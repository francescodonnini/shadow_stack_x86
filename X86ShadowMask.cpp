#include "MCTargetDesc/X86BaseInfo.h"
#include "X86ShadowStack.h"

#include "MCTargetDesc/X86MCTargetDesc.h"
#include "X86InstrInfo.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Statistic.h"
#include "llvm/CodeGen/LiveRegUnits.h"
#include "llvm/CodeGen/MachineFunction.h"
#include "llvm/CodeGen/MachineInstrBuilder.h"
#include "llvm/CodeGen/MachineRegisterInfo.h"
#include "llvm/CodeGen/TargetFrameLowering.h"
#include "llvm/CodeGen/TargetRegisterInfo.h"
#include "llvm/CodeGen/TargetSubtargetInfo.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/raw_ostream.h"

#define DEBUG_TYPE "x86-shadow-stack-mask"

STATISTIC(NumTotalMayStore, "Total mayStore instructions seen");
STATISTIC(NumModRMRipRel, "ModR/M stores: RIP-relative");
STATISTIC(NumModRMRspBase, "ModR/M stores: RSP base without index");
STATISTIC(NumModRMRbpFrame,
          "ModR/M stores: RBP base without index (RBP is the frame pointer)");
STATISTIC(NumModRMFsRel, "ModR/M stores: FS-relative constant disp");
STATISTIC(NumModRMFsReg, "ModR/M stores: FS-relative with base/index");
STATISTIC(NumModRMAbsDisp, "ModR/M stores: absolute disp32 only");
STATISTIC(NumModRMBaseDisp,
          "ModR/M stores: [base + disp] (in-place candidate)");
STATISTIC(NumModRMIndexed, "ModR/M stores: indexed addressing (SIB)");
STATISTIC(NumModRMAddr32, "ModR/M stores: 32-bit address size");
STATISTIC(NumModRMGsRel, "ModR/M stores: GS-relative");
STATISTIC(NumModRMVSIBScatter, "ModR/M stores: AVX-512 VSIB scatter");
STATISTIC(NumRegDest, "Stores to [reg] given as a register operand "
                      "(MOVDIR64B/ENQCMD)");
STATISTIC(NumImplicitStack, "Implicit stores: stack (PUSH/CALL/ENTER)");
STATISTIC(NumImplicitString, "Implicit stores: string (STOS/MOVS)");
STATISTIC(NumImplicitMaskMov, "Implicit stores: SIMD MASKMOV*");
STATISTIC(NumDirectMoffs, "Direct stores: moffs64 (MOV*ao*)");
STATISTIC(NumInlineAsm, "Opaque mayStore: inline assembly");
STATISTIC(NumPseudo, "Opaque mayStore: pseudo instructions");
STATISTIC(NumBarriers, "Non-store mayStore: barriers/side-effects");
STATISTIC(NumUnknownStores, "Unclassified mayStore instructions");

STATISTIC(NumToMask, "Stores that need a mask");
STATISTIC(NumToMaskFlagsLive, "Stores that need a mask: EFLAGS live");
STATISTIC(NumToMaskNoScratch, "Stores that need a scratch: no free register");
STATISTIC(NumToMaskFlagsLiveNoScratch,
          "Stores that need a scratch: EFLAGS live and no free register");

STATISTIC(NumUnmaskable, "Stores that write memory but can't be masked");
STATISTIC(NumMaskedInPlace, "Stores masked in place (btrq on the address reg)");
STATISTIC(NumDeferred,
          "Stores that need a mask, not masked yet (scratch or EFLAGS)");
STATISTIC(NumRspMasked, "RSP writes masked");
STATISTIC(NumRspDeferred,
          "RSP writes that need a mask, not masked yet (EFLAGS live)");

STATISTIC(NumRspBounded,
          "RSP writes: bounded (push/pop, add/sub/and imm, lea imm(%rsp))");
STATISTIC(NumRspLeave, "RSP writes: leave");
STATISTIC(NumRspUnbounded, "RSP writes: unbounded (mov/lea/sub reg/pop)");
STATISTIC(NumRspUnboundedFlagsLive,
          "RSP writes: leave/unbounded with EFLAGS live afterwards");

char X86ShadowStackMaskPass::ID = 0;

static RegisterPass<X86ShadowStackMaskPass>
    X("x86-shadow-stack-mask", "X86 Shadow Stack Mask Pass", false, false);

FunctionPass *llvm::createX86ShadowStackMaskPass() {
  return new X86ShadowStackMaskPass();
}

namespace {
enum class StoreKind {
  // ModR/M + SIB: staticamente sicure o gestibili senza scratch
  ModRM_RipRelative, // [rip + disp32]
  ModRM_RspBase,     // [rsp + disp] senza index -> sicura se rsp confinato
  ModRM_RbpFrame,    // [rbp + disp] senza index, rbp è il frame pointer
  ModRM_FsRelative,  // fs:[disp] senza base né index (TLS local-exec)
  ModRM_AbsDispOnly, // [disp32] senza base né index
  ModRM_BaseDisp,    // [base + disp] -> candidata a in-place sandboxing
  ModRM_Addr32,      // base/index a 32 bit -> non raggiunge la metà alta

  // ModR/M + SIB: richiedono calcolo indirizzo + maschera o gestione speciale
  ModRM_Indexed,      // [base + index*scale + disp] o [index*scale + disp]
  ModRM_FsReg,        // fs:[base + index*scale + disp] (TLS initial-exec)
  ModRM_GsRelative,   // gs:[...] -> da ispezionare / vietare se gs è riservato
  ModRM_VSIB_Scatter, // AVX-512 scatter con registro indice vettoriale

  // Destinazione in un operando registro, l'operando di memoria è la sorgente
  RegDest, // MOVDIR64B, ENQCMD, ENQCMDS

  // Senza ModR/M + SIB (o con ModR/M usato solo in lettura)
  Implicit_Stack,   // PUSH*, CALL*, ENTER (scrivono in [rsp])
  Implicit_String,  // STOS*, MOVS*, REP_STOS*, REP_MOVS* (scrivono in [rdi])
  Implicit_MaskMov, // MASKMOVQ / MASKMOVDQU (scrivono in [rdi])
  Direct_Moffs,     // MOV*ao* (indirizzo assoluto 64-bit)

  // Non-store o opache
  InlineAsm,           // Inline assembly (opaco)
  Pseudo,              // Pseudo istruzioni (espanse più avanti)
  BarrierOrSideEffect, // MFENCE, SFENCE, XSUSLDTRK, PAUSE, ecc.
  Unknown              // Rete di sicurezza: da ispezionare sempre
};

enum class RspWriteKind { None, Bounded, Leave, Unbounded };

constexpr MCPhysReg ScratchCandidates[] = {
    X86::R11, X86::R10, X86::R9,  X86::R8,  X86::RCX,
    X86::RDX, X86::RSI, X86::RDI, X86::RAX, X86::RBX,
    X86::R12, X86::R13, X86::R14, X86::R15, X86::RBP};

const char *storeKindToStr(StoreKind K) {
  switch (K) {
  case StoreKind::ModRM_RipRelative:
    return "ModRM_RipRelative";
  case StoreKind::ModRM_RspBase:
    return "ModRM_RspBase";
  case StoreKind::ModRM_RbpFrame:
    return "ModRM_RbpFrame";
  case StoreKind::ModRM_FsRelative:
    return "ModRM_FsRelative";
  case StoreKind::ModRM_AbsDispOnly:
    return "ModRM_AbsDispOnly";
  case StoreKind::ModRM_BaseDisp:
    return "ModRM_BaseDisp";
  case StoreKind::ModRM_Addr32:
    return "ModRM_Addr32";
  case StoreKind::ModRM_Indexed:
    return "ModRM_Indexed";
  case StoreKind::ModRM_FsReg:
    return "ModRM_FsReg";
  case StoreKind::ModRM_GsRelative:
    return "ModRM_GsRelative";
  case StoreKind::ModRM_VSIB_Scatter:
    return "ModRM_VSIB_Scatter";
  case StoreKind::RegDest:
    return "RegDest";
  case StoreKind::Implicit_Stack:
    return "Implicit_Stack";
  case StoreKind::Implicit_String:
    return "Implicit_String";
  case StoreKind::Implicit_MaskMov:
    return "Implicit_MaskMov";
  case StoreKind::Direct_Moffs:
    return "Direct_Moffs";
  case StoreKind::InlineAsm:
    return "InlineAsm";
  case StoreKind::Pseudo:
    return "Pseudo";
  case StoreKind::BarrierOrSideEffect:
    return "BarrierOrSideEffect";
  case StoreKind::Unknown:
    return "Unknown";
  }
  return "Invalid";
}

bool isVectorReg(Register Reg) {
  if (!Reg.isPhysical()) {
    return false;
  }

  MCRegister MCReg = Reg.asMCReg();
  return X86II::isXMMReg(MCReg) || X86II::isYMMReg(MCReg) ||
         X86II::isZMMReg(MCReg);
}

bool isStackImplicitWrite(unsigned Opc) {
  switch (Opc) {
  case X86::PUSHF16:
  case X86::PUSHF32:
  case X86::PUSHF64:
  case X86::PUSHA16:
  case X86::PUSHA32:
  case X86::ENTER:
    return true;
  default:
    return X86::isPUSH(Opc);
  }
}

bool isMaskMov(unsigned Opc) {
  switch (Opc) {
  case X86::MASKMOVDQU:
  case X86::MASKMOVDQU64:
  case X86::VMASKMOVDQU:
  case X86::VMASKMOVDQU64:
  case X86::MMX_MASKMOVQ:
  case X86::MMX_MASKMOVQ64:
    return true;
  default:
    return false;
  }
}

// La destinazione è il registro $dst, l'operando i512mem è la sorgente
bool isRegDest(unsigned Opc) {
  switch (Opc) {
  case X86::MOVDIR64B32:
  case X86::MOVDIR64B32_EVEX:
  case X86::MOVDIR64B64:
  case X86::MOVDIR64B64_EVEX:
  case X86::ENQCMD32:
  case X86::ENQCMD32_EVEX:
  case X86::ENQCMD64:
  case X86::ENQCMD64_EVEX:
  case X86::ENQCMDS32:
  case X86::ENQCMDS32_EVEX:
  case X86::ENQCMDS64:
  case X86::ENQCMDS64_EVEX:
    return true;
  default:
    return false;
  }
}

bool isNonStoreModRM(unsigned Opc) {
  switch (Opc) {
  case X86::PREFETCH:
  case X86::PREFETCHNTA:
  case X86::PREFETCHT0:
  case X86::PREFETCHT1:
  case X86::PREFETCHT2:
  case X86::PREFETCHW:
  case X86::PREFETCHWT1:
  case X86::PREFETCHRST2:
  case X86::PREFETCHIT0:
  case X86::PREFETCHIT1:
  case X86::VGATHERPF0DPDm:
  case X86::VGATHERPF0DPSm:
  case X86::VGATHERPF0QPDm:
  case X86::VGATHERPF0QPSm:
  case X86::VGATHERPF1DPDm:
  case X86::VGATHERPF1DPSm:
  case X86::VGATHERPF1QPDm:
  case X86::VGATHERPF1QPSm:
  case X86::VSCATTERPF0DPDm:
  case X86::VSCATTERPF0DPSm:
  case X86::VSCATTERPF0QPDm:
  case X86::VSCATTERPF0QPSm:
  case X86::VSCATTERPF1DPDm:
  case X86::VSCATTERPF1DPSm:
  case X86::VSCATTERPF1QPDm:
  case X86::VSCATTERPF1QPSm:
  case X86::CLFLUSH:
  case X86::CLFLUSHOPT:
  case X86::CLWB:
  case X86::CLDEMOTE:
  case X86::XRSTOR:
  case X86::XRSTOR64:
  case X86::XRSTORS:
  case X86::XRSTORS64:
  case X86::FXRSTOR:
  case X86::FXRSTOR64:
  case X86::LDMXCSR:
  case X86::VLDMXCSR:
  case X86::LDTILECFG:
  case X86::LDTILECFG_EVEX:
  case X86::INVPCID32:
  case X86::PTWRITEm:
  case X86::PTWRITE64m:
  case X86::LWPVAL32rmi:
  case X86::LWPVAL64rmi:
  case X86::LWPINS32rmi:
  case X86::LWPINS64rmi:
  case X86::RSTORSSP:
  case X86::CLRSSBSY:
    return true;
  default:
    return false;
  }
}

struct Classifier {
  const TargetRegisterInfo *TRI;
  const TargetRegisterClass *GR32;
  bool HasFP; // RBP è riservato come frame pointer

  StoreKind classify(const MachineInstr &MI) const;
  RspWriteKind classifyRspWrite(const MachineInstr &MI) const;
};

StoreKind Classifier::classify(const MachineInstr &MI) const {
  if (MI.isInlineAsm()) {
    return StoreKind::InlineAsm;
  }

  const auto &Desc = MI.getDesc();
  auto Opc = MI.getOpcode();
  auto TSFlags = Desc.TSFlags;
  if (MI.isPseudo() || X86II::isPseudo(TSFlags)) {
    return StoreKind::Pseudo;
  }

  auto Form = TSFlags & X86II::FormMask;
  if (MI.isCall() || isStackImplicitWrite(Opc)) {
    return StoreKind::Implicit_Stack;
  }

  if (isMaskMov(Opc)) {
    return StoreKind::Implicit_MaskMov;
  }

  if (isRegDest(Opc)) {
    // $dst è l'operando 0; con un registro a 32 bit l'indirizzo è a 32 bit
    if (GR32->contains(MI.getOperand(0).getReg())) {
      return StoreKind::ModRM_Addr32;
    }
    return StoreKind::RegDest;
  }

  if (Form == X86II::RawFrmMemOffs) {
    return StoreKind::Direct_Moffs;
  }

  if (Form == X86II::RawFrmDst || Form == X86II::RawFrmDstSrc ||
      (Form == X86II::RawFrm && (TSFlags & X86II::REP))) {
    return StoreKind::Implicit_String;
  }

  if (isNonStoreModRM(Opc)) {
    return StoreKind::BarrierOrSideEffect;
  }

  auto MemOpIdx = X86II::getMemoryOperandNo(TSFlags);
  if (MemOpIdx >= 0) {
    MemOpIdx += X86II::getOperandBias(Desc);
    if (MemOpIdx + X86::AddrNumOperands >
        static_cast<int>(MI.getNumOperands())) {
      return StoreKind::Unknown;
    }

    const auto &BaseOp = MI.getOperand(MemOpIdx + X86::AddrBaseReg);
    const auto &IndexOp = MI.getOperand(MemOpIdx + X86::AddrIndexReg);
    const auto &SegOp = MI.getOperand(MemOpIdx + X86::AddrSegmentReg);
    auto BaseReg = BaseOp.isReg() ? BaseOp.getReg() : Register();
    auto IndexReg = IndexOp.isReg() ? IndexOp.getReg() : Register();
    auto SegReg = SegOp.isReg() ? SegOp.getReg() : Register();
    if (isVectorReg(IndexReg)) {
      return StoreKind::ModRM_VSIB_Scatter;
    }

    if (SegReg == X86::GS) {
      return StoreKind::ModRM_GsRelative;
    }

    // L'address size a 32 bit va controllato prima di FS: l'indirizzo
    // lineare è fs_base + zext32(addr) e fs_base è un indirizzo user
    // (arch_prctl lo verifica), quindi neanche fs:[r32] può raggiungere la
    // metà alta. Controllando prima FS, queste store finirebbero in
    // ModRM_FsReg e verrebbero mascherate senza motivo.
    if ((BaseReg.isValid() && GR32->contains(BaseReg)) ||
        (IndexReg.isValid() && GR32->contains(IndexReg))) {
      return StoreKind::ModRM_Addr32;
    }

    if (SegReg == X86::FS) {
      if (!BaseReg.isValid() && !IndexReg.isValid()) {
        return StoreKind::ModRM_FsRelative;
      }
      return StoreKind::ModRM_FsReg;
    }

    if (IndexReg.isValid()) {
      return StoreKind::ModRM_Indexed;
    }

    if (!BaseReg.isValid()) {
      return StoreKind::ModRM_AbsDispOnly;
    }

    if (BaseReg == X86::RIP) {
      return StoreKind::ModRM_RipRelative;
    }

    if (BaseReg == X86::RSP) {
      return StoreKind::ModRM_RspBase;
    }

    if (BaseReg == X86::RBP && HasFP) {
      return StoreKind::ModRM_RbpFrame;
    }

    return StoreKind::ModRM_BaseDisp;
  }

  if (MI.getNumExplicitOperands() == 0 || Desc.hasUnmodeledSideEffects() ||
      Form == X86II::MRMSrcReg || Form == X86II::MRM0r)
    return StoreKind::BarrierOrSideEffect;

  return StoreKind::Unknown;
}

RspWriteKind Classifier::classifyRspWrite(const MachineInstr &MI) const {
  if (MI.isCall() || MI.isReturn() || !MI.modifiesRegister(X86::RSP, TRI)) {
    return RspWriteKind::None;
  }

  if (MI.isInlineAsm()) {
    return RspWriteKind::Unbounded;
  }

  auto Opc = MI.getOpcode();
  if (Opc == X86::LEAVE || Opc == X86::LEAVE64) {
    return RspWriteKind::Leave;
  }

  // Le definizioni implicite di RSP sono push/pop/pushf/popf/enter
  auto ExplicitDef = llvm::any_of(MI.operands(), [&](const MachineOperand &MO) {
    return MO.isReg() && MO.isDef() && !MO.isImplicit() && MO.getReg() &&
           TRI->regsOverlap(MO.getReg(), X86::RSP);
  });
  if (!ExplicitDef) {
    return RspWriteKind::Bounded;
  }

  switch (Opc) {
  case X86::ADD64ri8:
  case X86::ADD64ri32:
  case X86::SUB64ri8:
  case X86::SUB64ri32:
  case X86::AND64ri8:
  case X86::AND64ri32:
    return RspWriteKind::Bounded;
  case X86::LEA64r: {
    auto Base = MI.getOperand(1 + X86::AddrBaseReg).getReg();
    if (Base == X86::RSP && !MI.getOperand(1 + X86::AddrIndexReg).getReg() &&
        MI.getOperand(1 + X86::AddrDisp).isImm() &&
        !MI.getOperand(1 + X86::AddrSegmentReg).getReg()) {
      return RspWriteKind::Bounded;
    }
    return RspWriteKind::Unbounded;
  }
  default:
    return RspWriteKind::Unbounded;
  }
}

bool needsMask(StoreKind K) {
  switch (K) {
  case StoreKind::ModRM_RbpFrame:
  case StoreKind::ModRM_BaseDisp:
  case StoreKind::ModRM_Indexed:
  case StoreKind::ModRM_FsReg:
  case StoreKind::RegDest:
  case StoreKind::Implicit_String:
  case StoreKind::Implicit_MaskMov:
    return true;
  default:
    return false;
  }
}

// Store reali (o potenziali) che la fase 2 non sa mascherare: sono buchi
// nella protezione, non store sicure
bool isUnmaskable(StoreKind K) {
  switch (K) {
  case StoreKind::ModRM_GsRelative:
  case StoreKind::ModRM_VSIB_Scatter:
  case StoreKind::InlineAsm:
  case StoreKind::Pseudo:
  case StoreKind::Unknown:
    return true;
  default:
    return false;
  }
}

// [reg + imm]: la maschera si applica in-place sul registro base
bool canMaskInPlace(const MachineInstr &MI) {
  auto MemOpIdx = X86II::getMemoryOperandNo(MI.getDesc().TSFlags);
  if (MemOpIdx < 0)
    return false;
  MemOpIdx += X86II::getOperandBias(MI.getDesc());
  const auto &Disp = MI.getOperand(MemOpIdx + X86::AddrDisp);
  return Disp.isImm(); // Shadow stack non può stare negli ultimi 2GB degli
                       // indirizzi lato kernel
}

// Registro che contiene già tutto l'indirizzo di destinazione e che si può
// mascherare in place, oppure un registro nullo se serve uno scratch
Register inPlaceReg(const MachineInstr &MI, StoreKind K) {
  switch (K) {
  case StoreKind::ModRM_BaseDisp:
  case StoreKind::ModRM_RbpFrame: {
    if (!canMaskInPlace(MI)) {
      return Register();
    }
    auto MemOpIdx = X86II::getMemoryOperandNo(MI.getDesc().TSFlags) +
                    X86II::getOperandBias(MI.getDesc());
    return MI.getOperand(MemOpIdx + X86::AddrBaseReg).getReg();
  }
  case StoreKind::Implicit_String:
  case StoreKind::Implicit_MaskMov:
    return X86::RDI;
  case StoreKind::RegDest:
    return MI.getOperand(0).getReg();
  default:
    return Register();
  }
}

// btrq $63, Reg (EFLAGS dev'essere morto nel punto di inserimento)
void emitMask(MachineBasicBlock &MBB, MachineBasicBlock::iterator I,
              const DebugLoc &DL, Register Reg, const TargetInstrInfo *TII,
              const TargetRegisterInfo *TRI) {
  BuildMI(MBB, I, DL, TII->get(X86::BTR64ri8), Reg)
      .addReg(Reg)
      .addImm(63)
      ->addRegisterDead(X86::EFLAGS, TRI);
}

bool hasFreeScratch(const MachineInstr &MI, const LiveRegUnits &LiveBefore,
                    const MachineRegisterInfo &MRI,
                    const TargetRegisterInfo *TRI) {
  return llvm::any_of(ScratchCandidates, [&](MCPhysReg R) {
    return !MRI.isReserved(R) && !MI.readsRegister(R, TRI) &&
           !MI.modifiesRegister(R, TRI) && LiveBefore.available(R);
  });
}

void updateStat(StoreKind K) {
  ++NumTotalMayStore;
  switch (K) {
  case StoreKind::ModRM_RipRelative:
    ++NumModRMRipRel;
    break;
  case StoreKind::ModRM_RspBase:
    ++NumModRMRspBase;
    break;
  case StoreKind::ModRM_RbpFrame:
    ++NumModRMRbpFrame;
    break;
  case StoreKind::ModRM_FsRelative:
    ++NumModRMFsRel;
    break;
  case StoreKind::ModRM_AbsDispOnly:
    ++NumModRMAbsDisp;
    break;
  case StoreKind::ModRM_BaseDisp:
    ++NumModRMBaseDisp;
    break;
  case StoreKind::ModRM_Addr32:
    ++NumModRMAddr32;
    break;
  case StoreKind::ModRM_Indexed:
    ++NumModRMIndexed;
    break;
  case StoreKind::ModRM_FsReg:
    ++NumModRMFsReg;
    break;
  case StoreKind::ModRM_GsRelative:
    ++NumModRMGsRel;
    break;
  case StoreKind::ModRM_VSIB_Scatter:
    ++NumModRMVSIBScatter;
    break;
  case StoreKind::RegDest:
    ++NumRegDest;
    break;
  case StoreKind::Implicit_Stack:
    ++NumImplicitStack;
    break;
  case StoreKind::Implicit_String:
    ++NumImplicitString;
    break;
  case StoreKind::Implicit_MaskMov:
    ++NumImplicitMaskMov;
    break;
  case StoreKind::Direct_Moffs:
    ++NumDirectMoffs;
    break;
  case StoreKind::InlineAsm:
    ++NumInlineAsm;
    break;
  case StoreKind::Pseudo:
    ++NumPseudo;
    break;
  case StoreKind::BarrierOrSideEffect:
    ++NumBarriers;
    break;
  case StoreKind::Unknown:
    ++NumUnknownStores;
    break;
  }
}
} // namespace

bool X86ShadowStackMaskPass::runOnMachineFunction(MachineFunction &MF) {
  LLVM_DEBUG(dbgs() << "=== [Mask] Function: " << MF.getName() << " ===\n");

  const auto &ST = MF.getSubtarget();
  const auto *TII = ST.getInstrInfo();
  const auto *TRI = ST.getRegisterInfo();
  const auto &MRI = MF.getRegInfo();
  if (!MRI.tracksLiveness()) {
    report_fatal_error("x86-shadow-stack-mask: liveness is not tracked in " +
                       MF.getName());
  }

  Classifier C{TRI, TRI->getRegClass(X86::GR32RegClassID),
               ST.getFrameLowering()->hasFP(MF)};

  // Fase 1: analisi. Si raccolgono i punti da mascherare senza modificare
  // il blocco, altrimenti la scansione all'indietro rivedrebbe le maschere
  SmallVector<std::pair<MachineInstr *, Register>, 32> StoreSites;
  SmallVector<MachineInstr *, 8> RspSites;
  LiveRegUnits Units(*TRI);
  for (auto &MBB : MF) {
    Units.clear();
    Units.addLiveOuts(MBB);
    for (auto &MI : llvm::reverse(MBB)) {
      if (MI.isDebugInstr()) {
        continue;
      }

      // Units: registri vivi *dopo* MI (la maschera di RSP va dopo MI)
      auto K = C.classifyRspWrite(MI);
      switch (K) {
      case RspWriteKind::None:
        break;
      case RspWriteKind::Bounded:
        ++NumRspBounded;
        break;
      case RspWriteKind::Leave:
      case RspWriteKind::Unbounded: {
        if (K == RspWriteKind::Leave) {
          ++NumRspLeave;
        } else {
          ++NumRspUnbounded;
        }
        auto FlagsLive = !Units.available(X86::EFLAGS);
        if (FlagsLive) {
          ++NumRspUnboundedFlagsLive;
          ++NumRspDeferred;
        } else {
          RspSites.push_back(&MI);
        }
        LLVM_DEBUG(dbgs() << "  [RSP write" << (FlagsLive ? ", flags" : "")
                          << "] ";
                   MI.print(dbgs()));
        break;
      }
      }

      // Units: registri vivi *prima* di MI (la maschera delle store va prima)
      Units.stepBackward(MI);

      if (!MI.mayStore() || MI.isMetaInstruction()) {
        continue;
      }

      auto Kind = C.classify(MI);
      updateStat(Kind);
      if (isUnmaskable(Kind)) {
        ++NumUnmaskable;
      }

      auto FlagsLive = false;
      auto NoScratch = false;
      auto Masked = false;
      if (needsMask(Kind)) {
        ++NumToMask;
        FlagsLive = !Units.available(X86::EFLAGS);
        auto Reg = inPlaceReg(MI, Kind);
        auto Scratch = !Reg.isValid();
        NoScratch = Scratch && !hasFreeScratch(MI, Units, MRI, TRI);
        if (FlagsLive) {
          ++NumToMaskFlagsLive;
        }
        if (NoScratch) {
          ++NumToMaskNoScratch;
        }
        if (FlagsLive && NoScratch) {
          ++NumToMaskFlagsLiveNoScratch;
        }

        // Per ora solo il caso più semplice: maschera in place con EFLAGS
        // morti. Scratch e salvataggio dei flag arriveranno dopo
        if (!Scratch && !FlagsLive) {
          StoreSites.push_back({&MI, Reg});
          Masked = true;
        } else {
          ++NumDeferred;
        }
      }

      LLVM_DEBUG(dbgs() << "  [" << storeKindToStr(Kind)
                        << (FlagsLive ? ", flags" : "")
                        << (NoScratch ? ", no-scratch" : "")
                        << (Masked ? ", masked" : "") << "] ";
                 MI.print(dbgs()));
    }
  }

  // Fase 2: emissione
  for (auto [MI, Reg] : StoreSites) {
    emitMask(*MI->getParent(), MI->getIterator(), MI->getDebugLoc(), Reg, TII,
             TRI);
    ++NumMaskedInPlace;
  }

  for (auto *MI : RspSites) {
    emitMask(*MI->getParent(), std::next(MI->getIterator()), MI->getDebugLoc(),
             X86::RSP, TII, TRI);
    ++NumRspMasked;
  }

  return !StoreSites.empty() || !RspSites.empty();
}