#include "MCTargetDesc/X86BaseInfo.h"
#include "X86ShadowStack.h"

#include "MCTargetDesc/X86MCTargetDesc.h"
#include "X86InstrInfo.h"
#include "X86MachineFunctionInfo.h"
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
#include <optional>

#define DEBUG_TYPE "x86-shadow-stack-mask"

STATISTIC(NumTotalMayStore, "Total mayStore instructions seen");
STATISTIC(NumUnknownStores, "Unclassified mayStore instructions");

STATISTIC(NumToMask, "Stores that need a mask");
STATISTIC(NumToMaskFlagsLive, "Stores that need a mask: EFLAGS live");
STATISTIC(NumToMaskNoScratch, "Stores that need a scratch: no free register");
STATISTIC(NumToMaskFlagsLiveNoScratch,
          "Stores that need a scratch: EFLAGS live and no free register");

STATISTIC(NumUnmaskable, "Stores that write memory but can't be masked");
STATISTIC(NumMaskedInPlace, "Stores masked in place (btrq on the address reg)");
STATISTIC(NumDeferred,
          "Stores that need a mask, not masked yet (no scratch or RSP read)");
STATISTIC(NumRspMasked, "RSP writes masked");
STATISTIC(
    NumRspDeferred,
    "RSP writes that need a mask, not masked yet (EFLAGS live, no scratch)");
STATISTIC(NumRspBounded,
          "RSP writes: bounded (push/pop, add/sub/and imm, lea imm(%rsp))");
STATISTIC(NumRspLeave, "RSP writes: leave");
STATISTIC(NumRspUnbounded, "RSP writes: unbounded (mov/lea/sub reg/pop)");
STATISTIC(NumRspFlagsLive,
          "RSP writes: leave/unbounded with EFLAGS live afterwards");
STATISTIC(NumMaskedWithScratch,
          "Stores masked via LEA + btrq using a free scratch register");
STATISTIC(NumMaskedInPlaceFlags,
          "Stores masked in place preserving live EFLAGS");
STATISTIC(NumMaskedWithScratchFlags,
          "Stores masked via LEA + scratch preserving live EFLAGS");
STATISTIC(NumRspMaskedFlags, "RSP writes masked preserving live EFLAGS");
STATISTIC(NumMaskedSpillScratch,
          "Stores masked via LEA + spilled scratch register");
STATISTIC(NumMaskedSpillScratchFlags,
          "Stores masked via LEA + spilled scratch preserving live EFLAGS");
STATISTIC(NumRspMaskedFlagsSpill,
          "RSP writes masked preserving live EFLAGS with spilled scratch");

char X86ShadowStackMaskPass::ID = 0;

static RegisterPass<X86ShadowStackMaskPass>
    X("x86-shadow-stack-mask", "X86 Shadow Stack Mask Pass", false, false);

FunctionPass *llvm::createX86ShadowStackMaskPass() {
  return new X86ShadowStackMaskPass();
}

// Categorie dell'indirizzo di destinazione di una store. Ogni voce genera:
// il valore di StoreAddrKind, il nome stampato nei log di debug e la
// statistica NumStore<Nome> con la sua descrizione.
// Per aggiungere una categoria basta aggiungere una riga qui.
#define STORE_ADDR_KINDS(X)                                                    \
  /* ModR/M + SIB: staticamente sicure o gestibili senza scratch */            \
  /* [rip + disp32] */                                                         \
  X(ModRM_RipRelative, "ModR/M stores: RIP-relative")                          \
  /* [rsp + disp] senza index -> sicura se rsp confinato */                    \
  X(ModRM_RspBase, "ModR/M stores: RSP base without index")                    \
  /* [rbp + disp] senza index, rbp è il frame pointer */                       \
  X(ModRM_RbpFrame,                                                            \
    "ModR/M stores: RBP base without index (RBP is the frame pointer)")        \
  /* fs:[disp] senza base né index (TLS local-exec) */                         \
  X(ModRM_FsRelative, "ModR/M stores: FS-relative constant disp")              \
  /* [disp32] senza base né index */                                           \
  X(ModRM_AbsDispOnly, "ModR/M stores: absolute disp32 only")                  \
  /* [base + disp] -> candidata a in-place sandboxing */                       \
  X(ModRM_BaseDisp, "ModR/M stores: [base + disp] (in-place candidate)")       \
  /* base/index a 32 bit -> non raggiunge la metà alta */                      \
  X(ModRM_Addr32, "ModR/M stores: 32-bit address size")                        \
                                                                               \
  /* ModR/M + SIB: richiedono calcolo indirizzo + maschera o gestione */       \
  /* speciale */                                                               \
  /* [base + index*scale + disp] o [index*scale + disp] */                     \
  X(ModRM_Indexed, "ModR/M stores: indexed addressing (SIB)")                  \
  /* fs:[base + index*scale + disp] (TLS initial-exec) */                      \
  X(ModRM_FsReg, "ModR/M stores: FS-relative with base/index")                 \
  /* gs:[...] -> da ispezionare / vietare se gs è riservato */                 \
  X(ModRM_GsRelative, "ModR/M stores: GS-relative")                            \
  /* AVX-512 scatter con registro indice vettoriale */                         \
  X(ModRM_VSIB_Scatter, "ModR/M stores: AVX-512 VSIB scatter")                 \
                                                                               \
  /* Destinazione in un operando registro, l'operando di memoria è la */       \
  /* sorgente: MOVDIR64B, ENQCMD, ENQCMDS */                                   \
  X(RegDest, "Stores to [reg] given as a register operand (MOVDIR64B/ENQCMD)") \
                                                                               \
  /* Senza ModR/M + SIB (o con ModR/M usato solo in lettura) */                \
  /* PUSH*, CALL*, ENTER (scrivono in [rsp]) */                                \
  X(Implicit_Stack, "Implicit stores: stack (PUSH/CALL/ENTER)")                \
  /* STOS*, MOVS*, REP_STOS*, REP_MOVS* (scrivono in [rdi]) */                 \
  X(Implicit_String, "Implicit stores: string (STOS/MOVS)")                    \
  /* MASKMOVQ / MASKMOVDQU (scrivono in [rdi]) */                              \
  X(Implicit_MaskMov, "Implicit stores: SIMD MASKMOV*")                        \
  /* MOV*ao* (indirizzo assoluto 64-bit) */                                    \
  X(Direct_Moffs, "Direct stores: moffs64 (MOV*ao*)")                          \
                                                                               \
  /* Non-store o opache */                                                     \
  /* Inline assembly (opaco) */                                                \
  X(InlineAsm, "Opaque mayStore: inline assembly")                             \
  /* Pseudo istruzioni (espanse più avanti) */                                 \
  X(Pseudo, "Opaque mayStore: pseudo instructions")                            \
  /* MFENCE, SFENCE, XSUSLDTRK, PAUSE, ecc. */                                 \
  X(BarrierOrSideEffect, "Non-store mayStore: barriers/side-effects")

namespace {
enum class StoreAddrKind {
#define X(Name, Desc) Name,
  STORE_ADDR_KINDS(X)
#undef X
};

// Una statistica per categoria, nello stesso ordine di StoreAddrKind
llvm::Statistic StoreAddrKindStats[] = {
#define X(Name, Desc) {DEBUG_TYPE, "NumStore" #Name, Desc},
    STORE_ADDR_KINDS(X)
#undef X
};

const char *const StoreAddrKindNames[] = {
#define X(Name, Desc) #Name,
    STORE_ADDR_KINDS(X)
#undef X
};
#undef STORE_ADDR_KINDS

enum class RspUpdateKind { Bounded, Leave, Unbounded };

constexpr MCPhysReg ScratchCandidates[] = {
    X86::R11, X86::R10, X86::R9,  X86::R8,  X86::RCX,
    X86::RDX, X86::RSI, X86::RDI, X86::RAX, X86::RBX,
    X86::R12, X86::R13, X86::R14, X86::R15, X86::RBP};

[[maybe_unused]] const char *storeKindToStr(StoreAddrKind K) {
  return StoreAddrKindNames[static_cast<unsigned>(K)];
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

enum class MaskMode { InPlace, WithScratch, SpillScratch };

struct StoreMaskPlan {
  MachineInstr *MI;
  MaskMode Mode;
  Register TargetReg; // BaseReg (InPlace), ScratchReg (WithScratch),
                      // SpillReg (SpillScratch), NoReg se non mascherabile
  bool FlagsLive;
};

struct RspMaskPlan {
  MachineInstr *MI;
  Register ScratchReg; // usato solo se FlagsLive == true
  bool FlagsLive;
  bool SpillScratch; // true se ScratchReg è vivo e va salvato sullo stack
};

std::optional<unsigned> getMemOpIdx(const MachineInstr &MI) {
  const auto &Desc = MI.getDesc();
  int Idx = X86II::getMemoryOperandNo(Desc.TSFlags);
  if (Idx < 0) {
    return std::nullopt;
  }

  unsigned MemIdx = static_cast<unsigned>(Idx + X86II::getOperandBias(Desc));
  if (MemIdx + X86::AddrNumOperands > MI.getNumOperands()) {
    return std::nullopt;
  }

  return MemIdx;
}

// Registro che contiene già tutto l'indirizzo di destinazione e che si può
// mascherare in place, oppure un registro nullo se serve uno scratch
Register inPlaceReg(const MachineInstr &MI, StoreAddrKind K) {
  switch (K) {
  case StoreAddrKind::ModRM_BaseDisp:
  case StoreAddrKind::ModRM_RbpFrame: {
    auto MemIdx = getMemOpIdx(MI);
    if (!MemIdx || !MI.getOperand(*MemIdx + X86::AddrDisp).isImm()) {
      return Register();
    }

    return MI.getOperand(*MemIdx + X86::AddrBaseReg).getReg();
  }
  case StoreAddrKind::Implicit_String:
  case StoreAddrKind::Implicit_MaskMov:
    return X86::RDI;
  case StoreAddrKind::RegDest:
    return MI.getOperand(0).getReg();
  default:
    return Register();
  }
}

// AH/BH/CH/DH non si possono codificare in un'istruzione con prefisso REX
// (con REX quelle codifiche diventano SPL/BPL/SIL/DIL). Se MI ne usa uno,
// l'operando di memoria riscritto non può contenere R8-R15, che richiedono REX
bool usesHighByteReg(const MachineInstr &MI) {
  return llvm::any_of(MI.operands(), [](const MachineOperand &MO) {
    if (!MO.isReg()) {
      return false;
    }

    auto R = MO.getReg();
    return R == X86::AH || R == X86::BH || R == X86::CH || R == X86::DH;
  });
}

// Registro utilizzabile come scratch per MI, indipendentemente dalla liveness
bool canUseAsScratch(MCPhysReg R, const MachineInstr &MI,
                     const MachineRegisterInfo &MRI,
                     const TargetRegisterInfo *TRI, Register Exclude) {
  if (R == Exclude || MRI.isReserved(R) || MI.readsRegister(R, TRI) ||
      MI.modifiesRegister(R, TRI)) {
    return false;
  }

  return !(X86II::isX86_64ExtendedReg(R) && usesHighByteReg(MI));
}

Register findScratch(const MachineInstr &MI, const LiveRegUnits &LiveBefore,
                     const MachineRegisterInfo &MRI,
                     const TargetRegisterInfo *TRI,
                     Register Exclude = Register()) {
  for (auto R : ScratchCandidates) {
    if (canUseAsScratch(R, MI, MRI, TRI, Exclude) && LiveBefore.available(R)) {
      return R;
    }
  }

  return Register();
}

Register findSpillScratch(const MachineInstr &MI,
                          const MachineRegisterInfo &MRI,
                          const TargetRegisterInfo *TRI,
                          Register Exclude = Register()) {
  for (auto R : ScratchCandidates) {
    if (canUseAsScratch(R, MI, MRI, TRI, Exclude)) {
      return R;
    }
  }

  return Register();
}

// MI legge RSP fuori dall'operando di memoria (es. come valore da scrivere)
bool readsRspOutsideAddr(const MachineInstr &MI, unsigned MemIdx,
                         const TargetRegisterInfo *TRI) {
  for (unsigned I = 0, E = MI.getNumOperands(); I != E; ++I) {
    if (I >= MemIdx && I < MemIdx + X86::AddrNumOperands) {
      continue;
    }
    const auto &MO = MI.getOperand(I);
    if (MO.isReg() && MO.readsReg() && MO.getReg() &&
        TRI->regsOverlap(MO.getReg(), X86::RSP)) {
      return true;
    }
  }
  return false;
}

StoreMaskPlan planStoreMask(MachineInstr &MI, StoreAddrKind Kind,
                            const LiveRegUnits &LiveBefore,
                            const MachineRegisterInfo &MRI,
                            const TargetRegisterInfo *TRI,
                            Register RspScratch) {
  bool FlagsLive = !LiveBefore.available(X86::EFLAGS);

  if (Register BaseReg = inPlaceReg(MI, Kind)) {
    return {&MI, MaskMode::InPlace, BaseReg, FlagsLive};
  }

  if (Register ScratchReg = findScratch(MI, LiveBefore, MRI, TRI, RspScratch)) {
    return {&MI, MaskMode::WithScratch, ScratchReg, FlagsLive};
  }

  auto MemIdx = getMemOpIdx(MI);
  if (!MemIdx || readsRspOutsideAddr(MI, *MemIdx, TRI)) {
    return {&MI, MaskMode::SpillScratch, Register(), FlagsLive};
  }

  auto SpillReg = findSpillScratch(MI, MRI, TRI, RspScratch);
  return {&MI, MaskMode::SpillScratch, SpillReg, FlagsLive};
}

struct Classifier {
  const TargetRegisterInfo *TRI;
  const TargetRegisterClass *GR32;
  bool HasFP; // RBP è riservato come frame pointer

  std::optional<RspUpdateKind> classifyRspUpdate(const MachineInstr &MI) const;
  std::optional<StoreAddrKind> classifyStoreAddr(const MachineInstr &MI) const;
};

/// Ci sono alcune istruzioni come call e push che usano il registro %rsp in
/// modo implicito, in questo caso abbiamo due opzioni:
/// * Maschera all'uso: mascherare il registro %rsp prima di ogni istruzione che
/// usi %rsp in questo modo,
/// * Maschera alla definizione: mascherare il registro %rsp quando viene
/// modificato.
/// Attualmente stiamo usando la seconda strategia perché le istruzioni da
/// coprire sono molto meno frequenti di quelle che usano %rsp indirettamente e
/// inoltre tutte le istruzioni che ne fanno quell'uso modificano %rsp di un
/// piccolo offset.
/// ATTENZIONE: la seconda strategia è sicuramente più efficiente ma è
/// particolarmente esposta alle modifiche di %rsp effettuate da codice non
/// istrumentato come quello che si trova all'interno di glibc. Vulnerabilità
/// note:
/// * longjmp/setjmp
/// * unwinder delle eccezioni di C++ (libgcc)
/// * setcontext/swapcontext
/// * sigreturn
std::optional<RspUpdateKind>
Classifier::classifyRspUpdate(const MachineInstr &MI) const {
  if (MI.isCall() || MI.isReturn() || !MI.modifiesRegister(X86::RSP, TRI)) {
    return std::nullopt;
  }

  if (MI.isInlineAsm()) {
    return RspUpdateKind::Unbounded;
  }

  auto Opc = MI.getOpcode();
  if (Opc == X86::LEAVE || Opc == X86::LEAVE64) {
    return RspUpdateKind::Leave;
  }

  // Le definizioni implicite di RSP sono push/pop/pushf/popf/enter
  auto IsExplicit = llvm::any_of(MI.operands(), [&](const MachineOperand &MO) {
    return MO.isReg() &&                            // l'operando è un registro
           MO.isDef() &&                            // viene scritto
           !MO.isImplicit() &&                      // è esplicito
           MO.getReg() &&                           // non è il registro nullo
           TRI->regsOverlap(MO.getReg(), X86::RSP); // RSP, ESP, SP, SPL
  });
  if (!IsExplicit) {
    return RspUpdateKind::Bounded;
  }

  switch (Opc) {
  case X86::ADD64ri8:
  case X86::ADD64ri32:
  case X86::SUB64ri8:
  case X86::SUB64ri32:
  case X86::AND64ri8:
  case X86::AND64ri32:
    // Queste istruzioni modificano lo stack pointer usando operazioni
    // aritmetiche o logiche con operandi al più di 32 bit, spostano RSP di al
    // più ±2³¹ (o azzerano bit): partendo dalla metà bassa si resta lì, si
    // entra nella zona non canonica o si arriva negli ultimi 2 GiB, mai nello
    // shadow
    return RspUpdateKind::Bounded;
  case X86::LEA64r: {
    auto Mem = getMemOpIdx(MI);
    // bounded solo se è esattamente RSP + imm32: base RSP, niente index, disp
    // immediato, niente segmento. Se base non è RSP non è possibile fare
    // ipotesi sul nuovo valore di RSP La presenza dell'indice renderebbe il
    // registro tramite il quale si calcola il valore di RSP un valore
    // arbitrario Un valore immediato è al più 32 bit quindi se RSP è il
    // registro base non c'è pericolo che l'indirizzo finale calcolato da lea
    // possa andare a toccare la parte alta dello spazio d'indirizzamento Se non
    // è stato specificato nessun prefisso di segmento (e valgono le condizioni
    // sopra) allora non è possibile che rsp punterà nella zona protetta
    if (Mem && MI.getOperand(*Mem + X86::AddrBaseReg).getReg() == X86::RSP &&
        !MI.getOperand(*Mem + X86::AddrIndexReg).getReg() &&
        MI.getOperand(*Mem + X86::AddrDisp).isImm() &&
        !MI.getOperand(*Mem + X86::AddrSegmentReg).getReg()) {
      return RspUpdateKind::Bounded;
    }

    return RspUpdateKind::Unbounded;
  }
  default:
    return RspUpdateKind::Unbounded;
  }
}

std::optional<StoreAddrKind>
Classifier::classifyStoreAddr(const MachineInstr &MI) const {
  if (MI.isInlineAsm()) {
    return StoreAddrKind::InlineAsm;
  }

  const auto &Desc = MI.getDesc();
  auto Opc = MI.getOpcode();
  auto TSFlags = Desc.TSFlags;
  if (MI.isPseudo() || X86II::isPseudo(TSFlags)) {
    return StoreAddrKind::Pseudo;
  }

  auto Form = TSFlags & X86II::FormMask;
  if (MI.isCall() || isStackImplicitWrite(Opc)) {
    return StoreAddrKind::Implicit_Stack;
  }

  if (isMaskMov(Opc)) {
    return StoreAddrKind::Implicit_MaskMov;
  }

  if (isRegDest(Opc)) {
    // $dst è l'operando 0; con un registro a 32 bit l'indirizzo è a 32 bit
    if (GR32->contains(MI.getOperand(0).getReg())) {
      return StoreAddrKind::ModRM_Addr32;
    }

    return StoreAddrKind::RegDest;
  }

  if (Form == X86II::RawFrmMemOffs) {
    return StoreAddrKind::Direct_Moffs;
  }

  if (Form == X86II::RawFrmDst || Form == X86II::RawFrmDstSrc ||
      (Form == X86II::RawFrm && (TSFlags & X86II::REP))) {
    return StoreAddrKind::Implicit_String;
  }

  if (isNonStoreModRM(Opc)) {
    return StoreAddrKind::BarrierOrSideEffect;
  }

  auto MemOpIdx = X86II::getMemoryOperandNo(TSFlags);
  if (MemOpIdx >= 0) {
    MemOpIdx += X86II::getOperandBias(Desc);
    if (MemOpIdx + X86::AddrNumOperands >
        static_cast<int>(MI.getNumOperands())) {
      return std::nullopt;
    }

    const auto &BaseOp = MI.getOperand(MemOpIdx + X86::AddrBaseReg);
    const auto &IndexOp = MI.getOperand(MemOpIdx + X86::AddrIndexReg);
    const auto &SegOp = MI.getOperand(MemOpIdx + X86::AddrSegmentReg);
    auto BaseReg = BaseOp.isReg() ? BaseOp.getReg() : Register();
    auto IndexReg = IndexOp.isReg() ? IndexOp.getReg() : Register();
    auto SegReg = SegOp.isReg() ? SegOp.getReg() : Register();
    if (isVectorReg(IndexReg)) {
      return StoreAddrKind::ModRM_VSIB_Scatter;
    }

    if (SegReg == X86::GS) {
      return StoreAddrKind::ModRM_GsRelative;
    }

    // L'address size a 32 bit va controllato prima di FS: l'indirizzo
    // lineare è fs_base + zext32(addr) e fs_base è un indirizzo user
    // (arch_prctl lo verifica), quindi neanche fs:[r32] può raggiungere la
    // metà alta. Controllando prima FS, queste store finirebbero in
    // ModRM_FsReg e verrebbero mascherate senza motivo.
    if ((BaseReg.isValid() && GR32->contains(BaseReg)) ||
        (IndexReg.isValid() && GR32->contains(IndexReg))) {
      return StoreAddrKind::ModRM_Addr32;
    }

    if (SegReg == X86::FS) {
      if (!BaseReg.isValid() && !IndexReg.isValid()) {
        return StoreAddrKind::ModRM_FsRelative;
      }

      return StoreAddrKind::ModRM_FsReg;
    }

    if (IndexReg.isValid()) {
      return StoreAddrKind::ModRM_Indexed;
    }

    if (!BaseReg.isValid()) {
      return StoreAddrKind::ModRM_AbsDispOnly;
    }

    if (BaseReg == X86::RIP) {
      return StoreAddrKind::ModRM_RipRelative;
    }

    if (BaseReg == X86::RSP) {
      return StoreAddrKind::ModRM_RspBase;
    }

    if (BaseReg == X86::RBP && HasFP) {
      return StoreAddrKind::ModRM_RbpFrame;
    }

    return StoreAddrKind::ModRM_BaseDisp;
  }

  if (MI.getNumExplicitOperands() == 0 || Desc.hasUnmodeledSideEffects() ||
      Form == X86II::MRMSrcReg || Form == X86II::MRM0r) {
    return StoreAddrKind::BarrierOrSideEffect;
  }

  return std::nullopt;
}

bool storeAddrNeedsMask(StoreAddrKind K) {
  switch (K) {
  case StoreAddrKind::ModRM_RbpFrame:
  case StoreAddrKind::ModRM_BaseDisp:
  case StoreAddrKind::ModRM_Indexed:
  case StoreAddrKind::ModRM_FsReg:
  case StoreAddrKind::RegDest:
  case StoreAddrKind::Implicit_String:
  case StoreAddrKind::Implicit_MaskMov:
    return true;
  default:
    return false;
  }
}

// Store reali (o potenziali) attualmente il pass non è in grado di proteggere
bool isUnmaskableStore(StoreAddrKind K) {
  switch (K) {
  case StoreAddrKind::ModRM_GsRelative:
  case StoreAddrKind::ModRM_VSIB_Scatter:
  case StoreAddrKind::InlineAsm:
  case StoreAddrKind::Pseudo:
    return true;
  default:
    return false;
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

void emitRspAdjust(MachineBasicBlock &MBB, MachineBasicBlock::iterator I,
                   const DebugLoc &DL, int64_t Offset,
                   const TargetInstrInfo *TII) {
  BuildMI(MBB, I, DL, TII->get(X86::LEA64r), X86::RSP)
      .addReg(X86::RSP)
      .addImm(1)
      .addReg(0)
      .addImm(Offset)
      .addReg(0);
}

void emitAddFsBase(MachineBasicBlock &MBB, MachineBasicBlock::iterator I,
                   const DebugLoc &DL, Register Reg, const TargetInstrInfo *TII,
                   const TargetRegisterInfo *TRI) {
  BuildMI(MBB, I, DL, TII->get(X86::ADD64rm), Reg)
      .addReg(Reg)
      .addReg(0)       // Base
      .addImm(1)       // Scale
      .addReg(0)       // Index
      .addImm(0)       // Disp
      .addReg(X86::FS) // Segment
      ->addRegisterDead(X86::EFLAGS, TRI);
}

// Preserva EFLAGS (e la red zone se attiva) attorno a btrq $63, Reg.
// Richiede che RSP sia già confinato in user space
void emitMaskPreservingFlags(MachineBasicBlock &MBB,
                             MachineBasicBlock::iterator I, const DebugLoc &DL,
                             Register Reg, bool UsesRedZone,
                             const TargetInstrInfo *TII,
                             const TargetRegisterInfo *TRI,
                             bool AddFsBase = false) {
  assert(Reg != X86::RSP &&
         "Cannot mask RSP directly between PUSHF64 and POPF64");
  if (UsesRedZone) {
    emitRspAdjust(MBB, I, DL, -128, TII);
  }

  auto PushF = BuildMI(MBB, I, DL, TII->get(X86::PUSHF64));
  for (auto &MO : PushF->implicit_operands()) {
    if (MO.isReg() && MO.getReg() == X86::DF && MO.isUse()) {
      MO.setIsUndef(true);
    }
  }

  if (AddFsBase) {
    emitAddFsBase(MBB, I, DL, Reg, TII, TRI);
  }

  emitMask(MBB, I, DL, Reg, TII, TRI);
  BuildMI(MBB, I, DL, TII->get(X86::POPF64));
  if (UsesRedZone) {
    emitRspAdjust(MBB, I, DL, 128, TII);
  }
}

// Materializza l'indirizzo effettivo in Scratch con LEA64r (linearizzando
// eventuale prefisso FS tramite %fs:0), applica btrq $63 e riscrive l'operando
// di memoria di MI in [Scratch]. Se SpillScratch è true, salva e ripristina
// Scratch sullo stack attorno a MI.
void emitScratchMask(MachineInstr &MI, Register Scratch, bool FlagsLive,
                     bool UsesRedZone, bool SpillScratch,
                     const TargetInstrInfo *TII,
                     const TargetRegisterInfo *TRI) {
  auto MemIdx = getMemOpIdx(MI);
  assert(MemIdx && "Scratch masking requires a ModR/M memory operand");
  assert(Scratch.isValid() && "Scratch masking requires a valid register");

  auto &MBB = *MI.getParent();
  auto BeforeMI = MI.getIterator();
  auto AfterMI = std::next(BeforeMI);
  const auto &DL = MI.getDebugLoc();

  auto BaseOp = MI.getOperand(*MemIdx + X86::AddrBaseReg);
  auto ScaleOp = MI.getOperand(*MemIdx + X86::AddrScaleAmt);
  auto IndexOp = MI.getOperand(*MemIdx + X86::AddrIndexReg);
  auto DispOp = MI.getOperand(*MemIdx + X86::AddrDisp);

  bool BaseIsRsp = BaseOp.isReg() && BaseOp.getReg() == X86::RSP;
  int64_t RspDelta = UsesRedZone ? 136 : 8;

  // Rimuove isKill per non invalidare eventuali altri usi in MI (es. dato
  // sorgente)
  if (BaseOp.isReg()) {
    BaseOp.setIsKill(false);
  }
  if (IndexOp.isReg()) {
    IndexOp.setIsKill(false);
  }

  if (SpillScratch) {
    if (UsesRedZone) {
      emitRspAdjust(MBB, BeforeMI, DL, -128, TII);
    }
    BuildMI(MBB, BeforeMI, DL, TII->get(X86::PUSH64r)).addReg(Scratch);
  }

  // LEA64r: 1 def + 5 operandi di memoria (segmento sempre NoReg)
  BuildMI(MBB, BeforeMI, DL, TII->get(X86::LEA64r), Scratch)
      .add(BaseOp)
      .add(ScaleOp)
      .add(IndexOp)
      .add(DispOp)
      .addReg(0);
  if (SpillScratch && BaseIsRsp) {
    BuildMI(MBB, BeforeMI, DL, TII->get(X86::LEA64r), Scratch)
        .addReg(Scratch)
        .addImm(1)
        .addReg(0)
        .addImm(RspDelta)
        .addReg(0);
  }

  auto &SegOp = MI.getOperand(*MemIdx + X86::AddrSegmentReg);
  bool IsFsRel = SegOp.isReg() && SegOp.getReg() == X86::FS;
  // Con SpillScratch la red zone è già stata superata sopra
  bool MaskRedZone = UsesRedZone && !SpillScratch;
  if (FlagsLive) {
    emitMaskPreservingFlags(MBB, BeforeMI, DL, Scratch, MaskRedZone, TII, TRI,
                            IsFsRel);
  } else {
    if (IsFsRel) {
      emitAddFsBase(MBB, BeforeMI, DL, Scratch, TII, TRI);
    }
    emitMask(MBB, BeforeMI, DL, Scratch, TII, TRI);
  }

  // Riscrive l'operando di memoria di MI in [Scratch] (rimuovendo FS se già
  // sommato in Scratch)
  MI.getOperand(*MemIdx + X86::AddrBaseReg).ChangeToRegister(Scratch, false);
  MI.getOperand(*MemIdx + X86::AddrScaleAmt).ChangeToImmediate(1);
  MI.getOperand(*MemIdx + X86::AddrIndexReg)
      .ChangeToRegister(Register(), false);
  MI.getOperand(*MemIdx + X86::AddrDisp).ChangeToImmediate(0);
  if (IsFsRel) {
    SegOp.ChangeToRegister(Register(), false);
  }

  if (SpillScratch) {
    assert(!MI.readsRegister(X86::RSP, TRI) &&
           "SpillScratch store reads RSP as a non-address operand");
    // POP64r e LEA64r non modificano EFLAGS
    BuildMI(MBB, AfterMI, DL, TII->get(X86::POP64r), Scratch);
    if (UsesRedZone) {
      emitRspAdjust(MBB, AfterMI, DL, 128, TII);
    }
  }
}

void emitRspMaskPreservingFlags(MachineInstr &MI, Register Scratch,
                                bool UsesRedZone, const TargetInstrInfo *TII,
                                const TargetRegisterInfo *TRI) {
  auto &MBB = *MI.getParent();
  auto BeforeMI = MI.getIterator();
  auto AfterMI = std::next(BeforeMI);
  const auto &DL = MI.getDebugLoc();
  // Prima di MI: salva il vecchio RSP (sicuramente user space)
  BuildMI(MBB, BeforeMI, DL, TII->get(X86::MOV64rr), Scratch).addReg(X86::RSP);
  // Dopo MI: ripristina il vecchio RSP per pushfq/popfq senza alterare EFLAGS
  BuildMI(MBB, AfterMI, DL, TII->get(X86::XCHG64rr), X86::RSP)
      .addDef(Scratch)
      .addReg(X86::RSP)
      .addReg(Scratch);
  emitMaskPreservingFlags(MBB, AfterMI, DL, Scratch, UsesRedZone, TII, TRI);
  BuildMI(MBB, AfterMI, DL, TII->get(X86::MOV64rr), X86::RSP).addReg(Scratch);
}

// Maschera il nuovo RSP preservando EFLAGS quando tutti i GPR sono vivi.
void emitRspMaskSpillScratch(MachineInstr &MI, Register Scratch,
                             bool UsesRedZone, const TargetInstrInfo *TII,
                             const TargetRegisterInfo *TRI) {
  assert(Scratch.isValid() && "RspMaskSpillScratch requires a valid register");
  auto &MBB = *MI.getParent();
  auto BeforeMI = MI.getIterator();
  auto AfterMI = std::next(BeforeMI);
  const auto &DL = MI.getDebugLoc();
  auto ReadsRsp = MI.readsRegister(X86::RSP, TRI);
  int64_t RspDelta = UsesRedZone ? 136 : 8;
  if (UsesRedZone) {
    emitRspAdjust(MBB, BeforeMI, DL, -128, TII);
  }

  BuildMI(MBB, BeforeMI, DL, TII->get(X86::PUSH64r)).addReg(Scratch);
  BuildMI(MBB, BeforeMI, DL, TII->get(X86::MOV64rr), Scratch).addReg(X86::RSP);
  if (ReadsRsp) {
    emitRspAdjust(MBB, BeforeMI, DL, RspDelta, TII);
  }

  // Dopo MI: ripristina il vecchio RSP sicuro per pushfq/popfq (no EFLAGS)
  BuildMI(MBB, AfterMI, DL, TII->get(X86::XCHG64rr), X86::RSP)
      .addDef(Scratch)
      .addReg(X86::RSP)
      .addReg(Scratch);

  // Red zone già superata sopra: passa UsesRedZone = false
  emitMaskPreservingFlags(MBB, AfterMI, DL, Scratch, /*UsesRedZone=*/false, TII,
                          TRI);

  // Scambia il nuovo RSP mascherato con il valore originale di Scratch in
  // [rsp], poi installa il nuovo RSP mascherato da [rsp] senza toccare EFLAGS
  BuildMI(MBB, AfterMI, DL, TII->get(X86::XCHG64rm), Scratch)
      .addReg(Scratch)
      .addReg(X86::RSP)
      .addImm(1)
      .addReg(0)
      .addImm(0)
      .addReg(0);
  BuildMI(MBB, AfterMI, DL, TII->get(X86::MOV64rm), X86::RSP)
      .addReg(X86::RSP)
      .addImm(1)
      .addReg(0)
      .addImm(0)
      .addReg(0);
}

void updateMaskStat(const StoreMaskPlan &Plan) {
  ++NumToMask;
  auto NoScratch = Plan.Mode == MaskMode::SpillScratch;
  if (Plan.FlagsLive) {
    ++NumToMaskFlagsLive;
  }
  if (NoScratch) {
    ++NumToMaskNoScratch;
  }
  if (Plan.FlagsLive && NoScratch) {
    ++NumToMaskFlagsLiveNoScratch;
  }
}

void updateRspStat(RspUpdateKind K, bool FlagsLive) {
  switch (K) {
  case RspUpdateKind::Bounded:
    ++NumRspBounded;
    return;
  case RspUpdateKind::Leave:
    ++NumRspLeave;
    break;
  case RspUpdateKind::Unbounded:
    ++NumRspUnbounded;
    break;
  }

  if (FlagsLive) {
    ++NumRspFlagsLive;
  }
}

void updateStat(std::optional<StoreAddrKind> K) {
  ++NumTotalMayStore;
  if (!K) {
    ++NumUnknownStores;
    return;
  }

  ++StoreAddrKindStats[static_cast<unsigned>(*K)];
}

void emitMasks(ArrayRef<StoreMaskPlan> StorePlans,
               ArrayRef<RspMaskPlan> RspLocations, bool UsesRedZone,
               const TargetInstrInfo *TII, const TargetRegisterInfo *TRI) {
  for (const auto &Plan : StorePlans) {
    auto *MI = Plan.MI;
    switch (Plan.Mode) {
    case MaskMode::InPlace:
      if (Plan.FlagsLive) {
        emitMaskPreservingFlags(*MI->getParent(), MI->getIterator(),
                                MI->getDebugLoc(), Plan.TargetReg, UsesRedZone,
                                TII, TRI);
        ++NumMaskedInPlaceFlags;
      } else {
        emitMask(*MI->getParent(), MI->getIterator(), MI->getDebugLoc(),
                 Plan.TargetReg, TII, TRI);
        ++NumMaskedInPlace;
      }
      break;
    case MaskMode::WithScratch:
      emitScratchMask(*MI, Plan.TargetReg, Plan.FlagsLive, UsesRedZone,
                      /*SpillScratch=*/false, TII, TRI);
      if (Plan.FlagsLive) {
        ++NumMaskedWithScratchFlags;
      } else {
        ++NumMaskedWithScratch;
      }
      break;
    case MaskMode::SpillScratch:
      emitScratchMask(*MI, Plan.TargetReg, Plan.FlagsLive, UsesRedZone,
                      /*SpillScratch=*/true, TII, TRI);
      if (Plan.FlagsLive) {
        ++NumMaskedSpillScratchFlags;
      } else {
        ++NumMaskedSpillScratch;
      }
      break;
    }
  }

  for (const auto &Plan : RspLocations) {
    auto *MI = Plan.MI;
    if (Plan.FlagsLive) {
      if (Plan.SpillScratch) {
        emitRspMaskSpillScratch(*MI, Plan.ScratchReg, UsesRedZone, TII, TRI);
        ++NumRspMaskedFlagsSpill;
      } else {
        emitRspMaskPreservingFlags(*MI, Plan.ScratchReg, UsesRedZone, TII, TRI);
        ++NumRspMaskedFlags;
      }
    } else {
      emitMask(*MI->getParent(), std::next(MI->getIterator()),
               MI->getDebugLoc(), X86::RSP, TII, TRI);
      ++NumRspMasked;
    }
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

  SmallVector<StoreMaskPlan, 32> StoreLocations;
  SmallVector<RspMaskPlan, 8> RspLocations;
  LiveRegUnits Units(*TRI);
  for (auto &MBB : MF) {
    Units.clear();
    Units.addLiveOuts(MBB);
    for (auto &MI : llvm::reverse(MBB)) {
      if (MI.isDebugInstr()) {
        continue;
      }

      Register RspScratch;
      if (auto K = C.classifyRspUpdate(MI)) {
        auto FlagsLive = !Units.available(X86::EFLAGS);
        updateRspStat(*K, FlagsLive);
        if (*K != RspUpdateKind::Bounded) {
          auto Spill = false;
          if (FlagsLive) {
            RspScratch = findScratch(MI, Units, MRI, TRI);
            if (!RspScratch.isValid()) {
              RspScratch = findSpillScratch(MI, MRI, TRI);
              Spill = RspScratch.isValid();
            }
          }

          auto Masked = !FlagsLive || RspScratch.isValid();
          if (Masked) {
            RspLocations.push_back({&MI, RspScratch, FlagsLive, Spill});
          } else {
            ++NumRspDeferred;
          }

          LLVM_DEBUG(dbgs() << "  ["
                            << (*K == RspUpdateKind::Leave ? "RSP leave"
                                                           : "RSP unbounded")
                            << (FlagsLive ? ", flags" : "")
                            << (Spill ? ", spill" : "")
                            << (!Masked ? ", no-scratch" : ", masked") << "] ";
                     MI.print(dbgs()));
        }
      }

      // La maschera su %rsp viene inserita dopo l'istruzione che la modifica
      // quindi è necessario conoscere lo stato di liveness dei registri dopo
      // l'istruzione.
      // La maschera sulle store d'interesse deve essere inserita prima
      // dell'istruzione quindi è necessario conoscere lo stato di liveness dei
      // registri prima della suddetta.
      Units.stepBackward(MI);
      if (!MI.mayStore() || MI.isMetaInstruction()) {
        continue;
      }

      auto KO = C.classifyStoreAddr(MI);
      updateStat(KO);
      if (!KO || isUnmaskableStore(*KO)) {
        ++NumUnmaskable;
      }
      if (!KO || !storeAddrNeedsMask(*KO)) {
        LLVM_DEBUG(dbgs() << "  [" << (KO ? storeKindToStr(*KO) : "Unknown")
                          << "] ";
                   MI.print(dbgs()));
        continue;
      }

      auto Kind = *KO;
      auto Plan = planStoreMask(MI, Kind, Units, MRI, TRI, RspScratch);
      updateMaskStat(Plan);
      auto Masked = Plan.TargetReg.isValid();
      if (Masked) {
        StoreLocations.push_back(Plan);
      } else {
        ++NumDeferred;
      }

      LLVM_DEBUG(dbgs() << "  [" << storeKindToStr(Kind)
                        << (Plan.FlagsLive ? ", flags" : "")
                        << (Plan.Mode == MaskMode::SpillScratch
                                ? (Masked ? ", spill" : ", no-scratch")
                                : "")
                        << (Masked ? ", masked" : "") << "] ";
                 MI.print(dbgs()));
    }
  }

  auto UsesRedZone = MF.getInfo<X86MachineFunctionInfo>()->getUsesRedZone();
  emitMasks(StoreLocations, RspLocations, UsesRedZone, TII, TRI);
  return !StoreLocations.empty() || !RspLocations.empty();
}