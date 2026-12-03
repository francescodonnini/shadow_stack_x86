#include "MCTargetDesc/X86BaseInfo.h"
#include "X86ShadowStack.h"

#include "MCTargetDesc/X86MCTargetDesc.h"
#include "X86InstrInfo.h"
#include "X86MachineFunctionInfo.h"
#include "llvm/ADT/PostOrderIterator.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Statistic.h"
#include "llvm/CodeGen/LiveRegUnits.h"
#include "llvm/CodeGen/MachineFunction.h"
#include "llvm/CodeGen/MachineInstrBuilder.h"
#include "llvm/CodeGen/MachineRegisterInfo.h"
#include "llvm/CodeGen/TargetFrameLowering.h"
#include "llvm/CodeGen/TargetRegisterInfo.h"
#include "llvm/CodeGen/TargetSubtargetInfo.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/ErrorHandling.h"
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
STATISTIC(NumRedundantInPlaceMasksEliminated,
          "In-place store masks eliminated as redundant (RIPME)");

static cl::opt<bool> EnableRIPME(
    "x86-shadow-stack-mask-ripme",
    cl::desc("Eliminate redundant in-place store masks within basic blocks"),
    cl::init(false), cl::Hidden);

char X86ShadowStackMaskPass::ID = 0;

static RegisterPass<X86ShadowStackMaskPass>
    X("x86-shadow-stack-mask", "X86 Shadow Stack Mask Pass", false, false);

FunctionPass *llvm::createX86ShadowStackMaskPass() {
  return new X86ShadowStackMaskPass();
}

// Categorie dell'indirizzo di destinazione di una store. Ogni voce genera:
// il valore di StoreAddrKind, il nome stampato nei log di debug e la
// statistica NumStore<Nome> con la sua descrizione.
#define STORE_ADDR_KINDS(X)                                                    \
  /* ModR/M + SIB: staticamente sicure o gestibili senza scratch */            \
  /* [rip + disp32] */                                                         \
  X(ModRM_RipRelative, "ModR/M stores: RIP-relative")                          \
  /* [rsp + disp] senza index, sicura se rsp confinato */                      \
  X(ModRM_RspBase, "ModR/M stores: RSP base without index")                    \
  /* [rbp + disp] senza index, rbp è il frame pointer */                       \
  X(ModRM_RbpFrame,                                                            \
    "ModR/M stores: RBP base without index (RBP is the frame pointer)")        \
  /* fs:[disp] senza base né index (TLS local-exec) */                         \
  X(ModRM_FsRelative, "ModR/M stores: FS-relative constant disp")              \
  /* [disp32] senza base né index */                                           \
  X(ModRM_AbsDispOnly, "ModR/M stores: absolute disp32 only")                  \
  /* [base + disp] (candidata a in-place sandboxing) */                        \
  X(ModRM_BaseDisp, "ModR/M stores: [base + disp] (in-place candidate)")       \
  /* base/index a 32 bit: non raggiunge la metà alta */                        \
  X(ModRM_Addr32, "ModR/M stores: 32-bit address size")                        \
                                                                               \
  /* ModR/M + SIB: richiedono calcolo indirizzo + maschera o gestione */       \
  /* speciale */                                                               \
  /* [base + index*scale + disp] o [index*scale + disp] */                     \
  X(ModRM_Indexed, "ModR/M stores: indexed addressing (SIB)")                  \
  /* fs:[base + index*scale + disp] (TLS initial-exec) */                      \
  X(ModRM_FsReg, "ModR/M stores: FS-relative with base/index")                 \
  /* gs:[...] */                                                               \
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
/// Forma dell'indirizzo di destinazione di un'istruzione che può scrivere in
/// memoria (MI.mayStore()). Le categorie sono assegnate da classifyStoreAddr.
/// Le istruzioni che classifyStoreAddr non sa classificare non hanno una
/// categoria: restituisce std::nullopt e vengono contate in NumUnknownStores.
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

[[maybe_unused]] const char *storeKindToStr(StoreAddrKind K) {
  return StoreAddrKindNames[static_cast<unsigned>(K)];
}

/// Come un'istruzione cambia il valore di RSP. Serve a mantenere l'invariante
/// su cui si basano le store implicite sullo stack (push, call, pushf, enter)
/// che il pass non maschera: RSP sta sempre nella metà bassa dello spazio di
/// indirizzamento (bit 63 = 0).
/// La maschera viene applicata alla definizione di RSP (btrq $63, %rsp dopo
/// l'istruzione).
enum class RspUpdateKind {
  /// RSP' = RSP + c con |c| < 2^31, oppure RSP' = RSP & imm.
  ///   push/pop/pushf/popf/enter (RSP implicito, ±8 o poco più)
  ///   add/sub/and $imm, %rsp
  ///   lea imm(%rsp), %rsp
  /// Se prima RSP era nella metà bassa, dopo resta lì, entra nella zona non
  /// canonica (il primo accesso fa #GP) oppure fa wrap negli ultimi 2 GiB:
  /// mai nell'area shadow, purché questa non stia negli ultimi 2 GiB.
  /// Non serve la maschera.
  Bounded,
  /// leave:
  ///   RSP := RBP
  ///   RBP := POP()
  /// RBP non è affidabile (RBP viene salvato sullo stack, che non è protetto),
  /// quindi il valore di RSP dopo leave è arbitrario come per Unbounded. Serve
  /// la maschera.
  Leave,
  /// Il nuovo RSP dipende da un altro registro o dalla memoria, quindi può
  /// valere qualsiasi cosa, compreso un indirizzo dell'area shadow:
  ///   mov %rbp, %rsp            lea -16(%rbp), %rsp
  ///   sub %rax, %rsp (VLA)      lea (%rsp,%rax), %rsp
  ///   pop %rsp                  inline asm che modifica RSP
  /// Serve la maschera.
  Unbounded
};

/// Lista dei registri che potrebbero essere usati come scratch (se non sono
/// vivi in quel punto del codice).
constexpr MCPhysReg ScratchCandidates[] = {
    X86::R11, X86::R10, X86::R9,  X86::R8,  X86::RCX,
    X86::RDX, X86::RSI, X86::RDI, X86::RAX, X86::RBX,
    X86::R12, X86::R13, X86::R14, X86::R15, X86::RBP};

/// MI usa uno dei registri AH, BH, CH, DH (gli 8 bit alti di RAX..RDX).
///
/// Serve a scegliere lo scratch quando la maschera riscrive l'operando di
/// memoria di MI. Nella codifica x86 i numeri di registro 4-7 a 8 bit
/// indicano AH/CH/DH/BH senza prefisso REX e SPL/BPL/SIL/DIL con il
/// prefisso REX. Un'istruzione che usa AH..DH quindi non può avere REX. I
/// registri R8-R15 invece si codificano solo con REX: se MI usa un registro
/// byte alto, l'indirizzo riscritto non può contenere R8-R15.
///
/// Esempio (sqlite, ptrmapPut): la store di un byte alto con indirizzo
/// indicizzato
///
///   movb %dh, (%rdi,%rsi)     ; MOV8mr_NOREX
///
/// con lo scratch R11 (il primo candidato) diventerebbe
///
///   leaq (%rdi,%rsi), %r11
///   btrq $63, %r11
///   movb %dh, (%r11)          ; serve REX per R11, impossibile con DH
///
/// e il backend fallisce all'emissione con "Cannot encode high byte register
/// in REX-prefixed instruction". Con questo controllo lo scratch viene
/// scelto tra RAX, RCX, RDX, RBX, RSI, RDI e RBP, che non richiedono REX:
///
///   leaq (%rdi,%rsi), %rcx
///   btrq $63, %rcx
///   movb %dh, (%rcx)          ; codificabile
///
/// Le istruzioni aggiunte prima di MI (leaq, btrq, ...) non usano registri
/// byte alti, quindi per loro R8-R15 vanno bene: il vincolo riguarda solo
/// la store riscritta.
bool usesHighByteReg(const MachineInstr &MI) {
  return llvm::any_of(MI.operands(), [](const MachineOperand &MO) {
    if (!MO.isReg()) {
      return false;
    }

    auto R = MO.getReg();
    return R == X86::AH || R == X86::BH || R == X86::CH || R == X86::DH;
  });
}

/// Controlla se R può essere usato come scratch per mascherare MI. Non
/// controlla se R è vivo, è responsabilità del chiamante verificare che R sia
/// disponibile.
bool canUseAsScratch(MCPhysReg R, const MachineInstr &MI,
                     const MachineRegisterInfo &MRI,
                     const TargetRegisterInfo *TRI, Register Exclude) {
  if (R == Exclude || MRI.isReserved(R) || MI.readsRegister(R, TRI) ||
      MI.modifiesRegister(R, TRI)) {
    return false;
  }

  // R8-R15 richiedono REX, incompatibile con AH..DH: vedi usesHighByteReg
  return !(X86II::isX86_64ExtendedReg(R) && usesHighByteReg(MI));
}

Register findScratch(const MachineInstr &MI, const LiveRegUnits *Live,
                     const MachineRegisterInfo &MRI,
                     const TargetRegisterInfo *TRI,
                     Register Exclude = Register()) {
  for (auto R : ScratchCandidates) {
    if (canUseAsScratch(R, MI, MRI, TRI, Exclude) &&
        (!Live || Live->available(R))) {
      return R;
    }
  }

  return Register();
}

Register findSpillScratch(const MachineInstr &MI,
                          const MachineRegisterInfo &MRI,
                          const TargetRegisterInfo *TRI,
                          Register Exclude = Register()) {
  return findScratch(MI, nullptr, MRI, TRI, Exclude);
}

bool isVectorReg(Register Reg) {
  if (!Reg.isPhysical()) {
    return false;
  }

  MCRegister MCReg = Reg.asMCReg();
  return X86II::isXMMReg(MCReg) || X86II::isYMMReg(MCReg) ||
         X86II::isZMMReg(MCReg);
}

/// Istruzioni che scrivono in memoria all'indirizzo implicito RSP (sotto il
/// valore corrente): push, pushf, pusha, enter. Le call sono
/// gestite a parte (MI.isCall()). Non vengono mascherate: sono sicure finché
/// RSP resta nella metà bassa (vedi RspUpdateKind).
bool isImplicitStackStore(unsigned Opc) {
  return X86::isPUSH(Opc) || X86::isPUSHF(Opc) || X86::isPUSHFQ(Opc) ||
         X86::isPUSHAW(Opc) || X86::isPUSHAL(Opc) || X86::isENTER(Opc) ||
         X86::isPUSHP(Opc) || X86::isPUSH2(Opc) || X86::isPUSH2P(Opc);
}

/// maskmovdqu / maskmovq: scrivono i byte di $src selezionati da $mask
/// all'indirizzo implicito [RDI] (oppure [EDI] nelle varianti senza "64").
/// Non hanno un operando di memoria: in MIR la destinazione compare solo
/// come uso implicito del registro, per esempio
///   MASKMOVDQU64 $xmm0, $xmm1, implicit $rdi
bool isImplicitMaskMovStore(unsigned Opc) {
  return X86::isMASKMOVDQU(Opc) || X86::isVMASKMOVDQU(Opc) ||
         X86::isMASKMOVQ(Opc);
}

/// Store il cui indirizzo di destinazione è un operando registro ($dst,
/// operando 0) e non un operando di memoria. L'operando di memoria che
/// getMemOpIdx trova (i512mem, Mem = 1) è la sorgente: mascherarlo non
/// proteggerebbe nulla.
///
///   movdir64b (%rsi), %rdi     copia 64 byte da [rsi] a es:[rdi] con una
///                              scrittura diretta (non passa dalla cache)
///     MOVDIR64B64 $rdi, $rsi, 1, $noreg, 0, $noreg
///                 ^dst  ^-------- sorgente --------^
///
///   enqcmd (%rsi), %rdi        invia 64 byte da [rsi] al portale di un
///                              dispositivo in es:[rdi], imposta ZF
///   enqcmds (%rsi), %rdi       come enqcmd, ma privilegiata: in user space
///                              fa #GP e non compare nel codice compilato
///
/// In modalità 64 bit ES ha base 0, quindi l'indirizzo è proprio $dst e si
/// maschera in place (vedi inPlaceReg). Le varianti con $dst a 32 o 16 bit
/// hanno un indirizzo a 32/16 bit e non raggiungono la metà alta:
/// classifyStoreAddr le classifica come Addr32.
bool isRegDest(unsigned Opc) {
  return X86::isMOVDIR64B(Opc) || X86::isENQCMD(Opc) || X86::isENQCMDS(Opc);
}

/// Istruzioni con un operando di memoria ModR/M e mayStore() == true che però
/// non scrivono dati in memoria. Per LLVM sono "store" perché hanno
/// effetti sulla memoria non modellabili come semplici load (cache,
/// prefetch, stato del processore), ma l'operando di memoria è solo letto o
/// usato come indirizzo di riferimento. Non vanno mascherate.
///
/// Senza questa lista finirebbero nelle categorie ModR/M (BaseDisp, Indexed,
/// o ModRM_VSIB_Scatter/NumUnmaskable per i prefetch AVX-512PF).
bool isNonStoreModRM(unsigned Opc) {
  // Famiglie con varianti 32/64/EVEX/rmi
  if (X86::isXRSTOR(Opc) || X86::isXRSTORS(Opc) || X86::isFXRSTOR(Opc) ||
      X86::isLDMXCSR(Opc) || X86::isVLDMXCSR(Opc) || X86::isLDTILECFG(Opc) ||
      X86::isINVPCID(Opc) || X86::isPTWRITE(Opc) || X86::isLWPVAL(Opc) ||
      X86::isLWPINS(Opc) || X86::isRSTORSSP(Opc) || X86::isCLRSSBSY(Opc)) {
    return true;
  }

  switch (Opc) {
  // Prefetch: suggerimenti alla cache, nessuna scrittura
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
  // Prefetch gather/scatter (AVX-512PF): nonostante il nome, solo prefetch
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
  // Gestione della cache: spostano o invalidano righe, il contenuto della
  // memoria non cambia
  case X86::CLFLUSH:
  case X86::CLFLUSHOPT:
  case X86::CLWB:
  case X86::CLDEMOTE:
    return true;
  default:
    return false;
  }
}

/// Come viene mascherato l'indirizzo di una store, in ogni caso la maschera
/// sta subito prima della store, senza nulla in mezzo che possa modificare il
/// registro mascherato.
/// Ogni modalità può essere applicata con EFLAGS vivi
/// (StoreMaskPlan::FlagsLive): btrq (e l'eventuale add %fs:0) modificano i
/// flag, quindi vengono racchiusi tra pushfq e popfq.
/// pushfq scrive sotto RSP: se la funzione usa la red zone (i 128 byte sotto
/// RSP che una funzione foglia può usare senza spostare RSP) bisogna prima
/// scavalcarla, altrimenti pushfq la sovrascriverebbe.
enum class MaskMode {
  /// L'indirizzo sta già tutto in un registro: si maschera quel registro.
  ///
  ///   movq %rax, 8(%rdi)      ->  btrq $63, %rdi
  ///                               movq %rax, 8(%rdi)
  ///
  /// Con EFLAGS vivi (senza red zone):
  ///
  ///                               pushfq
  ///                               btrq $63, %rdi
  ///                               popfq
  ///                               movq %rax, 8(%rdi)
  ///
  /// Vale per [reg + imm] (il displacement è al più ±2^31, quindi dalla base
  /// mascherata non si raggiunge l'area shadow), per stos/movs/maskmov su
  /// [RDI] e per movdir64b/enqcmd sul registro $dst. Per un puntatore valido
  /// il btrq non cambia nulla, quindi modificare il registro è sicuro.
  InPlace,

  /// L'indirizzo va calcolato (index, displacement simbolico, %fs:) in un
  /// registro scratch morto prima della store. L'operando di memoria della
  /// store viene riscritto in [scratch].
  ///
  /// EFLAGS morti: nessuna scrittura sullo stack, la red zone non conta.
  ///
  ///   movq %rax, (%rdi,%rsi,8)  ->  leaq (%rdi,%rsi,8), %r11
  ///                                 btrq $63, %r11
  ///                                 movq %rax, (%r11)
  ///
  /// EFLAGS vivi, funzione senza red zone: pushfq scrive in -8(%rsp), che è
  /// libero.
  ///
  ///                                 leaq (%rdi,%rsi,8), %r11
  ///                                 pushfq
  ///                                 btrq $63, %r11
  ///                                 popfq
  ///                                 movq %rax, (%r11)
  ///
  /// EFLAGS vivi, funzione con red zone: RSP scende di 128 byte prima di
  /// pushfq e torna su prima della store. leaq non modifica i flag e la
  /// prima leaq calcola l'indirizzo prima dello spostamento, quindi una base
  /// RSP non va corretta.
  ///
  ///                                 leaq (%rdi,%rsi,8), %r11
  ///                                 leaq -128(%rsp), %rsp
  ///                                 pushfq
  ///                                 btrq $63, %r11
  ///                                 popfq
  ///                                 leaq 128(%rsp), %rsp
  ///                                 movq %rax, (%r11)
  ///
  /// Segmento %fs: (TLS initial-exec). Gli offset TLS sono negativi, quindi
  /// va mascherato l'indirizzo lineare fs_base + offset, non l'offset da
  /// solo. fs_base si legge da %fs:0 (ABI TLS x86-64) e il segmento viene
  /// tolto dalla store:
  ///
  ///   movq %rdi, %fs:(%rax)     ->  leaq (%rax), %r11
  ///                                 addq %fs:0, %r11
  ///                                 btrq $63, %r11
  ///                                 movq %rdi, (%r11)
  ///
  /// Con EFLAGS vivi anche addq va tra pushfq e popfq, perché modifica i flag:
  ///
  ///                                 leaq (%rax), %r11
  ///                                 pushfq
  ///                                 addq %fs:0, %r11
  ///                                 btrq $63, %r11
  ///                                 popfq
  ///                                 movq %rdi, (%r11)
  WithScratch,

  /// Come WithScratch, ma nessun registro è morto: lo scratch viene salvato
  /// sullo stack e ripristinato dopo la store. Qui si scrive sempre sullo
  /// stack (pushq), quindi la red zone conta anche con EFLAGS morti.
  ///
  /// Funzione senza red zone:
  ///
  ///   movq %rax, (%rdi,%rsi,8)  ->  pushq %r11
  ///                                 leaq (%rdi,%rsi,8), %r11
  ///                                 btrq $63, %r11
  ///                                 movq %rax, (%r11)
  ///                                 popq %r11
  ///
  /// Funzione con red zone: RSP scende di 128 byte prima di pushq e torna su
  /// dopo popq. La store viene eseguita con RSP ancora spostato.
  ///
  ///                                 leaq -128(%rsp), %rsp
  ///                                 pushq %r11
  ///                                 leaq (%rdi,%rsi,8), %r11
  ///                                 btrq $63, %r11
  ///                                 movq %rax, (%r11)
  ///                                 popq %r11
  ///                                 leaq 128(%rsp), %rsp
  ///
  /// Se la base è RSP, la leaq viene eseguita con RSP già spostato di 8
  /// (oppure 136 con la red zone), quindi l'indirizzo va corretto:
  ///
  ///   movq %rax, 16(%rsp,%rcx,8) ->  pushq %r11
  ///                                  leaq 16(%rsp,%rcx,8), %r11
  ///                                  leaq 8(%r11), %r11
  ///                                  btrq $63, %r11
  ///                                  movq %rax, (%r11)
  ///                                  popq %r11
  ///
  /// Con EFLAGS vivi si aggiungono pushfq/popfq attorno a btrq (e ad addq
  /// con %fs:), senza un secondo scavalcamento della red zone: RSP è già
  /// sotto.
  ///
  /// Non si usa se la store scrive il valore di RSP. Tra pushq e popq RSP è
  /// spostato di 8 (o 136 con la red zone) byte, quindi il valore scritto
  /// sarebbe sbagliato:
  ///
  ///   movq %rsp, (%rdi,%rsi,8)  ->  pushq %r11            ; RSP = RSP - 8
  ///                                 leaq (%rdi,%rsi,8), %r11
  ///                                 btrq $63, %r11
  ///                                 movq %rsp, (%r11)     ; scrive RSP - 8
  ///                                 popq %r11             ; RSP = RSP + 8
  ///
  SpillScratch
};

/// Come mascherare una store.
struct StoreMaskPlan {
  /// La store da mascherare. Il codice della maschera va inserito prima di
  /// MI (e, con SpillScratch, anche subito dopo per il pop dello scratch).
  MachineInstr *MI;

  MaskMode Mode;

  /// Il registro su cui si applica btrq $63:
  ///   InPlace       il registro che contiene già l'indirizzo
  ///                 (la base di [reg + imm], RDI per stos/movs/maskmov,
  ///                 $dst per movdir64b/enqcmd);
  ///   WithScratch   lo scratch, morto prima di MI, in cui si calcola
  ///                 l'indirizzo;
  ///   SpillScratch  lo scratch, vivo, salvato sullo stack attorno a MI.
  Register TargetReg;

  /// EFLAGS è vivo prima di MI: btrq (e l'eventuale add %fs:0) va racchiuso
  /// tra pushfq e popfq.
  bool FlagsLive;
};

/// Come mascherare un aggiornamento non limitato di RSP (RspUpdateKind
/// Leave o Unbounded). La maschera va dopo MI, perché è il nuovo valore di
/// RSP che va corretto.
struct RspMaskPlan {
  /// L'istruzione che assegna a RSP un valore arbitrario (leave,
  /// mov %rbp, %rsp, sub %rax, %rsp, ...).
  MachineInstr *MI;

  /// Usato solo se FlagsLive. pushfq scrive tramite RSP, quindi non si può
  /// usare finché RSP contiene il valore non ancora mascherato: si salva il
  /// vecchio RSP (affidabile) in ScratchReg prima di MI e lo si rimette in
  /// RSP per la durata di pushfq/popfq, mentre il nuovo valore viene
  /// mascherato in ScratchReg.
  ///
  /// Funzione senza red zone:
  ///
  ///   leave         ->  movq %rsp, %r11
  ///                     leave
  ///                     xchgq %rsp, %r11      ; RSP = vecchio, R11 = nuovo
  ///                     pushfq
  ///                     btrq $63, %r11
  ///                     popfq
  ///                     movq %r11, %rsp
  ///
  /// Funzione con red zone: pushfq scriverebbe nella red zone sotto il
  /// vecchio RSP, quindi RSP scende di 128 byte prima di pushfq e torna su
  /// dopo popfq:
  ///
  ///   leave         ->  movq %rsp, %r11
  ///                     leave
  ///                     xchgq %rsp, %r11      ; RSP = vecchio, R11 = nuovo
  ///                     leaq -128(%rsp), %rsp
  ///                     pushfq
  ///                     btrq $63, %r11
  ///                     popfq
  ///                     leaq 128(%rsp), %rsp
  ///                     movq %r11, %rsp
  Register ScratchReg;

  /// EFLAGS è vivo dopo MI. Se è falso basta btrq $63, %rsp subito dopo MI:
  ///
  ///   leave         ->  leave
  ///                     btrq $63, %rsp
  bool FlagsLive;

  /// ScratchReg è vivo (nessun registro libero) e va salvato sullo stack.
  /// Il suo valore originale viene ripristinato con xchgq dallo slot in cui
  /// era stato salvato, e lo stesso slot serve a passare il nuovo RSP
  /// mascherato. Significativo solo se FlagsLive.
  ///
  /// Funzione senza red zone:
  ///
  ///   movq %rbp, %rsp  ->  pushq %r11             ; slot = R11
  ///                        movq %rsp, %r11        ; R11 = &slot
  ///                        movq %rbp, %rsp
  ///                        xchgq %rsp, %r11       ; RSP = &slot, R11 = nuovo
  ///                        pushfq
  ///                        btrq $63, %r11
  ///                        popfq
  ///                        xchgq %r11, (%rsp)     ; R11 ripristinato,
  ///                                               ; slot = nuovo mascherato
  ///                        movq (%rsp), %rsp      ; RSP = nuovo mascherato
  ///
  /// Funzione con red zone: prima di pushq RSP scende di 128 byte, così né
  /// pushq né pushfq sovrascrivono la red zone. Alla fine non serve
  /// riportarlo su, perché RSP viene comunque sostituito dal nuovo valore:
  ///
  ///   movq %rbp, %rsp  ->  leaq -128(%rsp), %rsp
  ///                        pushq %r11             ; slot = R11
  ///                        movq %rsp, %r11        ; R11 = &slot
  ///                        movq %rbp, %rsp
  ///                        xchgq %rsp, %r11       ; RSP = &slot, R11 = nuovo
  ///                        pushfq
  ///                        btrq $63, %r11
  ///                        popfq
  ///                        xchgq %r11, (%rsp)     ; R11 ripristinato,
  ///                                               ; slot = nuovo mascherato
  ///                        movq (%rsp), %rsp      ; RSP = nuovo mascherato
  ///
  /// Se MI legge RSP (leave, sub %rax, %rsp, ...) deve vederne il valore
  /// originale: dopo aver salvato &slot in R11, RSP viene riportato su di 8
  /// (o 136 con la red zone) prima di MI:
  ///
  ///   subq %rax, %rsp  ->  leaq -128(%rsp), %rsp  ; solo con la red zone
  ///                        pushq %r11
  ///                        movq %rsp, %r11
  ///                        leaq 136(%rsp), %rsp   ; 8 senza red zone
  ///                        subq %rax, %rsp
  ///                        xchgq %rsp, %r11
  ///                        ...                    ; come sopra
  bool SpillScratch;
};

/// Restituisce l'indice, tra gli operandi di MI, del primo dei 5 operandi che
/// descrivono un indirizzo x86, oppure std::nullopt se MI non ha un operando
/// di memoria codificato con ModR/M.
///
/// In un MachineInstr un indirizzo x86 occupa sempre 5 operandi consecutivi:
///
///   Mem + X86::AddrBaseReg    (0)  registro base      ($noreg se assente)
///   Mem + X86::AddrScaleAmt   (1)  scale              (immediato: 1/2/4/8)
///   Mem + X86::AddrIndexReg   (2)  registro index     ($noreg se assente)
///   Mem + X86::AddrDisp       (3)  displacement       (imm, @global, ...)
///   Mem + X86::AddrSegmentReg (4)  segmento           ($noreg, $fs, $gs)
///
/// L'indirizzo è segmento:[base + index * scale + disp].
///
/// La posizione del primo operando dipende dall'istruzione, e si calcola in
/// due passi:
///
/// 1. X86II::getMemoryOperandNo(TSFlags) dà la posizione dell'indirizzo
///    secondo la codifica:
///    a) Per MRMDestMem l'indirizzo è la destinazione e viene
///       per primo (0),
///
///    b) Per MRMSrcMem è una sorgente e viene dopo il registro di
///       destinazione (1, più eventuali registri VEX/maschera).
///
///    c) Per le istruzioni senza ModR/M (push, stos, movs, moffs, ...)
///       restituisce -1.
///
/// 2. X86II::getOperandBias(Desc) corregge per gli operandi "tied": nelle
///    istruzioni a due indirizzi il registro sorgente legato alla
///    destinazione compare due volte nel MachineInstr (def e use) ma una
///    sola volta nella codifica, quindi va saltato.
///
/// Esempi (MIR dopo l'allocazione dei registri):
///
///   movq %rax, 8(%rdi)            MRMDestMem, nessun def -> Mem = 0 + 0 = 0
///     MOV64mr $rdi, 1, $noreg, 8, $noreg, $rax
///             ^0    ^1 ^2      ^3 ^4      ^5 valore da scrivere
///
///   movq $1, (%rdi,%rsi,8)        MRMDestMem -> Mem = 0
///     MOV64mi32 $rdi, 8, $rsi, 0, $noreg, 1
///
///   movq %rdi, %fs:(%rax)         TLS initial-exec, segmento FS -> Mem = 0
///     MOV64mr $rax, 1, $noreg, 0, $fs, $rdi
///
///   addq %rax, (%rdi)             store read-modify-write -> Mem = 0
///     ADD64mr $rdi, 1, $noreg, 0, $noreg, $rax, implicit-def $eflags
///
///   leaq -16(%rbp), %rsp          MRMSrcMem, 1 def -> Mem = 1 + 0 = 1
///     $rsp = LEA64r $rbp, 1, $noreg, -16, $noreg
///     ^0            ^1    ^2 ^3      ^4   ^5
///
///   addq 8(%rdi), %rax            MRMSrcMem a due indirizzi: $rax è sia
///                                 def che use (tied) -> Mem = 1 + 1 = 2
///     $rax = ADD64rm $rax(tied-def 0), $rdi, 1, $noreg, 8, $noreg, ...
///     ^0             ^1                ^2    ^3 ^4      ^5 ^6
///
///   xchgq %rax, (%rdi)            MRMSrcMem, tied -> Mem = 1 + 1 = 2
///     $rax = XCHG64rm $rax(tied-def 0), $rdi, 1, $noreg, 0, $noreg
///
///   movdir64b (%rsi), %rdi        MRMSrcMem senza def: l'operando 0 è il
///                                 registro di *destinazione* (RegDest),
///                                 l'indirizzo a Mem = 1 è la *sorgente*
///     MOVDIR64B64 $rdi, $rsi, 1, $noreg, 0, $noreg
///
///   rep stosq / pushq %rbx        nessun ModR/M -> std::nullopt
///
/// Attenzione: l'indice trovato è quello dell'operando di memoria
/// codificato, che non sempre è la destinazione della store (vedi MOVDIR64B,
/// PUSH64rmm).
///
///   movdir64b (%rsi), %rdi        MRMDestMem, ma l'operando di memoria
///     MOVDIR64b $rdi, $rsi, ...   codificato è la sorgente (%rsi), non la
///             ^dest ^0            destinazione della scrittura (64B in %rdi)
///
///   pushq 8(%rdi)                 MRMSrcMem (o multi-operando): l'operando
///                                 di memoria codificato è letto per il push;
///                                 la scrittura avviene sullo stack in %rsp
///     PUSH64rmm $rdi, 1, $noreg, 8, $noreg, ...
///               ^0    ^1 ^2      ^3 ^4
///
/// Il controllo finale scarta le istruzioni che hanno meno operandi di quelli
/// previsti dal descrittore (pseudo-istruzioni o MachineInstr malformati).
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

/// Restituisce il registro su cui si può applicare direttamente btrq $63
/// senza dover calcolare l'indirizzo effettivo in uno scratch, oppure
/// Register() se la store richiede uno scratch.
///
/// Un registro è mascherabile direttamente quando l'indirizzo di destinazione
/// coincide con quel registro (eventualmente più un displacement immediato
/// a 32 bit, che non può raggiungere la metà alta partendo dalla metà bassa):
///
///   movq %rax, 8(%rdi)         ->  %rdi  (base + disp immediato)
///   movq %rax, -16(%rbp)       ->  %rbp  (frame pointer + disp immediato)
///   rep stosq                  ->  %rdi  (destinazione implicita [RDI])
///   maskmovdqu %xmm1, %xmm0    ->  %rdi  (destinazione implicita [RDI])
///   movdir64b (%rsi), %rdx     ->  %rdx  (destinazione nell'operando $dst)
///
/// Ritorna Register() quando l'indirizzo va materializzato in uno scratch:
///
///   movq %rax, table(%rbx)     ->  nessuno: con un disp simbolico %rbx può
///                                  essere un indice intero negativo, che
///                                  btrq $63 corromperebbe
///   movq %rax, (%rdi,%rsi,8)   ->  nessuno: indirizzo composto (SIB)
///   movq %rdi, %fs:(%rax)      ->  nessuno: va sommata la base %fs:0 prima
Register getInPlaceMaskReg(const MachineInstr &MI, StoreAddrKind K) {
  switch (K) {
  case StoreAddrKind::ModRM_BaseDisp:
  case StoreAddrKind::ModRM_RbpFrame: {
    auto MemIdx = getMemOpIdx(MI);
    if (MemIdx && MI.getOperand(*MemIdx + X86::AddrDisp).isImm()) {
      return MI.getOperand(*MemIdx + X86::AddrBaseReg).getReg();
    }
    return Register();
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

/// Restituisce true se MI legge %rsp come dato/valore, e non solo per
/// calcolare l'indirizzo di memoria all'indice MemIdx.
///
/// Perché serve: con MaskMode::SpillScratch salviamo un registro scratch sullo
/// stack prima di MI e lo ripristiniamo dopo (`pushq` ... `MI` ... `popq`).
/// Mentre MI esegue, %rsp è temporaneamente spostato (-8, oppure -136 se la
/// funzione usa la red zone):
///
/// 1) %rsp usato solo nell'indirizzo: ritorna false (SpillScratch sicuro):
///    lo scarto su %rsp viene compensato nella `leaq` (+8/+136), e quando MI
///    esegue non legge più %rsp:
///
///      movq %rax, 16(%rsp,%rcx,8)
///
///    diventa:
///
///      pushq %r11                  ; %rsp -= 8
///      leaq  24(%rsp,%rcx,8), %r11 ; +8
///      btrq  $63, %r11
///      movq  %rax, (%r11)          ; non legge %rsp
///      popq  %r11                  ; %rsp ripristinato
///
/// 2) %rsp letto fuori dall'indirizzo: ritorna true (SpillScratch vietato):
///    MI leggerebbe il %rsp spostato invece di quello originale, corrompendo
///    il valore scritto in memoria:
///
///      movq %rsp, (%rdi,%rsi,8)
///
///      diventa:
///
///      pushq %r11                  ; %rsp -= 8
///      leaq  (%rdi,%rsi,8), %r11
///      btrq  $63, %r11
///      movq  %rsp, (%r11)          ; BUG: scrive %rsp - 8! popq  %r11
///
bool readsRspAsValue(const MachineInstr &MI, unsigned MemIdx,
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

/// Pianifica la maschera di un aggiornamento non limitato di RSP (Leave o
/// Unbounded). LiveAfter sono i registri vivi dopo MI, perché la maschera
/// va dopo MI.
///
/// 1) EFLAGS morti: {&MI, NoReg, FlagsLive=false, SpillScratch=false}
///    Basta btrq $63, %rsp subito dopo MI:
///
///      movq %rbp, %rsp      ->  movq %rbp, %rsp
///      retq                     btrq $63, %rsp
///                               retq
///
/// 2) EFLAGS vivi, almeno un GPR libero (es. %r11 morto dopo MI):
///    {&MI, R11, FlagsLive=true, SpillScratch=false}
///    Il vecchio RSP (sicuro) passa per %r11 per proteggere pushfq/popfq:
///
///      cmpq $0, %rdi            cmpq $0, %rdi
///      movq %rbp, %rsp      ->  movq %rsp, %r11
///      je   .Ltarget            movq %rbp, %rsp
///                               xchgq %rsp, %r11
///                               pushfq
///                               btrq $63, %r11
///                               popfq
///                               movq %r11, %rsp
///                               je   .Ltarget
///
/// 3) EFLAGS vivi, tutti i GPR vivi dopo MI, ma un GPR non è toccato da MI:
///    {&MI, R11, FlagsLive=true, SpillScratch=true}
///    Lo scratch viene salvato e ripristinato tramite lo stack:
///
///      cmpq $0, %rdi            cmpq $0, %rdi
///      movq %rbp, %rsp      ->  pushq %r11
///      je   .Ltarget            movq %rsp, %r11
///      ; (%r11 vivo qui)        movq %rbp, %rsp
///                               xchgq %rsp, %r11
///                               pushfq
///                               btrq $63, %r11
///                               popfq
///                               xchgq %r11, (%rsp)
///                               movq (%rsp), %rsp
///                               je   .Ltarget
///
/// 4) EFLAGS vivi e nessun GPR utilizzabile nemmeno con spill:
///    std::nullopt (aggiornamento non mascherato, contato in NumRspDeferred)
///    Accade solo se MI legge o modifica tutti i GPR non riservati (es. inline
///    asm che aggiorna RSP con clobber su tutti i GPR), per cui nessuno
///    scratch può attraversare MI intatto:
///
///      cmpq $0, %rdi
///      #APP                     ; inline asm: modifica %rsp e clobbera
///      movq %rbp, %rsp          ; tutti i GPR non riservati (rax..r15)
///      #NO_APP                  ; -> planRspMask restituisce std::nullopt
///      je   .Ltarget
std::optional<RspMaskPlan> planRspMask(MachineInstr &MI,
                                       const LiveRegUnits &LiveAfter,
                                       const MachineRegisterInfo &MRI,
                                       const TargetRegisterInfo *TRI) {
  if (LiveAfter.available(X86::EFLAGS)) {
    return RspMaskPlan{&MI, Register(), false, false};
  }

  if (Register Scratch = findScratch(MI, &LiveAfter, MRI, TRI)) {
    return RspMaskPlan{&MI, Scratch, true, false};
  }

  if (Register Scratch = findSpillScratch(MI, MRI, TRI)) {
    return RspMaskPlan{&MI, Scratch, true, true};
  }

  return std::nullopt;
}

/// Pianifica la maschera di una store che richiede protezione. LiveBefore
/// sono i registri vivi prima di MI, perché la maschera va inserita prima di
/// MI. FlagsLive (!LiveBefore.available(EFLAGS)) è ortogonale alla modalità:
/// se vero, btrq (e l'eventuale add %fs:0) viene racchiuso tra pushfq/popfq
/// (vedi MaskMode). RspScratch, se valido, è escluso dai candidati perché
/// riservato dalla maschera RSP sulla stessa MI.
///
/// 1) Indirizzo già in un registro (base + disp imm, stos/movs/maskmov su RDI,
///    movdir64b/enqcmd su $dst)
///
///    Ritorna {&MI, MaskMode::InPlace, BaseReg, FlagsLive}
///
///    Si maschera il registro direttamente, senza scratch:
///
///      movq %rax, 8(%rdi)        ->  btrq $63, %rdi
///                                    movq %rax, 8(%rdi)
///
///      rep stosq                 ->  btrq $63, %rdi
///      ; (scrive in (%rdi))          rep stosq
///
///      maskmovdqu %xmm1, %xmm0   ->  btrq $63, %rdi
///      ; (scrive in (%rdi))          maskmovdqu %xmm1, %xmm0
///
///      movdir64b (%rsi), %rdx    ->  btrq $63, %rdx
///      ; (scrive in (%rdx))          movdir64b (%rsi), %rdx
///
/// 2) Indirizzo da materializzare (SIB, disp simbolico, %fs:) e almeno un GPR
///    morto prima di MI (es. %r11)
///
///    Ritorna {&MI, MaskMode::WithScratch, R11, FlagsLive}
///
///    L'indirizzo viene calcolato in %r11 e la store riscritta su (%r11):
///
///      movq %rax, (%rdi,%rsi,8)  ->  leaq (%rdi,%rsi,8), %r11
///      ; (%r11 morto qui)            btrq $63, %r11
///                                    movq %rax, (%r11)
///
///      movq %rax, sym(%rbx)      ->  leaq sym(%rbx), %r11
///      ; (disp simbolico: %rbx       btrq $63, %r11
///      ;  può essere un indice)      movq %rax, (%r11)
///
///      movq %rdi, %fs:(%rax)     ->  leaq (%rax), %r11
///      ; (TLS %fs: con registro)     addq %fs:0, %r11
///                                    btrq $63, %r11
///                                    movq %rdi, (%r11)
///
/// 3) Indirizzo da materializzare, tutti i GPR vivi prima di MI, MI non legge
///    RSP fuori dall'indirizzo ed esiste un GPR non toccato da MI (es. %r11)
///
///    Ritorna {&MI, MaskMode::SpillScratch, R11, FlagsLive}
///
///    Lo scratch viene salvato sullo stack prima di MI e ripristinato dopo:
///
///      movq %rax, (%rdi,%rsi,8)  ->  pushq %r11
///      ; (tutti i GPR vivi qui)      leaq (%rdi,%rsi,8), %r11
///                                    btrq $63, %r11
///                                    movq %rax, (%r11)
///                                    popq %r11
///
/// 4) Nessuno scratch libero e spill non applicabile
///
///    Ritorna std::nullopt (store non mascherata)
///
///    Succede se:
///    - MI scrive il valore di RSP (con pushq/popq RSP sarebbe spostato di
///      8 o 136 byte e la store scriverebbe il valore sbagliato):
///
///      movq %rsp, (%rdi,%rsi,8)  ; tutti i GPR vivi => std::nullopt
///
///    - oppure nessun GPR è utilizzabile come scratch (tutti i registri non
///      riservati — o tutti quelli senza REX se MI usa AH..DH — sono usati
///      da MI o occupati da RspScratch).
///
/// Ruolo di RspScratch:
/// Un'istruzione può essere al tempo stesso una store ModR/M e una scrittura
/// non limitata su RSP (es. xchgq %rsp, mem). Se EFLAGS è vivo, entrambe le
/// maschere (quella dell'indirizzo di memoria e quella del nuovo RSP) hanno
/// bisogno di uno scratch prima di MI: se scegliessero lo stesso registro,
/// il salvataggio del vecchio RSP sovrascriverebbe l'indirizzo appena
/// calcolato. RspScratch è il registro già riservato per RSP e va escluso:
///
///   cmpq  $0, %rdx
///   xchgq %rsp, (%rdi,%rsi,8)   ; store SIB + scrittura unbounded su RSP
///   je    .Ltarget              ; EFLAGS vivo prima e dopo
///
/// Con lo stesso registro (%r11) per entrambe le maschere (BUG):
///
///   leaq  (%rdi,%rsi,8), %r11
///   pushfq
///   btrq  $63, %r11
///   popfq
///   movq  %rsp, %r11            ; sovrascrive l'indirizzo mascherato!
///   xchgq %rsp, (%r11)          ; accede a (%rsp) invece che a (%rdi,%rsi,8)
///   ...
///
/// Escludendo RspScratch (%r11), la store usa un registro distinto (%r10):
///
///   leaq  (%rdi,%rsi,8), %r10
///   pushfq
///   btrq  $63, %r10
///   popfq
///   movq  %rsp, %r11            ; salva il vecchio RSP senza toccare %r10
///   xchgq %rsp, (%r10)          ; accede all'indirizzo mascherato in %r10
///   xchgq %rsp, %r11
///   pushfq
///   btrq  $63, %r11
///   popfq
///   movq  %r11, %rsp
std::optional<StoreMaskPlan> planStoreMask(MachineInstr &MI, StoreAddrKind Kind,
                                           const LiveRegUnits &LiveBefore,
                                           const MachineRegisterInfo &MRI,
                                           const TargetRegisterInfo *TRI,
                                           Register RspScratch) {
  bool FlagsLive = !LiveBefore.available(X86::EFLAGS);

  if (Register BaseReg = getInPlaceMaskReg(MI, Kind)) {
    return StoreMaskPlan{&MI, MaskMode::InPlace, BaseReg, FlagsLive};
  }

  if (Register Scratch = findScratch(MI, &LiveBefore, MRI, TRI, RspScratch)) {
    return StoreMaskPlan{&MI, MaskMode::WithScratch, Scratch, FlagsLive};
  }

  // Con lo spill MI viene eseguita con RSP spostato: se scrive il valore di
  // RSP, scriverebbe un valore sbagliato
  auto MemIdx = getMemOpIdx(MI);
  if (!MemIdx || readsRspAsValue(MI, *MemIdx, TRI)) {
    return std::nullopt;
  }

  if (Register Scratch = findSpillScratch(MI, MRI, TRI, RspScratch)) {
    return StoreMaskPlan{&MI, MaskMode::SpillScratch, Scratch, FlagsLive};
  }

  return std::nullopt;
}

struct Classifier {
  const TargetRegisterInfo *TRI;
  const TargetRegisterClass *GR32;
  const TargetRegisterClass *GR64;
  bool HasFP; // RBP è riservato come frame pointer

  std::optional<RspUpdateKind> classifyRspUpdate(const MachineInstr &MI) const;
  std::optional<StoreAddrKind> classifyStoreAddr(const MachineInstr &MI) const;
};

/// Ci sono alcune istruzioni come call e push che usano il registro %rsp in
/// modo implicito, in questo caso abbiamo due opzioni:
///
/// * Maschera all'uso: mascherare il registro %rsp prima di ogni istruzione che
///   usi %rsp in questo modo,
///
/// * Maschera alla definizione: mascherare il registro %rsp quando viene
///   modificato.
///
/// Attualmente stiamo usando la seconda strategia perché le istruzioni da
/// coprire sono molto meno frequenti di quelle che usano %rsp indirettamente e
/// inoltre tutte le istruzioni che ne fanno quell'uso modificano %rsp di un
/// piccolo offset.
/// ATTENZIONE: la seconda strategia è sicuramente più efficiente ma è
/// particolarmente esposta alle modifiche di %rsp effettuate da codice non
/// istrumentato come quello che si trova all'interno di glibc.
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
    // bounded solo se è esattamente RSP + imm32.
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

/// Assegna a una store (MI.mayStore()) la categoria del suo indirizzo di
/// destinazione. Da questa dipende se la store va mascherata
/// (storeAddrNeedsMask), se non si può mascherare (isUnmaskableStore) e come
/// mascherarla (inPlaceReg, planStoreMask).
///
/// Restituisce std::nullopt se l'istruzione non è classificabile (operandi
/// mancanti, moffs con offset simbolico o con bit 63 a 1, forma
/// sconosciuta): viene contata in NumUnknownStores e trattata come non
/// mascherabile.
///
/// 1. Opache: inline asm e pseudo-istruzioni. Il pass non sa cosa scrivano.
///
/// 2. Store implicite sullo stack: call, push, pushf, enter. Vanno prima del
///    ramo ModR/M perché push mem (PUSH64rmm) ha un operando di memoria, ma
///    è la *sorgente*: la scrittura va in [RSP].
///
/// 3. Store con destinazione implicita o in un registro, senza un operando di
///    memoria che descriva la destinazione:
///      maskmovdqu/maskmovq   [RDI]   (EDI nelle varianti senza "64")
///      movdir64b/enqcmd      [$dst]  (l'operando di memoria è la sorgente)
///      mov*o* (moffs)        indirizzo assoluto nell'istruzione
///      stos/movs             [RDI], letto dall'operando esplicito dstidx
///      rep stos/rep movs     [RDI], letto dagli Uses impliciti
///    Se l'indirizzo è a 32/16 bit (EDI, $dst a 32 bit) non può raggiungere
///    la metà alta: ModRM_Addr32.
///
/// 4. Istruzioni con mayStore() ma che non scrivono dati (prefetch, clflush,
///    xrstor, ...): BarrierOrSideEffect. Vanno prima del ramo ModR/M,
///    altrimenti il loro operando di memoria verrebbe mascherato inutilmente.
///
/// 5. Ramo ModR/M: la destinazione è l'operando di memoria
///    segmento:[base + index*scale + disp] (vedi getMemOpIdx). I controlli
///    vanno dal caso più specifico al più generale:
///      index vettoriale                  ModRM_VSIB_Scatter
///      segmento GS                       ModRM_GsRelative
///      base o index a 32 bit             ModRM_Addr32
///      segmento FS senza registri        ModRM_FsRelative  fs:x@tpoff
///      segmento FS con registri          ModRM_FsReg       fs:(%rax)
///      index presente                    ModRM_Indexed     (%rdi,%rsi,8)
///      niente base né index              ModRM_AbsDispOnly 0x1000
///      base RIP                          ModRM_RipRelative x(%rip)
///      base RSP                          ModRM_RspBase     8(%rsp)
///      base RBP con frame pointer        ModRM_RbpFrame    -8(%rbp)
///      altrimenti                        ModRM_BaseDisp    8(%rdi)
///    Il controllo sui 32 bit sta prima di FS: fs:(%eax) ha indirizzo
///    fs_base + zext32(eax), che non raggiunge la metà alta, e non va
///    mascherato.
///
/// 6. Fallback per le istruzioni senza operando di memoria: se non hanno
///    operandi espliciti, hanno effetti non modellati o hanno solo operandi
///    registro (MRMSrcReg, MRM0r) non scrivono dati in memoria e diventano
///    BarrierOrSideEffect (mfence, sfence, ...). Il resto è std::nullopt.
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
  if (MI.isCall() || isImplicitStackStore(Opc)) {
    return StoreAddrKind::Implicit_Stack;
  }

  if (isImplicitMaskMovStore(Opc)) {
    // Le varianti senza "64" scrivono in [EDI]: indirizzo a 32 bit, non può
    // raggiungere la metà alta
    return Desc.hasImplicitUseOfPhysReg(X86::RDI)
               ? StoreAddrKind::Implicit_MaskMov
               : StoreAddrKind::ModRM_Addr32;
  }

  if (isRegDest(Opc)) {
    // $dst è l'operando 0: se non è a 64 bit l'indirizzo è a 32/16 bit
    if (!GR64->contains(MI.getOperand(0).getReg())) {
      return StoreAddrKind::ModRM_Addr32;
    }

    return StoreAddrKind::RegDest;
  }

  if (Form == X86II::RawFrmMemOffs) {
    // Operandi: offset (0) e segmento (1). Un offset costante con bit 63 a
    // zero non raggiunge la metà alta, nemmeno sommato a fs_base (user);
    // gs_base invece non è noto
    if (MI.getNumOperands() < 2 || !MI.getOperand(1).isReg()) {
      return std::nullopt;
    }

    if (MI.getOperand(1).getReg() == X86::GS) {
      return StoreAddrKind::ModRM_GsRelative;
    }

    const auto &OffsOp = MI.getOperand(0);
    if (OffsOp.isImm() && (static_cast<uint64_t>(OffsOp.getImm()) >> 63) == 0) {
      return StoreAddrKind::Direct_Moffs;
    }

    return std::nullopt;
  }

  if (Form == X86II::RawFrmDst || Form == X86II::RawFrmDstSrc) {
    // stos/movs: la destinazione è l'operando esplicito dstidx (operando 0).
    // Se manca un operando registro esplicito, fail-closed verso
    // Implicit_String per non scambiare un implicit-def $edi con un indirizzo a
    // 32 bit.
    if (MI.getNumOperands() > 0 && MI.getOperand(0).isReg() &&
        !MI.getOperand(0).isImplicit()) {
      return GR64->contains(MI.getOperand(0).getReg())
                 ? StoreAddrKind::Implicit_String
                 : StoreAddrKind::ModRM_Addr32;
    }

    return StoreAddrKind::Implicit_String;
  }

  if (Form == X86II::RawFrm && (TSFlags & X86II::REP)) {
    // REP_STOS*/REP_MOVS*: nessun operando, RDI (_64) o EDI (_32) negli Uses
    return Desc.hasImplicitUseOfPhysReg(X86::RDI)
               ? StoreAddrKind::Implicit_String
               : StoreAddrKind::ModRM_Addr32;
  }

  if (isNonStoreModRM(Opc)) {
    return StoreAddrKind::BarrierOrSideEffect;
  }

  if (X86II::getMemoryOperandNo(TSFlags) >= 0) {
    auto MemOpIdx = getMemOpIdx(MI);
    if (!MemOpIdx) {
      return std::nullopt; // operandi mancanti: non classificabile
    }

    const auto &BaseOp = MI.getOperand(*MemOpIdx + X86::AddrBaseReg);
    const auto &IndexOp = MI.getOperand(*MemOpIdx + X86::AddrIndexReg);
    const auto &SegOp = MI.getOperand(*MemOpIdx + X86::AddrSegmentReg);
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

/// Inserisce `btrq $63, Reg` prima di I per confinare Reg nella metà bassa
/// dello spazio di indirizzamento (bit 63 = 0):
/// - su un indirizzo utente canonico il valore di Reg non cambia;
/// - su un indirizzo della metà alta (bit 63 = 1) produce un indirizzo non
///   canonico (0x7fff...), che alla dereferenziazione genera #GP.
/// Funziona sia con paginazione a 4 livelli (LA48) sia a 5 livelli (LA57).
///
/// Precondizione: EFLAGS deve essere morto nel punto di inserimento I
/// (oppure salvato e ripristinato attorno a I).
///
///   btrq $63, %rdi
void emitMask(MachineBasicBlock &MBB, MachineBasicBlock::iterator I,
              const DebugLoc &DL, Register Reg, const TargetInstrInfo *TII,
              const TargetRegisterInfo *TRI) {
  assert(Reg.isPhysical() &&
         TRI->getRegClass(X86::GR64RegClassID)->contains(Reg) &&
         "emitMask requires a 64-bit physical GPR");
  // addRegisterDead(X86::EFLAGS, TRI) dichiara esplicitamente che il valore
  // scritto in EFLAGS da btrq non verrà letto da nessuna istruzione successiva,
  // infatti emitMask viene chiamata solamente in due circostanze:
  //   1) EFLAGS è morto prima di MI
  //   2) EFLAGS è vivo prima di MI ma viene salvato e ripristinato attorno a MI
  //      con pushfq/popfq quindi le modifiche di EFLAGS da btrq non vengono
  //      lette da MI
  BuildMI(MBB, I, DL, TII->get(X86::BTR64ri8), Reg)
      .addReg(Reg)
      .addImm(63)
      ->addRegisterDead(X86::EFLAGS, TRI);
}

/// Sposta RSP di Offset byte senza modificare EFLAGS:
///
///   leaq -128(%rsp), %rsp   ; es. scavalca la red zone preservando i flag
void emitRspAdjust(MachineBasicBlock &MBB, MachineBasicBlock::iterator I,
                   const DebugLoc &DL, int64_t Offset,
                   const TargetInstrInfo *TII) {
  assert(isInt<32>(Offset) && "LEA64r displacement must fit in 32 bits");
  BuildMI(MBB, I, DL, TII->get(X86::LEA64r), X86::RSP)
      .addReg(X86::RSP)
      .addImm(1)
      .addReg(0)
      .addImm(Offset)
      .addReg(0);
}

/// Somma la base del segmento FS (letta da %fs:0 secondo l'ABI TLS x86-64)
/// a Reg per convertire un offset TLS in indirizzo lineare prima di btrq $63.
///
/// Su Linux x86-64 (TLS Variant II) le variabili thread-local si trovano a
/// offset *negativi* rispetto a fs_base (es. modello initial-exec per errno):
///
///   movq errno@GOTTPOFF(%rip), %rax   ; %rax = -0x40 (0xffffffffffffffc0)
///   movl %edi, %fs:(%rax)             ; scrive in fs_base - 0x40
///
/// Mascherare direttamente l'offset lasciando %fs: corromperebbe l'indirizzo:
///
///   btrq $63, %rax                    ; %rax = 0x7fffffffffffffc0 (bit 63=0)
///   movl %edi, %fs:(%rax)             ; fs_base + 0x7fff... -> indirizzo
///                                     ; non canonico (#GP immediato)
///
/// Linearizzando prima con %fs:0 (il TCB memorizza il proprio indirizzo a
/// offset 0), btrq $63 agisce sull'indirizzo lineare completo (bit 63 = 0)
/// e la store viene eseguita senza prefisso %fs::
///
///   leaq (%rax), %r11                 ; %r11 = -0x40
///   addq %fs:0, %r11                  ; %r11 = fs_base - 0x40 (user space)
///   btrq $63, %r11
///   movl %edi, (%r11)
///
/// Precondizione: EFLAGS deve essere morto nel punto di inserimento I
/// (oppure salvato e ripristinato attorno a I).
void emitAddFsBase(MachineBasicBlock &MBB, MachineBasicBlock::iterator I,
                   const DebugLoc &DL, Register Reg, const TargetInstrInfo *TII,
                   const TargetRegisterInfo *TRI) {
  assert(Reg.isPhysical() &&
         TRI->getRegClass(X86::GR64RegClassID)->contains(Reg) &&
         "emitAddFsBase requires a 64-bit physical GPR");
  BuildMI(MBB, I, DL, TII->get(X86::ADD64rm), Reg)
      .addReg(Reg)
      .addReg(0)       // Base
      .addImm(1)       // Scale
      .addReg(0)       // Index
      .addImm(0)       // Disp
      .addReg(X86::FS) // Segment
      ->addRegisterDead(X86::EFLAGS, TRI);
}

/// Maschera Reg (`btrq $63, Reg`) prima di I preservando EFLAGS tramite
/// pushfq/popfq (e, se AddFsBase è vero, somma prima %fs:0 all'interno della
/// stessa coppia pushfq/popfq, poiché anche addq modifica i flag).
///
/// Precondizioni:
/// - RSP deve essere già confinato nella metà bassa (pushfq/popfq accedono
///   allo stack tramite RSP).
/// - Reg non può essere RSP: mascherare RSP tra pushfq e popfq farebbe
///   leggere a popfq da un indirizzo diverso da quello scritto da pushfq,
///   e pushfq avrebbe comunque scritto usando il vecchio RSP non mascherato.
///
/// 1) Caso base (UsesRedZone = false, AddFsBase = false):
///
///      cmpq $0, %rdx            cmpq $0, %rdx
///      movq %rax, 8(%rdi)   ->  pushfq
///      je   .Ltarget            btrq $63, %rdi
///                               popfq
///                               movq %rax, 8(%rdi)
///                               je   .Ltarget
///
/// 2) Funzione foglia con red zone (UsesRedZone = true, AddFsBase = false):
///    i 128 byte sotto RSP possono contenere dati locali; pushfq li
///    sovrascriverebbe, quindi RSP viene spostato con leaq (che non tocca
///    EFLAGS) prima di pushfq e ripristinato dopo popfq:
///
///      cmpq $0, %rdx            cmpq $0, %rdx
///      movq %rax, 8(%rdi)   ->  leaq -128(%rsp), %rsp
///      je   .Ltarget            pushfq
///      ; (-8(%rsp) vivo nella   btrq $63, %rdi
///      ;  red zone)             popfq
///                               leaq 128(%rsp), %rsp
///                               movq %rax, 8(%rdi)
///                               je   .Ltarget
///
/// 3) Indirizzo TLS %fs: (UsesRedZone = false, AddFsBase = true):
///    Reg contiene già l'offset TLS (es. calcolato da una leaq precedente);
///    anche addq %fs:0 modifica EFLAGS e sta quindi tra pushfq e popfq:
///
///      cmpq $0, %rdx            cmpq $0, %rdx
///      leaq (%rax), %r11        leaq (%rax), %r11
///      movl %edi, (%r11)    ->  pushfq
///      je   .Ltarget            addq %fs:0, %r11
///                               btrq $63, %r11
///                               popfq
///                               movl %edi, (%r11)
///                               je   .Ltarget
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
  // PUSHF64 ha un uso implicito di DF (Direction Flag). Per ABI DF è sempre
  // 0, ma in MIR non risulta definito esplicitamente nei blocchi: marcarlo
  // undef evita falsi errori del MachineVerifier su registro non definito.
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

/// Materializza l'indirizzo effettivo di MI in Scratch tramite leaq, applica
/// btrq $63 su Scratch e riscrive l'operando di memoria di MI in (%Scratch).
/// Se l'operando usa il segmento %fs:, somma prima %fs:0 e rimuove il prefisso
/// dalla store. Se FlagsLive è vero, btrq (e l'eventuale addq %fs:0) viene
/// racchiuso tra pushfq/popfq; se UsesRedZone è vero, RSP scavalca i 128 byte
/// della red zone prima di qualsiasi scrittura sullo stack.
///
/// Precondizioni:
/// - MI ha un operando di memoria ModR/M;
/// - Scratch è un GPR a 64 bit non usato da MI (e non in R8-R15 se MI usa
///   AH..DH);
/// - con SpillScratch = true, MI non legge RSP fuori dall'indirizzo.
///
/// 1) Scratch libero (SpillScratch = false, FlagsLive = false):
///
///      movq %rax, (%rdi,%rsi,8)  ->  leaq (%rdi,%rsi,8), %r11
///                                    btrq $63, %r11
///                                    movq %rax, (%r11)
///
/// 2) Prefisso TLS %fs: (SpillScratch = false, FlagsLive = false):
///    leaq ignora %fs:, quindi la base del segmento viene sommata da %fs:0
///    prima della maschera e rimossa dalla store riscritta:
///
///      movl %edi, %fs:(%rax)     ->  leaq (%rax), %r11
///                                    addq %fs:0, %r11
///                                    btrq $63, %r11
///                                    movl %edi, (%r11)
///
/// 3) Scratch salvato sullo stack (SpillScratch = true, UsesRedZone = false):
///
///      movq %rax, (%rdi,%rsi,8)  ->  pushq %r11
///                                    leaq (%rdi,%rsi,8), %r11
///                                    btrq $63, %r11
///                                    movq %rax, (%r11)
///                                    popq %r11
///
/// 4) Scratch salvato sullo stack con base RSP (SpillScratch = true):
///    al momento della prima leaq, RSP è già sceso di 8 byte (o 136 con la
///    red zone); una seconda leaq corregge Scratch senza alterare EFLAGS:
///
///      movq %rax, 16(%rsp,%rcx,8) -> pushq %r11
///                                    leaq 16(%rsp,%rcx,8), %r11
///                                    leaq 8(%r11), %r11
///                                    btrq $63, %r11
///                                    movq %rax, (%r11)
///                                    popq %r11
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

/// Maschera il nuovo valore di RSP dopo MI preservando EFLAGS, usando un
/// registro Scratch morto dopo MI (e non toccato da MI).
///
/// Poiché pushfq scrive sullo stack tramite RSP, non può essere eseguita con
/// il nuovo RSP non ancora mascherato: il vecchio RSP (sicuro) viene salvato
/// in Scratch prima di MI e rimesso temporaneamente in RSP con xchgq per la
/// durata di pushfq/popfq.
///
/// 1) Funzione senza red zone (UsesRedZone = false):
///
///      cmpq $0, %rdi            cmpq $0, %rdi
///      leave                ->  movq %rsp, %r11
///      je   .Ltarget            leave
///                               xchgq %rsp, %r11      ; RSP=vecchio, R11=nuovo
///                               pushfq
///                               btrq $63, %r11
///                               popfq
///                               movq %r11, %rsp
///                               je   .Ltarget
///
/// 2) Funzione con red zone (UsesRedZone = true):
///    RSP scende di 128 byte prima di pushfq e torna su dopo popfq:
///
///      cmpq $0, %rdi            cmpq $0, %rdi
///      leave                ->  movq %rsp, %r11
///      je   .Ltarget            leave
///                               xchgq %rsp, %r11
///                               leaq -128(%rsp), %rsp
///                               pushfq
///                               btrq $63, %r11
///                               popfq
///                               leaq 128(%rsp), %rsp
///                               movq %r11, %rsp
///                               je   .Ltarget
void emitRspMaskPreservingFlags(MachineInstr &MI, Register Scratch,
                                bool UsesRedZone, const TargetInstrInfo *TII,
                                const TargetRegisterInfo *TRI) {
  assert(Scratch.isValid() && Scratch != X86::RSP &&
         "RspMaskPreservingFlags requires a valid scratch register != RSP");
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

/// Maschera il nuovo valore di RSP dopo MI preservando EFLAGS quando tutti i
/// GPR sono vivi: Scratch (non toccato da MI) viene salvato in uno slot sullo
/// stack e ripristinato senza alterare EFLAGS.
///
/// Lo slot funge sia da backup di Scratch sia da appoggio per installare il
/// nuovo RSP mascherato: prima di MI, Scratch riceve &slot (indirizzo sicuro);
/// dopo MI, xchgq rimette &slot in RSP per proteggere pushfq/popfq, poi
/// xchgq %r11, (%rsp) ripristina Scratch e deposita il nuovo RSP mascherato
/// nello slot, infine movq (%rsp), %rsp lo carica in RSP.
///
/// 1) MI non legge RSP, senza red zone (es. movq %rbp, %rsp):
///
///      cmpq $0, %rdi            cmpq $0, %rdi
///      movq %rbp, %rsp      ->  pushq %r11            ; slot = R11 originale
///      je   .Ltarget            movq %rsp, %r11       ; R11 = &slot
///      ; (%r11 vivo qui)        movq %rbp, %rsp
///                               xchgq %rsp, %r11      ; RSP=&slot, R11=nuovo
///                               pushfq
///                               btrq $63, %r11
///                               popfq
///                               xchgq %r11, (%rsp)    ; R11 ripristinato,
///                                                     ; slot = nuovo
///                                                     mascherato
///                               movq (%rsp), %rsp     ; RSP = nuovo mascherato
///                               je   .Ltarget
///
/// 2) MI legge RSP, con red zone (es. subq %rax, %rsp):
///    prima di pushq RSP scende di 128 byte per scavalcare la red zone; dopo
///    aver salvato &slot in %r11, RSP viene riportato su di 136 byte (8 senza
///    red zone) così MI vede il valore originale di RSP. Alla fine non serve
///    riportarlo su perché RSP viene sostituito dal nuovo valore:
///
///      cmpq $0, %rdi            cmpq $0, %rdi
///      subq %rax, %rsp      ->  leaq -128(%rsp), %rsp
///      je   .Ltarget            pushq %r11
///      ; (%r11 vivo qui)        movq %rsp, %r11
///                               leaq 136(%rsp), %rsp
///                               subq %rax, %rsp
///                               xchgq %rsp, %r11
///                               pushfq
///                               btrq $63, %r11
///                               popfq
///                               xchgq %r11, (%rsp)
///                               movq (%rsp), %rsp
///                               je   .Ltarget
void emitRspMaskSpillScratch(MachineInstr &MI, Register Scratch,
                             bool UsesRedZone, const TargetInstrInfo *TII,
                             const TargetRegisterInfo *TRI) {
  assert(Scratch.isValid() && Scratch != X86::RSP &&
         "RspMaskSpillScratch requires a valid scratch register != RSP");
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

void updateStat(std::optional<StoreAddrKind> K) {
  ++NumTotalMayStore;
  if (!K) {
    ++NumUnknownStores;
    ++NumUnmaskable;
    return;
  }

  ++StoreAddrKindStats[static_cast<unsigned>(*K)];
  if (isUnmaskableStore(*K)) {
    ++NumUnmaskable;
  }
}

void updateMaskStat(const std::optional<StoreMaskPlan> &Plan, bool FlagsLive) {
  assert((!Plan || Plan->FlagsLive == FlagsLive) &&
         "FlagsLive mismatch with StoreMaskPlan");
  ++NumToMask;
  if (!Plan) {
    ++NumDeferred;
  }

  bool NoScratch = !Plan || Plan->Mode == MaskMode::SpillScratch;
  if (FlagsLive) {
    ++NumToMaskFlagsLive;
  }
  if (NoScratch) {
    ++NumToMaskNoScratch;
  }
  if (FlagsLive && NoScratch) {
    ++NumToMaskFlagsLiveNoScratch;
  }
}

void updateRspStat(RspUpdateKind K, bool FlagsLive,
                   const std::optional<RspMaskPlan> &Plan) {
  assert((!Plan || Plan->FlagsLive == FlagsLive) &&
         "FlagsLive mismatch with RspMaskPlan");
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
  if (!Plan) {
    ++NumRspDeferred;
  }
}

/// Applica i piani di mascheramento raccolti nella fase di analisi, inserendo
/// le sequenze MIR attorno alle istruzioni originali e aggiornando le
/// statistiche di emissione.
///
/// L'ordine dei due cicli (prima le store, poi gli aggiornamenti di RSP) è
/// vincolante quando una stessa MI compare in entrambe le liste (es.
/// `xchgq %rsp, (%rdi,%rsi,8)` con EFLAGS vivo):
/// - il primo ciclo inserisce il calcolo/maschera dell'indirizzo prima di MI
///   (vedendo il vecchio RSP intatto) e riscrive l'operando di memoria;
/// - il secondo ciclo inserisce il salvataggio del vecchio RSP subito prima
///   di MI (dopo la maschera della store, usando un registro distinto) e la
///   maschera del nuovo RSP subito dopo MI.
///
/// Precondizione: una stessa MI non può avere contemporaneamente una store
/// con SpillScratch e una maschera RSP (il pop dello scratch della store
/// verrebbe eseguito dopo il cambio di RSP).
void emitMasks(ArrayRef<StoreMaskPlan> StorePlans,
               ArrayRef<RspMaskPlan> RspPlans, bool UsesRedZone,
               const TargetInstrInfo *TII, const TargetRegisterInfo *TRI) {
  for (const auto &Plan : StorePlans) {
    assert(Plan.TargetReg.isValid() &&
           "StoreMaskPlan requires a valid target register");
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

  for (const auto &Plan : RspPlans) {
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

struct BlockInfo {
  SmallVector<StoreMaskPlan, 8> StorePlans;
  SmallVector<RspMaskPlan, 4> RspPlans;
};

constexpr unsigned NumSafeRegs = 16;

constexpr MCPhysReg Gpr64ById[] = {X86::RAX, X86::RCX, X86::RDX, X86::RBX,
                                   X86::RSP, X86::RBP, X86::RSI, X86::RDI,
                                   X86::R8,  X86::R9,  X86::R10, X86::R11,
                                   X86::R12, X86::R13, X86::R14, X86::R15};

std::optional<unsigned> gpr64Id(MCPhysReg Reg) {
  switch (Reg) {
  case X86::RAX:
    return 0;
  case X86::RCX:
    return 1;
  case X86::RDX:
    return 2;
  case X86::RBX:
    return 3;
  case X86::RSP:
    return 4;
  case X86::RBP:
    return 5;
  case X86::RSI:
    return 6;
  case X86::RDI:
    return 7;
  case X86::R8:
    return 8;
  case X86::R9:
    return 9;
  case X86::R10:
    return 10;
  case X86::R11:
    return 11;
  case X86::R12:
    return 12;
  case X86::R13:
    return 13;
  case X86::R14:
    return 14;
  case X86::R15:
    return 15;
  default:
    return std::nullopt;
  }
}

bool hasHiddenEntry(const MachineBasicBlock &MBB) {
  return MBB.isEntryBlock() || MBB.isEHPad() || MBB.hasAddressTaken() ||
         MBB.isInlineAsmBrIndirectTarget();
}

BitVector scanBlock(
    const MachineBasicBlock &MBB, const BlockInfo &Info,
    const BitVector &SafeIn, const TargetRegisterInfo *TRI,
    function_ref<void(const StoreMaskPlan &, const BitVector &)> OnStorePlan) {
  auto Safe = SafeIn;
  size_t StoreIdx = 0;
  size_t RspIdx = 0;
  for (const auto &MI : MBB) {
    if (MI.isDebugInstr()) {
      continue;
    }

    if (StoreIdx < Info.StorePlans.size() &&
        Info.StorePlans[StoreIdx].MI == &MI) {
      const auto &Plan = Info.StorePlans[StoreIdx++];
      OnStorePlan(Plan, Safe);
      if (auto Id = gpr64Id(Plan.TargetReg)) {
        if (Plan.Mode == MaskMode::InPlace) {
          Safe.set(*Id);
        } else {
          Safe.reset(*Id);
        }
      }
    }

    if (RspIdx < Info.RspPlans.size() && Info.RspPlans[RspIdx].MI == &MI) {
      const auto &Plan = Info.RspPlans[RspIdx++];
      if (Plan.FlagsLive) {
        if (auto Id = gpr64Id(Plan.ScratchReg)) {
          Safe.reset(*Id);
        }
      }
    }

    if (MI.isCall() || MI.isInlineAsm()) {
      Safe.reset();
      continue;
    }

    for (unsigned Id = 0; Id < std::size(Gpr64ById); ++Id) {
      if (Safe.test(Id) && MI.modifiesRegister(Gpr64ById[Id], TRI)) {
        Safe.reset(Id);
      }
    }
  }

  assert(StoreIdx == Info.StorePlans.size() && RspIdx == Info.RspPlans.size() &&
         "Plans not in block order");
  return Safe;
}

/// Funzione di trasferimento del punto fisso: SafeOut dato SafeIn.
BitVector transfer(const MachineBasicBlock &MBB, const BlockInfo &Info,
                   const BitVector &SafeIn, const TargetRegisterInfo *TRI) {
  return scanBlock(MBB, Info, SafeIn, TRI,
                   [](const StoreMaskPlan &, const BitVector &) {});
}

/// Rimuove da Info le plan InPlace il cui TargetReg è già protetto.
void eliminateRedundantInPlaceMasks(const MachineBasicBlock &MBB,
                                    BlockInfo &Info, const BitVector &SafeIn,
                                    const TargetRegisterInfo *TRI) {
  SmallVector<StoreMaskPlan, 8> Kept;
  scanBlock(MBB, Info, SafeIn, TRI,
            [&](const StoreMaskPlan &Plan, const BitVector &Safe) {
              auto Id = gpr64Id(Plan.TargetReg);
              if (Plan.Mode == MaskMode::InPlace && Id && Safe.test(*Id)) {
                ++NumRedundantInPlaceMasksEliminated;
              } else {
                Kept.push_back(Plan);
              }
            });
  Info.StorePlans = std::move(Kept);
}

/// Rimuove da MBBPlans (raccolti in ordine inverso) le maschere InPlace
/// ridondanti all'interno di MBB tramite una scansione in avanti.
///
/// Invariante di SafeRegs: un registro R appartiene a SafeRegs in un dato
/// punto del blocco se e solo se il suo bit 63 è garantito essere 0 (perché
/// è già stato mascherato con `btrq $63` e non è stato modificato né ricaricato
/// dalla memoria).
///
/// 1) Caso base — maschera eliminata (accessi successivi a campi di una struct
///    con stessa base e offset immediato costante, tutti MaskMode::InPlace):
///
///      btrq $63, %rdi              btrq $63, %rdi
///      movq %rax, 8(%rdi)      ->  movq %rax, 8(%rdi)
///      btrq $63, %rdi              movq %rbx, 16(%rdi)
///      movq %rbx, 16(%rdi)
///
/// 2) Invalidazione per modifica / reload / call / inline asm:
///    qualunque scrittura su R (inclusi sub-registri e reload da spill slot)
///    invalida R; `call` e `inline asm` svuotano l'intero insieme:
///
///      btrq $63, %rdi              btrq $63, %rdi
///      movq %rax, 8(%rdi)      ->  movq %rax, 8(%rdi)
///      movq (%rsi), %rdi           movq (%rsi), %rdi   ; invalida %rdi
///      btrq $63, %rdi              btrq $63, %rdi      ; necessaria
///      movq %rbx, 16(%rdi)         movq %rbx, 16(%rdi)
///
/// 3) Istruzione InPlace che modifica il proprio registro base (es. rep stosq):
///    la maschera precede MI, quindi il piano viene valutato prima di
///    applicare l'effetto di MI su SafeRegs; MI poi rimuove %rdi così una
///    store successiva viene ri-mascherata:
///
///      btrq $63, %rdi              btrq $63, %rdi
///      rep stosq               ->  rep stosq           ; modifica %rdi ->
///      invalida btrq $63, %rdi     btrq $63, %rdi      ; mantenuta
///      movq %rax, (%rdi)           movq %rax, (%rdi)
///
/// 4) Invalidazione per scratch salvato sullo stack
///    (StoreMaskPlan::SpillScratch o RspMaskPlan con FlagsLive):
///    lo scratch viene salvato sullo stack (memoria user-space scrivibile) e
///    ricaricato dopo MI: la store stessa o un thread concorrente potrebbero
///    corrompere lo slot prima del reload, quindi il registro non è più safe:
///
///      btrq $63, %r11              btrq $63, %r11
///      movq %rax, (%r11)           movq %rax, (%r11)
///      pushq %r11                  pushq %r11          ; spill sullo stack
///      leaq (%rdi,%rsi,8), %r11 -> leaq (%rdi,%rsi,8), %r11
///      btrq $63, %r11              btrq $63, %r11
///      movq %rcx, (%r11)           movq %rcx, (%r11)
///      popq %r11                   popq %r11           ; reload -> invalida
///      %r11 btrq $63, %r11         btrq $63, %r11      ; mantenuta movq
///      %rdx, 8(%r11)               movq %rdx, 8(%r11)
///
/// 5) Coesistenza di StoreMaskPlan e RspMaskPlan sulla stessa MI (es.
///    `xchgq %rsp, (%rdi)` con EFLAGS vivo):
///    l'ordine di valutazione (StorePlan -> RspPlan -> effetti di MI)
///    rispecchia 1:1 l'ordine delle istruzioni emesse attorno a MI; i due
///    registri sono disgiunti perché lo scratch di RspPlan non è usato da MI:
///
///      btrq $63, %rdi              ; 1. StorePlan (valutato per primo)
///      pushq %r11                  ; 2. RspPlan pre-MI (invalida %r11 per
///      movq  %rsp, %r11            ;    le istruzioni successive)
///      xchgq %rsp, (%rdi)          ; 3. MI (invalida i registri modificati)
///      xchgq %rsp, %r11            ; 4. RspPlan post-MI
///      pushfq
///      btrq $63, %r11
///      popfq
///      xchgq %r11, (%rsp)
///      movq  (%rsp), %rsp
void applyCrossBlockRIPME(SmallVectorImpl<BlockInfo> &Blocks,
                          MachineFunction &MF, const TargetRegisterInfo *TRI) {
  auto N = MF.getNumBlockIDs();
  SmallVector<BitVector> SafeIn(N, BitVector(NumSafeRegs, false));
  SmallVector<BitVector> SafeOut(N, BitVector(NumSafeRegs, true));
  ReversePostOrderTraversal<MachineFunction *> RPOT(&MF);
  bool Changed;
  do {
    Changed = false;
    for (const auto &MBB : RPOT) {
      auto B = MBB->getNumber();
      BitVector In(NumSafeRegs, !hasHiddenEntry(*MBB));
      if (!hasHiddenEntry(*MBB)) {
        for (auto *Pred : MBB->predecessors()) {
          In &= SafeOut[Pred->getNumber()];
        }
      }

      auto Out = transfer(*MBB, Blocks[B], In, TRI);
      SafeIn[B] = In;
      if (Out != SafeOut[B]) {
        SafeOut[B] = std::move(Out);
        Changed = true;
      }
    }

  } while (Changed);

  for (auto &MBB : MF) {
    auto B = MBB.getNumber();
    eliminateRedundantInPlaceMasks(MBB, Blocks[B], SafeIn[B], TRI);
  }
}
} // namespace

bool X86ShadowStackMaskPass::runOnMachineFunction(MachineFunction &MF) {
  const auto &ST = MF.getSubtarget();
  const auto *TII = ST.getInstrInfo();
  const auto *TRI = ST.getRegisterInfo();
  const auto &MRI = MF.getRegInfo();
  if (!MRI.tracksLiveness()) {
    report_fatal_error("x86-shadow-stack-mask: liveness is not tracked in " +
                       MF.getName());
  }

  // Fase di analisi: per ogni store o aggiornamento di RSP si determinano quali
  // istruzioni devono essere protette, StorePlans e RspPlans contengono
  // le istruzioni da proteggere e la strategia da seguire per ciascuna. In
  // generale, le maschere su RSP vanno inserite dopo l'istruzione che modifica
  // RSP, mentre le maschere sulle store vanno inserite prima dell'istruzione
  // che scrive in memoria, quindi le prime hanno bisogno di conoscere lo stato
  // di liveness dei registri dopo l'istruzione, mentre le seconde hanno bisogno
  // di conoscere lo stato di liveness dei registri prima dell'istruzione.
  // Le maschere su RSP vengono applicate solamente se la modifica di RSP
  // potrebbe produrre un valore arbitrario (unbounded) quindi attualmente una
  // volta che questa fase ha individuato un aggiornamento di RSP da proteggere,
  // questo viene sempre fatto, d'altra parte le maschere sulle store potrebbero
  // essere eliminate durante la fase di ottimizzazione se si scopre che sono
  // ridondanti.
  const auto *GR32 = TRI->getRegClass(X86::GR32RegClassID);
  const auto *GR64 = TRI->getRegClass(X86::GR64RegClassID);
  Classifier C{TRI, GR32, GR64, ST.getFrameLowering()->hasFP(MF)};
  SmallVector<BlockInfo, 0> Blocks(MF.getNumBlockIDs());
  LiveRegUnits Units(*TRI);
  for (auto &MBB : MF) {
    auto &Info = Blocks[MBB.getNumber()];
    Units.clear();
    Units.addLiveOuts(MBB);
    for (auto &MI : llvm::reverse(MBB)) {
      if (MI.isDebugInstr()) {
        continue;
      }

      Register RspScratch;
      if (auto K = C.classifyRspUpdate(MI)) {
        std::optional<RspMaskPlan> Plan;
        if (*K != RspUpdateKind::Bounded) {
          Plan = planRspMask(MI, Units, MRI, TRI);
          if (Plan) {
            RspScratch = Plan->ScratchReg;
            Info.RspPlans.push_back(*Plan);
          }
        }
        auto FlagsLive = !Units.available(X86::EFLAGS);
        updateRspStat(*K, FlagsLive, Plan);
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
      if (!KO || !storeAddrNeedsMask(*KO)) {
        continue;
      }

      auto Plan = planStoreMask(MI, *KO, Units, MRI, TRI, RspScratch);
      updateMaskStat(Plan, !Units.available(X86::EFLAGS));
      if (Plan) {
        Info.StorePlans.push_back(*Plan);
      }
    }

    std::reverse(Info.StorePlans.begin(), Info.StorePlans.end());
    std::reverse(Info.RspPlans.begin(), Info.RspPlans.end());
  }

  if (EnableRIPME) {
    applyCrossBlockRIPME(Blocks, MF, TRI);
  }

  SmallVector<StoreMaskPlan, 32> StorePlans;
  SmallVector<RspMaskPlan, 16> RspPlans;
  for (const auto &Info : Blocks) {
    StorePlans.append(Info.StorePlans.begin(), Info.StorePlans.end());
    RspPlans.append(Info.RspPlans.begin(), Info.RspPlans.end());
  }

  // Fase di modifica del codice: le maschere vengono materializzate in MIR nei
  // punti in cui sono state individuate istruzioni di scrittura da proteggere.
  auto UsesRedZone = MF.getInfo<X86MachineFunctionInfo>()->getUsesRedZone();
  emitMasks(StorePlans, RspPlans, UsesRedZone, TII, TRI);
  return !StorePlans.empty() || !RspPlans.empty();
}