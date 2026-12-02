#include "X86ShadowStack.h"
#include "MCTargetDesc/X86BaseInfo.h"
#include "MCTargetDesc/X86MCTargetDesc.h"
#include "llvm/CodeGen/MachineFrameInfo.h"
#include "llvm/CodeGen/MachineInstrBuilder.h"
#include "llvm/CodeGen/TargetInstrInfo.h"
#include "llvm/CodeGen/TargetSubtargetInfo.h"
#include "llvm/IR/Module.h"

char X86ShadowStackPass::ID = 0;

static RegisterPass<X86ShadowStackPass>
    X("x86-shadow-stack-func", "X86 Shadow Stack Function Pass", false, false);

FunctionPass *llvm::createX86ShadowStackPass() {
  return new X86ShadowStackPass();
}

bool X86ShadowStackPass::doInitialization(Module &M) {
  OffsetGV = M.getGlobalVariable("__ss_shadow_offset");
  if (!OffsetGV) {
    OffsetGV = new GlobalVariable(M, Type::getInt64Ty(M.getContext()), false,
                                  GlobalValue::ExternalLinkage, nullptr,
                                  "__ss_shadow_offset");
  }
  return false;
}

bool X86ShadowStackPass::runOnMachineFunction(MachineFunction &MF) {
  instrumentPreamble(MF);

  SmallVector<MachineBasicBlock *, 16> Originals;
  for (auto &MBB : MF) {
    Originals.push_back(&MBB);
  }

  TrapBB = nullptr;
  const auto *TRI = MF.getSubtarget().getRegisterInfo();
  LiveRegUnits Live(*TRI);
  for (auto &MBB : Originals) {
    Live.clear();
    Live.addLiveOuts(*MBB);
    auto I = MBB->end();
    while (I != MBB->begin()) {
      --I;
      Live.stepBackward(*I);
      if (I->isReturn()) {
        instrumentRet(MF, *MBB, Live, I);
        break;
      }
    }
  }

  return true;
}

void X86ShadowStackPass::emitLoadOffset(MachineBasicBlock &MBB,
                                        MachineBasicBlock::iterator MI,
                                        const DebugLoc &DL,
                                        const TargetInstrInfo *TII,
                                        Register Dst) {
  // Dst = &__ss_shadow_offset;
  BuildMI(MBB, MI, DL, TII->get(X86::MOV64rm), Dst)
      .addReg(X86::RIP)
      .addImm(1) // Scale = 1
      .addReg(0) // Index = None
      .addGlobalAddress(OffsetGV, 0, X86II::MO_GOTPCREL)
      .addReg(0); // Segment = None
  // Dst = *Dst
  BuildMI(MBB, MI, DL, TII->get(X86::MOV64rm), Dst)
      .addReg(Dst)
      .addImm(1)
      .addReg(0)
      .addImm(0)
      .addReg(0);
}

void X86ShadowStackPass::instrumentPreamble(MachineFunction &MF) {
  auto &MBB = MF.front();
  auto MI = MBB.begin();
  while (MI != MBB.end() && MI->isMetaInstruction()) {
    ++MI;
  }

  if (MI != MBB.end() && MI->getOpcode() == X86::ENDBR64) {
    ++MI;
  }

  auto DL = MI != MBB.end() ? MI->getDebugLoc() : DebugLoc();
  const auto *TII = MF.getSubtarget().getInstrInfo();
  const auto *TRI = MF.getSubtarget().getRegisterInfo();

  auto IsRegOrAliasLiveIn = [&](Register Reg) {
    for (auto Alias = MCRegAliasIterator(Reg, TRI, true); Alias.isValid();
         ++Alias) {
      if (MBB.isLiveIn(*Alias)) {
        return true;
      }
    }

    return false;
  };

  auto RspOffset = (int64_t)0;
  auto SpillR11 = IsRegOrAliasLiveIn(X86::R11);
  if (SpillR11) {
    BuildMI(MBB, MI, DL, TII->get(X86::PUSH64r)).addReg(X86::R11);
    RspOffset += 8;
  }

  auto SpillR10 = IsRegOrAliasLiveIn(X86::R10);
  if (SpillR10) {
    BuildMI(MBB, MI, DL, TII->get(X86::PUSH64r)).addReg(X86::R10);
    RspOffset += 8;
  }

  // movq 16(%rsp), %r11       -> r11 = return address
  BuildMI(MBB, MI, DL, TII->get(X86::MOV64rm), X86::R11)
      .addReg(X86::RSP)
      .addImm(1)
      .addReg(0)
      .addImm(RspOffset)
      .addReg(0);

  // movq __ss_shadow_offset@GOTPCREL(%rip), %r10
  // movq (%r10), %r10         -> r10 = offset
  emitLoadOffset(MBB, MI, DL, TII, X86::R10);

  // movq %r11, 16(%rsp,%r10,1) -> *(ret_slot + offset) = return address
  BuildMI(MBB, MI, DL, TII->get(X86::MOV64mr))
      .addReg(X86::RSP)
      .addImm(1)
      .addReg(X86::R10)
      .addImm(RspOffset)
      .addReg(0)
      .addReg(X86::R11);

  // popq %r10 ; popq %r11
  if (SpillR10) {
    BuildMI(MBB, MI, DL, TII->get(X86::POP64r), X86::R10);
  }

  if (SpillR11) {
    BuildMI(MBB, MI, DL, TII->get(X86::POP64r), X86::R11);
  }
}

void X86ShadowStackPass::instrumentRet(MachineFunction &MF,
                                       MachineBasicBlock &MBB,
                                       const LiveRegUnits &LiveBefore,
                                       MachineBasicBlock::iterator MI) {
  const auto *TII = MF.getSubtarget().getInstrInfo();
  const auto *TRI = MF.getSubtarget().getRegisterInfo();
  const auto &MRI = MF.getRegInfo();
  auto DL = MI->getDebugLoc();

  constexpr MCPhysReg Candidates[] = {X86::R11, X86::R10, X86::R9,  X86::R8,
                                      X86::RCX, X86::RDX, X86::RSI, X86::RDI};

  Register ScratchReg;
  for (auto R : Candidates) {
    if (!MRI.isReserved(R) && LiveBefore.available(R)) {
      ScratchReg = R;
      break;
    }
  }

  int64_t RspOffset = 0;
  bool NeedManualSpilling = !ScratchReg.isValid();
  if (NeedManualSpilling) {
    ScratchReg = X86::R11;
    // R11 è vivo: non va marcato RegState::Undef.
    BuildMI(MBB, MI, DL, TII->get(X86::PUSH64r)).addReg(ScratchReg);
    RspOffset = 8;
  }

  emitLoadOffset(MBB, MI, DL, TII, ScratchReg);

  BuildMI(MBB, MI, DL, TII->get(X86::MOV64rm), ScratchReg)
      .addReg(X86::RSP)
      .addImm(1)
      .addReg(ScratchReg)
      .addImm(RspOffset)
      .addReg(0);

  if (Strategy == ViolationStrategy::BlindWrite) {
    BuildMI(MBB, MI, DL, TII->get(X86::MOV64mr))
        .addReg(X86::RSP)
        .addImm(1)
        .addReg(0)
        .addImm(RspOffset)
        .addReg(0)
        .addReg(ScratchReg);
  } else {
    BuildMI(MBB, MI, DL, TII->get(X86::CMP64mr))
        .addReg(X86::RSP)
        .addImm(1)
        .addReg(0)
        .addImm(RspOffset)
        .addReg(0)
        .addReg(ScratchReg);
  }

  if (NeedManualSpilling) {
    BuildMI(MBB, MI, DL, TII->get(X86::POP64r), ScratchReg);
  }

  if (Strategy == ViolationStrategy::Trap) {
    auto *RetBB = MF.CreateMachineBasicBlock(MBB.getBasicBlock());
    MF.insert(std::next(MBB.getIterator()), RetBB);
    RetBB->splice(RetBB->end(), &MBB, MI, MBB.end());
    RetBB->transferSuccessors(&MBB);

    auto *Trap = getOrCreateTrapBB(MF, DL);
    BuildMI(&MBB, DL, TII->get(X86::JCC_1)).addMBB(Trap).addImm(X86::COND_NE);
    MBB.addSuccessor(Trap, BranchProbability::getZero());
    MBB.addSuccessor(RetBB, BranchProbability::getOne());
  }
}

MachineBasicBlock *X86ShadowStackPass::getOrCreateTrapBB(MachineFunction &MF,
                                                         DebugLoc DL) {
  if (!TrapBB) {
    TrapBB = MF.CreateMachineBasicBlock();
    MF.push_back(TrapBB);
    const auto *TII = MF.getSubtarget().getInstrInfo();
    BuildMI(TrapBB, DL, TII->get(X86::TRAP));
  }

  return TrapBB;
}
