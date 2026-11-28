#ifndef X86_SHADOW_STACK_PASS_H
#define X86_SHADOW_STACK_PASS_H

#include "llvm/CodeGen/MachineFunctionPass.h"
#include "llvm/CodeGen/RegisterScavenging.h"
#include "llvm/Pass.h"

#define X86_SHADOW_STACK_PASS_NAME "x86-shadow-stack"

using namespace llvm;

enum class ViolationStrategy { BlindWrite, Trap };

namespace llvm {
FunctionPass *createX86ShadowAuditPass();
FunctionPass *createX86ShadowStackPass();
FunctionPass *createX86ShadowStackMaskPass();
} // namespace llvm

class X86ShadowStackPass : public MachineFunctionPass {
public:
  static char ID;
  ViolationStrategy Strategy;
  GlobalVariable *OffsetGV = nullptr;

  X86ShadowStackPass(ViolationStrategy Strategy = ViolationStrategy::BlindWrite)
      : MachineFunctionPass(ID), Strategy(Strategy) {}

  bool doInitialization(Module &M) override;

  bool runOnMachineFunction(MachineFunction &MF) override;

  StringRef getPassName() const override { return "x86-shadow-stack-func"; }

private:
  MachineBasicBlock *TrapBB = nullptr;

  void instrumentPreamble(MachineFunction &MF);

  void instrumentRet(MachineFunction &MF, MachineBasicBlock &MBB,
                     RegScavenger &RS, MachineBasicBlock::iterator I);

  void emitLoadOffset(MachineBasicBlock &MBB, MachineBasicBlock::iterator MI,
                      const DebugLoc &DL, const TargetInstrInfo *TII,
                      Register Dst);

  MachineBasicBlock *getOrCreateTrapBB(MachineFunction &MF, DebugLoc DL);
};

class X86ShadowStackMaskPass : public MachineFunctionPass {
public:
  static char ID;

  X86ShadowStackMaskPass() : MachineFunctionPass(ID) {}

  bool runOnMachineFunction(MachineFunction &MF) override;

  StringRef getPassName() const override { return "x86-shadow-stack-mask"; }

  void getAnalysisUsage(AnalysisUsage &AU) const override {
    AU.setPreservesCFG();
    MachineFunctionPass::getAnalysisUsage(AU);
  }
};

class X86ShadowAuditPass : public MachineFunctionPass {
public:
  static char ID;

  X86ShadowAuditPass() : MachineFunctionPass(ID) {}

  bool runOnMachineFunction(MachineFunction &MF) override;

  StringRef getPassName() const override { return "x86-shadow-stack-audit"; }

  void getAnalysisUsage(AnalysisUsage &AU) const override {
    AU.setPreservesCFG();
    MachineFunctionPass::getAnalysisUsage(AU);
  }
};
#endif