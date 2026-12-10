// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include <memory>
#include <functional>
#include <vector>

#include "paddle/pir/include/core/value.h"

#include "paddle/pir/include/pass/pass.h"
#include "paddle/pir/include/pass/pass_registry.h"

namespace pir {

struct QuantizationContext;
class Block;

// Validate target support from the real compute and its output QuantizeLinear.
// Null output denotes a real-output candidate. Otherwise the latter
// describes the proposed output dtype/encoding; input DQs remain
// available through compute operands. Called before any candidate mutation.
using QdqFusionPredicate = std::function<bool(const ::pir::Operation *, const ::pir::Operation *)>;

// Evaluate real-domain dense bias without mutating IR. A direct F32 operand
// is returned unchanged; constant F16 or integer DQ produces owned F32 values.
// False leaves unsupported or nonconstant encodings for the consumer to reject.
// Native Conv additionally folds I16 storage and F16 scales; callers must opt in.
bool EvaluateBias(::pir::Value bias,
                  const QuantizationContext & constants,
                  ::pir::Value * direct,
                  std::vector<float> * folded,
                  bool allow_extended_dq = false);

bool IsQdqConvolution(const ::pir::Operation * op);

// A private FP32-to-FP16 cast can be the DEQUANT kernel's final store.
Operation * DenseRealOutput(Operation * compute, const std::vector<Value> * outputs);
float MaxDynamicActivationScale(const Operation * quantizer);

bool HasPackedMatmulWeight(::pir::Value weight, ::pir::Value zero_point, const QuantizationContext & constants);

// Bound the centered s32 dot separately from the FP32 DEQUANT multiplier.
bool MatmulInt32AccumulationSafe(Value weight, bool transposed, const QuantizationContext & constants);
bool DynamicDenseScaleSafe(double weight_scale, float max_activation_scale);

// Consumer-scoped Conv contract: signed integer payloads, fixed encodings,
// per-tensor activation/output and scalar or symmetric channel weight encoding.
// A null output retains the real result dtype and leaves output slots empty.
bool SupportsConvQdq(const ::pir::Operation * compute,
                     const ::pir::Operation * output,
                     const QuantizationContext & constants,
                     bool default_consumer = false);

// Distinct execution-consumer pointwise contracts. Default covers every
// registered unary/binary using native quantized kernels or a bounded FP32 QDQ
// bridge. TileCompiler accepts only its implemented quantized lowering family
// and native encoding range. Both require immutable per-tensor F32/I8 encoding
// and F32 real-domain semantics; Clip requires constant bounds.
bool SupportsDefaultPointwiseQdq(const ::pir::Operation * compute,
                                 const ::pir::Operation * output,
                                 const QuantizationContext & constants);
bool SupportsTileCompilerPointwiseQdq(const ::pir::Operation * compute,
                                      const ::pir::Operation * output,
                                      const QuantizationContext & constants);

// Default Mean/Sum use complete centered integer reduction before final Q.
// Max is encoding-preserving transport and never binds encoding operands.
bool SupportsDefaultReductionQdq(const ::pir::Operation * compute,
                                 const ::pir::Operation * output,
                                 const QuantizationContext & constants);

// Default's unpacked MatMul uses immutable per-tensor encodings, including
// nonzero RHS zero point. A vector, batched or empty RHS uses the same
// contract whether it is an initializer or a runtime input.
bool SupportsRuntimeMatmulQdq(const ::pir::Operation * compute,
                              const ::pir::Operation * output,
                              const QuantizationContext & constants);

// Binds one output Q using the same rules as QdqFusionPass. False means no
// graph, output, or initializer mutation. When requested, commit_started marks
// the point after validation; exceptions before it permit caller rollback,
// while commit-phase failures terminate compilation and may have mutated IR.
bool TryFuseQdq(::pir::Operation *          q,
                ::pir::Block &              block,
                std::vector<::pir::Value> * outputs,
                QuantizationContext &       constants,
                std::vector<::pir::Value> * initializers,
                bool *                      commit_started = nullptr);

/// Binds QDQ boundaries to ordinary operators with precision=int8 and
/// explicit scale/zero-point operands, preserving output quantization.
class QdqFusionPass : public ::pir::Pass {
  public:
    explicit QdqFusionPass(QdqFusionPredicate accepts_quantized = {}, bool dynamic_matmul = false);

  protected:
    void Run(::pir::Operation * op) override;

  private:
    QdqFusionPredicate accepts_quantized_;
    bool dynamic_matmul_;
};

std::unique_ptr<::pir::Pass> CreateQdqFusionPass(QdqFusionPredicate accepts_quantized = {}, bool dynamic_matmul = false);

/// Align Concat inputs to its output encoding and Split outputs to its input
/// encoding using explicit QDQ conversions before ordinary QDQ fusion.
class QdqLegalizePass : public ::pir::Pass {
  public:
    QdqLegalizePass();

  protected:
    void Run(::pir::Operation * op) override;
};

std::unique_ptr<::pir::Pass> CreateQdqLegalizePass();

}  // namespace pir
