// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "contrib_ops/attention.h"

namespace mlir::speir::speoperator {

int32_t SwinAttentionPrepare(SpineCompilerRuntimeContext * runtime,
                             int64_t                       site,
                             const DLTensor *              inputs,
                             int64_t                       input_size,
                             const DLTensor *              outputs,
                             int64_t                       output_size,
                             const char *                  attributes) {
    return attention_detail::Prepare(runtime, site, inputs, input_size, outputs, output_size, attributes, true);
}

void SwinAttentionForward(spert::Context * worker,
                          void *           context,
                          const DLTensor * inputs,
                          int64_t          input_size,
                          const DLTensor * outputs,
                          int64_t          output_size) {
    attention_detail::Forward(worker, context, inputs, input_size, outputs, output_size, true);
}
}  // namespace mlir::speir::speoperator
