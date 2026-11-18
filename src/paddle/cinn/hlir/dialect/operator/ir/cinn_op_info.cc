// Copyright (c) 2023 PaddlePaddle Authors. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// The generated cinn op class-name list, consumed by op_dialect.cc via the
// GET_OP_LIST include pattern. This migration generates it from
// cinn/hlir/dialect/operator/ir/ops.yaml (see gen_generic_op.py) instead of the
// upstream cinn op_gen.py.

#ifdef GET_OP_LIST
#undef GET_OP_LIST
cinn::dialect::ArangeOp,
    cinn::dialect::ArgmaxOp,
    cinn::dialect::ArgminOp,
    cinn::dialect::BroadcastOp,
    cinn::dialect::GatherOp,
    cinn::dialect::IscloseOp,
    cinn::dialect::Pool2dOp,
    cinn::dialect::ReduceMaxOp,
    cinn::dialect::ReduceMinOp,
    cinn::dialect::ReduceProdOp,
    cinn::dialect::ReduceSumOp,
    cinn::dialect::ReshapeOp,
    cinn::dialect::ReverseOp,
    cinn::dialect::ScaleOp,
    cinn::dialect::SliceOp,
    cinn::dialect::UniformRandomOp
#endif
