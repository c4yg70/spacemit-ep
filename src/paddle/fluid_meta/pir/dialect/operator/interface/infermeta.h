// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Bridge from the pd_op IR to phi_meta shape inference. RunInferMeta reads an
// operation's operand types + attributes, dispatches to phi_meta/infermeta, and
// writes the recomputed result types back. InferMetaInterface is the PIR
// interface the check-infer-symbolic pass dyn_casts to.

#pragma once

#include "paddle/phi_meta/core/infermeta_utils.h"
#include "paddle/pir/include/core/op_base.h"
#include "paddle/pir/include/core/operation.h"
#include "paddle/pir/include/core/operation_utils.h"
#include "paddle/pir/include/core/value.h"

namespace paddle {
namespace dialect {

class InferMetaInterface : public pir::OpInterfaceBase<InferMetaInterface> {
  public:
    struct Concept {
        explicit Concept(void (*infer_meta)(phi::InferMetaContext *),
                         std::vector<pir::Type> (*infer_meta_by_value)(const std::vector<pir::Value> &,
                                                                       pir::AttributeMap *)) :
            infer_meta_(infer_meta),
            infer_meta_by_value_(infer_meta_by_value) {}

        void (*infer_meta_)(phi::InferMetaContext *);
        std::vector<pir::Type> (*infer_meta_by_value_)(const std::vector<pir::Value> &, pir::AttributeMap *);
    };

    template <class ConcreteOp> struct Model : public Concept {
        static inline void InferMeta(phi::InferMetaContext * infer_meta) { return ConcreteOp::InferMeta(infer_meta); }

        static inline std::vector<pir::Type> InferMetaByValue(const std::vector<pir::Value> & input_values,
                                                              pir::AttributeMap *             p_attributes) {
            return ConcreteOp::InferMeta(input_values, p_attributes);
        }

        Model() : Concept(InferMeta, InferMetaByValue) {}
    };

    InferMetaInterface(const pir::Operation * op, Concept * impl) :
        pir::OpInterfaceBase<InferMetaInterface>(op),
        impl_(impl) {}

    void InferMeta(phi::InferMetaContext * infer_meta) { impl_->infer_meta_(infer_meta); }

    std::vector<pir::Type> InferMeta(const std::vector<pir::Value> & input_values, pir::AttributeMap * p_attributes) {
        return impl_->infer_meta_by_value_(input_values, p_attributes);
    }

  private:
    Concept * impl_;
};

}  // namespace dialect
}  // namespace paddle

IR_DECLARE_EXPLICIT_TYPE_ID(paddle::dialect::InferMetaInterface)

namespace paddle {
namespace dialect {

/// Recompute the result types of an op from its name + operand types +
/// attributes. Returns an empty vector if the op is unsupported.
/// The optional mutable map receives the concrete padding aliases derived
/// during this inference. Callers must explicitly commit those attributes.
std::vector<::pir::Type> InferMetaForOp(const std::string &               name,
                                        const std::vector<::pir::Value> & inputs,
                                        const ::pir::AttributeMap &       attrs,
                                        ::pir::AttributeMap *             refined = nullptr);

}  // namespace dialect
}  // namespace paddle
