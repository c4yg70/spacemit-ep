// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once
#include "backend/default/operator_item.h"

namespace spacemit::operator_impl {
// Private implementation boundary: no concrete IR types escape this adapter.
class IRAdapter {
  public:
    IRAdapter(void * handle, IRHandleType type);
    std::optional<core::SpineDims> ShapeDerivedInput(size_t) const;
    std::string                    Name() const;
    std::string                    OpType() const;
    std::string                    Domain() const;
    int64_t                        Version() const;
    bool                           Has(const std::string &) const;
    DLDataType                     DataType(const std::string &, DLDataType fallback) const;
    int64_t                        Int(const std::string &, int64_t) const;
    float                          Float(const std::string &, float) const;
    double                         Double(const std::string &, double) const;
    bool                           Bool(const std::string &, bool) const;
    std::string                    String(const std::string &, const std::string &) const;
    std::vector<int64_t>           Ints(const std::string &, const std::vector<int64_t> &) const;
    std::vector<float>             Floats(const std::string &, const std::vector<float> &) const;

  private:
    bool         HasExact(const std::string &) const;
    void *       handle_;
    IRHandleType type_;
};
}  // namespace spacemit::operator_impl
