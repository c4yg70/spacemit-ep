// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once
#include "framework/spine_graph.h"
#include "spacemit_ep_core.h"
#include "spert.hpp"
#include "utils/utils.h"

namespace spacemit::operator_impl {
class ComputeDispatch;
using framework::SpineTensorInfo;
struct NativeKernelOptions;
enum class IRHandleType { kSpineNode, kPirOperation };

class OperatorItem {
  public:
    OperatorItem(void * ir_handle, IRHandleType ir_handle_type);
    virtual ~OperatorItem();
    OperatorItem(const OperatorItem &)                              = delete;
    OperatorItem &                  operator=(const OperatorItem &) = delete;
    // The owning region wires these lists once before dispatch initialization.
    // Descriptor objects and their metadata outlive the item; Predict only reads them.
    std::vector<DLTensor *> &       GetInputs();
    const std::vector<DLTensor *> & GetInputs() const;
    std::vector<DLTensor *> &       GetOutputs();
    const std::vector<DLTensor *> & GetOutputs() const;
    std::vector<bool> &             GetConstantInputs();
    // Set only by the executor after its compiled storage/region proof.
    void                            SetBindingsValidated();
    // Execute an immutable preparation item once with scalar/RVV kernels and no TCM.
    void                            Prerun(const NativeKernelOptions &);
    void                            KernelDispatch(const NativeKernelOptions &);
    void                            KernelReDispatch(const NativeKernelOptions &);
    // The caller owns the aligned scratch and keeps it live until all workers finish.
    size_t                          WorkspaceBytes() const;
    void                 Predict(int64_t worker_id, int64_t worker_num, spert::Context * context, void * workspace);
    std::string          Name() const;
    std::string          OpType() const;
    std::string          DispatchName() const;
    std::string          Domain() const;
    int64_t              Version() const;
    bool                 HasAttribute(const std::string &) const;
    DLDataType           GetDataTypeAttribute(const std::string &, DLDataType fallback = core::dtype::kUndefined) const;
    int64_t              GetIntAttribute(const std::string &, int64_t fallback = 0) const;
    float                GetFloatAttribute(const std::string &, float fallback = 0) const;
    double               GetDoubleAttribute(const std::string &, double fallback = 0) const;
    bool                 GetBoolAttribute(const std::string &, bool fallback = false) const;
    std::string          GetStringAttribute(const std::string &, const std::string & fallback = "") const;
    std::vector<int64_t> GetIntsAttribute(const std::string &, const std::vector<int64_t> & fallback = {}) const;
    std::vector<float>   GetFloatsAttribute(const std::string &, const std::vector<float> & fallback = {}) const;
    size_t               InputCount() const;
    size_t               OutputCount() const;
    bool                 HasInput(size_t) const;
    DLTensor &           GetInput(size_t) const;
    DLTensor &           GetOutput(size_t) const;
    bool                 IsConstantInput(size_t) const;
    std::optional<core::SpineDims> GetShapeDerivedInput(size_t) const;

  protected:
    virtual bool ChannelsFirstActivation() const { return false; }

    virtual std::unique_ptr<ComputeDispatch> CreateDispatch(const std::vector<SpineTensorInfo> &,
                                                            const SpineTensorInfo &,
                                                            const NativeKernelOptions &);

    virtual std::unique_ptr<ComputeDispatch> CreateDispatch(const std::vector<SpineTensorInfo> &,
                                                            const std::vector<SpineTensorInfo> &,
                                                            const NativeKernelOptions &);

  private:
    void ConfigureDispatch(const NativeKernelOptions &, bool initialize, bool constant_preparation = false);
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}  // namespace spacemit::operator_impl
