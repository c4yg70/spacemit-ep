// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/operator_item.h"

#include "backend/default/impl/native_kernel_utils.h"
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/ir_adapter.h"
#include <new>

namespace spacemit::operator_impl {
namespace {
struct AlignedDeleter {
    void operator()(uint8_t * p) const { ::operator delete(p, std::align_val_t(core::kSpineMemoryAlignment)); }
};

using Buffer = std::unique_ptr<uint8_t, AlignedDeleter>;

Buffer Allocate(size_t size) {
    return Buffer(size ? static_cast<uint8_t *>(::operator new(size, std::align_val_t(core::kSpineMemoryAlignment))) :
                         nullptr);
}

TensorSpec Describe(const core::SpineMemref * view) {
    if (!view) {
        return {};
    }
    SPINE_EXPECT(view->rank >= 0 && (!view->rank || view->shape) && !view->reserved, "invalid Default memref metadata");
    TensorSpec spec;
    spec.dtype = view->dtype;
    if (view->rank) {
        spec.shape.assign(view->shape, view->shape + view->rank);
    }
    TensorBytes(spec);
    spec.strides = TensorLayout(spec.shape, spec.dtype, view->strides).strides;
    return spec;
}
}  // namespace

struct OperatorItem::Impl {
    Impl(void * h, IRHandleType t) : ir(h, t) {}

    IRAdapter                        ir;
    std::vector<core::SpineMemref *> inputs, outputs;
    std::vector<bool>                constants;
    std::vector<const void *>        constant_bases;
    std::vector<TensorSpec>          input_specs;
    std::unique_ptr<ComputeDispatch> dispatch;
    Buffer                           workspace;
    int64_t                          workers{ 1 };
    bool                             ready{ false };
    bool                             constant_prepared{ false };
    bool                             bindings_validated{ false };
};

OperatorItem::OperatorItem(void * h, IRHandleType t) : impl_(std::make_unique<Impl>(h, t)) {}

OperatorItem::~OperatorItem() = default;

std::optional<core::SpineDims> OperatorItem::GetShapeDerivedInput(size_t index) const {
    return impl_->ir.ShapeDerivedInput(index);
}

void OperatorItem::SetBindingsValidated() {
    impl_->bindings_validated = true;
}

std::vector<core::SpineMemref *> & OperatorItem::GetInputs() {
    return impl_->inputs;
}

const std::vector<core::SpineMemref *> & OperatorItem::GetInputs() const {
    return impl_->inputs;
}

std::vector<core::SpineMemref *> & OperatorItem::GetOutputs() {
    return impl_->outputs;
}

const std::vector<core::SpineMemref *> & OperatorItem::GetOutputs() const {
    return impl_->outputs;
}

std::vector<bool> & OperatorItem::GetConstantInputs() {
    return impl_->constants;
}

size_t OperatorItem::InputCount() const {
    return impl_->inputs.size();
}

size_t OperatorItem::OutputCount() const {
    return impl_->outputs.size();
}

bool OperatorItem::HasInput(size_t i) const {
    return i < InputCount() && impl_->inputs[i];
}

core::SpineMemref & OperatorItem::GetInput(size_t i) const {
    if (!HasInput(i)) {
        SPINE_THROW_INVALID_ARGUMENT("missing Default input slot {}", i);
    }
    return *impl_->inputs[i];
}

core::SpineMemref & OperatorItem::GetOutput(size_t i) const {
    if (i >= OutputCount() || !impl_->outputs[i]) {
        SPINE_THROW_INVALID_ARGUMENT("missing Default output slot");
    }
    return *impl_->outputs[i];
}

bool OperatorItem::IsConstantInput(size_t i) const {
    return HasInput(i) && impl_->constants.at(i);
}

std::string OperatorItem::DispatchName() const {
    return impl_->dispatch ? std::string(impl_->dispatch->Name()) : std::string{};
}

std::string OperatorItem::Name() const {
    return impl_->ir.Name();
}

std::string OperatorItem::OpType() const {
    return impl_->ir.OpType();
}

std::string OperatorItem::Domain() const {
    return impl_->ir.Domain();
}

int64_t OperatorItem::Version() const {
    return impl_->ir.Version();
}

bool OperatorItem::HasAttribute(const std::string & k) const {
    return impl_->ir.Has(k);
}

int64_t OperatorItem::GetIntAttribute(const std::string & k, int64_t d) const {
    return impl_->ir.Int(k, d);
}

float OperatorItem::GetFloatAttribute(const std::string & k, float d) const {
    return impl_->ir.Float(k, d);
}

double OperatorItem::GetDoubleAttribute(const std::string & key, double fallback) const {
    return impl_->ir.Double(key, fallback);
}

bool OperatorItem::GetBoolAttribute(const std::string & k, bool d) const {
    return impl_->ir.Bool(k, d);
}

std::string OperatorItem::GetStringAttribute(const std::string & k, const std::string & d) const {
    return impl_->ir.String(k, d);
}

std::vector<int64_t> OperatorItem::GetIntsAttribute(const std::string & k, const std::vector<int64_t> & d) const {
    return impl_->ir.Ints(k, d);
}

std::vector<float> OperatorItem::GetFloatsAttribute(const std::string & k, const std::vector<float> & d) const {
    return impl_->ir.Floats(k, d);
}

std::unique_ptr<ComputeDispatch> OperatorItem::CreateDispatch(const std::vector<TensorSpec> &,
                                                              const TensorSpec &,
                                                              const NativeKernelOptions &) {
    SPINE_THROW_LOGIC_ERROR("Default item has no registered dispatch creator");
}

std::unique_ptr<ComputeDispatch> OperatorItem::CreateDispatch(const std::vector<TensorSpec> & inputs,
                                                              const std::vector<TensorSpec> & outputs,
                                                              const NativeKernelOptions &     options) {
    SPINE_EXPECT(outputs.size() == 1 && HasInput(0), "Default legacy item requires one output and its first input");
    return CreateDispatch(inputs, outputs.front(), options);
}

void OperatorItem::Prerun(const NativeKernelOptions & native_options) {
    SPINE_EXPECT(!impl_->constant_prepared, "Default preparation item executes only once");
    for (size_t i = 0; i < InputCount(); ++i) {
        SPINE_EXPECT(!HasInput(i) || IsConstantInput(i), "Default preparation depends on runtime data");
    }
    ConfigureDispatch(native_options, true, true);
    Predict(0, 1, nullptr);
    impl_->constant_prepared = true;
}

void OperatorItem::KernelDispatch(const NativeKernelOptions & native_options) {
    ConfigureDispatch(native_options, true);
}

void OperatorItem::KernelReDispatch(const NativeKernelOptions & native_options) {
    if (!impl_->dispatch) {
        SPINE_THROW_LOGIC_ERROR("Default redispatch requires an existing dispatch");
    }
    ConfigureDispatch(native_options, false);
}

void OperatorItem::ConfigureDispatch(const NativeKernelOptions & native_options,
                                     bool                        initialize,
                                     bool                        constant_preparation) {
    SPINE_EXPECT(!impl_->constant_prepared, "Default preparation item is immutable");
    impl_->ready = false;
    SPINE_EXPECT(OutputCount() > 0, "Default executable item requires an output");
    SPINE_EXPECT(impl_->constants.size() == InputCount(), "Default constant flags must preserve input slots");
    SPINE_EXPECT(!ChannelsFirstActivation(), "Default spatial kernels require an explicit channels-last layout");
    std::vector<TensorSpec> specs;
    specs.reserve(InputCount());
    for (const auto * input : impl_->inputs) {
        specs.push_back(Describe(input));
    }
    std::vector<TensorSpec> output_specs;
    output_specs.reserve(OutputCount());
    for (size_t i = 0; i < OutputCount(); ++i) {
        output_specs.push_back(Describe(&GetOutput(i)));
    }
    NativeKernelOptions options = native_options;
    if (constant_preparation) {
        options.arch             = detail::PreparationArch(options.arch);
        options.workers          = 1;
        options.shared_mem_bytes = 0;
    }
    if (initialize) {
        SPINE_EXPECT(!impl_->dispatch, "Default kernel selection is initialized only once");
        impl_->constant_bases.resize(InputCount(), nullptr);
        for (size_t i = 0; i < InputCount(); ++i) {
            if (IsConstantInput(i)) {
                SPINE_EXPECT(detail::Layout(specs[i]).Compact(), "Default immutable operands must be compact");
                impl_->constant_bases[i] = GetInput(i).base;
            }
        }
        impl_->dispatch = CreateDispatch(specs, output_specs, options);
    } else {
        for (size_t i = 0; i < InputCount(); ++i) {
            if (!IsConstantInput(i)) {
                continue;
            }
            const auto & previous = impl_->input_specs.at(i);
            SPINE_EXPECT(GetInput(i).base == impl_->constant_bases.at(i) && specs[i].dtype == previous.dtype &&
                             specs[i].shape == previous.shape && specs[i].strides == previous.strides,
                         "Default externally owned constants cannot change storage or metadata");
        }
    }
    SPINE_EXPECT(impl_->dispatch, "Default item has no dispatch");
    impl_->dispatch->SetBindingsValidated(impl_->bindings_validated);
    impl_->dispatch->ReDispatch(*this, specs, output_specs, options);
    // Only invocation scratch is item-local. Initializers and prerun tensors
    // retain their external owner; no snapshot or private prepared copy exists.
    auto workspace     = Allocate(impl_->dispatch->WorkspaceBytes());
    impl_->input_specs = std::move(specs);
    impl_->workspace   = std::move(workspace);
    impl_->workers     = options.workers;
    impl_->ready       = true;
}

void OperatorItem::Predict(int64_t worker_id, int64_t worker_num, spert::Context * context) {
    SPINE_EXPECT(!impl_->constant_prepared, "Default preparation item executes only once");
    if (!impl_->dispatch || !impl_->ready) {
        SPINE_THROW_LOGIC_ERROR("Default item is not prepared");
    }
    if (worker_num != impl_->workers) {
        SPINE_THROW_INVALID_ARGUMENT("Default worker count changed without redispatch");
    }
    impl_->dispatch->Run(impl_->inputs, impl_->outputs, impl_->workspace.get(), worker_id, worker_num, context);
}
}  // namespace spacemit::operator_impl
