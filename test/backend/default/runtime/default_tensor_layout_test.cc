// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/impl/spine_compute_packed_kernels.h"
#include "backend/default/operator_manager.h"
#include "backend/default/runtime_memory_plan.h"
#include "backend/default/spine_default_graph_executor.h"
#include "backend/default/tensor_layout.h"
#include "backend/default/tensor_layout_plan.h"
#include "backend/spine_executor_factory.h"
#include "core/core.h"
#include "framework/constant_buffer.h"
#include "paddle/fluid_meta/pir/transforms/general/pass_utils.h"
#include "paddle/frontend/frontend_optimize.h"
#include "pir_item_fixture.h"
#include "spacemit_ep_core.h"
#include "spert_arch_info.h"
#include "spine_graph_test_builder.h"
#include <algorithm>
#include <cstring>
#include <future>
#include <gtest/gtest.h>
#include <limits>
#include <memory>
#include <set>
#include <vector>

namespace spacemit::test::internal_layout {
namespace {
using Dims    = core::SpineDims;
using Builder = onnxruntime::spacemit::SpineGraphTestBuilder;
using Item    = operator_impl::OperatorItem;

// Independent coordinate oracle. Metadata belongs to the region, not the
// dispatch; resetting it models redispatch while the memref object stays put.
class Buffer {
  public:
    Buffer(DLDataType dtype, Dims shape, int64_t gap = 0) : dtype_(dtype), shape_(std::move(shape)) { Reset(gap); }

    Buffer(const Buffer &)             = delete;
    Buffer & operator=(const Buffer &) = delete;

    void Reset(int64_t gap) {
        const auto bytes = core::DTypeBytes(dtype_);
        strides_.resize(shape_.size());
        int64_t span = bytes;
        for (size_t axis = shape_.size(); axis-- > 0;) {
            strides_[axis] = axis + 1 == shape_.size() ? bytes : span + (gap ? (gap + axis) * bytes : 0);
            span += (shape_[axis] - 1) * strides_[axis];
        }
        storage_.assign(guard + span + guard, poison);
        logical_.assign(span, false);
        for (int64_t i = 0; i < Count(); ++i) {
            for (int64_t byte = 0; byte < bytes; ++byte) {
                logical_[Offset(i) + byte] = true;
            }
        }
        strides_elements_.resize(strides_.size());
        std::transform(strides_.begin(), strides_.end(), strides_elements_.begin(),
                       [bytes](auto pitch) { return pitch / bytes; });
        view =
            core::MakeTensor(storage_.data() + guard, dtype_, shape_.size(), shape_.data(), strides_elements_.data());
    }

    void Reset(Dims shape, int64_t gap) {
        shape_ = std::move(shape);
        Reset(gap);
    }

    int64_t Count() const { return core::ShapeSize(shape_); }

    const Dims & Shape() const { return shape_; }

    DLDataType Type() const { return dtype_; }

    void Set(int64_t i, double value) {
        switch (core::DTypeKey(dtype_)) {
            case core::DTypeKey(core::dtype::kFloat32):
                Store<float>(i, value);
                break;
            case core::DTypeKey(core::dtype::kFloat16):
                Store<_spe_fp16_>(i, value);
                break;
            case core::DTypeKey(core::dtype::kInt8):
                Store<int8_t>(i, value);
                break;
            case core::DTypeKey(core::dtype::kBool):
            case core::DTypeKey(core::dtype::kUInt8):
                Store<uint8_t>(i, value);
                break;
            case core::DTypeKey(core::dtype::kInt16):
                Store<int16_t>(i, value);
                break;
            case core::DTypeKey(core::dtype::kInt32):
                Store<int32_t>(i, value);
                break;
            case core::DTypeKey(core::dtype::kInt64):
                Store<int64_t>(i, value);
                break;
            default:
                SPINE_THROW_INVALID_ARGUMENT("unsupported internal-layout test dtype");
        }
    }

    double Get(int64_t i) const {
        switch (core::DTypeKey(dtype_)) {
            case core::DTypeKey(core::dtype::kFloat32):
                return Load<float>(i);
            case core::DTypeKey(core::dtype::kFloat16):
                return Load<_spe_fp16_>(i);
            case core::DTypeKey(core::dtype::kInt8):
                return Load<int8_t>(i);
            case core::DTypeKey(core::dtype::kBool):
            case core::DTypeKey(core::dtype::kUInt8):
                return Load<uint8_t>(i);
            case core::DTypeKey(core::dtype::kInt16):
                return Load<int16_t>(i);
            case core::DTypeKey(core::dtype::kInt32):
                return Load<int32_t>(i);
            case core::DTypeKey(core::dtype::kInt64):
                return Load<int64_t>(i);
            default:
                SPINE_THROW_INVALID_ARGUMENT("unsupported internal-layout test dtype");
        }
    }

    void ExpectGuards() const {
        for (size_t i = 0; i < storage_.size(); ++i) {
            if (i < guard || i - guard >= logical_.size() || !logical_[i - guard]) {
                ASSERT_EQ(storage_[i], poison) << "physical byte " << i;
            }
        }
    }

    std::vector<uint8_t> Snapshot() const { return storage_; }

    void ExpectUnchanged(const std::vector<uint8_t> & before) const { EXPECT_EQ(storage_, before); }

    DLTensor view{};

  private:
    int64_t Offset(int64_t i) const {
        int64_t offset = 0;
        for (size_t axis = shape_.size(); axis-- > 0;) {
            offset += (i % shape_[axis]) * strides_[axis];
            i /= shape_[axis];
        }
        return offset;
    }

    template <typename T> void Store(int64_t i, double value) {
        T typed = static_cast<T>(value);
        std::memcpy(storage_.data() + guard + Offset(i), &typed, sizeof(T));
    }

    template <typename T> double Load(int64_t i) const {
        T value;
        std::memcpy(&value, storage_.data() + guard + Offset(i), sizeof(T));
        return static_cast<double>(value);
    }

    static constexpr size_t  guard  = 64;
    static constexpr uint8_t poison = 0xa5;
    DLDataType               dtype_;
    Dims                     shape_, strides_, strides_elements_;
    std::vector<uint8_t>     storage_;
    std::vector<bool>        logical_;
};

operator_impl::NativeKernelOptions Options(int64_t workers = 3) {
    operator_impl::NativeKernelOptions options;
    const auto                         info = spert::backend_info(spert::default_backend());
    SpineArchInfoDef                   arch{};
    SpineCoreInfo::GetSpineCoreArchInfo(arch, SpineCoreArchID(info.core_arch_id));
    options.arch             = arch.value;
    options.vector_bits      = std::max<int64_t>(256, info.vlen * 8);
    options.workers          = workers;
    options.shared_mem_bytes = info.shared_mem_size;
    return options;
}

void RunItems(std::vector<std::unique_ptr<Item>> &       items,
              const operator_impl::NativeKernelOptions & options,
              bool                                       initialize = true) {
    size_t workspace_bytes = 0;
    for (auto & item : items) {
        if (initialize) {
            item->KernelDispatch(options);
        } else {
            item->KernelReDispatch(options);
        }
        workspace_bytes = std::max(workspace_bytes, item->WorkspaceBytes());
    }
    std::unique_ptr<void, decltype(&spert::Free)> workspace(workspace_bytes ? spert::Alloc(workspace_bytes) : nullptr,
                                                            &spert::Free);
    ASSERT_TRUE(!workspace_bytes || workspace);
    spert::Stream stream(spert::default_backend(), static_cast<uint32_t>(options.workers));
    auto future = stream.launch(spert::Grid(static_cast<uint32_t>(options.workers)), [&](spert::Context * context) {
        for (auto & item : items) {
            item->Predict(context->program_id(0), options.workers, context, workspace.get());
            context->sync();
        }
    });
    ASSERT_TRUE(future.valid());
    ASSERT_EQ(future.sync(), spert::Status::Ok);
}

// Compile normal compact graph ports to obtain the real target-specialized
// operation and immutable prerun buffers. Tests then supply internal layouts
// directly to its dispatch; no production test hook or synthetic block policy.
std::unique_ptr<framework::SpineGraphExecutor> CompileGraph(std::unique_ptr<framework::SpineGraph>  graph,
                                                            const std::map<std::string, Buffer *> & inputs,
                                                            const std::map<std::string, Buffer *> & initializers) {
    for (const auto & [name, buffer] : initializers) {
        auto data = std::make_shared<ONNX_NAMESPACE::TensorProto>();
        data->set_name(name);
        switch (core::DTypeKey(buffer->Type())) {
            case core::DTypeKey(core::dtype::kFloat32):
                data->set_data_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
                break;
            case core::DTypeKey(core::dtype::kFloat16):
                data->set_data_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT16);
                break;
            case core::DTypeKey(core::dtype::kInt8):
                data->set_data_type(ONNX_NAMESPACE::TensorProto_DataType_INT8);
                break;
            case core::DTypeKey(core::dtype::kUInt8):
                data->set_data_type(ONNX_NAMESPACE::TensorProto_DataType_UINT8);
                break;
            case core::DTypeKey(core::dtype::kInt32):
                data->set_data_type(ONNX_NAMESPACE::TensorProto_DataType_INT32);
                break;
            case core::DTypeKey(core::dtype::kInt64):
                data->set_data_type(ONNX_NAMESPACE::TensorProto_DataType_INT64);
                break;
            default:
                SPINE_THROW_INVALID_ARGUMENT("unsupported layout-test initializer dtype");
        }
        for (auto dim : buffer->Shape()) {
            data->add_dims(dim);
        }
        data->set_raw_data(buffer->view.data, buffer->Count() * core::DTypeBytes(buffer->Type()));
        graph->AddInitializerData(std::move(data), true);
    }
    backend::SpineExecutorConfiguration config;
    config.kind                         = backend::SpineImplBackendKind::kDefaultImpl;
    config.runtime.num_threads          = 3;
    const auto options                  = Options();
    config.runtime.core_arch_info.value = options.arch;
    auto executor                       = backend::CreateSpineGraphExecutor(std::move(graph), config);
    executor->Compile();
    std::vector<const DLTensor *> bindings;
    for (const auto & name : executor->GetOrderedInputs()) {
        const auto found = inputs.find(name);
        bindings.push_back(found == inputs.end() ? nullptr : &found->second->view);
    }
    executor->BindInputs(bindings);
    executor->PrepareForRun();
    return executor;
}

operator_impl::SpineTensorInfo Spec(const DLTensor * view) {
    if (!view) {
        return {};
    }
    core::SpineDims shape;
    if (view->ndim) {
        shape.assign(view->shape, view->shape + view->ndim);
    }
    operator_impl::SpineTensorInfo spec(view->dtype, std::move(shape));
    if (view->strides) {
        spec.element_strides.assign(view->strides, view->strides + view->ndim);
    }
    return spec;
}

std::vector<operator_impl::SpineTensorInfo> Specs(const std::vector<DLTensor *> & views) {
    std::vector<operator_impl::SpineTensorInfo> specs;
    for (const auto * view : views) {
        specs.push_back(Spec(view));
    }
    return specs;
}

void RunDispatch(operator_impl::ComputeDispatch &           dispatch,
                 const std::vector<DLTensor *> &            inputs,
                 Buffer &                                   output,
                 const operator_impl::NativeKernelOptions & options) {
    struct Deleter {
        void operator()(uint8_t * p) const { spert::Free(p); }
    };

    constexpr size_t                  guard = 64;
    const auto                        bytes = dispatch.WorkspaceBytes();
    std::unique_ptr<uint8_t, Deleter> storage(static_cast<uint8_t *>(spert::Alloc(bytes + 2 * guard)));
    std::fill(storage.get(), storage.get() + bytes + 2 * guard, uint8_t(0xa5));
    std::vector<DLTensor *> outputs{ &output.view };
    spert::Stream           stream(spert::default_backend(), static_cast<uint32_t>(options.workers));
    auto future = stream.launch(spert::Grid(static_cast<uint32_t>(options.workers)), [&](spert::Context * context) {
        dispatch.Run(inputs, outputs, bytes ? storage.get() + guard : nullptr, context->program_id(0), options.workers,
                     context);
    });
    ASSERT_TRUE(future.valid());
    ASSERT_EQ(future.sync(), spert::Status::Ok);
    for (size_t i = 0; i < guard; ++i) {
        ASSERT_EQ(storage.get()[i], 0xa5);
        ASSERT_EQ(storage.get()[guard + bytes + i], 0xa5);
    }
}

// Operator tests own numerical references. Layout tests compare one compact
// dispatch with later physical layouts of the same logical values and keep
// sentinel checks independent from the dispatch's own address arithmetic.
class CompactReference {
  public:
    void Check(int frame, std::initializer_list<Buffer *> outputs, double tolerance = -1) {
        size_t slot = 0;
        for (const auto * output : outputs) {
            const double error = tolerance >= 0                          ? tolerance :
                                 output->Type() == core::dtype::kFloat32 ? .0001 :
                                 output->Type() == core::dtype::kFloat16 ? .005 :
                                                                           1.;
            if (!frame) {
                values_.emplace_back();
                for (int64_t i = 0; i < output->Count(); ++i) {
                    values_.back().push_back(output->Get(i));
                }
            } else {
                ASSERT_EQ(values_.at(slot).size(), size_t(output->Count()));
                for (int64_t i = 0; i < output->Count(); ++i) {
                    EXPECT_NEAR(output->Get(i), values_[slot][i], error) << "output " << slot << " element " << i;
                }
            }
            output->ExpectGuards();
            ++slot;
        }
    }

  private:
    std::vector<std::vector<double>> values_;
};

TEST(RuntimeMemoryPlan, RetainedCapacityRemainsOwnedAfterASmallerPlan) {
    DLTensor                         value{};
    operator_impl::RuntimeMemoryPlan plan;
    plan.Plan({
        { &value, 128, 0, 1 }
    });
    const auto * base = static_cast<const uint8_t *>(value.data);
    plan.Plan({
        { &value, 1, 0, 1 }
    });
    ASSERT_EQ(value.data, base);
    // A future shape can reuse the retained tail; it must not become an
    // independently caller-owned buffer just because the active span shrank.
    EXPECT_TRUE(plan.Overlaps(base + 64, 1));
    EXPECT_FALSE(plan.Overlaps(base + 128, 1));
    EXPECT_FALSE(plan.Overlaps(base, 0));
}

TEST(DefaultTensorLayout, OuterPitchMustCoverThePhysicalInnerSpan) {
    const core::SpineDims shape{ 2, 3, 4 }, valid{ 80, 32, 4 }, overlap{ 64, 32, 4 };
    EXPECT_EQ(operator_impl::TensorLayout(shape, core::dtype::kFloat32, valid.data()).span, 160);
    EXPECT_THROW(operator_impl::TensorLayout(shape, core::dtype::kFloat32, overlap.data()), std::exception);
    const core::SpineDims inner{ 96, 32, 8 }, zero{ 96, 0, 4 };
    EXPECT_THROW(operator_impl::TensorLayout(shape, core::dtype::kFloat32, inner.data()), std::exception);
    EXPECT_THROW(operator_impl::TensorLayout(shape, core::dtype::kFloat32, zero.data()), std::exception);
}

TEST(DefaultTensorLayout, SingletonAndEmptyAxesDoNotAddressUnusedPitches) {
    const core::SpineDims             shape{ 2, 3, 1 }, pitches{ 64, 16, -99 };
    const operator_impl::TensorLayout layout(shape, core::dtype::kFloat32, pitches.data());
    EXPECT_EQ(layout.strides.back(), 4);
    EXPECT_EQ(layout.Offset(4), 80);
    const core::SpineDims empty{ INT64_MAX, 0, INT64_MAX }, unused{ -1, 0, -7 };
    EXPECT_EQ(operator_impl::TensorLayout(empty, core::dtype::kFloat32, unused.data()).span, 0);
}

TEST(DefaultPhysicalViews, SqueezingSingletonChannelsCannotExposeAnInnerGap) {
    const core::SpineDims             shape{ 2, 3, 1 }, pitches{ 64, 16, 4 };
    const operator_impl::TensorLayout source(shape, core::dtype::kFloat32, pitches.data());
    operator_impl::TensorLayout       result;
    EXPECT_FALSE(source.TryReshape({ 2, 3 }, core::dtype::kFloat32, result));
    EXPECT_TRUE(source.TryReshape({ 2, 3, 1, 1 }, core::dtype::kFloat32, result));
    for (int64_t i = 0; i < source.count; ++i) {
        EXPECT_EQ(source.Offset(i), result.Offset(i));
    }
}

TEST(DefaultPhysicalViews, ReshapePreservesPhysicalChunksOrRequiresMaterialization) {
    const core::SpineDims             shape{ 2, 3, 4 }, pitches{ 128, 32, 4 };
    const operator_impl::TensorLayout source(shape, core::dtype::kFloat32, pitches.data());
    operator_impl::TensorLayout       result;
    EXPECT_TRUE(source.TryReshape({ 2, 3, 2, 2 }, core::dtype::kFloat32, result));
    EXPECT_FALSE(source.TryReshape({ 2, 12 }, core::dtype::kFloat32, result));
    EXPECT_FALSE(source.SameMapping(operator_impl::TensorLayout(shape, core::dtype::kFloat32), core::dtype::kFloat32));
}

TEST(GraphBoundaryLayout, WholeGraphPortsRemainCompact) {
    onnxruntime::spacemit::SpineGraphTestBuilder builder("compact_default_boundary");
    const core::SpineDims                        shape{ 2, 3, 4 }, pitches{ 24, 8, 1 };
    builder.AddInput("x", shape, core::dtype::kFloat32);
    builder.AddOutput("y", shape, core::dtype::kFloat32);
    builder.AddNode("relu", "Relu", { "x" }, { "y" });
    backend::SpineExecutorConfiguration config;
    config.kind   = backend::SpineImplBackendKind::kDefaultImpl;
    auto executor = backend::CreateSpineGraphExecutor(builder.Build(), config);
    executor->Compile();
    std::array<float, 64> input{}, output{};
    for (size_t i = 0; i < 24; ++i) {
        input[i] = static_cast<float>(static_cast<int>(i) - 12);
    }
    auto x = core::MakeTensor(input.data(), core::dtype::kFloat32, shape.size(), shape.data(), pitches.data());
    EXPECT_THROW(executor->BindInputs({ &x }), std::exception);
    x.strides = nullptr;
    executor->BindInputs({ &x });
    executor->PrepareForRun();
    auto y = core::MakeTensor(output.data(), core::dtype::kFloat32, shape.size(), shape.data(), pitches.data());
    EXPECT_THROW(executor->BindOutputs({ &y }), std::exception);
    y.strides = nullptr;
    executor->BindOutputs({ &y });
    ASSERT_TRUE(executor->Predict().ok());
    for (size_t i = 0; i < 24; ++i) {
        EXPECT_EQ(output[i], std::max(input[i], 0.f));
    }
}

const Item & FindItem(const framework::SpineGraphExecutor & executor, const std::string & kind) {
    const auto & owner = dynamic_cast<const operator_impl::SpineDefaultGraphExecutor &>(executor);
    for (size_t i = 0; i < owner.OperatorCount(); ++i) {
        if (owner.OperatorAt(i).OpType() == kind) {
            return owner.OperatorAt(i);
        }
    }
    SPINE_THROW_INVALID_ARGUMENT("missing operation {}", kind);
}

std::unique_ptr<framework::SpineGraphExecutor> CompileArenaBoundaryGraph(Buffer & x) {
    Builder builder("arena_boundary_ownership");
    builder.AddInput("x", { 2, 4 }, core::dtype::kFloat32);
    builder.AddTensor("a", { 2, 4 }, core::dtype::kFloat32);
    builder.AddOutput("y", { 2, 4 }, core::dtype::kFloat32);
    builder.AddNode("relu", "Relu", { "x" }, { "a" });
    builder.AddNode("neg", "Neg", { "a" }, { "y" });
    return CompileGraph(builder.Build(),
                        {
                            { "x", &x }
    },
                        {});
}

TEST(DefaultPartition, StaticReplicasShareOneCopyBeforeConcurrentFirstRun) {
    const auto dtype = core::dtype::kFloat32;
    Builder    builder("static_replicas");
    builder.AddInput("x", { 4 }, dtype);
    builder.AddInitializer("bias", { 4 }, dtype);
    builder.AddTensor("a", { 4 }, dtype);
    builder.AddOutput("y", { 4 }, dtype);
    builder.AddNode("add", "Add", { "x", "bias" }, { "a" }).SetSinceVersion(13);
    builder.AddNode("mul", "Mul", { "a", "bias" }, { "y" }).SetSinceVersion(13);
    auto graph = builder.Build();
    auto bias  = std::make_shared<ONNX_NAMESPACE::TensorProto>();
    bias->set_name("bias");
    bias->set_data_type(ONNX_NAMESPACE::TensorProto::FLOAT);
    bias->add_dims(4);
    const float values[]{ 1, 2, 3, 4 };
    bias->set_raw_data(values, sizeof(values));
    std::weak_ptr<const ONNX_NAMESPACE::TensorProto> source = bias;
    graph->AddInitializerData(std::move(bias), true);
    auto executors = backend::CompilePartition(std::move(graph), {}, { "x" }, { "y" }, 2);
    EXPECT_TRUE(source.expired());
    using Default      = operator_impl::SpineDefaultGraphExecutor;
    const auto & first = dynamic_cast<const Default &>(*executors[0]);
    ASSERT_EQ(first.PreparedConstantCount(), 1u);
    EXPECT_EQ(first.AdoptedConstantBytes(), 0u);
    const void * constant = first.PreparedConstantData(0);
    ASSERT_NE(constant, nullptr);
    for (const auto & executor : executors) {
        auto & instance = dynamic_cast<const Default &>(*executor);
        EXPECT_EQ(instance.GetOutputInfo("y").shape, Dims{ 4 });
        EXPECT_GT(instance.TemporaryBytes(), 0u);
        EXPECT_EQ(FindItem(instance, "pd_op.add").GetInput(1).data, constant);
        EXPECT_EQ(FindItem(instance, "pd_op.multiply").GetInput(1).data, constant);
    }
    EXPECT_NE(FindItem(first, "pd_op.add").GetOutput(0).data, FindItem(*executors[1], "pd_op.add").GetOutput(0).data);
    auto run = [&](size_t i) {
        auto &       executor     = *executors[i];
        const auto * intermediate = FindItem(executor, "pd_op.add").GetOutput(0).data;
        Buffer       a(dtype, { 4 }), b(dtype, { 4 }), y(dtype, { 4 });
        for (auto * x : { &a, &b }) {
            for (int j = 0; j < 4; ++j) {
                x->Set(j, (x == &a ? 1 : 10) + i);
            }
            executor.BindInputs({ &x->view });
            executor.PrepareForRun();
            executor.BindOutputs({ &y.view });
            ASSERT_TRUE(executor.Predict().ok());
            EXPECT_EQ(FindItem(executor, "pd_op.add").GetOutput(0).data, intermediate);
            for (int j = 0; j < 4; ++j) {
                EXPECT_EQ(y.Get(j), (x->Get(j) + values[j]) * values[j]);
            }
        }
    };
    auto first_run = std::async(std::launch::async, run, 0);
    run(1);
    first_run.get();
    Buffer wrong(dtype, { 5 });
    executors[0]->BindInputs({ &wrong.view });
    EXPECT_THROW(executors[0]->PrepareForRun(), std::exception);
}

TEST(DefaultPartition, FoldedConstantIsAdoptedAndProtectedAcrossReplicas) {
    const auto dtype = core::dtype::kFloat32;
    Builder    builder("folded_partition");
    builder.AddInput("x", { 4 }, dtype);
    builder.AddInitializer("a", { 4 }, dtype);
    builder.AddInitializer("b", { 4 }, dtype);
    builder.AddTensor("sum", { 4 }, dtype);
    builder.AddOutput("w", { 4 }, dtype);
    builder.AddOutput("y", { 4 }, dtype);
    builder.AddNode("sum", "Add", { "a", "b" }, { "sum" }).SetSinceVersion(13);
    builder.AddNode("relu", "Relu", { "sum" }, { "w" });
    builder.AddNode("output", "Mul", { "w", "x" }, { "y" }).SetSinceVersion(13);
    auto        graph = builder.Build();
    const float data[]{ -1, 2, 3, -4 };
    for (auto name : { "a", "b" }) {
        auto source = std::make_shared<ONNX_NAMESPACE::TensorProto>();
        source->set_name(name);
        source->set_data_type(ONNX_NAMESPACE::TensorProto::FLOAT);
        source->add_dims(4);
        source->set_raw_data(data, sizeof(data));
        graph->AddInitializerData(std::move(source), true);
    }
    auto   executors = backend::CompilePartition(std::move(graph), {}, { "x" }, { "w", "y" }, 2);
    auto & first     = dynamic_cast<operator_impl::SpineDefaultGraphExecutor &>(*executors[0]);
    auto & second    = dynamic_cast<operator_impl::SpineDefaultGraphExecutor &>(*executors[1]);
    // The folded output must retain its independent writer allocation, not a second Copy slot.
    EXPECT_EQ(first.PreparedConstantCount(), 1u);
    EXPECT_EQ(first.AdoptedConstantBytes(), sizeof(data));
    const void * weights = first.PreparedConstantData(0);
    EXPECT_EQ(second.PreparedConstantData(0), weights);
    Buffer x(dtype, { 4 }), w(dtype, { 4 }), y(dtype, { 4 });
    for (int i = 0; i < 4; ++i) {
        x.Set(i, 3);
    }
    first.BindInputs({ &x.view });
    first.PrepareForRun();
    auto overlap = y.view;
    overlap.data = static_cast<uint8_t *>(const_cast<void *>(weights)) + sizeof(float);
    first.BindOutputs({ &w.view, &overlap });
    EXPECT_THROW((void) first.Predict(), std::exception);
    first.BindOutputs({ &w.view, &y.view });
    ASSERT_TRUE(first.Predict().ok());
    w.Set(1, -1000);
    executors[0].reset();
    second.BindInputs({ &x.view });
    second.PrepareForRun();
    second.BindOutputs({ &w.view, &y.view });
    ASSERT_TRUE(second.Predict().ok());
    for (int i = 0; i < 4; ++i) {
        EXPECT_EQ(w.Get(i), std::max(0.f, 2 * data[i]));
        EXPECT_EQ(y.Get(i), 3 * w.Get(i));
    }
}

TEST(DefaultPartition, LargeConstantsStaggerCacheSetOffsetsWithoutChangingValues) {
    const auto         dtype = core::dtype::kFloat32;
    constexpr int64_t  count = 131072;  // 512 KiB (at large-constant stagger threshold)
    std::vector<float> w0(count), w1(count), fa(count), fb(count);
    for (int64_t i = 0; i < count; ++i) {
        w0[i] = static_cast<float>((i % 17) - 8);
        w1[i] = static_cast<float>((i % 13) - 6) * 0.5f;
        fa[i] = static_cast<float>((i % 11) - 5) * 0.25f;
        fb[i] = static_cast<float>((i % 7) - 3) * 0.25f;
    }
    const auto build_graph = [&]() {
        Builder builder("staggered_large_constants");
        builder.AddInput("x", { count }, dtype);
        builder.AddInitializer("small_bias", { 1 }, dtype);
        builder.AddInitializer("w0", { count }, dtype);
        builder.AddInitializer("w1", { count }, dtype);
        builder.AddInitializer("fa", { count }, dtype);
        builder.AddInitializer("fb", { count }, dtype);
        builder.AddTensor("folded", { count }, dtype);
        builder.AddTensor("s0", { count }, dtype);
        builder.AddTensor("s1", { count }, dtype);
        builder.AddTensor("s2", { count }, dtype);
        builder.AddOutput("y", { count }, dtype);
        builder.AddNode("fold_add", "Add", { "fa", "fb" }, { "folded" }).SetSinceVersion(13);
        builder.AddNode("add_small", "Add", { "x", "small_bias" }, { "s0" }).SetSinceVersion(13);
        builder.AddNode("add_w0", "Add", { "s0", "w0" }, { "s1" }).SetSinceVersion(13);
        builder.AddNode("add_w1", "Add", { "s1", "w1" }, { "s2" }).SetSinceVersion(13);
        builder.AddNode("add_folded", "Add", { "s2", "folded" }, { "y" }).SetSinceVersion(13);

        auto graph      = builder.Build();
        auto attach_f32 = [&](const char * name, const std::vector<float> & values) {
            auto proto = std::make_shared<ONNX_NAMESPACE::TensorProto>();
            proto->set_name(name);
            proto->set_data_type(ONNX_NAMESPACE::TensorProto::FLOAT);
            proto->add_dims(static_cast<int64_t>(values.size()));
            proto->set_raw_data(values.data(), values.size() * sizeof(float));
            graph->AddInitializerData(std::move(proto), true);
        };
        attach_f32("small_bias", { 1.5f });
        attach_f32("w0", w0);
        attach_f32("w1", w1);
        attach_f32("fa", fa);
        attach_f32("fb", fb);
        return graph;
    };

    const auto check_large_address = [](const void * ptr) -> uintptr_t {
        EXPECT_NE(ptr, nullptr);
        const auto addr = reinterpret_cast<uintptr_t>(ptr);
        EXPECT_EQ(addr % SPINE_CACHE_LINE, 0u);
        EXPECT_EQ(addr % framework::kConstantStaggerUnit, 0u);
        EXPECT_EQ(addr % (2 * framework::kConstantStaggerUnit), framework::kConstantStaggerUnit);
        EXPECT_NE(addr % 4096u, 0u);
        EXPECT_NE(addr % framework::kConstantStaggerPeriod, 0u);
        return addr;
    };

    auto   executors = backend::CompilePartition(build_graph(), {}, { "x" }, { "y" }, 1);
    auto & executor  = dynamic_cast<operator_impl::SpineDefaultGraphExecutor &>(*executors[0]);
    ASSERT_EQ(executor.PreparedConstantCount(), 4u);
    EXPECT_EQ(executor.AdoptedConstantBytes(), static_cast<size_t>(count) * sizeof(float));
    ASSERT_EQ(executor.OperatorCount(), 4u);

    const void * small_ptr = executor.OperatorAt(0).GetInput(1).data;
    ASSERT_NE(small_ptr, nullptr);
    EXPECT_EQ(reinterpret_cast<uintptr_t>(small_ptr) % SPINE_CACHE_LINE, 0u);
    const auto                addr_w0     = check_large_address(executor.OperatorAt(1).GetInput(1).data);
    const auto                addr_w1     = check_large_address(executor.OperatorAt(2).GetInput(1).data);
    const auto                addr_folded = check_large_address(executor.OperatorAt(3).GetInput(1).data);
    // Adopted (ConstantWriter) and executor-allocated (AllocateConstants) large
    // constants share one deterministic slot sequence and must not collide.
    const std::set<uintptr_t> bands{
        addr_w0 % framework::kConstantStaggerPeriod,
        addr_w1 % framework::kConstantStaggerPeriod,
        addr_folded % framework::kConstantStaggerPeriod,
    };
    EXPECT_EQ(bands.size(), 3u);

    // Recompiling the same graph in the same process must assign the exact same bands.
    auto   executors2 = backend::CompilePartition(build_graph(), {}, { "x" }, { "y" }, 1);
    auto & executor2  = dynamic_cast<operator_impl::SpineDefaultGraphExecutor &>(*executors2[0]);
    EXPECT_EQ(reinterpret_cast<uintptr_t>(executor2.OperatorAt(1).GetInput(1).data) % framework::kConstantStaggerPeriod,
              addr_w0 % framework::kConstantStaggerPeriod);
    EXPECT_EQ(reinterpret_cast<uintptr_t>(executor2.OperatorAt(2).GetInput(1).data) % framework::kConstantStaggerPeriod,
              addr_w1 % framework::kConstantStaggerPeriod);
    EXPECT_EQ(reinterpret_cast<uintptr_t>(executor2.OperatorAt(3).GetInput(1).data) % framework::kConstantStaggerPeriod,
              addr_folded % framework::kConstantStaggerPeriod);

    Buffer x(dtype, { count }), y(dtype, { count });
    for (int64_t i = 0; i < count; ++i) {
        x.Set(i, static_cast<float>((i % 23) - 11));
    }
    executor.BindInputs({ &x.view });
    executor.PrepareForRun();
    executor.BindOutputs({ &y.view });
    ASSERT_TRUE(executor.Predict().ok());
    for (int64_t i = 0; i < count; ++i) {
        EXPECT_FLOAT_EQ(static_cast<float>(y.Get(i)),
                        static_cast<float>(x.Get(i)) + 1.5f + w0[i] + w1[i] + fa[i] + fb[i]);
    }
    y.ExpectGuards();
}

TEST(DefaultPartition, DynamicFailureReusesPackedStorageAfterFirstReplicaDies) {
    const auto dtype = core::dtype::kFloat32;
    Builder    builder("dynamic_packed");
    builder.AddInput("x", { -1, 2 }, dtype);
    builder.AddInitializer("w", { 2, 2 }, dtype);
    builder.AddOutput("y", { -1, 2 }, dtype);
    builder.AddNode("mm", "MatMul", { "x", "w" }, { "y" }).SetSinceVersion(13);
    auto graph = builder.Build();
    auto w     = std::make_shared<ONNX_NAMESPACE::TensorProto>();
    w->set_name("w");
    w->set_data_type(ONNX_NAMESPACE::TensorProto::FLOAT);
    w->add_dims(2);
    w->add_dims(2);
    const float weights[]{ 1, 0, 0, 2 };
    w->set_raw_data(weights, sizeof(weights));
    std::weak_ptr<const ONNX_NAMESPACE::TensorProto> source = w;
    graph->AddInitializerData(std::move(w), true);
    backend::SpineExecutorConfiguration config;
    config.runtime.core_arch_info.value   = Options().arch;
    config.default_impl.shape_bucket_size = 1;
    auto executors                        = backend::CompilePartition(std::move(graph), config, { "x" }, { "y" }, 2);
    EXPECT_TRUE(source.expired());
    using Default         = operator_impl::SpineDefaultGraphExecutor;
    auto &       executor = dynamic_cast<Default &>(*executors[1]);
    const auto & first    = dynamic_cast<const Default &>(*executors[0]);
    EXPECT_EQ(executor.TemporaryBytes(), 0u);
    EXPECT_EQ(executor.WorkspaceBytes(), 0u);
    EXPECT_THROW(executor.GetOutputInfo(0), std::exception);
    ASSERT_GT(first.PreparedConstantCount(), 0u);
    const auto * prepared = FindItem(first, "pd_op.matmul_mmt4d_constant").GetInput(1).data;
    ASSERT_NE(prepared, nullptr);
    EXPECT_EQ(prepared, FindItem(executor, "pd_op.matmul_mmt4d_constant").GetInput(1).data);
    executors[0].reset();
    for (int64_t rows : { 1, 3, 1 }) {
        Buffer x(dtype, { rows, 2 }), y(dtype, { rows, 2 });
        for (int64_t i = 0; i < x.Count(); ++i) {
            x.Set(i, i + 1);
        }
        executor.BindInputs({ &x.view });
        executor.PrepareForRun();
        EXPECT_EQ(prepared, FindItem(executor, "pd_op.matmul_mmt4d_constant").GetInput(1).data);
        executor.BindOutputs({ &y.view });
        ASSERT_TRUE(executor.Predict().ok());
        for (int64_t i = 0; i < y.Count(); ++i) {
            EXPECT_EQ(y.Get(i), x.Get(i) * (1 + i % 2));
        }
        if (rows == 3) {
            Buffer invalid(dtype, { 1, 3 });
            executor.BindInputs({ &invalid.view });
            EXPECT_THROW(executor.PrepareForRun(), std::exception);
            EXPECT_THROW(executor.GetOutputInfo(0), std::exception);
        }
    }
}

TEST(DefaultTensorLayoutPlan, ExternalOutputCannotOverlapInternalArena) {
    Buffer x(core::dtype::kFloat32, { 2, 4 }), y(core::dtype::kFloat32, { 2, 4 });
    for (int64_t i = 0; i < x.Count(); ++i) {
        x.Set(i, i + 1);
    }
    auto executor = CompileArenaBoundaryGraph(x);
    auto alias    = y.view;
    alias.data    = static_cast<uint8_t *>(FindItem(*executor, "pd_op.relu").GetOutput(0).data) + sizeof(float);
    executor->BindOutputs({ &alias });
    EXPECT_THROW(executor->Predict(), std::exception);
    executor->BindOutputs({ &y.view });
    ASSERT_TRUE(executor->Predict().ok());
    for (int64_t i = 0; i < y.Count(); ++i) {
        EXPECT_EQ(y.Get(i), -x.Get(i));
    }
    y.ExpectGuards();
}

TEST(DefaultTensorLayoutPlan, ExternalInputCannotOverlapAnInternalWrite) {
    Buffer x(core::dtype::kFloat32, { 2, 4 }), y(core::dtype::kFloat32, { 2, 4 });
    for (int64_t i = 0; i < x.Count(); ++i) {
        x.Set(i, i + 1);
    }
    auto executor = CompileArenaBoundaryGraph(x);
    executor->BindOutputs({ &y.view });
    ASSERT_TRUE(executor->Predict().ok());
    auto alias = x.view;
    alias.data = static_cast<uint8_t *>(FindItem(*executor, "pd_op.relu").GetOutput(0).data) + sizeof(float);
    executor->BindInputs({ &alias });
    EXPECT_THROW(executor->Predict(), std::exception);
    executor->BindInputs({ &x.view });
    ASSERT_TRUE(executor->Predict().ok());
    for (int64_t i = 0; i < y.Count(); ++i) {
        EXPECT_EQ(y.Get(i), -x.Get(i));
    }
    y.ExpectGuards();
}

TEST(DefaultTensorLayoutPlan, ExternalInputCannotBorrowPersistentPreparationStorage) {
    Builder builder("persistent_boundary_ownership");
    builder.AddInput("x", { 2, 4 }, core::dtype::kFloat32);
    builder.AddInitializer("a", { 2, 2 }, core::dtype::kFloat32);
    builder.AddInitializer("b", { 2, 2 }, core::dtype::kFloat32);
    builder.AddTensor("constant", { 2, 4 }, core::dtype::kFloat32);
    builder.AddOutput("y", { 2, 4 }, core::dtype::kFloat32);
    builder.AddNode("concat", "Concat", { "a", "b" }, { "constant" }).AddAttribute("axis", 1);
    builder.AddNode("add", "Add", { "x", "constant" }, { "y" });
    Buffer x(core::dtype::kFloat32, { 2, 4 }), a(core::dtype::kFloat32, { 2, 2 }), b(core::dtype::kFloat32, { 2, 2 }),
        y(core::dtype::kFloat32, { 2, 4 });
    for (int64_t i = 0; i < x.Count(); ++i) {
        x.Set(i, i + 1);
    }
    for (int64_t i = 0; i < a.Count(); ++i) {
        a.Set(i, 2);
        b.Set(i, 3);
    }
    auto         executor = CompileGraph(builder.Build(),
                                         {
                                     { "x", &x }
    },
                                         { { "a", &a }, { "b", &b } });
    const auto & owner    = dynamic_cast<const operator_impl::SpineDefaultGraphExecutor &>(*executor);
    ASSERT_GT(owner.PreparedConstantCount(), 0u);
    auto alias = x.view;
    alias.data = const_cast<void *>(owner.PreparedConstantData(0));
    executor->BindInputs({ &alias });
    executor->BindOutputs({ &y.view });
    EXPECT_THROW(executor->Predict(), std::exception);
    executor->BindInputs({ &x.view });
    ASSERT_TRUE(executor->Predict().ok());
    for (int64_t i = 0; i < y.Count(); ++i) {
        EXPECT_EQ(y.Get(i), x.Get(i) + (i % 4 < 2 ? 2 : 3));
    }
}

TEST(DefaultTensorLayoutPlan, AttentionKeepsPitchedQkvSplitViews) {
    namespace fe = cinn::tile_compiler;
    for (int64_t s : { 1, 5 }) {
        SCOPED_TRACE(s);
        const auto f32 = core::dtype::kFloat32;
        const Dims heads{ 1, 2, s, 3 };
        Builder    b("pitched_qkv");
        b.AddInput("x", { s, 2, 9 }, f32);
        b.AddInput("scale", {}, f32);
        b.AddTensor("qkv", { s, 2, 9 }, f32);
        b.AddNode("qkv", "Relu", { "x" }, { "qkv" });
        for (const auto * name : { "q", "k", "v" }) {
            b.AddTensor(name, { s, 2, 3 }, f32);
        }
        auto & split = b.AddNode("split", "Split", { "qkv" }, { "q", "k", "v" });
        split.AddAttribute("axis", 2);
        split.AddAttribute("split", Dims{ 3, 3, 3 });
        for (const std::string name : { "q", "v" }) {
            b.AddTensor(name + "t", { 2, s, 3 }, f32);
            b.AddNode(name + "t", "Transpose", { name }, { name + "t" }).AddAttribute("perm", Dims{ 1, 0, 2 });
            b.AddTensor(name + "4", heads, f32);
            b.AddNode(name + "4", "Unsqueeze", { name + "t" }, { name + "4" }).AddAttribute("axes", Dims{ 0 });
        }
        b.AddTensor("k4", { 1, s, 2, 3 }, f32);
        b.AddNode("k4", "Unsqueeze", { "k" }, { "k4" }).AddAttribute("axes", Dims{ 0 });
        b.AddTensor("scaled", { 1, s, 2, 3 }, f32);
        b.AddNode("scaled", "Mul", { "k4", "scale" }, { "scaled" });
        b.AddTensor("kt", { 1, 2, 3, s }, f32);
        b.AddNode("kt", "Transpose", { "scaled" }, { "kt" }).AddAttribute("perm", Dims{ 0, 2, 3, 1 });
        b.AddTensor("dot", { 1, 2, s, s }, f32);
        b.AddNode("dot", "MatMul", { "q4", "kt" }, { "dot" });
        b.AddTensor("p", { 1, 2, s, s }, f32);
        b.AddNode("p", "Softmax", { "dot" }, { "p" }).AddAttribute("axis", -1);
        b.AddTensor("ctx", heads, f32);
        b.AddNode("ctx", "MatMul", { "p", "v4" }, { "ctx" });
        b.AddTensor("out", { 1, s, 2, 3 }, f32);
        b.AddNode("out", "Transpose", { "ctx" }, { "out" }).AddAttribute("perm", Dims{ 0, 2, 1, 3 });
        b.AddOutput("y", { s, 6 }, f32);
        b.AddNode("y", "Reshape", { "out" }, { "y" }).AddAttribute("shape", Dims{ s, 6 });
        auto graph = b.Build();
        auto g     = fe::SpineGraphImporter::Import(*graph);
        fe::FrontendOptimizer::Optimize(g);
        operator_impl::TensorLayoutPlan plan;
        plan.Analyze(g);
        int splits = 0, attentions = 0, permutes = 0, multiplies = 0;
        for (auto & op : *g.program->block()) {
            if (op.name() == "pd_op.split") {
                ++splits;
                EXPECT_TRUE(plan.AliasOnly(&op));
            } else if (op.name() == "pd_op.attention") {
                ++attentions;
                EXPECT_EQ(pir::ValueDims(op.result(0)), heads);
                EXPECT_TRUE(pir::ValueDtype(op.result(0)).isa<pir::Float16Type>());
                if (s > 1) {
                    auto * key = op.operand_source(1).defining_op();
                    ASSERT_TRUE(key && key->name() == "pd_op.permute_single_axis");
                    auto * cast = key->operand_source(0).defining_op();
                    ASSERT_TRUE(cast && cast->name() == "pd_op.cast");
                    auto * scale = cast->operand_source(0).defining_op();
                    ASSERT_TRUE(scale && scale->name() == "pd_op.multiply");
                }
            } else if (op.name() == "pd_op.permute_single_axis") {
                ++permutes;
                EXPECT_TRUE(pir::ValueDtype(op.result(0)).isa<pir::Float16Type>());
            } else if (op.name() == "pd_op.multiply") {
                ++multiplies;
                EXPECT_TRUE(pir::ValueDtype(op.result(0)).isa<pir::Float32Type>());
            }
        }
        EXPECT_EQ(splits, 1);
        EXPECT_EQ(attentions, 1);
        EXPECT_EQ(multiplies, 1);
        EXPECT_EQ(permutes, s == 1 ? 0 : 4);
        EXPECT_TRUE(pir::ValueDtype(g.outputs.at(0)).isa<pir::Float32Type>());
    }
}

TEST(DefaultTensorLayoutPlan, ChannelSplitKeepsSiblingReadersAndInputUnchanged) {
    Builder builder("split_channel_views");
    builder.AddInput("x", { 2, 5 }, core::dtype::kFloat32);
    builder.AddTensor("a", { 2, 2 }, core::dtype::kFloat32);
    builder.AddTensor("b", { 2, 3 }, core::dtype::kFloat32);
    builder.AddOutput("y", { 2, 2 }, core::dtype::kFloat32);
    builder.AddOutput("z", { 2, 3 }, core::dtype::kFloat32);
    auto & split = builder.AddNode("split", "Split", { "x" }, { "a", "b" });
    split.AddAttribute("axis", -1);
    split.AddAttribute("split", Dims{ 2, 3 });
    builder.AddNode("relu", "Relu", { "a" }, { "y" });
    builder.AddNode("neg", "Neg", { "b" }, { "z" });
    Buffer x(core::dtype::kFloat32, { 2, 5 }), y(core::dtype::kFloat32, { 2, 2 }), z(core::dtype::kFloat32, { 2, 3 });
    for (int64_t i = 0; i < x.Count(); ++i) {
        x.Set(i, i - 4);
    }
    auto executor = CompileGraph(builder.Build(),
                                 {
                                     { "x", &x }
    },
                                 {});
    executor->BindOutputs({ &y.view, &z.view });
    const auto before = x.Snapshot();
    ASSERT_TRUE(executor->Predict().ok());
    const auto & item = FindItem(*executor, "pd_op.split");
    EXPECT_EQ(item.GetOutput(0).data, x.view.data);
    EXPECT_EQ(item.GetOutput(1).data, static_cast<uint8_t *>(x.view.data) + 2 * sizeof(float));
    EXPECT_EQ(item.GetOutput(0).strides[0], 5);
    for (int64_t i = 0; i < y.Count(); ++i) {
        EXPECT_EQ(y.Get(i), std::max(0., x.Get(i / 2 * 5 + i % 2)));
    }
    for (int64_t i = 0; i < z.Count(); ++i) {
        EXPECT_EQ(z.Get(i), -x.Get(i / 3 * 5 + 2 + i % 3));
    }
    x.ExpectUnchanged(before);
    y.ExpectGuards();
    z.ExpectGuards();
}

TEST(DefaultShapeCache, RevisitPromotesTheWholeInputSignatureAndRebindsArenaStorage) {
    const auto dtype = core::dtype::kFloat32;
    Builder    builder("shape_lru");
    builder.AddInput("a", { 1 }, dtype);
    builder.AddInput("b", { -1 }, dtype);
    builder.AddTensor("sum", { -1 }, dtype);
    builder.AddOutput("y", { -1 }, dtype);
    builder.AddNode("add", "Add", { "a", "b" }, { "sum" }).SetSinceVersion(13);
    builder.AddNode("neg", "Neg", { "sum" }, { "y" });
    operator_impl::SpineDefaultExecutorOptions options;
    options.shape_bucket_size = 2;
    operator_impl::SpineDefaultGraphExecutor executor(builder.Build(), {}, options);
    executor.Compile();

    // Only b changes shape. A, B, A, C must evict B even though A was inserted first.
    // B also forces the temporary arena to grow before A is restored with fresh data.
    Buffer a(dtype, { 1 });
    size_t frame = 0;
    for (auto [length, hits] : std::vector<std::pair<int64_t, size_t>>{
             { 3,   0 },
             { 513, 0 },
             { 3,   1 },
             { 7,   1 },
             { 7,   1 },
             { 3,   2 },
             { 513, 2 }
    }) {
        SCOPED_TRACE(frame);
        Buffer b(dtype, { length }), y(dtype, { length });
        a.Set(0, ++frame);
        for (int64_t i = 0; i < length; ++i) {
            b.Set(i, i * 2);
        }
        executor.BindInputs({ &a.view, &b.view });
        executor.PrepareForRun();
        EXPECT_EQ(executor.ShapeCacheHits(), hits);
        ASSERT_EQ(executor.GetOutputInfo("y").shape, Dims{ length });
        executor.BindOutputs({ &y.view });
        ASSERT_TRUE(executor.Predict().ok());
        for (int64_t i = 0; i < length; ++i) {
            EXPECT_EQ(y.Get(i), -a.Get(0) - b.Get(i));
        }
        y.ExpectGuards();
    }
}

TEST(DefaultShapeCache, RestoresSamePaddingAndPreparedWeightsAcrossEqualOutputWidths) {
    const auto dtype = core::dtype::kFloat32;
    Builder    builder("shape_conv_pads");
    builder.AddInput("x", { 1, 1, -1, 1 }, dtype);
    builder.AddInitializer("w", { 1, 1, 1, 3 }, dtype);
    builder.AddOutput("y", { 1, 1, -1, 1 }, dtype);
    auto & conv     = builder.AddNode("conv", "Conv", { "x", "w" }, { "y" });
    conv.OpDomain() = framework::kMSInternalNHWCDomain;
    conv.AddAttribute("auto_pad", std::string("SAME_UPPER"));
    conv.AddAttribute("strides", Dims{ 1, 2 });
    Buffer weights(dtype, { 1, 1, 1, 3 }), initial(dtype, { 1, 1, 5, 1 });
    for (int i = 0; i < 3; ++i) {
        weights.Set(i, 1);
    }
    const std::map<std::string, Buffer *> inputs{
        { "x", &initial }
    };
    auto         executor = CompileGraph(builder.Build(), inputs,
                                         {
                                     { "w", &weights }
    });
    const auto & owner    = dynamic_cast<const operator_impl::SpineDefaultGraphExecutor &>(*executor);
    ASSERT_GT(owner.PreparedConstantCount(), 0u);
    const auto * prepared = owner.PreparedConstantData(0);
    const auto   original = owner.DumpProgram();
    // Both widths produce three values, but the odd input needs a leading zero.
    for (int64_t width : { 6, 5 }) {
        Buffer x(dtype, { 1, 1, width, 1 }), y(dtype, { 1, 1, 3, 1 });
        for (int64_t i = 0; i < width; ++i) {
            x.Set(i, i + 1);
        }
        executor->BindInputs({ &x.view });
        executor->PrepareForRun();
        executor->BindOutputs({ &y.view });
        ASSERT_TRUE(executor->Predict().ok());
        EXPECT_EQ(owner.PreparedConstantData(0), prepared);
        EXPECT_EQ(y.Get(0), width == 5 ? 3 : 6);
        EXPECT_EQ(y.Get(1), width == 5 ? 9 : 12);
        EXPECT_EQ(y.Get(2), width == 5 ? 9 : 11);
    }
    EXPECT_EQ(owner.ShapeCacheHits(), 1u);
    EXPECT_EQ(owner.DumpProgram(), original);
}

TEST(DefaultShapeCache, IndependentContribContextsSurviveRevisitAndEviction) {
    const auto dtype = core::dtype::kFloat32;
    Builder    builder("shape_contrib_context");
    builder.AddInput("raw", { 1, 9, -1 }, dtype);
    builder.AddInitializer("projection", { 2 }, dtype);
    builder.AddInput("offset", { 1, 2, 1 }, dtype);
    builder.AddInput("scale", { 1, 1 }, dtype);
    builder.AddOutput("y", { 1, 5, -1 }, dtype);
    auto & decode =
        builder.AddNode("decode", "YoloDecode", { "raw", "projection", "offset", "offset", "scale" }, { "y" });
    decode.OpDomain() = "spacemit_functions";
    decode.SetSinceVersion(1);
    decode.AddAttribute("num_class", 1);
    decode.AddAttribute("reg_max", 2);
    Buffer projection(dtype, { 2 }), offset(dtype, { 1, 2, 1 }), scale(dtype, { 1, 1 }), first(dtype, { 1, 9, 2 });
    projection.Set(0, 1);
    projection.Set(1, 3);
    offset.Set(0, 0);
    offset.Set(1, 0);
    const std::map<std::string, Buffer *> inputs{
        { "raw",    &first  },
        { "offset", &offset },
        { "scale",  &scale  }
    };
    auto executor = CompileGraph(builder.Build(), inputs,
                                 {
                                     { "projection", &projection }
    });
    // The contrib site owns the feature count. Sharing it with another plan would
    // leave the tail unwritten or overwrite the next frame's smaller output.
    for (int64_t n : { 7, 2, 3, 4, 5, 6, 2 }) {
        Buffer raw(dtype, { 1, 9, n }), output(dtype, { 1, 5, n });
        for (int64_t i = 0; i < raw.Count(); ++i) {
            raw.Set(i, 0);
        }
        scale.Set(0, n);
        executor->BindInputs({ &raw.view, &offset.view, &scale.view });
        executor->PrepareForRun();
        executor->BindOutputs({ &output.view });
        ASSERT_TRUE(executor->Predict().ok());
        EXPECT_EQ(output.Get(4 * n - 1), 4 * n);
        EXPECT_EQ(output.Get(5 * n - 1), .5);
        output.ExpectGuards();
    }
}

TEST(DefaultTensorLayoutPlan, InvalidBroadcastDoesNotPoisonExecutor) {
    const auto dtype = core::dtype::kFloat32;
    Builder    builder("recover_dynamic_broadcast");
    builder.AddInput("a", { -1 }, dtype);
    builder.AddInput("b", { -1 }, dtype);
    builder.AddOutput("y", { -1 }, dtype);
    builder.AddNode("add", "Add", { "a", "b" }, { "y" }).SetSinceVersion(13);

    Buffer a(dtype, { 2 }), b(dtype, { 2 }), incompatible(dtype, { 3 }), y(dtype, { 2 });
    a.Set(0, 1);
    a.Set(1, 2);
    b.Set(0, 10);
    b.Set(1, 20);
    auto executor = CompileGraph(builder.Build(),
                                 {
                                     { "a", &a },
                                     { "b", &b }
    },
                                 {});
    ASSERT_NE(executor, nullptr);
    executor->BindOutputs({ &y.view });
    ASSERT_TRUE(executor->Predict().ok());
    EXPECT_EQ(y.Get(0), 11);

    executor->BindInputs({ &a.view, &incompatible.view });
    EXPECT_THROW(executor->PrepareForRun(), std::exception);
    EXPECT_THROW(executor->GetOutputInfo(0), std::exception);

    a.Set(0, 3);
    executor->BindInputs({ &a.view, &b.view });
    ASSERT_NO_THROW(executor->PrepareForRun());
    executor->BindOutputs({ &y.view });
    ASSERT_TRUE(executor->Predict().ok());
    EXPECT_EQ(y.Get(0), 13);
    EXPECT_EQ(y.Get(1), 22);
}

TEST(DefaultExecutionStages, OnlyDirectSiblingsShareAStageBeforeDepthFirstDescent) {
    const auto dtype = core::dtype::kFloat32;
    const Dims shape{ 67 };
    Builder    builder("parallel_branches");
    builder.AddInput("x", shape, dtype);
    for (const auto * name : { "r", "a1", "a2", "a3", "b1", "b2", "b3" }) {
        builder.AddTensor(name, shape, dtype);
    }
    builder.AddOutput("y", shape, dtype);
    builder.AddNode("root", "Neg", { "x" }, { "r" });
    builder.AddNode("left", "Abs", { "r" }, { "a1" });
    builder.AddNode("left_neg", "Neg", { "a1" }, { "a2" });
    builder.AddNode("left_abs", "Abs", { "a2" }, { "a3" });
    builder.AddNode("right", "Relu", { "r" }, { "b1" });
    builder.AddNode("right_neg", "Neg", { "b1" }, { "b2" });
    builder.AddNode("right_abs", "Abs", { "b2" }, { "b3" });
    builder.AddNode("join", "Sub", { "a3", "b3" }, { "y" });

    Buffer                                x(dtype, shape), y(dtype, shape);
    const std::map<std::string, Buffer *> inputs{
        { "x", &x }
    };
    auto         executor = CompileGraph(builder.Build(), inputs, {});
    const auto & native   = dynamic_cast<const operator_impl::SpineDefaultGraphExecutor &>(*executor);
    const auto & stages   = native.ExecutionStages();
    ASSERT_EQ(stages.size(), 7u);
    for (size_t i = 0; i < stages.size(); ++i) {
        ASSERT_EQ(stages[i].size(), i == 1 ? 2u : 1u);
    }
    const auto & root = native.OperatorAt(stages[0][0]).GetOutput(0);
    // Either branch can occur first in PIR. Finish it before descending the
    // other branch, even when both last operations feed the same join.
    for (size_t branch = 0; branch < 2; ++branch) {
        const auto & first  = native.OperatorAt(stages[1][branch]);
        const auto & second = native.OperatorAt(stages[2 + branch * 2][0]);
        const auto & third  = native.OperatorAt(stages[3 + branch * 2][0]);
        EXPECT_EQ(&first.GetInput(0), &root);
        EXPECT_EQ(&second.GetInput(0), &first.GetOutput(0));
        EXPECT_EQ(&third.GetInput(0), &second.GetOutput(0));
    }
    EXPECT_EQ(native.OperatorAt(stages.back()[0]).OpType(), "pd_op.subtract");
    executor->BindOutputs({ &y.view });
    for (int frame = 0; frame < 4; ++frame) {
        for (int64_t i = 0; i < x.Count(); ++i) {
            x.Set(i, i - 31 + frame);
        }
        ASSERT_TRUE(executor->Predict().ok());
        for (int64_t i = 0; i < y.Count(); ++i) {
            EXPECT_EQ(y.Get(i), std::max(0., x.Get(i)));
        }
    }
    // The common input remains live during both sibling writes.
    const auto & a = native.OperatorAt(stages[1][0]).GetOutput(0);
    const auto & b = native.OperatorAt(stages[1][1]).GetOutput(0);
    EXPECT_NE(a.data, b.data);
    EXPECT_NE(root.data, a.data);
    EXPECT_NE(root.data, b.data);
    EXPECT_EQ(native.WorkspaceBytes(), 0u);
    y.ExpectGuards();
}

TEST(DefaultExecutionStages, SharedPredecessorDoesNotBypassOtherOperands) {
    const auto dtype = core::dtype::kFloat32;
    const Dims shape{ 5 };
    Builder    builder("dependent_siblings");
    builder.AddInput("x", shape, dtype);
    builder.AddTensor("r", shape, dtype);
    builder.AddTensor("twice", shape, dtype);
    builder.AddOutput("y", shape, dtype);
    builder.AddNode("root", "Neg", { "x" }, { "r" });
    builder.AddNode("twice", "Add", { "r", "r" }, { "twice" });
    builder.AddNode("join", "Add", { "r", "twice" }, { "y" });
    Buffer                                x(dtype, shape), y(dtype, shape);
    const std::map<std::string, Buffer *> inputs{
        { "x", &x }
    };
    auto         executor = CompileGraph(builder.Build(), inputs, {});
    const auto & native   = dynamic_cast<const operator_impl::SpineDefaultGraphExecutor &>(*executor);
    ASSERT_EQ(native.ExecutionStages().size(), 3u);
    for (const auto & stage : native.ExecutionStages()) {
        EXPECT_EQ(stage.size(), 1u);
    }
    for (int64_t i = 0; i < x.Count(); ++i) {
        x.Set(i, i - 2);
    }
    executor->BindOutputs({ &y.view });
    ASSERT_TRUE(executor->Predict().ok());
    for (int64_t i = 0; i < y.Count(); ++i) {
        EXPECT_EQ(y.Get(i), -3 * x.Get(i));
    }
}

TEST(DefaultExecutionStages, IndependentWorkspacesFollowCachedShapes) {
    const auto dtype = core::dtype::kFloat32;
    Builder    builder("parallel_softmax");
    builder.AddInput("x", { 6, -1 }, dtype);
    builder.AddTensor("a", { 3, -1 }, dtype);
    builder.AddTensor("b", { 3, -1 }, dtype);
    auto & split = builder.AddNode("split", "Split", { "x" }, { "a", "b" });
    split.AddAttribute("axis", 0);
    split.AddAttribute("split", Dims{ 3, 3 });
    for (const std::string name : { "a", "b" }) {
        builder.AddTensor(name + "_rows", { 3, -1 }, dtype);
        auto & op = builder.AddNode(name + "_softmax", "Softmax", { name }, { name + "_rows" });
        op.SetSinceVersion(13);
        op.AddAttribute("axis", 1);
    }
    builder.AddOutput("y", { 3, -1 }, dtype);
    builder.AddNode("join", "Add", { "a_rows", "b_rows" }, { "y" });
    operator_impl::SpineDefaultExecutorOptions options;
    options.shape_bucket_size = 2;
    framework::SpineExecutorOptions runtime;
    runtime.num_threads = 3;
    operator_impl::SpineDefaultGraphExecutor executor(builder.Build(), runtime, options);
    executor.Compile();
    const auto & stages = executor.ExecutionStages();
    ASSERT_EQ(stages.size(), 2u);
    ASSERT_EQ(stages.front().size(), 2u);
    size_t capacity = 0;
    for (int64_t width : { 7, 257, 7, 257 }) {
        SCOPED_TRACE(width);
        const Dims shape{ 3, width };
        Buffer     x(dtype, { 6, width }), y(dtype, shape);
        for (int64_t i = 0; i < y.Count(); ++i) {
            x.Set(i, 0);
            x.Set(i + y.Count(), i % width == 0 ? 1 : 0);
        }
        executor.BindInputs({ &x.view });
        executor.PrepareForRun();
        size_t bytes = 0;
        for (auto index : stages.front()) {
            const auto & item = executor.OperatorAt(index);
            EXPECT_EQ(item.DispatchName(), "softmax");
            ASSERT_GT(item.WorkspaceBytes(), 0u);
            bytes += utils::ceil_align<size_t>(item.WorkspaceBytes(), SPINE_CACHE_LINE);
        }
        EXPECT_EQ(executor.WorkspaceBytes(), bytes);
        EXPECT_LE(executor.WorkspaceBytes(), executor.TemporaryBytes());
        EXPECT_LE(executor.TemporaryBytes(), executor.ArenaCapacityBytes());
        EXPECT_GE(executor.ArenaCapacityBytes(), capacity);
        capacity = executor.ArenaCapacityBytes();
        executor.BindOutputs({ &y.view });
        ASSERT_TRUE(executor.Predict().ok());
        for (int64_t i = 0; i < y.Count(); ++i) {
            EXPECT_NEAR(y.Get(i), 1. / width + std::exp(x.Get(i + y.Count())) / (width - 1 + std::exp(1.)), 1e-5);
        }
        y.ExpectGuards();
    }
    EXPECT_EQ(executor.ShapeCacheHits(), 2u);  // Both widths are revisited after the unified arena grows.
}

TEST(DefaultExecutionStages, FailureCompletesSiblingCollectiveButStopsConsumers) {
    const auto dtype = core::dtype::kFloat32;
    Builder    builder("collective_siblings");
    builder.AddInput("x", { 4 }, dtype);
    builder.AddTensor("neg", { 4 }, dtype);
    builder.AddTensor("a", { 2 }, dtype);
    builder.AddTensor("b", { 2 }, dtype);
    builder.AddNode("negate", "Neg", { "x" }, { "neg" });
    auto & split = builder.AddNode("split", "Split", { "neg" }, { "a", "b" });
    split.AddAttribute("axis", 0);
    split.AddAttribute("split", Dims{ 2, 2 });
    for (const std::string name : { "a", "b" }) {
        builder.AddTensor(name + "_q", { 2 }, core::dtype::kUInt8);
        builder.AddTensor(name + "_s", {}, dtype);
        builder.AddTensor(name + "_z", {}, core::dtype::kUInt8);
        builder
            .AddNode(name + "_quantize", "DynamicQuantizeLinear", { name }, { name + "_q", name + "_s", name + "_z" })
            .SetSinceVersion(11);
    }
    builder.AddOutput("y", {}, dtype);
    builder.AddNode("sum", "Add", { "a_s", "b_s" }, { "y" });
    Buffer                                x(dtype, { 4 }), y(dtype, {});
    const std::map<std::string, Buffer *> inputs{
        { "x", &x }
    };
    auto         executor = CompileGraph(builder.Build(), inputs, {});
    const auto & native   = dynamic_cast<const operator_impl::SpineDefaultGraphExecutor &>(*executor);
    const auto & stages   = native.ExecutionStages();
    ASSERT_EQ(stages.size(), 3u);
    ASSERT_EQ(stages[0].size(), 1u);
    ASSERT_EQ(stages[1].size(), 2u);
    const auto & first  = native.OperatorAt(stages[1][0]);
    const auto & second = native.OperatorAt(stages[1][1]);
    ASSERT_EQ(first.DispatchName(), "dynamic_quantize_linear");
    ASSERT_EQ(second.DispatchName(), "dynamic_quantize_linear");
    ASSERT_GT(native.GetThreadNum(), 2);
    EXPECT_EQ(native.WorkspaceBytes(), utils::ceil_align<size_t>(first.WorkspaceBytes(), SPINE_CACHE_LINE) +
                                           utils::ceil_align<size_t>(second.WorkspaceBytes(), SPINE_CACHE_LINE));
    executor->BindOutputs({ &y.view });
    x.Set(0, 0);
    x.Set(1, 255);
    x.Set(2, 0);
    x.Set(3, 510);
    ASSERT_TRUE(executor->Predict().ok());
    EXPECT_EQ(y.Get(0), 3);
    // Each reduction has fewer elements than workers. Fail the first one
    // in PIR order, also when the first consumer reads the second slice.
    const auto & split_item = FindItem(*executor, "pd_op.split");
    const auto   bad        = first.GetInput(0).data == split_item.GetOutput(0).data ? 1 : 3;
    const auto   valid      = x.Get(bad);
    x.Set(bad, std::numeric_limits<float>::infinity());
    auto *     sibling_scale  = static_cast<float *>(second.GetOutput(1).data);
    const auto expected_scale = *sibling_scale;
    *sibling_scale            = -1;
    y.Set(0, -1);
    EXPECT_THROW((void) executor->Predict(), std::exception);
    EXPECT_EQ(*sibling_scale, expected_scale);
    EXPECT_EQ(y.Get(0), -1);
    x.Set(bad, valid);
    ASSERT_TRUE(executor->Predict().ok());
    EXPECT_EQ(y.Get(0), 3);
}

TEST(DefaultExecutionStages, DuplicateExportCanRebindToSeparateDestinations) {
    const auto dtype = core::dtype::kFloat32;
    Builder    builder("repeated_exports");
    builder.AddInput("x", { 7 }, dtype);
    for (const std::string name : { "a", "b" }) {
        builder.AddOutput(name, { 7 }, dtype);
        builder.AddNode(name + "_view", "Identity", { "x" }, { name });
    }
    Buffer       x(dtype, { 7 }), a(dtype, { 7 }), b(dtype, { 7 });
    auto         executor = CompileGraph(builder.Build(),
                                         {
                                     { "x", &x }
    },
                                         {});
    const auto & native   = dynamic_cast<const operator_impl::SpineDefaultGraphExecutor &>(*executor);
    // A graph input alone is not a common producer operation.
    ASSERT_EQ(native.ExecutionStages().size(), 2u);
    for (auto * target : { &a, &b, &a }) {
        for (int64_t i = 0; i < x.Count(); ++i) {
            x.Set(i, i + (target == &a ? 10 : 20));
        }
        executor->BindOutputs({ &a.view, &target->view });
        ASSERT_TRUE(executor->Predict().ok());
        for (int64_t i = 0; i < x.Count(); ++i) {
            EXPECT_EQ(a.Get(i), x.Get(i));
            EXPECT_EQ(target->Get(i), x.Get(i));
        }
    }
    auto overlap = a.view;
    overlap.data = static_cast<float *>(a.view.data) + 1;
    executor->BindOutputs({ &a.view, &overlap });
    EXPECT_THROW((void) executor->Predict(), std::exception);
}

TEST(DefaultTensorLayoutPlan, SequentialItemsShareOneExternalWorkspace) {
    const auto dtype = core::dtype::kFloat32;
    const Dims shape{ 2, 3 };
    Builder    builder("shared_softmax_workspace");
    builder.AddInput("x", shape, dtype);
    builder.AddTensor("mid", shape, dtype);
    builder.AddOutput("y", shape, dtype);
    auto & first = builder.AddNode("rows", "Softmax", { "x" }, { "mid" });
    first.SetSinceVersion(13);
    first.AddAttribute("axis", 1);
    auto & second = builder.AddNode("columns", "Softmax", { "mid" }, { "y" });
    second.SetSinceVersion(13);
    second.AddAttribute("axis", 0);

    Buffer x(dtype, shape), y(dtype, shape);
    for (int64_t i = 0; i < x.Count(); ++i) {
        x.Set(i, 0);
    }
    auto executor = CompileGraph(builder.Build(),
                                 {
                                     { "x", &x }
    },
                                 {});
    ASSERT_NE(executor, nullptr);
    const auto & native = dynamic_cast<const operator_impl::SpineDefaultGraphExecutor &>(*executor);
    ASSERT_EQ(native.ExecutionStages().size(), 2u);
    size_t sum = 0, maximum = 0;
    size_t scratch_users = 0;
    for (size_t i = 0; i < native.OperatorCount(); ++i) {
        const auto bytes = utils::ceil_align<size_t>(native.OperatorAt(i).WorkspaceBytes(), SPINE_CACHE_LINE);
        if (bytes) {
            ++scratch_users;
            sum += bytes;
            maximum = std::max(bytes, maximum);
        }
    }
    EXPECT_EQ(scratch_users, 2u);
    EXPECT_LT(maximum, sum);
    EXPECT_EQ(native.WorkspaceBytes(), maximum);
    executor->BindOutputs({ &y.view });
    ASSERT_TRUE(executor->Predict().ok());
    for (int64_t i = 0; i < y.Count(); ++i) {
        EXPECT_NEAR(y.Get(i), .5, 1e-5);
    }
}

TEST(DefaultTensorLayoutPlan, ConcatPlacesProducersInReboundOutputWithDynamicRows) {
    Builder builder("concat_direct_destinations");
    builder.AddInput("a", { -1, 2 }, core::dtype::kFloat32);
    builder.AddInput("b", { -1, 3 }, core::dtype::kFloat32);
    builder.AddTensor("u", { -1, 2 }, core::dtype::kFloat32);
    builder.AddTensor("v", { -1, 3 }, core::dtype::kFloat32);
    builder.AddOutput("y", { -1, 5 }, core::dtype::kFloat32);
    builder.AddNode("relu", "Relu", { "a" }, { "u" });
    builder.AddNode("neg", "Neg", { "b" }, { "v" });
    builder.AddNode("concat", "Concat", { "u", "v" }, { "y" }).AddAttribute("axis", -1);
    Buffer       a(core::dtype::kFloat32, { 2, 2 }), b(core::dtype::kFloat32, { 2, 3 });
    auto         executor = CompileGraph(builder.Build(),
                                         {
                                     { "a", &a },
                                     { "b", &b }
    },
                                         {});
    const auto & item     = FindItem(*executor, "pd_op.concat");
    const auto & native   = dynamic_cast<const operator_impl::SpineDefaultGraphExecutor &>(*executor);
    // The two producers share only a Concat successor and its storage.
    ASSERT_EQ(native.ExecutionStages().size(), 2u);
    EXPECT_EQ(native.ExecutionStages()[0].size(), 1u);
    EXPECT_EQ(native.ExecutionStages()[1].size(), 1u);
    const auto * stable = &item.GetInput(0);
    for (int64_t rows : { 2, 2, 3, 2 }) {
        Buffer x(core::dtype::kFloat32, { rows, 2 }), z(core::dtype::kFloat32, { rows, 3 }),
            y(core::dtype::kFloat32, { rows, 5 });
        for (int64_t i = 0; i < x.Count(); ++i) {
            x.Set(i, i - 2);
        }
        for (int64_t i = 0; i < z.Count(); ++i) {
            z.Set(i, i + 1);
        }
        executor->BindInputs({ &x.view, &z.view });
        executor->PrepareForRun();
        executor->BindOutputs({ &y.view });
        ASSERT_TRUE(executor->Predict().ok());
        EXPECT_EQ(&item.GetInput(0), stable);
        EXPECT_EQ(item.GetInput(0).data, y.view.data);
        EXPECT_EQ(item.GetInput(1).data, static_cast<uint8_t *>(y.view.data) + 2 * sizeof(float));
        EXPECT_EQ(item.GetInput(0).strides[0], 5);
        for (int64_t r = 0; r < rows; ++r) {
            for (int64_t c = 0; c < 2; ++c) {
                EXPECT_EQ(y.Get(r * 5 + c), std::max(0., x.Get(r * 2 + c)));
            }
            for (int64_t c = 0; c < 3; ++c) {
                EXPECT_EQ(y.Get(r * 5 + 2 + c), -z.Get(r * 3 + c));
            }
        }
        y.ExpectGuards();
    }
}

TEST(DefaultTensorLayoutPlan, BatchSplitUsesOffsetViews) {
    Builder builder("split_batch_views");
    builder.AddInput("x", { 3, 4 }, core::dtype::kFloat32);
    builder.AddTensor("a", { 1, 4 }, core::dtype::kFloat32);
    builder.AddTensor("b", { 2, 4 }, core::dtype::kFloat32);
    builder.AddOutput("y", { 1, 4 }, core::dtype::kFloat32);
    builder.AddOutput("z", { 2, 4 }, core::dtype::kFloat32);
    auto & split = builder.AddNode("split", "Split", { "x" }, { "a", "b" });
    split.AddAttribute("axis", -2);
    split.AddAttribute("split", Dims{ 1, 2 });
    builder.AddNode("relu", "Relu", { "a" }, { "y" });
    builder.AddNode("neg", "Neg", { "b" }, { "z" });
    Buffer x(core::dtype::kFloat32, { 3, 4 }), y(core::dtype::kFloat32, { 1, 4 }), z(core::dtype::kFloat32, { 2, 4 });
    for (int64_t i = 0; i < x.Count(); ++i) {
        x.Set(i, i - 3);
    }
    auto executor = CompileGraph(builder.Build(),
                                 {
                                     { "x", &x }
    },
                                 {});
    executor->BindOutputs({ &y.view, &z.view });
    ASSERT_TRUE(executor->Predict().ok());
    const auto & item = FindItem(*executor, "pd_op.split");
    EXPECT_EQ(item.GetOutput(0).data, x.view.data);
    EXPECT_EQ(item.GetOutput(1).data, static_cast<uint8_t *>(x.view.data) + 4 * sizeof(float));
    for (int64_t i = 0; i < y.Count(); ++i) {
        EXPECT_EQ(y.Get(i), std::max(0., x.Get(i)));
    }
    for (int64_t i = 0; i < z.Count(); ++i) {
        EXPECT_EQ(z.Get(i), -x.Get(i + 4));
    }
}

TEST(DefaultTensorLayoutPlan, ConcatSiblingReadWriteUsesLogicalRegionsRatherThanEnclosingSpans) {
    for (const bool copy : { false, true }) {
        SCOPED_TRACE(copy);

        Builder builder("concat_sibling_dependency");
        builder.AddInput("x", { 3, 3 }, core::dtype::kFloat32);
        builder.AddTensor("a", { 3, 3 }, core::dtype::kFloat32);
        builder.AddTensor("b", { 3, 3 }, core::dtype::kFloat32);
        builder.AddOutput("y", { 3, 6 }, core::dtype::kFloat32);
        builder.AddNode("relu", "Relu", { "x" }, { "a" });
        auto & consumer = builder.AddNode("consume", copy ? "ReduceMean" : "Neg", { "a" }, { "b" });
        if (copy) {
            consumer.AddAttribute("noop_with_empty_axes", 1);
        }
        builder.AddNode("concat", "Concat", { "a", "b" }, { "y" }).AddAttribute("axis", 1);
        Buffer x(core::dtype::kFloat32, { 3, 3 }), y(core::dtype::kFloat32, { 3, 6 });
        for (int64_t i = 0; i < x.Count(); ++i) {
            x.Set(i, i - 3);
        }
        auto executor = CompileGraph(builder.Build(),
                                     {
                                         { "x", &x }
        },
                                     {});
        executor->BindOutputs({ &y.view });
        ASSERT_TRUE(executor->Predict().ok());
        const auto & concat = FindItem(*executor, "pd_op.concat");
        EXPECT_EQ(concat.GetInput(0).data, y.view.data);
        EXPECT_EQ(concat.GetInput(1).data, static_cast<uint8_t *>(y.view.data) + 3 * sizeof(float));
        for (int64_t r = 0; r < 3; ++r) {
            for (int64_t c = 0; c < 3; ++c) {
                EXPECT_EQ(y.Get(r * 6 + c), std::max(0., x.Get(r * 3 + c)));
                EXPECT_EQ(y.Get(r * 6 + 3 + c), (copy ? 1 : -1) * std::max(0., x.Get(r * 3 + c)));
            }
        }
        y.ExpectGuards();
    }
}

TEST(DefaultTensorLayoutPlan, CallerOwnedSplitOutputsKeepCopies) {
    for (const int axis : { 0, 1, 2 }) {
        Dims shape{ 2, 2, 2 }, part = shape;
        part[axis] = 1;
        Builder builder("split_copy_boundaries");
        builder.AddInput("x", shape, core::dtype::kFloat32);
        builder.AddOutput("a", part, core::dtype::kFloat32);
        builder.AddOutput("b", part, core::dtype::kFloat32);
        auto & split = builder.AddNode("split", "Split", { "x" }, { "a", "b" });
        split.AddAttribute("axis", axis);
        split.AddAttribute("split", Dims{ 1, 1 });
        Buffer x(core::dtype::kFloat32, shape), a(core::dtype::kFloat32, part), b(core::dtype::kFloat32, part);
        for (int64_t i = 0; i < x.Count(); ++i) {
            x.Set(i, i + 1);
        }
        auto executor = CompileGraph(builder.Build(),
                                     {
                                         { "x", &x }
        },
                                     {});
        executor->BindOutputs({ &a.view, &b.view });
        ASSERT_TRUE(executor->Predict().ok());
        const auto & item = FindItem(*executor, "pd_op.split");
        // The shared frontend may already materialize output Copy operations;
        // their distinct caller destinations remain authoritative even if the
        // internal Split itself can share its source.
        EXPECT_NE(item.GetOutput(0).data, a.view.data);
        EXPECT_NE(item.GetOutput(1).data, b.view.data);
        const int64_t inner = axis == 0 ? 4 : axis == 1 ? 2 : 1;
        for (int64_t i = 0; i < a.Count(); ++i) {
            EXPECT_EQ(a.Get(i), x.Get(i / inner * 2 * inner + i % inner));
            EXPECT_EQ(b.Get(i), x.Get(i / inner * 2 * inner + inner + i % inner));
        }
    }
}

TEST(DefaultTensorLayoutPlan, RepeatedInternalConcatOperandKeepsCopies) {
    Builder builder("concat_fixed_input");
    builder.AddInput("x", { 2, 3 }, core::dtype::kFloat32);
    builder.AddOutput("y", { 2, 6 }, core::dtype::kFloat32);
    builder.AddTensor("u", { 2, 3 }, core::dtype::kFloat32);
    builder.AddNode("relu", "Relu", { "x" }, { "u" });
    builder.AddNode("concat", "Concat", { "u", "u" }, { "y" }).AddAttribute("axis", -1);
    Buffer x(core::dtype::kFloat32, { 2, 3 }), y(core::dtype::kFloat32, { 2, 6 });
    for (int64_t i = 0; i < x.Count(); ++i) {
        x.Set(i, i + 1);
    }
    auto executor = CompileGraph(builder.Build(),
                                 {
                                     { "x", &x }
    },
                                 {});
    executor->BindOutputs({ &y.view });
    ASSERT_TRUE(executor->Predict().ok());
    const auto & item = FindItem(*executor, "pd_op.concat");
    EXPECT_EQ(item.GetInput(0).data, item.GetInput(1).data);
    EXPECT_NE(item.GetInput(0).data, y.view.data);
    for (int64_t i = 0; i < y.Count(); ++i) {
        EXPECT_EQ(y.Get(i), x.Get(i / 6 * 3 + i % 3));
    }
}

TEST(DefaultTensorLayoutPlan, SplitGroupLivesThroughLastSiblingReader) {
    Builder builder("split_lifetime_union");
    builder.AddInput("x", { 3, 6 }, core::dtype::kFloat32);
    builder.AddTensor("u", { 3, 6 }, core::dtype::kFloat32);
    builder.AddTensor("a", { 3, 3 }, core::dtype::kFloat32);
    builder.AddTensor("b", { 3, 3 }, core::dtype::kFloat32);
    builder.AddTensor("n", { 3, 3 }, core::dtype::kFloat32);
    builder.AddOutput("y", { 3, 3 }, core::dtype::kFloat32);
    builder.AddNode("relu", "Relu", { "x" }, { "u" });
    auto & split = builder.AddNode("split", "Split", { "u" }, { "a", "b" });
    split.AddAttribute("axis", -1);
    split.AddAttribute("split", Dims{ 3, 3 });
    builder.AddNode("neg", "Neg", { "a" }, { "n" });
    builder.AddNode("sub", "Sub", { "n", "b" }, { "y" });
    Buffer x(core::dtype::kFloat32, { 3, 6 }), y(core::dtype::kFloat32, { 3, 3 });
    for (int64_t i = 0; i < x.Count(); ++i) {
        x.Set(i, i - 4);
    }
    auto executor = CompileGraph(builder.Build(),
                                 {
                                     { "x", &x }
    },
                                 {});
    executor->BindOutputs({ &y.view });
    ASSERT_TRUE(executor->Predict().ok());
    const auto & split_item = FindItem(*executor, "pd_op.split");
    EXPECT_EQ(split_item.GetInput(0).data, split_item.GetOutput(0).data);
    for (int64_t i = 0; i < y.Count(); ++i) {
        EXPECT_EQ(y.Get(i), -std::max(0., x.Get(i / 3 * 6 + i % 3)) - std::max(0., x.Get(i / 3 * 6 + 3 + i % 3)));
    }
}

TEST(DefaultTensorLayoutPlan, InternalMiddleAxisSplitRetainsMaterializedStorage) {
    Builder builder("middle_axis_split");
    builder.AddInput("x", { 2, 4, 3 }, core::dtype::kFloat32);
    builder.AddTensor("a", { 2, 2, 3 }, core::dtype::kFloat32);
    builder.AddTensor("b", { 2, 2, 3 }, core::dtype::kFloat32);
    builder.AddOutput("y", { 2, 2, 3 }, core::dtype::kFloat32);
    auto & split = builder.AddNode("split", "Split", { "x" }, { "a", "b" });
    split.AddAttribute("axis", 1);
    split.AddAttribute("split", Dims{ 2, 2 });
    builder.AddNode("sub", "Sub", { "a", "b" }, { "y" });
    Buffer x(core::dtype::kFloat32, { 2, 4, 3 }), y(core::dtype::kFloat32, { 2, 2, 3 });
    for (int64_t i = 0; i < x.Count(); ++i) {
        x.Set(i, i);
    }
    auto executor = CompileGraph(builder.Build(),
                                 {
                                     { "x", &x }
    },
                                 {});
    executor->BindOutputs({ &y.view });
    ASSERT_TRUE(executor->Predict().ok());
    const auto & item = FindItem(*executor, "pd_op.split");
    EXPECT_NE(item.GetOutput(0).data, x.view.data);
    EXPECT_EQ(item.GetOutput(0).strides[0], 6);
    for (int64_t i = 0; i < y.Count(); ++i) {
        EXPECT_EQ(y.Get(i), -6);
    }
}

TEST(DefaultTensorLayoutPlan, SplitCanAliasReadOnlyConvAddResidual) {
    const Dims whole{ 1, 1, 2, 6 }, half{ 1, 1, 2, 3 }, weights{ 3, 3, 1, 1 };
    Builder    builder("split_old_version_protection");
    builder.AddInput("x", whole, core::dtype::kFloat32);
    builder.AddInput("c", half, core::dtype::kInt8);
    builder.AddInitializer("w", weights, core::dtype::kInt8);
    builder.AddInitializer("bias", { 3 }, core::dtype::kFloat32);
    builder.AddInitializer("s", {}, core::dtype::kFloat32);
    builder.AddInitializer("z", {}, core::dtype::kInt8);
    builder.AddTensor("u", whole, core::dtype::kInt8);
    for (const auto * name : { "a", "b", "cq" }) {
        builder.AddTensor(name, half, core::dtype::kInt8);
    }
    for (const auto * name : { "cd", "conv", "conv_decoded", "ad", "sum" }) {
        builder.AddTensor(name, half, core::dtype::kFloat32);
    }
    builder.AddTensor("wd", weights, core::dtype::kFloat32);
    builder.AddTensor("ud", whole, core::dtype::kFloat32);
    builder.AddOutput("y", half, core::dtype::kInt8);
    builder.AddOutput("old", whole, core::dtype::kFloat32);
    builder.AddNode("quantize", "QuantizeLinear", { "x", "s", "z" }, { "u" });
    auto & split = builder.AddNode("split", "Split", { "u" }, { "a", "b" });
    split.AddAttribute("axis", -1);
    split.AddAttribute("split", Dims{ 3, 3 });
    builder.AddNode("cdq", "DequantizeLinear", { "c", "s", "z" }, { "cd" });
    builder.AddNode("wdq", "DequantizeLinear", { "w", "s", "z" }, { "wd" });
    auto & conv     = builder.AddNode("conv", "Conv", { "cd", "wd", "bias" }, { "conv" });
    conv.OpDomain() = framework::kMSInternalNHWCDomain;
    conv.AddAttribute("kernel_shape", Dims{ 1, 1 });
    builder.AddNode("cq", "QuantizeLinear", { "conv", "s", "z" }, { "cq" });
    builder.AddNode("cdq2", "DequantizeLinear", { "cq", "s", "z" }, { "conv_decoded" });
    builder.AddNode("adq", "DequantizeLinear", { "a", "s", "z" }, { "ad" });
    builder.AddNode("add", "Add", { "conv_decoded", "ad" }, { "sum" });
    builder.AddNode("yq", "QuantizeLinear", { "sum", "s", "z" }, { "y" });
    builder.AddNode("udq", "DequantizeLinear", { "u", "s", "z" }, { "ud" });
    builder.AddNode("old_reader", "Neg", { "ud" }, { "old" });
    Buffer x(core::dtype::kFloat32, whole), c(core::dtype::kInt8, half), w(core::dtype::kInt8, weights),
        bias(core::dtype::kFloat32, { 3 });
    Buffer scale(core::dtype::kFloat32, {}), zero(core::dtype::kInt8, {}), y(core::dtype::kInt8, half),
        old(core::dtype::kFloat32, whole);
    for (int64_t i = 0; i < x.Count(); ++i) {
        x.Set(i, i + 1);
    }
    for (int64_t i = 0; i < c.Count(); ++i) {
        c.Set(i, i + 1);
    }
    for (int64_t i = 0; i < w.Count(); ++i) {
        w.Set(i, 1);
    }
    for (int64_t i = 0; i < bias.Count(); ++i) {
        bias.Set(i, 0);
    }
    scale.Set(0, 1);
    zero.Set(0, 0);
    auto                          executor = CompileGraph(builder.Build(),
                                                          {
                                     { "x", &x },
                                     { "c", &c }
    },
                                                          { { "w", &w }, { "bias", &bias }, { "s", &scale }, { "z", &zero } });
    std::vector<const DLTensor *> outputs;
    for (const auto & name : executor->GetOrderedOutputs()) {
        outputs.push_back(name == "y" ? &y.view : &old.view);
    }
    executor->BindOutputs(outputs);
    ASSERT_TRUE(executor->Predict().ok());
    const auto & item   = FindItem(*executor, "pd_op.split");
    const auto & fused  = FindItem(*executor, "pd_op.conv2d_im2col_mmt4d_with_binary");
    // ConvAdd reads a Split result, the other branch reads the original
    // quantization. They share storage, but have different direct producers.
    const auto & native = dynamic_cast<const operator_impl::SpineDefaultGraphExecutor &>(*executor);
    const auto & stages = native.ExecutionStages();
    for (const auto & stage : stages) {
        ASSERT_EQ(stage.size(), 1u);
        EXPECT_NE(&native.OperatorAt(stage.front()), &item);
    }
    EXPECT_NE(fused.GetInput(9).data, fused.GetOutput(0).data);
    EXPECT_EQ(item.GetOutput(0).data, item.GetInput(0).data);
    EXPECT_EQ(fused.GetInput(9).strides[2], 6);
    EXPECT_EQ(fused.GetOutput(0).strides[2], 3);
    for (int64_t i = 0; i < old.Count(); ++i) {
        EXPECT_EQ(old.Get(i), -x.Get(i));
    }
    for (int64_t i = 0; i < y.Count(); ++i) {
        EXPECT_EQ(y.Get(i), c.Get(i / 3 * 3) + c.Get(i / 3 * 3 + 1) + c.Get(i / 3 * 3 + 2) + x.Get(i / 3 * 6 + i % 3));
    }
}

int64_t BroadcastIndex(int64_t flat, const Dims & output, const Dims & input) {
    int64_t index = 0, stride = 1;
    for (size_t axis = output.size(); axis-- > 0;) {
        const auto coordinate = flat % output[axis];
        flat /= output[axis];
        index += (input[axis] == 1 ? 0 : coordinate) * stride;
        stride *= input[axis];
    }
    return index;
}

TEST(DefaultInternalLayout, PitchedPointwiseChainKeepsCompactPortsAndIndependentReaders) {
    for (const auto dtype : { core::dtype::kFloat32, core::dtype::kFloat16 }) {
        for (const Dims shape : {
                 Dims{ 2, 5, 7 },
                 Dims{ 2, 3, 5, 7 },
                 Dims{ 2, 2, 3, 5, 7 }
        }) {
            SCOPED_TRACE(core::DTypeName(dtype));
            SCOPED_TRACE(shape.size());
            Dims rhs_shape(shape.size(), 1);
            rhs_shape[1] = shape[1];
            if (shape.size() == 4) {
                rhs_shape.back() = shape.back();
            }
            Buffer   input(dtype, shape), rhs(dtype, rhs_shape), output(dtype, shape), other(dtype, shape);
            Buffer   a(dtype, shape), b(dtype, rhs_shape), u(dtype, shape), y(dtype, shape);
            PirItems ops;
            std::vector<std::unique_ptr<Item>> items;
            items.push_back(ops.Wire("pd_op.copy", { &input.view }, { &a.view }));
            items.push_back(ops.Wire("pd_op.copy", { &rhs.view }, { &b.view }));
            items.push_back(ops.Wire("pd_op.relu", { &a.view }, { &u.view }));
            items.push_back(ops.Wire("pd_op.subtract", { &u.view, &b.view }, { &y.view }));
            items.push_back(ops.Wire("pd_op.add", { &a.view, &u.view }, { &other.view }));
            items.push_back(ops.Wire("pd_op.copy", { &y.view }, { &output.view }));
            const auto options = Options();
            for (int frame = 0; frame < 5; ++frame) {
                SCOPED_TRACE(frame);
                // Only internal values change layout. First/last frames also
                // cover the compact fast path using the same items/memrefs.
                a.Reset(frame == 1 || frame == 2 ? 2 : frame == 3 ? 5 : 0);
                b.Reset(frame == 2 || frame == 3 ? 7 : 0);
                u.Reset(frame == 1 || frame == 3 ? 11 : 0);
                y.Reset(frame == 2 || frame == 3 ? 13 : 0);
                output.Reset(0);
                other.Reset(0);
                for (int64_t i = 0; i < input.Count(); ++i) {
                    input.Set(i, ((i * 7 + frame) % 29 - 14) / 8.0);
                }
                for (int64_t i = 0; i < rhs.Count(); ++i) {
                    rhs.Set(i, ((i * 3 + frame) % 9 - 4) / 4.0);
                }
                const auto before = input.Snapshot(), rhs_before = rhs.Snapshot();
                RunItems(items, options, frame == 0);
                for (int64_t i = 0; i < output.Count(); ++i) {
                    const double x = input.Get(i), relu = std::max(x, 0.0);
                    EXPECT_EQ(output.Get(i), relu - rhs.Get(BroadcastIndex(i, shape, rhs_shape))) << i;
                    EXPECT_EQ(other.Get(i), x + relu) << i;
                }
                input.ExpectUnchanged(before);
                rhs.ExpectUnchanged(rhs_before);
                for (const auto * buffer : { &a, &b, &u, &y, &output, &other }) {
                    buffer->ExpectGuards();
                }
            }
        }
    }
}

TEST(DefaultInternalLayout, PitchedPerAxisQuantizeDequantizeKeepsSeparateStorageWidths) {
    const Dims shape{ 2, 5, 7 };
    for (const auto dtype : { core::dtype::kFloat32, core::dtype::kFloat16 }) {
        for (const auto integer : { core::dtype::kInt8, core::dtype::kUInt8 }) {
            for (const int axis : { -1, 1 }) {
                SCOPED_TRACE(core::DTypeName(dtype));
                SCOPED_TRACE(core::DTypeName(integer));
                SCOPED_TRACE(axis);
                const int64_t channels = shape[axis < 0 ? 2 : 1];
                Buffer        input(dtype, shape), output(dtype, shape), x(dtype, shape, 2);
                Buffer        q(integer, shape, 5), dq(dtype, shape, 11);
                Buffer        scale(core::dtype::kFloat32, { channels }), zero(integer, { channels });
                for (int64_t i = 0; i < channels; ++i) {
                    scale.Set(i, .125 * (1 << (i % 3)));
                    zero.Set(i, integer == core::dtype::kUInt8 ? 127 : 3);
                }
                for (int64_t i = 0; i < input.Count(); ++i) {
                    input.Set(i, (i * 7 % 41 - 20) / 8.0);
                }
                PirItems                ops;
                const pir::AttributeMap axis_attr = {
                    { "axis", ops.builder.int64_attr(axis) }
                };
                std::vector<std::unique_ptr<Item>> items;
                items.push_back(ops.Wire("pd_op.copy", { &input.view }, { &x.view }));
                items.push_back(ops.Wire("pd_op.quantize_linear", { &x.view, &scale.view, &zero.view }, { &q.view },
                                         { 1, 2 }, axis_attr));
                items.push_back(ops.Wire("pd_op.dequantize_linear", { &q.view, &scale.view, &zero.view }, { &dq.view },
                                         { 1, 2 }, axis_attr));
                items.push_back(ops.Wire("pd_op.copy", { &dq.view }, { &output.view }));
                const auto before = input.Snapshot(), scale_before = scale.Snapshot(), zero_before = zero.Snapshot();
                RunItems(items, Options());
                for (int64_t i = 0; i < input.Count(); ++i) {
                    const auto   channel = axis == -1 ? i % channels : i / shape.back() % channels;
                    const double s = scale.Get(channel), z = zero.Get(channel);
                    const double code =
                        std::clamp(std::nearbyint(input.Get(i) / s) + z, integer == core::dtype::kUInt8 ? 0.0 : -128.0,
                                   integer == core::dtype::kUInt8 ? 255.0 : 127.0);
                    EXPECT_EQ(q.Get(i), code);
                    EXPECT_EQ(output.Get(i), (code - z) * s);
                }
                input.ExpectUnchanged(before);
                scale.ExpectUnchanged(scale_before);
                zero.ExpectUnchanged(zero_before);
                for (const auto * buffer : { &x, &q, &dq, &output }) {
                    buffer->ExpectGuards();
                }
            }
        }
    }
}

TEST(DefaultInternalLayout, PitchedRequantizeRetainsFlatArithmeticAcrossScratchBudgets) {
    const Dims shape{ 2, 19, 17 };
    for (const auto dtype : { core::dtype::kInt8, core::dtype::kUInt8 }) {
        Buffer input(dtype, shape), pitched(dtype, shape, 3), expected(dtype, shape), actual(dtype, shape, 7);
        Buffer xs(core::dtype::kFloat32, {}), xz(dtype, {}), ys(core::dtype::kFloat32, {}), yz(dtype, {});
        xs.Set(0, .1234567);
        ys.Set(0, .0876543);
        xz.Set(0, 17);
        yz.Set(0, dtype == core::dtype::kInt8 ? -23 : 23);
        for (int64_t i = 0; i < input.Count(); ++i) {
            const auto value = dtype == core::dtype::kUInt8 ? i % 256 : i % 256 - 128;
            input.Set(i, value);
            pitched.Set(i, value);
        }
        PirItems ops;
        auto reference = ops.Wire("pd_op.requantize_linear", { &input.view, &xs.view, &xz.view, &ys.view, &yz.view },
                                  { &expected.view }, { 1, 2, 3, 4 });
        auto item      = ops.Wire("pd_op.requantize_linear", { &pitched.view, &xs.view, &xz.view, &ys.view, &yz.view },
                                  { &actual.view }, { 1, 2, 3, 4 });
        auto options   = Options();
        const auto reference_inputs = Specs(reference->GetInputs());
        const auto reference_output = Spec(&expected.view);
        auto       oracle =
            operator_impl::CreateRequantizationDispatch(*reference, reference_inputs, reference_output, options);
        oracle->ReDispatch(*reference, reference_inputs, reference_output, options);
        RunDispatch(*oracle, reference->GetInputs(), expected, options);
        // This ratio/zero-point pair distinguishes signed RVV's FP16 four-row
        // mode from its original FP32 single-row mode. Compare against that
        // same architecture's compact flat call, not a different scalar formula.
        const auto inputs   = Specs(item->GetInputs());
        const auto output   = Spec(&actual.view);
        auto       dispatch = operator_impl::CreateRequantizationDispatch(*item, inputs, output, options);
        for (size_t budget : { size_t(0), size_t(128), size_t(4096) }) {
            SCOPED_TRACE(budget);
            options.shared_mem_bytes = budget;
            dispatch->ReDispatch(*item, inputs, output, options);
            RunDispatch(*dispatch, item->GetInputs(), actual, options);
            for (int64_t i = 0; i < actual.Count(); ++i) {
                ASSERT_EQ(actual.Get(i), expected.Get(i)) << i;
            }
            pitched.ExpectGuards();
            actual.ExpectGuards();
        }
    }
}

TEST(DefaultInternalLayout, PitchedPermuteExpandFillsChannelsWithoutTouchingPixelHoles) {
    Buffer input(core::dtype::kInt8, { 1, 1, 1, 2 }), fill(core::dtype::kInt8, { 1 });
    Buffer internal(core::dtype::kInt8, { 1, 1, 2, 4 }, 2), output(core::dtype::kInt8, { 1, 1, 2, 4 });
    input.Set(0, 11);
    input.Set(1, -13);
    fill.Set(0, -7);
    PirItems                           ops;
    std::vector<std::unique_ptr<Item>> items;
    const pir::AttributeMap            attrs{
                   { "from",          ops.builder.int64_attr(1) },
                   { "to",            ops.builder.int64_attr(3) },
                   { "channel_align", ops.builder.int64_attr(4) },
                   { "paddings",      ops.Ints({ 0, 0, 0, 0 })  }
    };
    items.push_back(
        ops.Wire("pd_op.permute_expand_single_axis", { &input.view, &fill.view }, { &internal.view }, { 1 }, attrs));
    items.push_back(ops.Wire("pd_op.copy", { &internal.view }, { &output.view }));
    RunItems(items, Options());
    for (int64_t i = 0; i < output.Count(); ++i) {
        EXPECT_EQ(output.Get(i), i % 4 == 0 ? input.Get(i / 4) : -7);
    }
    internal.ExpectGuards();
    output.ExpectGuards();
}

TEST(DefaultInternalLayout, PitchedWhereUsesIndependentBroadcastAndOutputPitches) {
    constexpr auto dtype = core::dtype::kInt32;
    Buffer         condition(core::dtype::kBool, { 2, 1, 5 }, 2), x(dtype, { 2, 3, 1 }, 3), y(dtype, { 3, 5 }, 5);
    Buffer         output(dtype, { 2, 3, 5 }, 7);
    for (int64_t i = 0; i < condition.Count(); ++i) {
        condition.Set(i, i % 3 == 1);
    }
    for (int64_t i = 0; i < x.Count(); ++i) {
        x.Set(i, 100 + i);
    }
    for (int64_t i = 0; i < y.Count(); ++i) {
        y.Set(i, -100 - i);
    }

    PirItems                           ops;
    std::vector<std::unique_ptr<Item>> items;
    items.push_back(ops.Wire("pd_op.where", { &condition.view, &x.view, &y.view }, { &output.view }));
    RunItems(items, Options(4));

    const auto width = output.Shape().back();
    const auto plane = y.Count();
    for (int64_t i = 0; i < output.Count(); ++i) {
        const auto mask_index = (i / plane) * width + i % width;
        EXPECT_EQ(output.Get(i), condition.Get(mask_index) ? x.Get(i / width) : y.Get(i % plane));
    }
    output.ExpectGuards();
}

TEST(DefaultInternalLayout, WhereRedispatchRejectsSameWidthTypeChanges) {
    constexpr auto dtype         = core::dtype::kInt32;
    constexpr auto changed_dtype = core::dtype::kFloat32;
    const Dims     shape{ 2 };
    Buffer         condition(core::dtype::kBool, shape), x(dtype, shape), y(dtype, shape), output(dtype, shape);
    Buffer changed_x(changed_dtype, shape), changed_y(changed_dtype, shape), changed_output(changed_dtype, shape);

    PirItems   ops;
    auto       item    = ops.Wire("pd_op.where", { &condition.view, &x.view, &y.view }, { &output.view });
    const auto options = Options();
    item->KernelDispatch(options);

    item->GetInputs()[1]  = &changed_x.view;
    item->GetInputs()[2]  = &changed_y.view;
    item->GetOutputs()[0] = &changed_output.view;
    EXPECT_THROW(item->KernelReDispatch(options), std::runtime_error);
}

TEST(DefaultInternalLayout, NarrowUnaryStagesDenseInputThroughWorkerScratch) {
    auto                   options = Options(1);
    const SpineArchInfoDef arch{ options.arch };
    if ((arch.fields.core_arch_id != SpineCoreArchID::CoreArchA60 || options.vector_bits != 256) &&
        (arch.fields.core_arch_id != SpineCoreArchID::CoreArchA100 || options.vector_bits != 1024)) {
        GTEST_SKIP() << "Unary scratch staging is specific to K1 and K3";
    }
    std::vector<SpineCoreInfo> cores;
    const bool                 native =
        SpineCoreInfo::GetSpineCoreInfo(cores) && std::any_of(cores.begin(), cores.end(), [](const auto & core) {
            const auto id = core.arch_info.fields.core_arch_id;
            return id == SpineCoreArchID::CoreArchX60 || id == SpineCoreArchID::CoreArchA60 ||
                   id == SpineCoreArchID::CoreArchA100;
        });
    for (const auto dtype : { core::dtype::kFloat16, core::dtype::kFloat32, core::dtype::kInt8 }) {
        const auto bytes = core::DTypeBytes(dtype);
        const auto limit = options.vector_bits / 8 / bytes;
        for (const auto columns : { limit, limit + 1 }) {
            SCOPED_TRACE(columns);
            const Dims shape{ 25, columns };
            Buffer     input(dtype, shape), actual(dtype, shape, 5), expected(dtype, shape, 5);
            Buffer     in_scale(core::dtype::kFloat32, {}), out_scale(core::dtype::kFloat32, {});
            Buffer     in_zero(core::dtype::kInt8, {}), out_zero(core::dtype::kInt8, {});
            in_scale.Set(0, .0758f);
            out_scale.Set(0, .1256f);
            in_zero.Set(0, -3);
            out_zero.Set(0, 5);
            for (int64_t i = 0; i < input.Count(); ++i) {
                const auto value = (i * 13) % 256 - 128;
                input.Set(i, dtype == core::dtype::kInt8 ? value : value / 16.0);
            }
            PirItems   ops;
            const bool quantized = dtype == core::dtype::kInt8;
            auto       item      = quantized ?
                                       ops.Wire("pd_op.swish",
                                                { &input.view, &in_scale.view, &in_zero.view, &out_scale.view, &out_zero.view },
                                                { &actual.view }, { 1, 2, 3, 4 }) :
                                       ops.Wire("pd_op.swish", { &input.view }, { &actual.view });
            const auto make_dispatch =
                quantized ? operator_impl::CreateUnaryInt8Dispatch : operator_impl::CreateUnaryDispatch;
            // Selecting without a scratch budget must still allow staging at bind time.
            options.shared_mem_bytes = 0;
            const auto specs         = Specs(item->GetInputs());
            const auto output        = Spec(&actual.view);
            auto       dispatch      = make_dispatch(*item, specs, output, options);
            options.shared_mem_bytes = 3 * columns * bytes;
            dispatch->ReDispatch(*item, specs, output, options);
            ASSERT_EQ(dispatch->WorkspaceBytes(), 0u);
            const auto              before = input.Snapshot();
            std::vector<DLTensor *> reference{ &expected.view }, outputs{ &actual.view };
            bool                    staged = false;
            spert::Stream           stream(spert::default_backend(), 1);
            auto                    future = stream.launch(spert::Grid(1), [&](spert::Context * context) {
                dispatch->Run(item->GetInputs(), reference, nullptr, 0, 1, nullptr);
                const auto shared = context->shared_buffer();
                ASSERT_TRUE(shared);
                ASSERT_GE(shared.size, options.shared_mem_bytes);
                auto * scratch = static_cast<uint8_t *>(shared.data);
                std::fill_n(scratch, options.shared_mem_bytes, uint8_t{ 0xa5 });
                dispatch->Run(item->GetInputs(), outputs, nullptr, 0, 1, context);
                staged = std::any_of(scratch, scratch + options.shared_mem_bytes, [](uint8_t v) { return v != 0xa5; });
            });
            ASSERT_TRUE(future.valid());
            ASSERT_EQ(future.sync(), spert::Status::Ok);
            EXPECT_EQ(staged, native && columns == limit);
            for (int64_t i = 0; i < actual.Count(); ++i) {
                ASSERT_EQ(actual.Get(i), expected.Get(i)) << i;
            }
            actual.ExpectGuards();
            input.ExpectUnchanged(before);
        }
    }
}

TEST(DefaultInternalLayout, NarrowBinaryStagesOnlyPitchedOperandsAndResult) {
    auto                   options = Options(1);
    const SpineArchInfoDef arch{ options.arch };
    if ((arch.fields.core_arch_id != SpineCoreArchID::CoreArchA60 || options.vector_bits != 256) &&
        (arch.fields.core_arch_id != SpineCoreArchID::CoreArchA100 || options.vector_bits != 1024)) {
        GTEST_SKIP() << "Binary scratch staging is specific to K1 and K3";
    }
    std::vector<SpineCoreInfo> cores;
    if (!SpineCoreInfo::GetSpineCoreInfo(cores) || !std::any_of(cores.begin(), cores.end(), [](const auto & core) {
            const auto id = core.arch_info.fields.core_arch_id;
            return id == SpineCoreArchID::CoreArchX60 || id == SpineCoreArchID::CoreArchA60 ||
                   id == SpineCoreArchID::CoreArchA100;
        })) {
        GTEST_SKIP() << "Binary scratch staging requires a native K1 or K3";
    }
    for (const auto dtype : { core::dtype::kFloat16, core::dtype::kFloat32, core::dtype::kInt8 }) {
        const auto bytes = core::DTypeBytes(dtype);
        const auto limit = options.vector_bits / 8 / bytes;
        for (const auto columns : { limit, limit + 1 }) {
            SCOPED_TRACE(columns);
            const std::array<std::array<int64_t, 3>, 4> gaps{
                { { 0, 0, 7 }, { 5, 0, 7 }, { 0, 3, 0 }, { 5, 3, 7 } }
            };
            for (const auto & [lhs_gap, rhs_gap, out_gap] : gaps) {
                SCOPED_TRACE(::testing::Message() << lhs_gap << ',' << rhs_gap << ',' << out_gap);
                const Dims shape{ 25, columns };
                Buffer     lhs(dtype, shape, lhs_gap), rhs(dtype, shape, rhs_gap);
                Buffer     actual(dtype, shape, out_gap), reference(dtype, shape, out_gap);
                Buffer     scale(core::dtype::kFloat32, {}), zero(core::dtype::kInt8, {});
                scale.Set(0, .125);
                zero.Set(0, -3);
                for (int64_t i = 0; i < lhs.Count(); ++i) {
                    lhs.Set(i, (i * 13) % 256 - 128);
                    rhs.Set(i, (i * 29) % 193 - 96);
                }
                PirItems   ops;
                const bool quantized     = dtype == core::dtype::kInt8;
                auto       item          = quantized ? ops.Wire("pd_op.add",
                                                                { &lhs.view, &rhs.view, &scale.view, &zero.view, &scale.view,
                                                                  &zero.view, &scale.view, &zero.view },
                                                                { &actual.view }, { 2, 3, 4, 5, 6, 7 }) :
                                                       ops.Wire("pd_op.add", { &lhs.view, &rhs.view }, { &actual.view });
                options.shared_mem_bytes = 0;
                const auto specs         = Specs(item->GetInputs());
                const auto output        = Spec(&actual.view);
                auto       dispatch =
                    quantized ? operator_impl::CreateInt8BinaryDispatch(*item, specs, output, options) :
                                      operator_impl::CreateBinaryDispatch("pd_op.add", specs[0], specs[1], output, options);
                // Split the work into tiles and leave a singleton tail.
                options.shared_mem_bytes = 12 * columns * bytes;
                dispatch->ReDispatch(*item, specs, output, options);
                ASSERT_EQ(dispatch->WorkspaceBytes(), 0u);
                const auto              lhs_before = lhs.Snapshot();
                const auto              rhs_before = rhs.Snapshot();
                std::vector<DLTensor *> expected{ &reference.view }, outputs{ &actual.view };
                bool                    staged = false;
                spert::Stream           stream(spert::default_backend(), 1);
                auto                    future = stream.launch(spert::Grid(1), [&](spert::Context * context) {
                    dispatch->Run(item->GetInputs(), expected, nullptr, 0, 1, nullptr);
                    const auto shared = context->shared_buffer();
                    ASSERT_TRUE(shared);
                    constexpr size_t guard_bytes = 32;
                    ASSERT_GE(shared.size, options.shared_mem_bytes + guard_bytes);
                    auto * const scratch    = static_cast<uint8_t *>(shared.data);
                    auto * const budget_end = scratch + options.shared_mem_bytes;
                    std::fill(scratch, budget_end + guard_bytes, uint8_t{ 0xa5 });
                    dispatch->Run(item->GetInputs(), outputs, nullptr, 0, 1, context);
                    staged = std::any_of(scratch, budget_end, [](uint8_t v) { return v != 0xa5; });
                    EXPECT_TRUE(std::all_of(budget_end, budget_end + guard_bytes, [](uint8_t v) { return v == 0xa5; }));
                });
                ASSERT_TRUE(future.valid());
                ASSERT_EQ(future.sync(), spert::Status::Ok);
                EXPECT_EQ(staged, columns == limit);
                for (int64_t i = 0; i < actual.Count(); ++i) {
                    ASSERT_EQ(actual.Get(i), reference.Get(i)) << i;
                }
                actual.ExpectGuards();
                lhs.ExpectUnchanged(lhs_before);
                rhs.ExpectUnchanged(rhs_before);
            }
        }
    }
}

TEST(DefaultInternalLayout, PitchedInt8NativeAndFloatingBridgesKeepEachOperandMapping) {
    const Dims shape{ 2, 5, 7 }, rhs_shape{ 1, 5, 1 };
    for (const bool nonlinear : { false, true }) {
        SCOPED_TRACE(nonlinear);
        Buffer input(core::dtype::kInt8, shape), rhs(core::dtype::kInt8, rhs_shape), output(core::dtype::kInt8, shape);
        Buffer x(core::dtype::kInt8, shape, 2), r(core::dtype::kInt8, rhs_shape, 5), u(core::dtype::kInt8, shape, 7),
            y(core::dtype::kInt8, shape, 11);
        Buffer scale(core::dtype::kFloat32, {}), zero(core::dtype::kInt8, {});
        scale.Set(0, .125);
        zero.Set(0, 0);
        for (int64_t i = 0; i < input.Count(); ++i) {
            input.Set(i, nonlinear ? i % 9 + 4 : i % 17 - 8);
        }
        for (int64_t i = 0; i < rhs.Count(); ++i) {
            rhs.Set(i, nonlinear ? (i % 3 + 2) * 4 : i % 7 - 3);
        }
        PirItems                           ops;
        std::vector<std::unique_ptr<Item>> items;
        items.push_back(ops.Wire("pd_op.copy", { &input.view }, { &x.view }));
        items.push_back(ops.Wire("pd_op.copy", { &rhs.view }, { &r.view }));
        items.push_back(ops.Wire(nonlinear ? "pd_op.sin" : "pd_op.relu",
                                 { &x.view, &scale.view, &zero.view, &scale.view, &zero.view }, { &u.view },
                                 { 1, 2, 3, 4 }));
        items.push_back(
            ops.Wire(nonlinear ? "pd_op.pow" : "pd_op.add",
                     { &u.view, &r.view, &scale.view, &zero.view, &scale.view, &zero.view, &scale.view, &zero.view },
                     { &y.view }, { 2, 3, 4, 5, 6, 7 }));
        items.push_back(ops.Wire("pd_op.copy", { &y.view }, { &output.view }));
        RunItems(items, Options());
        for (int64_t i = 0; i < output.Count(); ++i) {
            const double expected_unary =
                nonlinear ? std::nearbyint(std::sin(input.Get(i) * .125) / .125) : std::max(input.Get(i), 0.0);
            EXPECT_NEAR(u.Get(i), expected_unary, nonlinear ? 1 : 0);
            const auto   right = rhs.Get(BroadcastIndex(i, shape, rhs_shape));
            // Use the stored unary result: this assertion isolates Binary's
            // independent physical mappings from Unary's existing rounding.
            const double expected =
                nonlinear ? std::nearbyint(std::pow(u.Get(i) * .125, right * .125) / .125) : u.Get(i) + right;
            EXPECT_NEAR(output.Get(i), std::clamp(expected, -128.0, 127.0), nonlinear ? 1 : 0);
        }
        for (const auto * buffer : { &x, &r, &u, &y, &output }) {
            buffer->ExpectGuards();
        }
    }
}

TEST(DefaultInternalLayout, PitchedCastKeepsIndependentByteWidths) {
    const Dims shape{ 2, 5, 7 };
    for (const auto & pair : std::vector<std::pair<DLDataType, DLDataType>>{
             { core::dtype::kFloat32, core::dtype::kFloat16 },
             { core::dtype::kFloat16, core::dtype::kFloat32 },
             { core::dtype::kInt64,   core::dtype::kFloat32 },
             { core::dtype::kInt32,   core::dtype::kInt64   },
             { core::dtype::kUInt8,   core::dtype::kInt32   }
    }) {
        SCOPED_TRACE(core::DTypeName(pair.first));
        SCOPED_TRACE(core::DTypeName(pair.second));
        Buffer input(pair.first, shape), x(pair.first, shape, 3), y(pair.second, shape, 11), output(pair.second, shape);
        for (int64_t i = 0; i < input.Count(); ++i) {
            input.Set(i, i % 31);
        }
        PirItems                           ops;
        std::vector<std::unique_ptr<Item>> items;
        items.push_back(ops.Wire("pd_op.copy", { &input.view }, { &x.view }));
        items.push_back(ops.Wire("pd_op.cast", { &x.view }, { &y.view }));
        items.push_back(ops.Wire("pd_op.copy", { &y.view }, { &output.view }));
        RunItems(items, Options());
        for (int64_t i = 0; i < output.Count(); ++i) {
            EXPECT_EQ(output.Get(i), input.Get(i));
        }
        x.ExpectGuards();
        y.ExpectGuards();
        output.ExpectGuards();
    }
}

using Dispatch = operator_impl::ComputeDispatch;
using SpecType = operator_impl::SpineTensorInfo;

std::unique_ptr<Dispatch> DenseDispatch(const Item &                               item,
                                        const std::vector<SpecType> &              inputs,
                                        const SpecType &                           output,
                                        const operator_impl::NativeKernelOptions & options) {
    using namespace operator_impl;
    const auto kind   = item.OpType();
    auto       create = CreateConvMmt4dDispatch;
    if (kind == "pd_op.matmul_mmt4d") {
        create = CreateMatmulMmt4dDispatch;
    } else if (kind == "pd_op.matmul_mmt4d_constant") {
        create = CreateMatmulMmt4dConstantDispatch;
    } else if (kind == "pd_op.conv1d_direct") {
        create = CreateConv1dDirectDispatch;
    } else if (kind == "pd_op.conv2d_direct") {
        create = CreateConv2dDirectDispatch;
    } else if (kind == "pd_op.conv2d_dw") {
        create = CreateAlgorithmDepthwiseDispatch;
    } else if (kind == "pd_op.conv2d_expand_im2col_mmt4d") {
        create = CreateConvExpandMmt4dDispatch;
    }
    auto dispatch = create(item, inputs, output, options);
    dispatch->ReDispatch(item, inputs, output, options);
    return dispatch;
}

const Item & DenseItem(const framework::SpineGraphExecutor & executor) {
    const auto & native = static_cast<const operator_impl::SpineDefaultGraphExecutor &>(executor);
    for (size_t i = 0; i < native.OperatorCount(); ++i) {
        const auto & item = native.OperatorAt(i);
        const auto   kind = item.OpType();
        if ((kind.find("pd_op.conv") == 0 && kind.find("pack_weight") == std::string::npos) ||
            kind == "pd_op.matmul_mmt4d" || kind == "pd_op.matmul_mmt4d_constant") {
            return item;
        }
    }
    SPINE_THROW_INVALID_ARGUMENT("layout test graph did not produce a native dense operation");
}

void FillPattern(Buffer & buffer, double factor, int64_t zero = 0) {
    for (int64_t i = 0; i < buffer.Count(); ++i) {
        buffer.Set(i, ((i * 7 + i / 11) % 9 - 4) * factor + zero);
    }
}

TEST(DefaultInternalLayout, LegacyInt8MatrixBlockKeepsInt32OutputAndBothKTilePitches) {
    // Existing PIR can carry 16x8x8 even when the current planner prefers another block.
    constexpr int mb = 16, nb = 8, kb = 8;
    constexpr int lhs_pitch = mb * kb + 5, rhs_pitch = nb * kb + 3;
    auto matrix = operator_impl::detail::SelectMmt4dKernel(0, core::dtype::kInt8, core::dtype::kInt32, mb, nb, kb,
                                                           false, EPILOGUE_TYPE_NONE);
    ASSERT_TRUE(matrix);
    std::array<int8_t, lhs_pitch + mb * kb> lhs{};
    std::array<int8_t, rhs_pitch + nb * kb> rhs{};
    lhs[0]              = 100;
    lhs[kb]             = -100;
    lhs[lhs_pitch]      = 3;
    lhs[lhs_pitch + kb] = 4;
    rhs[0]              = 2;
    rhs[kb]             = -3;
    rhs[rhs_pitch]      = 5;
    rhs[rhs_pitch + kb] = 7;
    std::array<int32_t, nb>                              cols{};
    mlir::speir::spekernel::spe_epilogue_params_t<float> epilogue{};
    epilogue.parameters.MMT4D.cols_sum = cols.data();
    std::array<int32_t, 6> out;
    out.fill(-999);
    matrix(lhs.data(), 0, { 2 * lhs_pitch, lhs_pitch }, rhs.data(), 0, { 2 * rhs_pitch, rhs_pitch }, out.data(),
           sizeof(int32_t), { mb * 3 * sizeof(int32_t), 3 * sizeof(int32_t) }, 2, 2, kb + 1, 0, 0, &epilogue);
    EXPECT_EQ(out, (std::array<int32_t, 6>{ -999, 215, -279, -999, -180, 328 }));
}

TEST(DefaultInternalLayout, PitchedMatmulKeepsIndependentOperandsBroadcastAndPreparedRhs) {
    for (const auto dtype : { core::dtype::kFloat32, core::dtype::kFloat16, core::dtype::kInt8 }) {
        for (const bool constant_rhs : { false, true }) {
            SCOPED_TRACE(core::DTypeName(dtype));
            SCOPED_TRACE(constant_rhs);
            const bool quantized = dtype == core::dtype::kInt8;
            const Dims a_shape   = constant_rhs ? Dims{ 2, 5, 7 } : Dims{ 2, 1, 5, 7 };
            const Dims b_shape   = constant_rhs ? Dims{ 7, 9 } : Dims{ 1, 3, 7, 9 };
            const Dims out_shape = constant_rhs ? Dims{ 2, 5, 9 } : Dims{ 2, 3, 5, 9 };
            Buffer     a(dtype, a_shape), b(dtype, b_shape);
            FillPattern(a, quantized ? 1 : .125, quantized ? 3 : 0);
            FillPattern(b, quantized ? 1 : .0625);
            Buffer xs(core::dtype::kFloat32, { 1 }), xz(core::dtype::kInt8, { 1 }), ws(core::dtype::kFloat32, { 1 });
            Buffer wz(core::dtype::kInt8, { 1 }), ys(core::dtype::kFloat32, { 1 }), yz(core::dtype::kInt8, { 1 });
            xs.Set(0, .25);
            xz.Set(0, 3);
            ws.Set(0, .125);
            wz.Set(0, 0);
            ys.Set(0, .5);
            yz.Set(0, -5);
            Builder builder("internal_matmul_layout");
            builder.AddInput("a", a_shape, dtype);
            if (constant_rhs) {
                builder.AddInitializer("b", b_shape, dtype);
            } else {
                builder.AddInput("b", b_shape, dtype);
            }
            builder.AddOutput("y", out_shape, dtype);
            std::map<std::string, Buffer *> constants;
            if (constant_rhs) {
                constants.emplace("b", &b);
            }
            std::string left = "a", right = "b", y = "y";
            if (quantized) {
                for (const auto & entry : std::map<std::string, Buffer *>{
                         { "xs", &xs },
                         { "xz", &xz },
                         { "ws", &ws },
                         { "wz", &wz },
                         { "ys", &ys },
                         { "yz", &yz }
                }) {
                    builder.AddInitializer(entry.first, { 1 }, entry.second->Type());
                    constants.emplace(entry);
                }
                builder.AddTensor("ar", a_shape, core::dtype::kFloat32);
                builder.AddTensor("br", b_shape, core::dtype::kFloat32);
                builder.AddTensor("yr", out_shape, core::dtype::kFloat32);
                builder.AddNode("adq", "DequantizeLinear", { "a", "xs", "xz" }, { "ar" });
                builder.AddNode("bdq", "DequantizeLinear", { "b", "ws", "wz" }, { "br" });
                left  = "ar";
                right = "br";
                y     = "yr";
            }
            builder.AddNode("mm", "MatMul", { left, right }, { y });
            if (quantized) {
                builder.AddNode("q", "QuantizeLinear", { "yr", "ys", "yz" }, { "y" });
            }
            std::map<std::string, Buffer *> ports{
                { "a", &a }
            };
            if (!constant_rhs) {
                ports.emplace("b", &b);
            }
            auto         owner     = CompileGraph(builder.Build(), ports, constants);
            const auto & prototype = DenseItem(*owner);
            SCOPED_TRACE(prototype.OpType());
            Buffer input_a(dtype, a_shape), input_b(dtype, b_shape), output(dtype, out_shape);
            auto   inputs = prototype.GetInputs();
            inputs[0]     = &input_a.view;
            if (!constant_rhs) {
                inputs[1] = &input_b.view;
            }
            const auto                options = Options();
            std::unique_ptr<Dispatch> dispatch;
            CompactReference          reference;
            for (int frame = 0; frame < 4; ++frame) {
                SCOPED_TRACE(frame);
                input_a.Reset(frame == 1 || frame == 2 ? 2 : 0);
                input_b.Reset(frame == 1 || frame == 2 ? 5 : 0);
                output.Reset(frame == 1 ? 7 : frame == 2 ? 11 : 0);
                for (int64_t i = 0; i < a.Count(); ++i) {
                    input_a.Set(i, a.Get(i));
                }
                for (int64_t i = 0; i < b.Count(); ++i) {
                    input_b.Set(i, b.Get(i));
                }
                if (!dispatch) {
                    dispatch = DenseDispatch(prototype, Specs(inputs), Spec(&output.view), options);
                } else {
                    dispatch->ReDispatch(prototype, Specs(inputs), Spec(&output.view), options);
                }
                RunDispatch(*dispatch, inputs, output, options);
                reference.Check(frame, { &output });
                input_a.ExpectGuards();
                input_b.ExpectGuards();
                output.ExpectGuards();
            }
        }
    }
}

// Gemm preserves explicit matrix-axis flags through the normal importer and
// specialization. Both operands remain runtime values, including encoded INT8.
void CheckTransposedRuntimeMatmul(DLDataType dtype) {
    constexpr int64_t m = 5, n = 9, k = 7;
    const bool        quantized = dtype == core::dtype::kInt8;
    for (const auto flags : {
             std::pair<bool, bool>{ true,  false },
              { false, true  },
              { true,  true  }
    }) {
        const auto [trans_a, trans_b] = flags;
        SCOPED_TRACE(core::DTypeName(dtype));
        SCOPED_TRACE(trans_a);
        SCOPED_TRACE(trans_b);
        const Dims a_shape = trans_a ? Dims{ k, m } : Dims{ m, k };
        const Dims b_shape = trans_b ? Dims{ n, k } : Dims{ k, n };
        const Dims result{ m, n };
        Buffer     a(dtype, a_shape), b(dtype, b_shape);
        FillPattern(a, quantized ? 1 : .125, quantized ? 3 : 0);
        FillPattern(b, quantized ? 1 : .0625, quantized ? -2 : 0);
        Buffer as(core::dtype::kFloat32, { 1 }), az(core::dtype::kInt8, { 1 }), bs(core::dtype::kFloat32, { 1 });
        Buffer bz(core::dtype::kInt8, { 1 }), ys(core::dtype::kFloat32, { 1 }), yz(core::dtype::kInt8, { 1 });
        as.Set(0, .125);
        az.Set(0, 3);
        bs.Set(0, .0625);
        bz.Set(0, -2);
        ys.Set(0, .25);
        yz.Set(0, -5);
        Builder builder("internal_transposed_runtime_matmul");
        builder.AddInput("a", a_shape, dtype);
        builder.AddInput("b", b_shape, dtype);
        builder.AddOutput("y", result, dtype);
        std::map<std::string, Buffer *> constants;
        std::string                     lhs = "a", rhs = "b", y = "y";
        if (quantized) {
            for (const auto & entry : std::map<std::string, Buffer *>{
                     { "as", &as },
                     { "az", &az },
                     { "bs", &bs },
                     { "bz", &bz },
                     { "ys", &ys },
                     { "yz", &yz }
            }) {
                builder.AddInitializer(entry.first, { 1 }, entry.second->Type());
                constants.emplace(entry);
            }
            builder.AddTensor("ar", a_shape, core::dtype::kFloat32);
            builder.AddTensor("br", b_shape, core::dtype::kFloat32);
            builder.AddTensor("yr", result, core::dtype::kFloat32);
            builder.AddNode("adq", "DequantizeLinear", { "a", "as", "az" }, { "ar" });
            builder.AddNode("bdq", "DequantizeLinear", { "b", "bs", "bz" }, { "br" });
            lhs = "ar";
            rhs = "br";
            y   = "yr";
        }
        auto & gemm = builder.AddNode("gemm", "Gemm", { lhs, rhs }, { y });
        gemm.AddAttribute("transA", int(trans_a));
        gemm.AddAttribute("transB", int(trans_b));
        if (quantized) {
            builder.AddNode("q", "QuantizeLinear", { "yr", "ys", "yz" }, { "y" });
        }
        auto         owner     = CompileGraph(builder.Build(),
                                              {
                                      { "a", &a },
                                      { "b", &b }
        },
                                              constants);
        const auto & prototype = DenseItem(*owner);
        ASSERT_EQ(prototype.OpType(), "pd_op.matmul_mmt4d");
        ASSERT_EQ(Spec(prototype.GetInputs()[0]).dtype, dtype);
        ASSERT_EQ(Spec(prototype.GetInputs()[0]).shape, a_shape);
        ASSERT_EQ(Spec(prototype.GetInputs()[1]).shape, b_shape);
        Buffer input_a(dtype, a_shape), input_b(dtype, b_shape), output(dtype, result);
        auto   inputs                     = prototype.GetInputs();
        inputs[0]                         = &input_a.view;
        inputs[1]                         = &input_b.view;
        const auto                options = Options();
        std::unique_ptr<Dispatch> dispatch;
        CompactReference          reference;
        for (int frame = 0; frame < 4; ++frame) {
            SCOPED_TRACE(frame);
            input_a.Reset(frame == 1 ? 2 : frame == 2 ? 5 : 0);
            input_b.Reset(frame == 1 ? 7 : frame == 2 ? 3 : 0);
            output.Reset(frame == 1 ? 4 : frame == 2 ? 9 : 0);
            for (int64_t i = 0; i < a.Count(); ++i) {
                input_a.Set(i, a.Get(i));
            }
            for (int64_t i = 0; i < b.Count(); ++i) {
                input_b.Set(i, b.Get(i));
            }
            const auto before_a = input_a.Snapshot(), before_b = input_b.Snapshot();
            if (!dispatch) {
                dispatch = DenseDispatch(prototype, Specs(inputs), Spec(&output.view), options);
            } else {
                dispatch->ReDispatch(prototype, Specs(inputs), Spec(&output.view), options);
            }
            RunDispatch(*dispatch, inputs, output, options);
            reference.Check(frame, { &output });
            input_a.ExpectUnchanged(before_a);
            input_b.ExpectUnchanged(before_b);
            input_a.ExpectGuards();
            input_b.ExpectGuards();
            output.ExpectGuards();
        }
    }
}

TEST(DefaultInternalLayout, PitchedRuntimeMatmulTransposesPreserveFloatingMatrixCoordinates) {
    CheckTransposedRuntimeMatmul(core::dtype::kFloat32);
    CheckTransposedRuntimeMatmul(core::dtype::kFloat16);
}

TEST(DefaultInternalLayout, PitchedRuntimeMatmulTransposesKeepInt8RowAndColumnCorrections) {
    CheckTransposedRuntimeMatmul(core::dtype::kInt8);
}

TEST(DefaultInternalLayout, RuntimeMatmulKeepsAsymmetricRequantizationAcrossKBlocks) {
    // Start with two panels so a kernel chosen only for the initial K would lose the
    // per-row correction on IME2 when the same dispatch reaches a single panel.
    constexpr int64_t kb = 16;
    const auto        i8 = core::dtype::kInt8;
    Buffer            a(i8, { 2, kb + 1 }), b(i8, { kb + 1, 1 }), y(i8, { 2, 1 });
    Buffer bias(core::dtype::kFloat32, { 1 }), scale(core::dtype::kFloat32, { 1 }), zero(i8, { 1 }), rhs_zp(i8, { 1 });
    bias.Set(0, 1);
    scale.Set(0, 1);
    zero.Set(0, 0);
    rhs_zp.Set(0, 1);

    PirItems                ops;
    const pir::AttributeMap attrs{
        { "mb",         ops.builder.int64_attr(16)                                        },
        { "nb",         ops.builder.int64_attr(32)                                        },
        { "kb",         ops.builder.int64_attr(kb)                                        },
        { "transA",     ops.builder.bool_attr(false)                                      },
        { "transB",     ops.builder.bool_attr(false)                                      },
        { "perm_inner", ops.builder.bool_attr(false)                                      },
        { "precision",  ops.builder.str_attr("int8")                                      },
        { "epilogue",   ops.builder.int64_attr(EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT) }
    };
    std::vector<std::unique_ptr<Item>> items;
    items.push_back(ops.Wire(
        "pd_op.matmul_mmt4d",
        { &a.view, &b.view, &bias.view, &scale.view, &zero.view, &scale.view, &rhs_zp.view, &scale.view, &zero.view },
        { &y.view }, { 3, 4, 5, 6, 7, 8 }, attrs));
    bool initialize = true;
    for (int64_t k : std::array<int64_t, 5>{ kb + 1, kb, kb - 1, 0, 2 * kb }) {
        SCOPED_TRACE(k);
        a.Reset({ 2, k }, 0);
        b.Reset({ k, 1 }, 0);
        for (int64_t j = 0; j < k; ++j) {
            a.Set(j, 1);
            a.Set(k + j, 2);
            b.Set(j, 2);
        }
        RunItems(items, Options(1), initialize);
        initialize = false;
        // With B - zero_point = 1 the two row sums differ, including at the K tail.
        EXPECT_EQ(y.Get(0), 1 + k);
        EXPECT_EQ(y.Get(1), 1 + 2 * k);
        y.ExpectGuards();
    }
}

struct SpecializedConvCase {
    DLDataType dtype, output_type;
    int        rank;
    int64_t    ic, oc, groups, kernel, stride, pad;
    bool       expanded{ false };
    int64_t    dilation{ 1 };
};

// Return false when the current real target selects a different algorithm.
// No block attributes or target flags are synthesized to force a route.
bool CheckSpecializedConv(const SpecializedConvCase & test, const std::string & expected_kind) {
    const bool quantized   = test.dtype == core::dtype::kInt8;
    const bool requantized = quantized && test.output_type == core::dtype::kInt8;
    const Dims spatial     = test.rank == 1 ? Dims{ 11 } : test.rank == 2 ? Dims{ 7, 9 } : Dims(test.rank, 7);
    Dims       shape{ 2 }, result{ 2 }, weight_shape{ test.oc, test.ic / test.groups };
    shape.insert(shape.end(), spatial.begin(), spatial.end());
    shape.push_back(test.ic);
    for (const auto extent : spatial) {
        result.push_back((extent + 2 * test.pad - test.dilation * (test.kernel - 1) - 1) / test.stride + 1);
    }
    result.push_back(test.oc);
    weight_shape.insert(weight_shape.end(), test.rank, test.kernel);
    const Dims source_shape = test.expanded ? Dims{ 2, test.ic, spatial[0], spatial[1] } : shape;
    const auto real         = quantized ? core::dtype::kFloat32 : test.dtype;
    Buffer     source(test.dtype, source_shape), weight(test.dtype, weight_shape), bias(real, { test.oc });
    FillPattern(source, quantized ? 1 : .125, quantized ? 3 : 0);
    FillPattern(weight, quantized ? 1 : .0625);
    FillPattern(bias, .125);
    Buffer xs(core::dtype::kFloat32, { 1 }), xz(core::dtype::kInt8, { 1 }), ws(core::dtype::kFloat32, { 1 });
    Buffer wz(core::dtype::kInt8, { 1 }), ys(core::dtype::kFloat32, { 1 }), yz(core::dtype::kInt8, { 1 });
    xs.Set(0, .25);
    xz.Set(0, 3);
    ws.Set(0, .125);
    wz.Set(0, 0);
    ys.Set(0, .5);
    yz.Set(0, -5);
    Builder builder("internal_specialized_conv_layout");
    builder.AddInput("x", source_shape, test.dtype);
    builder.AddInitializer("w", weight_shape, test.dtype);
    builder.AddInitializer("b", { test.oc }, real);
    builder.AddOutput("y", result, test.output_type);
    std::map<std::string, Buffer *> constants{
        { "w", &weight },
        { "b", &bias   }
    };
    std::string x = "x", w = "w", y = requantized ? "yr" : "y";
    if (quantized) {
        for (const auto & entry : std::map<std::string, Buffer *>{
                 { "xs", &xs },
                 { "xz", &xz },
                 { "ws", &ws },
                 { "wz", &wz },
                 { "ys", &ys },
                 { "yz", &yz }
        }) {
            builder.AddInitializer(entry.first, { 1 }, entry.second->Type());
            constants.emplace(entry);
        }
        builder.AddTensor("xr", source_shape, real);
        builder.AddTensor("wr", weight_shape, real);
        if (requantized) {
            builder.AddTensor("yr", result, real);
        }
        builder.AddNode("xdq", "DequantizeLinear", { "x", "xs", "xz" }, { "xr" });
        builder.AddNode("wdq", "DequantizeLinear", { "w", "ws", "wz" }, { "wr" });
        x = "xr";
        w = "wr";
    }
    if (test.expanded) {
        builder.AddTensor("nhwc", shape, real);
        builder.AddNode("layout", "Transpose", { x }, { "nhwc" }).AddAttribute("perm", Dims{ 0, 2, 3, 1 });
        x = "nhwc";
    }
    auto & conv     = builder.AddNode("conv", "Conv", { x, w, "b" }, { y });
    conv.OpDomain() = framework::kMSInternalNHWCDomain;
    conv.AddAttribute("kernel_shape", Dims(test.rank, test.kernel));
    conv.AddAttribute("strides", Dims(test.rank, test.stride));
    conv.AddAttribute("dilations", Dims(test.rank, test.dilation));
    conv.AddAttribute("pads", Dims(2 * test.rank, test.pad));
    conv.AddAttribute("group", int(test.groups));
    if (requantized) {
        builder.AddNode("q", "QuantizeLinear", { "yr", "ys", "yz" }, { "y" });
    }
    auto         owner     = CompileGraph(builder.Build(),
                                          {
                                  { "x", &source }
    },
                                          constants);
    const auto & prototype = DenseItem(*owner);
    if ((!expected_kind.empty() && prototype.OpType() != expected_kind) ||
        Spec(prototype.GetInputs()[0]).dtype != test.dtype ||
        Spec(prototype.GetOutputs()[0]).dtype != test.output_type) {
        return false;
    }
    SCOPED_TRACE(prototype.OpType());
    const auto internal_shape = Spec(prototype.GetInputs()[0]).shape;
    Buffer     input(test.dtype, internal_shape), output(test.output_type, result);
    auto       inputs       = prototype.GetInputs();
    inputs[0]               = &input.view;
    const auto options      = Options();
    const auto input_volume = core::ShapeSize(spatial);
    const auto source_value = [&](int64_t batch, int64_t position, int64_t channel) {
        return source.Get(test.expanded ? (batch * test.ic + channel) * input_volume + position :
                                          (batch * input_volume + position) * test.ic + channel);
    };
    std::unique_ptr<Dispatch> dispatch;
    CompactReference          reference;
    for (int frame = 0; frame < 4; ++frame) {
        SCOPED_TRACE(frame);
        input.Reset(frame == 1 ? 3 : frame == 2 ? 6 : 0);
        output.Reset(frame == 1 ? 7 : frame == 2 ? 11 : 0);
        if (test.expanded) {
            const auto pad_h = (internal_shape[1] - spatial[0]) / 2;
            for (int64_t index = 0; index < input.Count(); ++index) {
                const auto channel = index % internal_shape[3];
                const auto iw      = index / internal_shape[3] % internal_shape[2] - test.pad;
                const auto ih      = index / internal_shape[3] / internal_shape[2] % internal_shape[1] - pad_h;
                const auto batch   = index / internal_shape[3] / internal_shape[2] / internal_shape[1];
                input.Set(index, ih >= 0 && ih < spatial[0] && iw >= 0 && iw < spatial[1] && channel < test.ic ?
                                     source_value(batch, ih * spatial[1] + iw, channel) :
                                     3);
            }
        } else {
            for (int64_t index = 0; index < source.Count(); ++index) {
                input.Set(index, source.Get(index));
            }
        }
        const auto before = input.Snapshot();
        if (!dispatch) {
            dispatch = DenseDispatch(prototype, Specs(inputs), Spec(&output.view), options);
        } else {
            dispatch->ReDispatch(prototype, Specs(inputs), Spec(&output.view), options);
        }
        RunDispatch(*dispatch, inputs, output, options);
        reference.Check(frame, { &output });
        input.ExpectUnchanged(before);
        input.ExpectGuards();
        output.ExpectGuards();
    }
    return true;
}

TEST(DefaultInternalLayout, PitchedConvRanksUseActualSpatialBatchAndOutputPitches) {
    for (const auto dtype : { core::dtype::kFloat32, core::dtype::kFloat16, core::dtype::kInt8 }) {
        for (const int rank : { 1, 2, 3 }) {
            for (const int kernel : { 1, 3 }) {
                const int64_t dilation = rank == 2 && kernel == 3 ? 2 : 1;
                ASSERT_TRUE(CheckSpecializedConv({ dtype, dtype, rank, 6, 10, kernel == 1 ? 1 : 2, kernel, 1,
                                                   (kernel - 1) * dilation / 2, false, dilation },
                                                 ""));
            }
        }
    }
}

TEST(DefaultInternalLayout, PitchedDepthwisePreservesPixelPitchAndChannelTails) {
    for (const auto dtype : { core::dtype::kFloat32, core::dtype::kFloat16, core::dtype::kInt8 }) {
        SCOPED_TRACE(core::DTypeName(dtype));
        for (const int channels : { 5, 97, 129 }) {
            SCOPED_TRACE(channels);
            EXPECT_TRUE(
                CheckSpecializedConv({ dtype, dtype, 2, channels, channels, channels, 3, 2, 1 }, "pd_op.conv2d_dw"));
        }
    }
}

TEST(DefaultInternalLayout, PitchedDirect1dUsesActualBatchAndWidthPitches) {
    for (const auto output_type : { core::dtype::kInt8, core::dtype::kFloat32 }) {
        if (CheckSpecializedConv({ core::dtype::kInt8, output_type, 1, 6, 9, 1, 3, 1, 1 }, "pd_op.conv1d_direct")) {
            return;
        }
    }
    GTEST_SKIP() << "The current target does not select a Direct1D integer or real-output tuple";
}

TEST(DefaultInternalLayout, PitchedDirect2dPreservesInputAndOutputSpatialPitches) {
    if (!CheckSpecializedConv({ core::dtype::kInt8, core::dtype::kInt8, 2, 6, 9, 1, 3, 2, 1 }, "pd_op.conv2d_direct")) {
        GTEST_SKIP() << "The current target does not select an INT8 Direct2D tuple";
    }
}

TEST(DefaultInternalLayout, PitchedDirect2dFp16PreservesInputAndOutputSpatialPitches) {
    if (!CheckSpecializedConv({ core::dtype::kFloat16, core::dtype::kFloat16, 2, 6, 9, 1, 3, 2, 1 },
                              "pd_op.conv2d_direct")) {
        GTEST_SKIP() << "The current target does not select an FP16 Direct2D tuple";
    }
}

TEST(DefaultInternalLayout, Direct2dUpdatesSamePaddingAtEqualOutputSize) {
    const auto dtype = core::dtype::kFloat16;
    Builder    builder("direct_same_padding");
    builder.AddInput("x", { 1, -1, -1, 6 }, dtype);
    builder.AddInitializer("w", { 9, 6, 3, 3 }, dtype);
    builder.AddOutput("y", { 1, -1, -1, 9 }, dtype);
    auto & conv     = builder.AddNode("conv", "Conv", { "x", "w" }, { "y" });
    conv.OpDomain() = framework::kMSInternalNHWCDomain;
    conv.AddAttribute("auto_pad", std::string("SAME_UPPER"));
    conv.AddAttribute("strides", Dims{ 2, 2 });
    Buffer weight(dtype, { 9, 6, 3, 3 }), input(dtype, { 1, 5, 5, 6 });
    for (int64_t i = 0; i < weight.Count(); ++i) {
        weight.Set(i, i == 0 ? 1 : 0);
    }
    const std::map<std::string, Buffer *> inputs{
        { "x", &input }
    };
    const std::map<std::string, Buffer *> constants{
        { "w", &weight }
    };
    auto executor = CompileGraph(builder.Build(), inputs, constants);
    if (DenseItem(*executor).OpType() != "pd_op.conv2d_direct") {
        GTEST_SKIP() << "The current target does not select FP16 Direct2D";
    }
    // The top-left tap sees padding on an odd side and data on an even side.
    // All four cases have the same output shape and use the same packed weights.
    for (const auto & hw : {
             Dims{ 5, 5 },
             Dims{ 5, 6 },
             Dims{ 6, 5 },
             Dims{ 6, 6 }
    }) {
        SCOPED_TRACE(::testing::PrintToString(hw));
        input.Reset({ 1, hw[0], hw[1], 6 }, 0);
        for (int64_t i = 0; i < input.Count(); ++i) {
            input.Set(i, 1);
        }
        Buffer output(dtype, { 1, 3, 3, 9 });
        executor->BindInputs({ &input.view });
        executor->PrepareForRun();
        executor->BindOutputs({ &output.view });
        ASSERT_TRUE(executor->Predict().ok());
        for (int row = 0; row < 3; ++row) {
            for (int col = 0; col < 3; ++col) {
                const bool padded = (row == 0 && hw[0] == 5) || (col == 0 && hw[1] == 5);
                EXPECT_EQ(output.Get((row * 3 + col) * 9), padded ? 0 : 1);
            }
        }
        output.ExpectGuards();
    }
}

TEST(DefaultInternalLayout, PitchedExpandedConvPreservesCapturedSourceConvolution) {
    EXPECT_TRUE(CheckSpecializedConv({ core::dtype::kInt8, core::dtype::kInt8, 2, 3, 9, 1, 3, 2, 1, true },
                                     "pd_op.conv2d_expand_im2col_mmt4d"));
}

TEST(DefaultInternalLayout, PitchedSingleOutputConvRetainsCompleteReductionBeforeBias) {
    EXPECT_TRUE(CheckSpecializedConv({ core::dtype::kFloat32, core::dtype::kFloat32, 2, 7, 1, 1, 1, 1, 0 },
                                     "pd_op.conv2d_im2col_mmt4d"));
}

TEST(DefaultInternalLayout, EmptyConvInputUsesPaddingWithoutComputingAnInputAddress) {
    Buffer source(core::dtype::kFloat32, { 1, 0, 2 }), weight(core::dtype::kFloat32, { 3, 2, 3 }),
        bias(core::dtype::kFloat32, { 3 });
    FillPattern(weight, .125);
    FillPattern(bias, .25);
    Builder builder("empty_conv_layout");
    builder.AddInput("x", source.Shape(), source.Type());
    builder.AddInitializer("w", weight.Shape(), weight.Type());
    builder.AddInitializer("b", bias.Shape(), bias.Type());
    builder.AddOutput("y", { 1, 2, 3 }, core::dtype::kFloat32);
    auto & conv     = builder.AddNode("conv", "Conv", { "x", "w", "b" }, { "y" });
    conv.OpDomain() = framework::kMSInternalNHWCDomain;
    conv.AddAttribute("kernel_shape", Dims{ 3 });
    conv.AddAttribute("pads", Dims{ 2, 2 });
    auto         owner     = CompileGraph(builder.Build(),
                                          {
                                  { "x", &source }
    },
                                          { { "w", &weight }, { "b", &bias } });
    const auto & prototype = DenseItem(*owner);
    Buffer       output(core::dtype::kFloat32, { 1, 2, 3 }, 7);
    auto         inputs = prototype.GetInputs();
    inputs[0]           = &source.view;
    const auto options  = Options();
    auto       dispatch = DenseDispatch(prototype, Specs(inputs), Spec(&output.view), options);
    RunDispatch(*dispatch, inputs, output, options);
    for (int64_t i = 0; i < output.Count(); ++i) {
        EXPECT_EQ(output.Get(i), bias.Get(i % 3));
    }
    output.ExpectGuards();
}

void FillCoordinates(Buffer & buffer) {
    for (int64_t i = 0; i < buffer.Count(); ++i) {
        buffer.Set(i, (i * 13 % 37 - 18) * .25);
    }
}

TEST(DefaultInternalLayout, PitchedLocalPoolRanksAndGlobalReductionPreserveHoles) {
    for (const auto dtype : { core::dtype::kFloat32, core::dtype::kFloat16, core::dtype::kInt8 }) {
        for (int rank : { 1, 2, 3 }) {
            for (const bool average : { false, true }) {
                SCOPED_TRACE(core::DTypeName(dtype));
                SCOPED_TRACE(rank);
                SCOPED_TRACE(average);
                Dims shape{ 2 };
                shape.insert(shape.end(), rank, 5);
                shape.push_back(7);
                Dims global_shape{ 2 };
                global_shape.insert(global_shape.end(), rank, 1);
                global_shape.push_back(7);
                Buffer input(dtype, shape), x(dtype, shape), local(dtype, shape), global(dtype, global_shape);
                Buffer scale(core::dtype::kFloat32, {}), zero(core::dtype::kInt8, {});
                scale.Set(0, .25);
                zero.Set(0, 0);
                FillCoordinates(input);
                PirItems   ops;
                const auto pool_kind   = "pd_op.pool" + std::to_string(rank) + "d_" + (average ? "avg" : "max");
                const auto global_kind = average ? "pd_op.poolnd_global_avg" : "pd_op.poolnd_global_max";
                const auto format      = ops.builder.str_attr(rank == 1 ? "NWC" : rank == 2 ? "NHWC" : "NDHWC");
                const pir::AttributeMap pool_attrs = {
                    { "kernel_size", ops.Ints(Dims(rank, 3)) },
                    { "paddings", ops.Ints(Dims(rank * 2, 1)) },
                    { "strides", ops.Ints(Dims(rank, 1)) },
                    { "count_include_pad", ops.builder.int64_attr(0) },
                    { "mb", ops.builder.int64_attr(4) },
                    { "nb", ops.builder.int64_attr(32) },
                    { "data_format", format }
                };
                const pir::AttributeMap global_attrs{
                    { "data_format", format }
                };
                std::vector<std::unique_ptr<Item>> items;
                items.push_back(ops.Wire("pd_op.copy", { &input.view }, { &x.view }));
                if (dtype == core::dtype::kInt8) {
                    items.push_back(ops.Wire(pool_kind,
                                             { &x.view, nullptr, &scale.view, &zero.view, &scale.view, &zero.view },
                                             { &local.view }, { 2, 3, 4, 5 }, pool_attrs));
                    items.push_back(ops.Wire(global_kind, { &x.view, &scale.view, &zero.view, &scale.view, &zero.view },
                                             { &global.view }, { 1, 2, 3, 4 }, global_attrs));
                } else {
                    items.push_back(ops.Wire(pool_kind, { &x.view, nullptr, nullptr, nullptr, nullptr, nullptr },
                                             { &local.view }, {}, pool_attrs));
                    items.push_back(ops.Wire(global_kind, { &x.view }, { &global.view }, {}, global_attrs));
                }
                CompactReference reference;
                for (int frame = 0; frame < 4; ++frame) {
                    SCOPED_TRACE(frame);
                    x.Reset(frame == 1 || frame == 2 ? 3 : 0);
                    local.Reset(frame == 1 ? 7 : frame == 2 ? 11 : 0);
                    global.Reset(frame == 1 ? 2 : frame == 2 ? 5 : 0);
                    RunItems(items, Options(), frame == 0);
                    reference.Check(frame, { &local, &global });
                    x.ExpectGuards();
                    local.ExpectGuards();
                    global.ExpectGuards();
                    input.ExpectGuards();
                }
            }
        }
    }
}

TEST(DefaultInternalLayout, PitchedResizeRanksUseSeparateInputAndOutputSpatialPitches) {
    for (const auto dtype : { core::dtype::kFloat32, core::dtype::kFloat16, core::dtype::kInt8 }) {
        for (int rank : { 1, 2, 3 }) {
            SCOPED_TRACE(core::DTypeName(dtype));
            SCOPED_TRACE(rank);
            const int64_t channels = rank == 2 ? 35 : 7;
            Dims          shape{ 2 }, result{ 2 };
            shape.insert(shape.end(), rank, 3);
            result.insert(result.end(), rank, 6);
            shape.push_back(channels);
            result.push_back(channels);
            Buffer input(dtype, shape), x(dtype, shape), y(dtype, result);
            FillCoordinates(input);
            PirItems                           ops;
            std::vector<std::unique_ptr<Item>> items;
            items.push_back(ops.Wire("pd_op.copy", { &input.view }, { &x.view }));
            const pir::AttributeMap attrs{
                { "mode",                           ops.builder.str_attr("nearest")    },
                { "nearest_mode",                   ops.builder.str_attr("floor")      },
                { "coordinate_transformation_mode", ops.builder.str_attr("asymmetric") },
                { "out_shape",                      ops.Ints(result)                   }
            };
            items.push_back(ops.Wire("pd_op.resize" + std::to_string(rank) + "d", { &x.view }, { &y.view }, {}, attrs));
            for (int frame = 0; frame < 4; ++frame) {
                x.Reset(frame == 1 || frame == 2 ? 2 : 0);
                y.Reset(frame == 1 ? 5 : frame == 2 ? 11 : 0);
                RunItems(items, Options(), frame == 0);
                for (int64_t i = 0; i < y.Count(); ++i) {
                    auto    cursor = i / channels;
                    int64_t flat = 0, multiplier = 1;
                    for (int axis = rank; axis-- > 0;) {
                        flat += (cursor % 6 / 2) * multiplier;
                        cursor /= 6;
                        multiplier *= 3;
                    }
                    flat += cursor * multiplier;
                    EXPECT_EQ(y.Get(i), input.Get(flat * channels + i % channels));
                }
                x.ExpectGuards();
                y.ExpectGuards();
            }
        }
    }
}

TEST(DefaultInternalLayout, ShortResizeRowsPreserveChannelTailsAndPixelHoles) {
    // Fewer source-row/channel groups than workers requires splitting width.
    // Each worker must own complete fanout groups without touching a sibling's
    // pixels or the unused bytes between channel-last pixels.
    for (const auto dtype : { core::dtype::kFloat32, core::dtype::kFloat16, core::dtype::kInt8 }) {
        SCOPED_TRACE(core::DTypeName(dtype));
        auto          options  = Options(3);
        const int64_t channels = 35;
        const Dims    shape{ 1, 1, 13, channels }, result{ 1, 2, 26, channels };
        Buffer        input(dtype, shape), x(dtype, shape), y(dtype, result);
        FillCoordinates(input);
        PirItems                           ops;
        std::vector<std::unique_ptr<Item>> items;
        items.push_back(ops.Wire("pd_op.copy", { &input.view }, { &x.view }));
        const pir::AttributeMap attrs{
            { "mode",                           ops.builder.str_attr("nearest")    },
            { "nearest_mode",                   ops.builder.str_attr("floor")      },
            { "coordinate_transformation_mode", ops.builder.str_attr("asymmetric") },
            { "out_shape",                      ops.Ints(result)                   }
        };
        items.push_back(ops.Wire("pd_op.resize2d", { &x.view }, { &y.view }, {}, attrs));
        // Capacity edges exercise direct reads, channel splitting and a full
        // source pixel. No task may become empty when a tile cannot be staged.
        const auto bytes      = core::DTypeBytes(dtype);
        const auto capacity   = options.shared_mem_bytes;
        bool       initialize = true;
        for (const size_t budget :
             { size_t(0), size_t(31 * bytes), size_t(32 * bytes), size_t(channels * bytes), capacity }) {
            SCOPED_TRACE(budget);
            options.shared_mem_bytes = budget;
            for (int frame = 0; frame < 3; ++frame) {
                x.Reset(frame ? 3 : 0);
                y.Reset(frame == 1 ? 5 : frame == 2 ? 11 : 0);
                RunItems(items, options, initialize);
                initialize = false;
                for (int64_t i = 0; i < y.Count(); ++i) {
                    const auto column = (i / channels) % 26;
                    EXPECT_EQ(y.Get(i), input.Get((column / 2) * channels + i % channels));
                }
                x.ExpectGuards();
                y.ExpectGuards();
                input.ExpectGuards();
            }
        }
    }
}

TEST(DefaultInternalLayout, Shape64WritesCurrentRuntimeMetadataAfterRedispatch) {
    Buffer                             input(core::dtype::kFloat32, { 2, 3, 7 }), shape(core::dtype::kInt64, { 3 });
    PirItems                           ops;
    std::vector<std::unique_ptr<Item>> items;
    items.push_back(ops.Wire("pd_op.shape64", { &input.view }, { &shape.view }));
    for (int frame = 0; frame < 2; ++frame) {
        if (frame) {
            input.Reset({ 3, 2, 5 }, 11);
        }
        shape.Reset(0);
        RunItems(items, Options(), frame == 0);
        for (size_t axis = 0; axis < input.Shape().size(); ++axis) {
            EXPECT_EQ(shape.Get(axis), input.Shape()[axis]);
        }
        shape.ExpectGuards();
        input.ExpectGuards();
    }
}

TEST(DefaultInternalLayout, PitchedSoftmaxAxesAndLayerNormSuffixPreserveReductionDomains) {
    const Dims shape{ 2, 5, 7 };
    for (const auto dtype : { core::dtype::kFloat32, core::dtype::kFloat16 }) {
        for (const int axis : { 0, 1, 2 }) {
            for (const int mode : { 0, 1, 2, 3 }) {
                const bool layernorm = mode == 1;
                SCOPED_TRACE(core::DTypeName(dtype));
                SCOPED_TRACE(axis);
                SCOPED_TRACE(layernorm);
                const Dims affine(shape.begin() + axis, shape.end());
                Dims       collapsed(shape.begin(), shape.begin() + axis);
                collapsed.push_back(core::ShapeSize(affine));
                Buffer flat_x(dtype, collapsed), flat_y(dtype, collapsed);
                Buffer input(dtype, shape), x(dtype, shape), y(dtype, shape), gamma(dtype, affine), beta(dtype, affine);
                FillCoordinates(input);
                for (int64_t i = 0; i < gamma.Count(); ++i) {
                    gamma.Set(i, .75 + i % 3 * .125);
                    beta.Set(i, (i % 5 - 2) * .125);
                }
                PirItems                ops;
                const auto              normalize_kind = layernorm ? "pd_op.layer_norm" :
                                                         mode >= 2 ? "pd_op.log_softmax" :
                                                                     "pd_op.softmax";
                const pir::AttributeMap norm_attrs     = {
                    { "axis",    ops.builder.int64_attr(mode == 3 ? -1 : axis) },
                    { "epsilon", ops.builder.float_attr(1e-5f)                 }
                };
                std::vector<std::unique_ptr<Item>> items;
                items.push_back(ops.Wire("pd_op.copy", { &input.view }, { &x.view }));
                if (mode == 3) {
                    const pir::AttributeMap collapse_attrs{
                        { "shape", ops.Ints(collapsed) }
                    };
                    items.push_back(ops.Wire("pd_op.reshape", { &x.view }, { &flat_x.view }, {}, collapse_attrs));
                    items.push_back(ops.Wire(normalize_kind, { &flat_x.view }, { &flat_y.view }, {}, norm_attrs));
                    const pir::AttributeMap view_attrs{
                        { "shape", ops.Ints(shape) }
                    };
                    items.push_back(ops.Wire("pd_op.reshape", { &flat_y.view }, { &y.view }, {}, view_attrs));
                } else {
                    items.push_back(
                        layernorm ? ops.Wire(normalize_kind,
                                             { &x.view, &gamma.view, &beta.view, nullptr, nullptr, nullptr, nullptr },
                                             { &y.view }, {}, norm_attrs) :
                                    ops.Wire(normalize_kind, { &x.view }, { &y.view }, {}, norm_attrs));
                }
                CompactReference reference;
                for (int frame = 0; frame < 4; ++frame) {
                    SCOPED_TRACE(frame);
                    x.Reset(frame == 1 || frame == 2 ? 3 : 0);
                    y.Reset(frame == 1 ? 7 : frame == 2 ? 13 : 0);
                    flat_x.Reset(frame == 1 ? 5 : frame == 2 ? 7 : 0);
                    flat_y.Reset(frame == 1 ? 11 : frame == 2 ? 17 : 0);
                    gamma.Reset(frame == 1 ? 3 : frame == 2 ? 5 : 0);
                    beta.Reset(frame == 1 ? 7 : frame == 2 ? 11 : 0);
                    for (int64_t i = 0; i < gamma.Count(); ++i) {
                        gamma.Set(i, .75 + i % 3 * .125);
                        beta.Set(i, (i % 5 - 2) * .125);
                    }
                    RunItems(items, Options(), frame == 0);
                    reference.Check(frame, { &y });
                    flat_x.ExpectGuards();
                    flat_y.ExpectGuards();
                    gamma.ExpectGuards();
                    beta.ExpectGuards();
                    x.ExpectGuards();
                    y.ExpectGuards();
                }
            }
        }
    }
}

TEST(DefaultInternalLayout, LstmRecurrenceUsesOnlyAvailableWorkerScratch) {
    constexpr auto    dtype      = core::dtype::kFloat32;
    constexpr int64_t h          = 4;
    constexpr size_t  gate_bytes = 2 * 4 * h * sizeof(float), r_bytes = 4 * h * h * sizeof(float);
    constexpr size_t  total = gate_bytes + r_bytes, guard = 64;
    auto              options = Options(1);
    Buffer            xw(dtype, { 3, 1, 4 * h }), r(dtype, { 4 * h, h });
    Buffer            y(dtype, { 3, 1, 1, h }), yh(dtype, { 1, 1, h }), yc(dtype, { 1, 1, h });
    Buffer            ref_y(dtype, y.Shape()), ref_h(dtype, yh.Shape()), ref_c(dtype, yc.Shape());
    for (int64_t i = 0; i < xw.Count(); ++i) {
        xw.Set(i, (i % 11 - 4) * 0.125);
    }
    for (int64_t i = 0; i < r.Count(); ++i) {
        r.Set(i, (i % 7 - 2) * 0.0625);
    }
    PirItems ops;
    auto     item   = ops.Wire("pd_op.lstm_recurrence", { &xw.view, &r.view }, { &y.view, &yh.view, &yc.view }, { 1 });
    auto     inputs = Specs(item->GetInputs()), outputs = Specs(item->GetOutputs());
    auto     dispatch = operator_impl::CreateLstmRecurrenceDispatch(*item, inputs, outputs, options);
    dispatch->ReDispatch(*item, inputs, outputs, options);
    std::unique_ptr<void, decltype(&spert::Free)> workspace(spert::Alloc(dispatch->WorkspaceBytes()), &spert::Free);
    ASSERT_TRUE(workspace);
    std::vector<DLTensor *> reference{ &ref_y.view, &ref_h.view, &ref_c.view };
    spert::Stream           stream(spert::default_backend(), 1);
    auto                    future = stream.launch(spert::Grid(1), [&](spert::Context * context) {
        dispatch->Run(item->GetInputs(), reference, workspace.get(), 0, 1, nullptr);
        const auto shared = context->shared_buffer();
        ASSERT_TRUE(shared);
        ASSERT_GE(shared.size, total + guard);
        ASSERT_EQ(reinterpret_cast<uintptr_t>(shared.data) % SPINE_CACHE_LINE, 0u);
        auto * bytes = static_cast<uint8_t *>(shared.data);
        for (size_t budget : { gate_bytes - 1, gate_bytes, total - 1, total, total }) {
            SCOPED_TRACE(budget);
            options.shared_mem_bytes = budget;
            dispatch->ReDispatch(*item, inputs, outputs, options);
            // Another item may overwrite the entire worker buffer between inferences.
            std::fill_n(bytes, total + guard, uint8_t{ 0xa5 });
            dispatch->Run(item->GetInputs(), item->GetOutputs(), workspace.get(), 0, 1, context);
            const auto untouched = [](uint8_t byte) {
                return byte == 0xa5;
            };
            const bool used_gates = !std::all_of(bytes, bytes + gate_bytes, untouched);
            EXPECT_EQ(used_gates, budget >= gate_bytes);
            if (budget == total) {
                EXPECT_EQ(std::memcmp(bytes + gate_bytes, r.view.data, r_bytes), 0);
            }
            const size_t end = budget == total ? total : used_gates ? gate_bytes : 0;
            EXPECT_TRUE(std::all_of(bytes + end, bytes + total + guard, untouched));
            EXPECT_EQ(y.Snapshot(), ref_y.Snapshot());
            EXPECT_EQ(yh.Snapshot(), ref_h.Snapshot());
            EXPECT_EQ(yc.Snapshot(), ref_c.Snapshot());
        }
    });
    ASSERT_TRUE(future.valid());
    ASSERT_EQ(future.sync(), spert::Status::Ok);
}

// Three logical workers on one physical core force cooperative barriers to
// reuse worker-local TCM. No borrowed scratch or cached R may survive a yield.
TEST(DefaultInternalLayout, LstmRecurrenceReacquiresScratchAfterCooperativeBarriers) {
    constexpr auto    dtype = core::dtype::kFloat32;
    constexpr int64_t h     = 7;
    Buffer            xw(dtype, { 4, 2, 4 * h }), r(dtype, { 4 * h, h });
    Buffer            y(dtype, { 4, 1, 2, h }), yh(dtype, { 1, 2, h }), yc(dtype, { 1, 2, h });
    Buffer            ref_y(dtype, y.Shape()), ref_h(dtype, yh.Shape()), ref_c(dtype, yc.Shape());
    for (int64_t i = 0; i < xw.Count(); ++i) {
        xw.Set(i, (i % 13 - 6) * 0.125);
    }
    for (int64_t i = 0; i < r.Count(); ++i) {
        r.Set(i, (i % 11 - 5) * 0.0625);
    }
    PirItems ops;
    auto     item    = ops.Wire("pd_op.lstm_recurrence", { &xw.view, &r.view }, { &y.view, &yh.view, &yc.view }, { 1 });
    auto     options = Options(3);
    auto     inputs = Specs(item->GetInputs()), outputs = Specs(item->GetOutputs());
    auto     dispatch = operator_impl::CreateLstmRecurrenceDispatch(*item, inputs, outputs, options);
    std::vector<DLTensor *> reference{ &ref_y.view, &ref_h.view, &ref_c.view };
    spert::Stream           stream(spert::default_backend(), 1);
    const auto              capacity = options.shared_mem_bytes;
    for (size_t budget : { size_t(0), capacity }) {
        options.shared_mem_bytes = budget;
        dispatch->ReDispatch(*item, inputs, outputs, options);
        std::unique_ptr<void, decltype(&spert::Free)> workspace(spert::Alloc(dispatch->WorkspaceBytes()), &spert::Free);
        ASSERT_TRUE(workspace);
        auto future = stream.launch(spert::Grid(3), [&](spert::Context * context) {
            dispatch->Run(item->GetInputs(), budget ? item->GetOutputs() : reference, workspace.get(),
                          context->program_id(0), 3, context);
        });
        ASSERT_TRUE(future.valid());
        ASSERT_EQ(future.sync(), spert::Status::Ok);
    }
    EXPECT_EQ(y.Snapshot(), ref_y.Snapshot());
    EXPECT_EQ(yh.Snapshot(), ref_h.Snapshot());
    EXPECT_EQ(yc.Snapshot(), ref_c.Snapshot());
}

TEST(DefaultInternalLayout, PitchedLstmRecurrenceBindingsKeepIndependentRowsAndGuards) {
    constexpr auto                     dtype = core::dtype::kFloat32;
    Buffer                             xw(dtype, { 3, 2, 8 }), r(dtype, { 8, 2 }), h(dtype, { 1, 2, 2 });
    Buffer                             y(dtype, { 3, 1, 2, 2 }), yh(dtype, { 1, 2, 2 }), yc(dtype, { 1, 2, 2 });
    PirItems                           ops;
    std::vector<std::unique_ptr<Item>> items;
    items.push_back(ops.Wire("pd_op.lstm_recurrence", { &xw.view, &r.view, nullptr, &h.view },
                             { &y.view, &yh.view, &yc.view }, { 1, 2 }));
    for (int64_t i = 0; i < r.Count(); ++i) {
        r.Set(i, (i % 5 - 2) * 0.0625);
    }

    CompactReference reference;
    for (int frame = 0; frame < 2; ++frame) {
        xw.Reset(frame * 3);
        h.Reset(frame * 5);
        y.Reset(frame * 7);
        yh.Reset(frame * 11);
        yc.Reset(frame * 13);
        for (int64_t i = 0; i < xw.Count(); ++i) {
            xw.Set(i, (i % 11 - 5) * 0.125);
        }
        for (int64_t i = 0; i < h.Count(); ++i) {
            h.Set(i, (i - 2) * 0.25);
        }
        const auto xw_before = xw.Snapshot(), h_before = h.Snapshot();
        RunItems(items, Options(), frame == 0);
        reference.Check(frame, { &y, &yh, &yc });
        xw.ExpectUnchanged(xw_before);
        h.ExpectUnchanged(h_before);
    }
}

TEST(DefaultInternalLayout, PitchedConcatCopiesRectanglesWithoutCrossingBatchGaps) {
    for (const auto dtype : { core::dtype::kInt8, core::dtype::kFloat16, core::dtype::kFloat32 }) {
        Buffer a(dtype, { 2, 13, 3 }, 3), b(dtype, { 2, 13, 5 }, 7), output(dtype, { 2, 13, 8 }, 11);
        for (int64_t i = 0; i < a.Count(); ++i) {
            a.Set(i, i % 97 - 48);
        }
        for (int64_t i = 0; i < b.Count(); ++i) {
            b.Set(i, i % 101 - 50);
        }
        PirItems                           ops;
        std::vector<std::unique_ptr<Item>> items;
        const pir::AttributeMap            axis_attr{
                       { "axis", ops.builder.int64_attr(-1) }
        };
        items.push_back(ops.Wire("pd_op.concat", { &a.view, &b.view }, { &output.view }, {}, axis_attr));
        RunItems(items, Options());
        for (int64_t row = 0; row < 26; ++row) {
            for (int64_t column = 0; column < 8; ++column) {
                ASSERT_EQ(output.Get(row * 8 + column),
                          column < 3 ? a.Get(row * 3 + column) : b.Get(row * 5 + column - 3));
            }
        }
        a.ExpectGuards();
        b.ExpectGuards();
        output.ExpectGuards();
    }
}

TEST(DefaultInternalLayout, PitchedMatrixPermutePreservesIndependentBatchStridesAndTileTails) {
    for (const auto dtype : { core::dtype::kInt8, core::dtype::kFloat16, core::dtype::kFloat32 }) {
        SCOPED_TRACE(core::DTypeName(dtype));
        const Dims                         input_shape{ 2, 65, 67 }, output_shape{ 2, 67, 65 };
        PirItems                           ops;
        Buffer                             input(dtype, input_shape, 3), output(dtype, output_shape, 7);
        std::vector<std::unique_ptr<Item>> items;
        const pir::AttributeMap            permute_attrs{
                       { "from", ops.builder.int64_attr(2) },
                       { "to",   ops.builder.int64_attr(1) }
        };
        items.push_back(ops.Wire("pd_op.permute_single_axis", { &input.view }, { &output.view }, {}, permute_attrs));
        for (int frame = 0; frame < 2; ++frame) {
            input.Reset(frame ? 5 : 3);
            output.Reset(frame ? 11 : 7);
            for (int64_t i = 0; i < input.Count(); ++i) {
                input.Set(i, i % 97 - 48);
            }
            const auto before = input.Snapshot();
            RunItems(items, Options(), frame == 0);
            for (int64_t b = 0; b < 2; ++b) {
                for (int64_t m = 0; m < 65; ++m) {
                    for (int64_t n = 0; n < 67; ++n) {
                        ASSERT_EQ(output.Get((b * 67 + n) * 65 + m), input.Get((b * 65 + m) * 67 + n));
                    }
                }
            }
            // Different batch pitches and partial M/N tiles must not make a
            // rectangular native call write a sibling row, batch gap or tail.
            input.ExpectUnchanged(before);
            output.ExpectGuards();
        }
    }
}

TEST(DefaultInternalLayout, PitchedSplitConcatReverseSliceAndPermuteKeepLogicalCoordinates) {
    for (const auto dtype : { core::dtype::kInt8, core::dtype::kFloat16, core::dtype::kFloat32 }) {
        SCOPED_TRACE(core::DTypeName(dtype));
        const Dims shape{ 2, 5, 7 }, first{ 2, 2, 7 }, second{ 2, 3, 7 }, permuted{ 3, 2, 7 };
        Buffer     input(dtype, shape), x(dtype, shape), a(dtype, first), b(dtype, second), joined(dtype, shape);
        Buffer     sliced(dtype, second), moved(dtype, permuted), output(dtype, permuted);
        for (int64_t i = 0; i < input.Count(); ++i) {
            input.Set(i, i % 127 - 63);
        }
        PirItems                           ops;
        std::vector<std::unique_ptr<Item>> items;
        items.push_back(ops.Wire("pd_op.copy", { &input.view }, { &x.view }));
        const pir::AttributeMap axis_attr{
            { "axis", ops.builder.int64_attr(1) }
        };
        items.push_back(ops.Wire("pd_op.split", { &x.view }, { &a.view, &b.view }, {}, axis_attr));
        items.push_back(ops.Wire("pd_op.concat", { &b.view, &a.view }, { &joined.view }, {}, axis_attr));
        const pir::AttributeMap slice_attrs{
            { "axes",    ops.Ints({ 1 })  },
            { "starts",  ops.Ints({ 4 })  },
            { "ends",    ops.Ints({ -6 }) },
            { "strides", ops.Ints({ -2 }) }
        };
        items.push_back(ops.Wire("pd_op.slice", { &joined.view }, { &sliced.view }, {}, slice_attrs));
        const pir::AttributeMap permute_attrs{
            { "from", ops.builder.int64_attr(0) },
            { "to",   ops.builder.int64_attr(1) }
        };
        items.push_back(ops.Wire("pd_op.permute_single_axis", { &sliced.view }, { &moved.view }, {}, permute_attrs));
        items.push_back(ops.Wire("pd_op.copy", { &moved.view }, { &output.view }));
        const auto before = input.Snapshot();
        for (int frame = 0; frame < 4; ++frame) {
            SCOPED_TRACE(frame);
            const bool pitched = frame == 1 || frame == 2;
            x.Reset(pitched ? 2 : 0);
            a.Reset(pitched ? 5 : 0);
            b.Reset(pitched ? 7 : 0);
            joined.Reset(pitched ? 11 : 0);
            sliced.Reset(pitched ? 13 : 0);
            moved.Reset(pitched ? 17 + frame : 0);
            RunItems(items, Options(), frame == 0);
            for (int64_t i = 0; i < output.Count(); ++i) {
                const auto    row = i / 7 / 2, batch = i / 7 % 2, channel = i % 7;
                // Split [0,1] / [2,3,4], concatenate second then first,
                // select positions [4,2,0], then move B behind W.
                const int64_t original_row[] = { 1, 4, 2 };
                EXPECT_EQ(output.Get(i), input.Get((batch * 5 + original_row[row]) * 7 + channel));
            }
            for (const auto * buffer : { &x, &a, &b, &joined, &sliced, &moved, &output }) {
                buffer->ExpectGuards();
            }
            input.ExpectUnchanged(before);
        }
    }
}

// Compact numerical operator tests own the arithmetic oracles. These cases
// isolate descriptor forwarding: changing physical storage must preserve the
// compact result and leave every unrelated byte untouched.
void SetAdapterValues(Buffer & buffer, double offset = 0) {
    for (int64_t i = 0; i < buffer.Count(); ++i) {
        buffer.Set(i, offset + (i * 7 % 23 - 11) / 16.);
    }
}

TEST(DefaultInternalLayout, PitchedAttentionForwardsAllOperandAndResultDescriptors) {
    for (const auto dtype : { core::dtype::kFloat32, core::dtype::kFloat16 }) {
        Buffer                             q(dtype, { 2, 2, 5, 3 }), k(dtype, { 2, 2, 5, 3 }), v(dtype, { 2, 2, 5, 4 });
        Buffer                             mask(dtype, { 1, 2, 5, 5 }), y(dtype, { 2, 2, 5, 4 });
        PirItems                           ops;
        std::vector<std::unique_ptr<Item>> items;
        const pir::AttributeMap            attrs{
                       { "q_num_heads",  ops.builder.int64_attr(2)   },
                       { "kv_num_heads", ops.builder.int64_attr(2)   },
                       { "qk_scale",     ops.builder.float_attr(.5f) }
        };
        items.push_back(ops.Wire("pd_op.attention", { &q.view, &k.view, &v.view, &mask.view }, { &y.view }, {}, attrs));
        CompactReference reference;
        for (int frame = 0; frame < 4; ++frame) {
            const bool pitched = frame == 1 || frame == 2;
            q.Reset(pitched ? 2 : 0);
            k.Reset(pitched ? 5 : 0);
            v.Reset(pitched ? 7 : 0);
            mask.Reset(pitched ? 11 : 0);
            y.Reset(pitched ? 13 + frame : 0);
            for (auto * buffer : { &q, &k, &v, &mask }) {
                SetAdapterValues(*buffer);
            }
            const auto before_q = q.Snapshot(), before_k = k.Snapshot(), before_v = v.Snapshot(),
                       before_mask = mask.Snapshot();
            RunItems(items, Options(), frame == 0);
            reference.Check(frame, { &y }, dtype == core::dtype::kFloat16 ? .003 : 2e-6);
            q.ExpectUnchanged(before_q);
            k.ExpectUnchanged(before_k);
            v.ExpectUnchanged(before_v);
            mask.ExpectUnchanged(before_mask);
            y.ExpectGuards();
        }
    }
}

TEST(DefaultInternalLayout, PitchedYoloDecodeForwardsBroadcastOperandsAndResult) {
    for (const auto dtype : { core::dtype::kFloat32, core::dtype::kFloat16 }) {
        Buffer raw(dtype, { 2, 19, 7 }), weight(dtype, { 1, 4, 1, 1 });
        Buffer left(dtype, { 2, 2, 1 }), right(dtype, { 1, 2, 7 });
        Buffer divisor(dtype, { 1 }), scale(dtype, { 1, 7 }), y(dtype, { 2, 7, 7 });
        SetAdapterValues(weight, .25);
        divisor.Set(0, 2);
        PirItems                           ops;
        std::vector<std::unique_ptr<Item>> items;
        const pir::AttributeMap            attrs{
                       { "classnum", ops.builder.int64_attr(3) },
                       { "gridnum",  ops.builder.int64_attr(4) }
        };
        items.push_back(ops.Wire("pd_op.yolo_decode",
                                 { &raw.view, &weight.view, &left.view, &right.view, &divisor.view, &scale.view },
                                 { &y.view }, { 1 }, attrs));
        CompactReference reference;
        const auto       before_weight = weight.Snapshot();
        for (int frame = 0; frame < 4; ++frame) {
            const bool pitched = frame == 1 || frame == 2;
            raw.Reset(pitched ? 2 : 0);
            left.Reset(pitched ? 5 : 0);
            right.Reset(pitched ? 7 : 0);
            scale.Reset(pitched ? 11 : 0);
            y.Reset(pitched ? 13 + frame : 0);
            SetAdapterValues(raw);
            SetAdapterValues(left, 1);
            SetAdapterValues(right, 2);
            SetAdapterValues(scale, 1);
            const auto before = raw.Snapshot();
            RunItems(items, Options(), frame == 0);
            reference.Check(frame, { &y }, dtype == core::dtype::kFloat16 ? .01 : 2e-6);
            raw.ExpectUnchanged(before);
            weight.ExpectUnchanged(before_weight);
            for (const auto * buffer : { &raw, &left, &right, &scale, &y }) {
                buffer->ExpectGuards();
            }
        }
    }
}

TEST(DefaultInternalLayout, PitchedSEUsesWholeSpatialReductionBeforeFinalGating) {
    for (const auto dtype : { core::dtype::kFloat32, core::dtype::kFloat16, core::dtype::kInt8 }) {
        const auto compute_dtype = dtype == core::dtype::kInt8 ? core::dtype::kFloat16 : dtype;
        Buffer     x(dtype, { 2, 3, 5, 7 }), y(dtype, x.Shape());
        Buffer     w0(compute_dtype, { 5, 7, 1, 1 }), b0(compute_dtype, { 5 }), w1(compute_dtype, { 7, 5, 1, 1 }),
            b1(compute_dtype, { 7 });
        Buffer xs(core::dtype::kFloat32, { 1 }), xz(core::dtype::kInt8, { 1 }), gs(core::dtype::kFloat32, { 1 }),
            gz(core::dtype::kInt8, { 1 }), ys(core::dtype::kFloat32, { 1 }), yz(core::dtype::kInt8, { 1 });
        xs.Set(0, .0625);
        xz.Set(0, 7);
        gs.Set(0, 1. / 256);
        gz.Set(0, -128);
        ys.Set(0, .03125);
        yz.Set(0, -3);
        for (auto * buffer : { &w0, &b0, &w1, &b1 }) {
            SetAdapterValues(*buffer);
        }
        PirItems                ops;
        const pir::AttributeMap se_attrs = {
            { "c0",        ops.builder.int64_attr(5)                                            },
            { "c1",        ops.builder.int64_attr(7)                                            },
            { "precision", ops.builder.str_attr(dtype == core::dtype::kInt8 ? "int8" : "float") }
        };
        std::vector<std::unique_ptr<Item>> items;
        items.push_back(dtype == core::dtype::kInt8 ?
                            ops.Wire("pd_op.se_module",
                                     { &x.view, &w0.view, &b0.view, &w1.view, &b1.view, &xs.view, &xz.view, &gs.view,
                                       &gz.view, &ys.view, &yz.view },
                                     { &y.view }, { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 }, se_attrs) :
                            ops.Wire("pd_op.se_module", { &x.view, &w0.view, &b0.view, &w1.view, &b1.view },
                                     { &y.view }, { 1, 2, 3, 4 }, se_attrs));
        CompactReference reference;
        for (int frame = 0; frame < 4; ++frame) {
            const bool pitched = frame == 1 || frame == 2;
            x.Reset(pitched ? 3 : 0);
            y.Reset(pitched ? 7 + frame : 0);
            if (dtype == core::dtype::kInt8) {
                for (int64_t i = 0; i < x.Count(); ++i) {
                    x.Set(i, (i * 13 + 5) % 151 - 72);
                }
            } else {
                SetAdapterValues(x);
            }
            const auto before = x.Snapshot();
            RunItems(items, Options(), frame == 0);
            reference.Check(frame, { &y },
                            dtype == core::dtype::kInt8    ? 0 :
                            dtype == core::dtype::kFloat16 ? .003 :
                                                             2e-6);
            x.ExpectUnchanged(before);
            y.ExpectGuards();
        }
    }
}

TEST(DefaultInternalLayout, PitchedGatherAndIncompatibleReshapeMaterializeLogicalOrder) {
    for (const auto dtype : { core::dtype::kInt8, core::dtype::kFloat16, core::dtype::kFloat32, core::dtype::kInt64 }) {
        Buffer x(dtype, { 2, 5, 7 }), indices(core::dtype::kInt64, { 3 }), gathered(dtype, { 2, 3, 7 }),
            y(dtype, { 2, 21 });
        indices.Set(0, 4);
        indices.Set(1, -4);
        indices.Set(2, 2);
        PirItems                           ops;
        std::vector<std::unique_ptr<Item>> items;
        const pir::AttributeMap            gather_attrs{
                       { "axis", ops.builder.int64_attr(1) }
        };
        items.push_back(ops.Wire("pd_op.gather", { &x.view, &indices.view }, { &gathered.view }, { 1 }, gather_attrs));
        const pir::AttributeMap view_attrs{
            { "shape", ops.Ints(y.Shape()) }
        };
        items.push_back(ops.Wire("pd_op.reshape", { &gathered.view }, { &y.view }, {}, view_attrs));
        for (int frame = 0; frame < 4; ++frame) {
            const bool pitched = frame == 1 || frame == 2;
            x.Reset(pitched ? 3 : 0);
            gathered.Reset(pitched ? 7 : 0);
            y.Reset(pitched ? 11 + frame : 0);
            for (int64_t i = 0; i < x.Count(); ++i) {
                x.Set(i, i % 127 - 63);
            }
            RunItems(items, Options(), frame == 0);
            const int64_t rows[] = { 4, 1, 2 };
            for (int64_t i = 0; i < y.Count(); ++i) {
                EXPECT_EQ(y.Get(i), x.Get((i / 21 * 5 + rows[i / 7 % 3]) * 7 + i % 7));
            }
            x.ExpectGuards();
            gathered.ExpectGuards();
            y.ExpectGuards();
        }
    }
}

// Moving Q/DQ to dispatch must retain independent residual encoding and
// broadcast addressing when the two integer sources have different pitches.
TEST(DefaultInternalLayout, SkipNormalizationQuantizationPreservesPitchedBroadcastInputs) {
    const Dims original{ 2, 3, 7 }, skip_shape{ 1, 3, 7 }, affine{ 7 };
    Buffer     x(core::dtype::kInt8, original), skip(core::dtype::kInt8, skip_shape), y(core::dtype::kInt8, original);
    Buffer     gamma(core::dtype::kFloat32, affine), bias(core::dtype::kFloat32, affine);
    Buffer     xs(core::dtype::kFloat32, {}), xz(core::dtype::kInt8, {}), ss(core::dtype::kFloat32, {}),
        sz(core::dtype::kInt8, {}), ys(core::dtype::kFloat32, {}), yz(core::dtype::kInt8, {});
    xs.Set(0, .0625);
    xz.Set(0, 3);
    ss.Set(0, .03125);
    sz.Set(0, -5);
    ys.Set(0, .03125);
    yz.Set(0, -7);
    PirItems                           ops;
    std::vector<std::unique_ptr<Item>> items;
    const pir::AttributeMap            attrs{
                   { "axis",        ops.builder.int64_attr(-1)    },
                   { "epsilon",     ops.builder.float_attr(1e-4f) },
                   { "precision",   ops.builder.str_attr("int8")  },
                   { "output_mask", ops.builder.int64_attr(1)     }
    };
    items.push_back(ops.Wire(
        "pd_op.skip_simplified_layer_norm",
        { &x.view, &skip.view, &gamma.view, &bias.view, &xs.view, &xz.view, &ss.view, &sz.view, &ys.view, &yz.view },
        { &y.view }, { 4, 5, 6, 7, 8, 9 }, attrs));
    const auto narrow = [](float value) {
        return float(_spe_fp16_(value));
    };
    for (int frame = 0; frame < 3; ++frame) {
        const Dims shape = frame == 2 ? Dims{ 3, 3, 7 } : original;
        x.Reset(shape, frame ? 5 : 0);
        skip.Reset(frame ? 9 : 0);
        y.Reset(shape, frame ? 13 : 0);
        gamma.Reset(frame ? 3 : 0);
        bias.Reset(frame ? 7 : 0);
        for (int64_t i = 0; i < x.Count(); ++i) {
            x.Set(i, int(i * 13 % 101) - 47);
        }
        for (int64_t i = 0; i < skip.Count(); ++i) {
            skip.Set(i, int(i * 7 % 19) - 11);
        }
        for (int64_t c = 0; c < 7; ++c) {
            gamma.Set(c, .75 + (c % 5) / 16.);
            bias.Set(c, (c - 3) / 32.);
        }
        const auto x_snapshot = x.Snapshot(), skip_snapshot = skip.Snapshot();
        const auto gamma_snapshot = gamma.Snapshot(), bias_snapshot = bias.Snapshot();
        RunItems(items, Options(), frame == 0);
        for (int64_t row = 0; row < x.Count() / 7; ++row) {
            float values[7], square = 0;
            for (int64_t c = 0; c < 7; ++c) {
                values[c] = narrow(float(x.Get(row * 7 + c) - 3) * .0625f) +
                            narrow(float(skip.Get((row % 3) * 7 + c) + 5) * .03125f) + narrow(float(bias.Get(c)));
                square += values[c] * values[c];
            }
            const float inverse = 1.f / std::sqrt(square / 7.f + 1e-4f);
            for (int64_t c = 0; c < 7; ++c) {
                const float real     = narrow(values[c] * inverse * narrow(float(gamma.Get(c))));
                const float expected = std::clamp(std::nearbyint(real * 32.f) - 7.f, -128.f, 127.f);
                EXPECT_NEAR(y.Get(row * 7 + c), expected, 1.);
            }
        }
        x.ExpectUnchanged(x_snapshot);
        skip.ExpectUnchanged(skip_snapshot);
        gamma.ExpectUnchanged(gamma_snapshot);
        bias.ExpectUnchanged(bias_snapshot);
        for (const auto * buffer : { &x, &skip, &y, &gamma, &bias }) {
            buffer->ExpectGuards();
        }
    }
}

// The kernels only see NC rows. This proves the dispatch's ND region mapping,
// direct-to-gather decisions and workspace refresh while descriptors stay fixed.
TEST(DefaultInternalLayout, ExtendedNormalizationRefreshesPitchedSuffixAndGroupRows) {
    struct Case {
        bool       grouped;
        DLDataType dtype;
    };

    for (const auto test : {
             Case{ false, core::dtype::kFloat16 },
             Case{ true,  core::dtype::kFloat32 },
             Case{ true,  core::dtype::kInt8    }
    }) {
        SCOPED_TRACE(test.grouped ? "group" : "rms");
        SCOPED_TRACE(core::DTypeName(test.dtype));
        const bool       quantized    = test.dtype == core::dtype::kInt8;
        const bool       half         = quantized || test.dtype == core::dtype::kFloat16;
        const DLDataType affine_dtype = quantized ? core::dtype::kFloat32 : test.dtype;
        const Dims       original{ 2, 5, 3, 8 }, affine = test.grouped ? Dims{ 8 } : Dims{ 3, 8 };
        Buffer           input(test.dtype, original), x(test.dtype, original), y(test.dtype, original),
            output(test.dtype, original);
        Buffer gamma(affine_dtype, affine), beta(affine_dtype, affine);
        Buffer xs(core::dtype::kFloat32, {}), xz(core::dtype::kInt8, {}), ys(core::dtype::kFloat32, {}),
            yz(core::dtype::kInt8, {});
        xs.Set(0, .0625);
        xz.Set(0, 3);
        ys.Set(0, .03125);
        yz.Set(0, -7);
        const auto xs_snapshot = xs.Snapshot(), xz_snapshot = xz.Snapshot(), ys_snapshot = ys.Snapshot(),
                   yz_snapshot = yz.Snapshot();
        PirItems          ops;
        const auto        norm_kind  = test.grouped ? "pd_op.group_norm" : "pd_op.rms_norm";
        pir::AttributeMap norm_attrs = {
            { "axis",       ops.builder.int64_attr(2)                          },
            { "epsilon",    ops.builder.float_attr(1e-4f)                      },
            { "stash_type", ops.builder.int64_attr(1)                          },
            { "precision",  ops.builder.str_attr(quantized ? "int8" : "float") }
        };
        if (test.grouped) {
            norm_attrs.insert({
                { "channel_axis",     ops.builder.int64_attr(3) },
                { "groups",           ops.builder.int64_attr(2) },
                { "group_affine",     ops.builder.int64_attr(0) },
                { "round_normalized", ops.builder.int64_attr(1) }
            });
        }
        std::vector<std::unique_ptr<Item>> items;
        items.push_back(ops.Wire("pd_op.copy", { &input.view }, { &x.view }));
        if (quantized) {
            items.push_back(ops.Wire(norm_kind,
                                     { &x.view, &gamma.view, &beta.view, &xs.view, &xz.view, &ys.view, &yz.view },
                                     { &y.view }, { 3, 4, 5, 6 }, norm_attrs));
        } else if (test.grouped) {
            items.push_back(ops.Wire(norm_kind,
                                     { &x.view, &gamma.view, &beta.view, nullptr, nullptr, nullptr, nullptr },
                                     { &y.view }, {}, norm_attrs));
        } else {
            items.push_back(ops.Wire(norm_kind, { &x.view, &gamma.view, nullptr, nullptr, nullptr, nullptr },
                                     { &y.view }, {}, norm_attrs));
        }
        items.push_back(ops.Wire("pd_op.copy", { &y.view }, { &output.view }));
        const auto * x_descriptor = &x.view;
        const auto * y_descriptor = &y.view;
        for (int frame = 0; frame < 4; ++frame) {
            SCOPED_TRACE(frame);
            const Dims shape   = frame == 2 ? Dims{ 3, 2, 3, 8 } : original;
            const bool pitched = frame == 1 || frame == 2;
            input.Reset(shape, 0);
            output.Reset(shape, 0);
            x.Reset(shape, pitched ? 3 + frame : 0);
            y.Reset(shape, pitched ? 9 + frame : 0);
            gamma.Reset(pitched ? 5 + frame : 0);
            beta.Reset(pitched ? 7 + frame : 0);
            for (int64_t i = 0; i < input.Count(); ++i) {
                input.Set(i, quantized ? int(i * 13 % 101) - 47 : (int(i * 13 % 101) - 47) / 32.);
            }
            for (int64_t i = 0; i < gamma.Count(); ++i) {
                gamma.Set(i, .75 + (i % 5) / 16.);
                beta.Set(i, (int(i % 7) - 3) / 32.);
            }
            const auto gamma_snapshot = gamma.Snapshot(), beta_snapshot = beta.Snapshot();
            RunItems(items, Options(), frame == 0);
            EXPECT_EQ(items[1]->GetInputs()[0], x_descriptor);
            EXPECT_EQ(items[1]->GetOutputs()[0], y_descriptor);
            EXPECT_EQ(items[1]->DispatchName(),
                      test.grouped ? (quantized ? "group_norm_int8" : "group_norm") : "rms_norm");
            const int64_t spatial = shape[1] * shape[2], channels = test.grouped ? spatial * 4 : 24;
            const int64_t rows  = input.Count() / channels;
            const auto    index = [&](int64_t row, int64_t c) {
                return test.grouped ? ((row / 2 * spatial + c / 4) * 8 + row % 2 * 4 + c % 4) : row * channels + c;
            };
            const auto narrow = [&](float v) {
                return half ? float(_spe_fp16_(v)) : v;
            };
            for (int64_t row = 0; row < rows; ++row) {
                std::vector<float> values(channels);
                float              mean = 0, square = 0;
                for (int64_t c = 0; c < channels; ++c) {
                    values[c] = quantized ? narrow(float(input.Get(index(row, c)) - 3) * .0625f) :
                                            float(input.Get(index(row, c)));
                    if (test.grouped) {
                        mean += values[c];
                    }
                    square += values[c] * values[c];
                }
                mean /= float(channels);
                const float deviation = std::sqrt(square / float(channels) - mean * mean + 1e-4f);
                for (int64_t c = 0; c < channels; ++c) {
                    const auto channel  = test.grouped ? row % 2 * 4 + c % 4 : c;
                    float      expected = narrow((values[c] - mean) / deviation);
                    expected            = narrow(expected * narrow(float(gamma.Get(channel))));
                    if (test.grouped) {
                        expected = narrow(expected + narrow(float(beta.Get(channel))));
                    }
                    if (quantized) {
                        expected = std::clamp(std::nearbyint(expected * 32) - 7, -128.f, 127.f);
                    }
                    EXPECT_NEAR(output.Get(index(row, c)), expected, quantized ? 1. : half ? .003 : 2e-5);
                }
            }
            for (const auto * buffer : { &input, &x, &y, &output, &gamma, &beta }) {
                buffer->ExpectGuards();
            }
            gamma.ExpectUnchanged(gamma_snapshot);
            beta.ExpectUnchanged(beta_snapshot);
            xs.ExpectUnchanged(xs_snapshot);
            xz.ExpectUnchanged(xz_snapshot);
            ys.ExpectUnchanged(ys_snapshot);
            yz.ExpectUnchanged(yz_snapshot);
        }
    }
}

// A stable dispatch must switch between matrix views and gathered ND spatial
// rows, while runtime affine payloads and the batch extent change each frame.
TEST(DefaultInternalLayout, SpatialNormalizationRefreshesDirectAndGatherPlans) {
    for (const auto dtype : { core::dtype::kFloat32, core::dtype::kFloat16 }) {
        for (const bool channel_last : { false, true }) {
            const Dims original = channel_last ? Dims{ 2, 3, 5, 10 } : Dims{ 2, 10, 3, 5 };
            Buffer     x(dtype, original), y(dtype, original), gamma(dtype, { 10 }), beta(dtype, { 10 });
            PirItems   ops;
            std::vector<std::unique_ptr<Item>> items;
            const pir::AttributeMap            attrs{
                           { "channel_axis", ops.builder.int64_attr(channel_last ? -1 : 1) },
                           { "epsilon",      ops.builder.float_attr(1e-5f)                 }
            };
            items.push_back(ops.Wire("pd_op.instance_norm",
                                     { &x.view, &gamma.view, &beta.view, nullptr, nullptr, nullptr, nullptr },
                                     { &y.view }, {}, attrs));
            for (int frame = 0; frame < 4; ++frame) {
                const Dims    shape   = frame == 2 ? (channel_last ? Dims{ 3, 7, 10 } : Dims{ 3, 10, 7 }) : original;
                const int64_t spatial = frame == 2 ? 7 : 15;
                x.Reset(shape, frame == 1 || frame == 2 ? 3 : 0);
                y.Reset(shape, frame == 1 || frame == 2 ? 9 : 0);
                for (int64_t i = 0; i < x.Count(); ++i) {
                    x.Set(i, (int(i * 7 % 37) - 18) / 16.);
                }
                for (int64_t c = 0; c < 10; ++c) {
                    gamma.Set(c, .75 + c / 32. + frame / 16.);
                    beta.Set(c, (c - 4) / 64. + frame / 32.);
                }
                const auto before = x.Snapshot();
                RunItems(items, Options(), frame == 0);
                for (int64_t n = 0; n < shape[0]; ++n) {
                    for (int64_t c = 0; c < 10; ++c) {
                        const auto index = [&](int64_t sp) {
                            return channel_last ? (n * spatial + sp) * 10 + c : (n * 10 + c) * spatial + sp;
                        };
                        float mean = 0, square = 0;
                        for (int64_t sp = 0; sp < spatial; ++sp) {
                            mean += float(x.Get(index(sp)));
                        }
                        mean /= spatial;
                        for (int64_t sp = 0; sp < spatial; ++sp) {
                            const float v = float(x.Get(index(sp))) - mean;
                            square += v * v;
                        }
                        const float inverse = 1.f / std::sqrt(square / spatial + 1e-5f);
                        for (int64_t sp = 0; sp < spatial; ++sp) {
                            const float expected =
                                (float(x.Get(index(sp))) - mean) * inverse * float(gamma.Get(c)) + float(beta.Get(c));
                            EXPECT_NEAR(y.Get(index(sp)),
                                        dtype == core::dtype::kFloat16 ? float(_spe_fp16_(expected)) : expected,
                                        dtype == core::dtype::kFloat16 ? .002 : 3e-6);
                        }
                    }
                }
                x.ExpectUnchanged(before);
                x.ExpectGuards();
                y.ExpectGuards();
                gamma.ExpectGuards();
                beta.ExpectGuards();
            }
        }
    }
}

// Worker starts can be inside a broadcast reuse segment. Gamma and pre-bias
// vary by batch and on each Run, while a pitched statistic cannot be dense N.
TEST(DefaultInternalLayout, SuffixNormalizationClipsBatchesAtAffineAndStatisticBoundaries) {
    for (const bool pitched : { false, true }) {
        const Dims shape{ 2, 5, 7 }, affine_shape{ 2, 1, 7 }, stat_shape{ 2, 5, 1 };
        Buffer     x(core::dtype::kFloat16, shape), skip(core::dtype::kFloat16, shape),
            gamma(core::dtype::kFloat16, affine_shape), bias(core::dtype::kFloat16, affine_shape),
            y(core::dtype::kFloat16, shape), mean(core::dtype::kFloat32, stat_shape),
            inverse(core::dtype::kFloat32, stat_shape), residual(core::dtype::kFloat16, shape);
        PirItems                           ops;
        std::vector<std::unique_ptr<Item>> items;
        const pir::AttributeMap            attrs{
                       { "axis",        ops.builder.int64_attr(-1)    },
                       { "epsilon",     ops.builder.float_attr(1e-5f) },
                       { "output_mask", ops.builder.int64_attr(15)    }
        };
        items.push_back(ops.Wire(
            "pd_op.skip_simplified_layer_norm",
            { &x.view, &skip.view, &gamma.view, &bias.view, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr },
            { &y.view, &mean.view, &inverse.view, &residual.view }, {}, attrs));
        for (int frame = 0; frame < 2; ++frame) {
            x.Reset(pitched ? 3 : 0);
            skip.Reset(0);
            y.Reset(pitched ? 7 : 0);
            gamma.Reset(pitched ? 5 : 0);
            bias.Reset(pitched ? 9 : 0);
            mean.Reset(pitched ? 11 : 0);
            inverse.Reset(pitched ? 13 : 0);
            residual.Reset(pitched ? 17 : 0);
            for (int64_t i = 0; i < x.Count(); ++i) {
                x.Set(i, 16 + (int(i % 13) - 6) / 16.);
                skip.Set(i, (int(i % 7) - 3) / 1024.);
            }
            for (int64_t i = 0; i < gamma.Count(); ++i) {
                gamma.Set(i, .75 + i / 64. + frame / 8.);
                bias.Set(i, (int(i % 5) - 2) / 1024. + frame / 32.);
            }
            RunItems(items, Options(), frame == 0);
            for (int64_t row = 0; row < 10; ++row) {
                float values[7], square = 0;
                for (int64_t c = 0; c < 7; ++c) {
                    values[c] =
                        float(x.Get(row * 7 + c)) + float(skip.Get(row * 7 + c)) + float(bias.Get(row / 5 * 7 + c));
                    square += values[c] * values[c];
                }
                const float inv = 1.f / std::sqrt(square / 7 + 1e-5f);
                EXPECT_FLOAT_EQ(mean.Get(row), 0.f);
                EXPECT_NEAR(inverse.Get(row), inv, 1e-7);
                for (int64_t c = 0; c < 7; ++c) {
                    EXPECT_EQ(residual.Get(row * 7 + c), float(_spe_fp16_(values[c])));
                    EXPECT_NEAR(y.Get(row * 7 + c),
                                float(_spe_fp16_(values[c] * inv * float(gamma.Get(row / 5 * 7 + c)))), .002);
                }
            }
            for (const auto * buffer : { &x, &skip, &gamma, &bias, &y, &mean, &inverse, &residual }) {
                buffer->ExpectGuards();
            }
        }
    }
}

TEST(DefaultExecutionStages, UnifiedArenaSharesStaggeredActivationAndWorkspace) {
    // Stage 0: Neg -> large A [0, 2)
    // Stage 1: ReduceSum -> tiny B [1, 3) (A dies at epoch 2)
    // Stage 2: Softmax on B -> external y, with workspace W [2, 3)
    // Disjoint A and W share the same unified arena so TemporaryBytes < align(A) + align(B) + align(W).
    const auto dtype = core::dtype::kFloat32;
    const Dims big{ 64, 64 };
    const Dims small{ 1, 64 };
    Builder    builder("staggered_activation_workspace");
    builder.AddInput("x", big, dtype);
    builder.AddTensor("a", big, dtype);
    builder.AddTensor("b", small, dtype);
    builder.AddOutput("y", small, dtype);
    builder.AddNode("neg", "Neg", { "x" }, { "a" });
    auto & reduce = builder.AddNode("reduce", "ReduceMean", { "a" }, { "b" });
    reduce.SetSinceVersion(13);
    reduce.AddAttribute("axes", Dims{ 0 });
    reduce.AddAttribute("keepdims", 1);
    auto & softmax = builder.AddNode("softmax", "Softmax", { "b" }, { "y" });
    softmax.SetSinceVersion(13);
    softmax.AddAttribute("axis", 1);

    Buffer x(dtype, big), y(dtype, small);
    for (int64_t i = 0; i < x.Count(); ++i) {
        x.Set(i, static_cast<double>(i % 7) - 3.0);
    }
    auto         executor = CompileGraph(builder.Build(),
                                         {
                                     { "x", &x }
    },
                                         {});
    const auto & native   = dynamic_cast<const operator_impl::SpineDefaultGraphExecutor &>(*executor);
    const size_t a_bytes  = utils::ceil_align<size_t>(big[0] * big[1] * sizeof(float), SPINE_CACHE_LINE);
    const size_t b_bytes  = utils::ceil_align<size_t>(small[0] * small[1] * sizeof(float), SPINE_CACHE_LINE);
    const size_t ws_bytes = native.WorkspaceBytes();
    ASSERT_GT(ws_bytes, 0u);
    EXPECT_EQ(native.TemporaryBytes(), b_bytes + std::max(a_bytes, ws_bytes));
    EXPECT_LT(native.TemporaryBytes(), a_bytes + b_bytes + ws_bytes);
    EXPECT_EQ(native.ArenaCapacityBytes(), native.TemporaryBytes());

    executor->BindOutputs({ &y.view });
    ASSERT_TRUE(executor->Predict().ok());
    double sum_exp = 0.0;
    for (int64_t c = 0; c < 64; ++c) {
        double col_mean = 0.0;
        for (int64_t r = 0; r < 64; ++r) {
            col_mean += -x.Get(r * 64 + c);
        }
        col_mean /= 64.0;
        sum_exp += std::exp(col_mean);
    }
    for (int64_t c = 0; c < 64; ++c) {
        double col_mean = 0.0;
        for (int64_t r = 0; r < 64; ++r) {
            col_mean += -x.Get(r * 64 + c);
        }
        col_mean /= 64.0;
        EXPECT_NEAR(y.Get(c), std::exp(col_mean) / sum_exp, 1e-5);
    }
    y.ExpectGuards();
}

TEST(DefaultExecutionStages, SingleWorkerReusesSiblingWorkspaceAndPreservesStages) {
    const auto dtype = core::dtype::kFloat32;
    Builder    builder("single_worker_parallel_softmax");
    builder.AddInput("x", { 6, 32 }, dtype);
    builder.AddTensor("a", { 3, 32 }, dtype);
    builder.AddTensor("b", { 3, 32 }, dtype);
    auto & split = builder.AddNode("split", "Split", { "x" }, { "a", "b" });
    split.AddAttribute("axis", 0);
    split.AddAttribute("split", Dims{ 3, 3 });
    for (const std::string name : { "a", "b" }) {
        builder.AddTensor(name + "_rows", { 3, 32 }, dtype);
        auto & op = builder.AddNode(name + "_softmax", "Softmax", { name }, { name + "_rows" });
        op.SetSinceVersion(13);
        op.AddAttribute("axis", 1);
    }
    builder.AddOutput("y", { 3, 32 }, dtype);
    builder.AddNode("join", "Add", { "a_rows", "b_rows" }, { "y" });

    const auto graph            = builder.Build();
    const auto run_with_workers = [&](uint32_t workers) {
        framework::SpineExecutorOptions rt;
        rt.num_threads          = workers;
        rt.core_arch_info.value = Options(workers).arch;
        operator_impl::SpineDefaultGraphExecutor exec(std::make_unique<framework::SpineGraph>(*graph), rt);
        exec.Compile();
        EXPECT_EQ(exec.ExecutionStages().size(), 2u);
        EXPECT_EQ(exec.ExecutionStages().front().size(), 2u);

        Buffer x(dtype, { 6, 32 }), y(dtype, { 3, 32 });
        for (int64_t i = 0; i < y.Count(); ++i) {
            x.Set(i, 0);
            x.Set(i + y.Count(), i % 32 == 0 ? 1 : 0);
        }
        exec.BindInputs({ &x.view });
        exec.PrepareForRun();
        exec.BindOutputs({ &y.view });
        EXPECT_TRUE(exec.Predict().ok());
        for (int64_t i = 0; i < y.Count(); ++i) {
            EXPECT_NEAR(y.Get(i), 1. / 32 + std::exp(x.Get(i + y.Count())) / (31 + std::exp(1.)), 1e-5);
        }
        y.ExpectGuards();
        const size_t ws0 =
            utils::ceil_align<size_t>(exec.OperatorAt(exec.ExecutionStages()[0][0]).WorkspaceBytes(), SPINE_CACHE_LINE);
        const size_t ws1 =
            utils::ceil_align<size_t>(exec.OperatorAt(exec.ExecutionStages()[0][1]).WorkspaceBytes(), SPINE_CACHE_LINE);
        return std::tuple{ exec.TemporaryBytes(), exec.WorkspaceBytes(), ws0, ws1 };
    };

    const auto [temp1, ws_stat1, ws1_0, ws1_1] = run_with_workers(1);
    const auto [temp2, ws_stat2, ws2_0, ws2_1] = run_with_workers(2);
    const size_t act_bytes                     = utils::ceil_align<size_t>(3 * 32 * sizeof(float), SPINE_CACHE_LINE);
    ASSERT_GT(ws1_0, 0u);
    ASSERT_EQ(ws1_0, ws1_1);
    ASSERT_GT(ws2_0, 0u);
    ASSERT_EQ(ws2_0, ws2_1);
    // Single worker packs sibling workspaces sequentially (2*A + W); two workers keep them concurrent (2*A + 2*W).
    EXPECT_EQ(ws_stat1, ws1_0);
    EXPECT_EQ(temp1, 2 * act_bytes + ws1_0);
    EXPECT_EQ(ws_stat2, ws2_0 + ws2_1);
    EXPECT_EQ(temp2, 2 * act_bytes + ws2_0 + ws2_1);
}

TEST(DefaultExecutionStages, SingleWorkerReusesExpiredSiblingActivations) {
    // Stage 0: Neg(x) -> a [64, 64] (big, zero workspace)
    // Stage 1: ReduceMean(a, axis=0) -> p [1, 64] (tiny, zero workspace)
    // Stage 2 (two direct children of p, both zero workspace):
    //   op0: Add(a, p) -> y0 [64, 64]  (external output; last use of a!)
    //   op1: Add(x, p) -> big_b [64, 64] (big internal activation!)
    // Stage 3: Relu(big_b) -> y1 [64, 64] (external output)
    // Under workers == 2 (stage epochs), a [0,3) and big_b [2,4) overlap -> 2*big + tiny.
    // Under workers == 1 (op-sequential epochs), a [0,3) dies before big_b [3,5) starts -> 1*big + tiny.
    const auto dtype = core::dtype::kFloat32;
    const Dims big{ 64, 64 };
    const Dims tiny{ 1, 64 };
    Builder    builder("single_worker_sibling_activation_reuse");
    builder.AddInput("x", big, dtype);
    builder.AddTensor("a", big, dtype);
    builder.AddTensor("p", tiny, dtype);
    builder.AddTensor("big_b", big, dtype);
    builder.AddOutput("y0", big, dtype);
    builder.AddOutput("y1", big, dtype);
    builder.AddNode("neg", "Neg", { "x" }, { "a" });
    auto & red = builder.AddNode("red", "ReduceMean", { "a" }, { "p" });
    red.SetSinceVersion(13);
    red.AddAttribute("axes", Dims{ 0 });
    red.AddAttribute("keepdims", 1);
    // SpineGraph's LIFO topological sort emits the later-added consumer of p (out0) first in Stage 2,
    // so under workers == 1 out0 finishes and expires a before add_b allocates big_b.
    builder.AddNode("add_b", "Add", { "x", "p" }, { "big_b" }).SetSinceVersion(13);
    builder.AddNode("out0", "Add", { "a", "p" }, { "y0" }).SetSinceVersion(13);
    builder.AddNode("out1", "Relu", { "big_b" }, { "y1" });

    const auto graph            = builder.Build();
    const auto run_with_workers = [&](uint32_t workers) {
        framework::SpineExecutorOptions rt;
        rt.num_threads          = workers;
        rt.core_arch_info.value = Options(workers).arch;
        operator_impl::SpineDefaultGraphExecutor exec(std::make_unique<framework::SpineGraph>(*graph), rt);
        exec.Compile();
        EXPECT_EQ(exec.ExecutionStages().size(), 4u);
        EXPECT_EQ(exec.ExecutionStages()[2].size(), 2u);
        EXPECT_EQ(exec.WorkspaceBytes(), 0u);
        Buffer x(dtype, big), y0(dtype, big), y1(dtype, big);
        for (int64_t i = 0; i < x.Count(); ++i) {
            x.Set(i, static_cast<double>((i % 7) - 3) * 0.25);
        }
        exec.BindInputs({ &x.view });
        exec.PrepareForRun();
        exec.BindOutputs({ &y0.view, &y1.view });
        EXPECT_TRUE(exec.Predict().ok());
        std::vector<double> p_ref(64, 0.0);
        for (int64_t c = 0; c < 64; ++c) {
            for (int64_t r = 0; r < 64; ++r) {
                p_ref[c] += -x.Get(r * 64 + c);
            }
            p_ref[c] /= 64.0;
        }
        for (int64_t r = 0; r < 64; ++r) {
            for (int64_t c = 0; c < 64; ++c) {
                const int64_t idx = r * 64 + c;
                EXPECT_NEAR(y0.Get(idx), -x.Get(idx) + p_ref[c], 1e-4);
                EXPECT_NEAR(y1.Get(idx), std::max(0.0, x.Get(idx) + p_ref[c]), 1e-4);
            }
        }
        y0.ExpectGuards();
        y1.ExpectGuards();
        return exec.TemporaryBytes();
    };

    const size_t temp1  = run_with_workers(1);
    const size_t temp2  = run_with_workers(2);
    const size_t big_b  = utils::ceil_align<size_t>(64 * 64 * sizeof(float), SPINE_CACHE_LINE);
    const size_t tiny_b = utils::ceil_align<size_t>(1 * 64 * sizeof(float), SPINE_CACHE_LINE);
    EXPECT_EQ(temp1, big_b + tiny_b);
    EXPECT_EQ(temp2, 2 * big_b + tiny_b);
}

TEST(DefaultExecutionStages, WorkspaceOnlyGraphPlacesWorkspaceAtZeroOffset) {
    const auto dtype = core::dtype::kFloat32;
    const Dims shape{ 4, 16 };
    Builder    builder("workspace_only_softmax");
    builder.AddInput("x", shape, dtype);
    builder.AddOutput("y", shape, dtype);
    auto & softmax = builder.AddNode("softmax", "Softmax", { "x" }, { "y" });
    softmax.SetSinceVersion(13);
    softmax.AddAttribute("axis", 1);

    Buffer x(dtype, shape), y(dtype, shape);
    for (int64_t i = 0; i < x.Count(); ++i) {
        x.Set(i, i % 16 == 0 ? 1.0 : 0.0);
    }
    auto         executor = CompileGraph(builder.Build(),
                                         {
                                     { "x", &x }
    },
                                         {});
    const auto & native   = dynamic_cast<const operator_impl::SpineDefaultGraphExecutor &>(*executor);
    ASSERT_GT(native.WorkspaceBytes(), 0u);
    EXPECT_EQ(native.TemporaryBytes(), native.WorkspaceBytes());
    EXPECT_EQ(native.ArenaCapacityBytes(), native.WorkspaceBytes());

    executor->BindOutputs({ &y.view });
    ASSERT_TRUE(executor->Predict().ok());
    for (int64_t i = 0; i < y.Count(); ++i) {
        EXPECT_NEAR(y.Get(i), std::exp(x.Get(i)) / (15 + std::exp(1.0)), 1e-5);
    }
    y.ExpectGuards();
}

TEST(DefaultTensorLayoutPlan, PrepareForRunRejectsOldArenaBorrowBeforeGrowth) {
    const auto dtype = core::dtype::kFloat32;
    Builder    builder("reject_borrowed_old_arena");
    builder.AddInput("w", { -1, 4 }, dtype);
    builder.AddInput("x", { 1, 4 }, dtype);
    builder.AddTensor("a", { -1, 4 }, dtype);
    builder.AddOutput("y", { -1, 4 }, dtype);
    builder.AddNode("relu", "Relu", { "w" }, { "a" });
    builder.AddNode("add", "Add", { "a", "x" }, { "y" }).SetSinceVersion(13);

    framework::SpineExecutorOptions rt;
    rt.num_threads          = 2;
    rt.core_arch_info.value = Options(2).arch;
    operator_impl::SpineDefaultGraphExecutor executor(builder.Build(), rt);
    executor.Compile();

    Buffer w_small(dtype, { 4, 4 }), x(dtype, { 1, 4 }), y_small(dtype, { 4, 4 });
    for (int64_t i = 0; i < w_small.Count(); ++i) {
        w_small.Set(i, i + 1);
    }
    for (int64_t i = 0; i < x.Count(); ++i) {
        x.Set(i, 2);
    }
    executor.BindInputs({ &w_small.view, &x.view });
    executor.PrepareForRun();
    executor.BindOutputs({ &y_small.view });
    ASSERT_TRUE(executor.Predict().ok());

    void * const old_internal = FindItem(executor, "pd_op.relu").GetOutput(0).data;
    const size_t old_cap      = executor.ArenaCapacityBytes();
    ASSERT_NE(old_internal, nullptr);
    ASSERT_GT(old_cap, 0u);
    // Larger frame would grow & free the old arena; borrowing old_internal for x must be rejected first.
    Buffer w_big(dtype, { 256, 4 }), y_big(dtype, { 256, 4 });
    for (int64_t i = 0; i < w_big.Count(); ++i) {
        w_big.Set(i, 1);
    }
    DLTensor borrowed_x = x.view;
    borrowed_x.data     = old_internal;
    executor.BindInputs({ &w_big.view, &borrowed_x });
    EXPECT_THROW(executor.PrepareForRun(), std::exception);
    // Logical metrics stay consistent (both 0 when not ready) while retained capacity remains intact.
    EXPECT_EQ(executor.TemporaryBytes(), 0u);
    EXPECT_EQ(executor.WorkspaceBytes(), 0u);
    EXPECT_EQ(executor.ArenaCapacityBytes(), old_cap);
    // Retrying without rebinding must still reject (old arena kept intact) and Predict stays unauthorized.
    EXPECT_THROW(executor.PrepareForRun(), std::exception);
    EXPECT_THROW((void) executor.Predict(), std::exception);

    // Rebinding the original signature restores readiness without reallocation.
    executor.BindInputs({ &w_small.view, &x.view });
    executor.PrepareForRun();
    EXPECT_GT(executor.TemporaryBytes(), 0u);
    EXPECT_EQ(executor.ArenaCapacityBytes(), old_cap);

    // Rebinding the larger valid input grows and executes cleanly.
    executor.BindInputs({ &w_big.view, &x.view });
    executor.PrepareForRun();
    EXPECT_GT(executor.TemporaryBytes(), 0u);
    EXPECT_GE(executor.ArenaCapacityBytes(), executor.TemporaryBytes());
    executor.BindOutputs({ &y_big.view });
    ASSERT_TRUE(executor.Predict().ok());
    for (int64_t i = 0; i < y_big.Count(); ++i) {
        EXPECT_EQ(y_big.Get(i), 3.0);
    }
}

TEST(DefaultTensorLayoutPlan, DynamicShapeCacheEvictionRestoresAliasesAndWorkspaces) {
    // Cache bucket = 2, sequence A -> B -> A -> C -> B with dynamic Split alias offsets + Softmax workspace.
    // A(rows=4) -> B(rows=32, grows arena) -> A(hit #1) -> C(rows=16, evicts B) -> B(miss, redispatches & reuses arena).
    const auto dtype = core::dtype::kFloat32;
    Builder    builder("dynamic_cache_alias_workspace");
    builder.AddInput("x", { -1, 16 }, dtype);
    builder.AddTensor("u", { -1, 16 }, dtype);
    builder.AddTensor("p", { -1, 6 }, dtype);
    builder.AddTensor("q", { -1, 10 }, dtype);
    builder.AddTensor("sp", { -1, 6 }, dtype);
    builder.AddTensor("sq", { -1, 10 }, dtype);
    builder.AddOutput("y", { -1, 16 }, dtype);
    builder.AddNode("relu", "Relu", { "x" }, { "u" });
    auto & split = builder.AddNode("split", "Split", { "u" }, { "p", "q" });
    split.AddAttribute("axis", -1);
    split.AddAttribute("split", Dims{ 6, 10 });
    auto & sm0 = builder.AddNode("sm0", "Softmax", { "p" }, { "sp" });
    sm0.SetSinceVersion(13);
    sm0.AddAttribute("axis", 1);
    auto & sm1 = builder.AddNode("sm1", "Softmax", { "q" }, { "sq" });
    sm1.SetSinceVersion(13);
    sm1.AddAttribute("axis", 1);
    builder.AddNode("concat", "Concat", { "sp", "sq" }, { "y" }).AddAttribute("axis", -1);

    framework::SpineExecutorOptions rt;
    rt.num_threads          = 2;
    rt.core_arch_info.value = Options(2).arch;
    operator_impl::SpineDefaultExecutorOptions opts;
    opts.shape_bucket_size = 2;
    operator_impl::SpineDefaultGraphExecutor executor(builder.Build(), rt, opts);
    executor.Compile();

    size_t                                        peak_cap = 0;
    const std::vector<std::pair<int64_t, size_t>> seq{
        { 4,  0 },
        { 32, 0 },
        { 4,  1 },
        { 16, 1 },
        { 32, 1 },
    };
    for (size_t step = 0; step < seq.size(); ++step) {
        const auto [rows, expected_hits] = seq[step];
        SCOPED_TRACE(step);
        Buffer x(dtype, { rows, 16 }), y(dtype, { rows, 16 });
        for (int64_t r = 0; r < rows; ++r) {
            for (int64_t c = 0; c < 16; ++c) {
                x.Set(r * 16 + c, (c == 0 || c == 6) ? static_cast<double>((r + step) % 3) : 0.0);
            }
        }
        executor.BindInputs({ &x.view });
        executor.PrepareForRun();
        EXPECT_EQ(executor.ShapeCacheHits(), expected_hits);
        EXPECT_GT(executor.WorkspaceBytes(), 0u);
        EXPECT_GE(executor.ArenaCapacityBytes(), peak_cap);
        peak_cap = executor.ArenaCapacityBytes();
        executor.BindOutputs({ &y.view });
        ASSERT_TRUE(executor.Predict().ok());
        // Verify Split aliases u at +0 and +6*sizeof(float).
        const auto & split_item = FindItem(executor, "pd_op.split");
        EXPECT_EQ(split_item.GetOutput(0).data, FindItem(executor, "pd_op.relu").GetOutput(0).data);
        EXPECT_EQ(split_item.GetOutput(1).data,
                  static_cast<uint8_t *>(split_item.GetOutput(0).data) + 6 * sizeof(float));
        for (int64_t r = 0; r < rows; ++r) {
            const double e0 = std::exp(std::max(0.0, x.Get(r * 16)));
            const double e6 = std::exp(std::max(0.0, x.Get(r * 16 + 6)));
            for (int64_t c = 0; c < 6; ++c) {
                EXPECT_NEAR(y.Get(r * 16 + c), (c == 0 ? e0 : 1.0) / (e0 + 5.0), 1e-5);
            }
            for (int64_t c = 0; c < 10; ++c) {
                EXPECT_NEAR(y.Get(r * 16 + 6 + c), (c == 0 ? e6 : 1.0) / (e6 + 9.0), 1e-5);
            }
        }
        y.ExpectGuards();
    }
}

TEST(DefaultTensorLayoutPlan, NonRootExactReshapeOutputAndRejectedRejoinPreserveSemantics) {
    // 1) Non-root exact reshape exported as graph output: producer writes directly to external y.
    {
        const auto dtype = core::dtype::kFloat32;
        Builder    builder("non_root_reshape_output");
        builder.AddInput("x", { 6 }, dtype);
        builder.AddTensor("u", { 6 }, dtype);
        builder.AddInitializer("shape", { 2 }, core::dtype::kInt64);
        builder.AddOutput("y", { 2, 3 }, dtype);
        builder.AddNode("relu", "Relu", { "x" }, { "u" });
        builder.AddNode("reshape", "Reshape", { "u", "shape" }, { "y" }).SetSinceVersion(14);
        Buffer x(dtype, { 6 }), shape(core::dtype::kInt64, { 2 }), y(dtype, { 2, 3 });
        shape.Set(0, 2);
        shape.Set(1, 3);
        for (int64_t i = 0; i < 6; ++i) {
            x.Set(i, i + 1);
        }
        auto executor = CompileGraph(builder.Build(),
                                     {
                                         { "x", &x }
        },
                                     { { "shape", &shape } });
        executor->BindOutputs({ &y.view });
        ASSERT_TRUE(executor->Predict().ok());
        EXPECT_EQ(FindItem(*executor, "pd_op.relu").GetOutput(0).data, y.view.data);
        for (int64_t i = 0; i < 6; ++i) {
            EXPECT_EQ(y.Get(i), i + 1);
        }
    }

    // 2) Borrowed input -> Split -> Concat -> output (rejoin rejected because output cannot alias borrowed input).
    // Verify directly on TensorLayoutPlan (without frontend Split+Concat folding) that Split stays admitted
    // with exact slice offsets while Concat falls back to materialization without corrupting partition_specs_.
    {
        const auto dtype = core::dtype::kFloat32;
        Builder    builder("borrowed_split_concat_rejoin_rejected");
        builder.AddInput("x", { 2, 5 }, dtype);
        builder.AddTensor("p", { 2, 2 }, dtype);
        builder.AddTensor("q", { 2, 3 }, dtype);
        builder.AddOutput("y", { 2, 5 }, dtype);
        auto & split = builder.AddNode("split", "Split", { "x" }, { "p", "q" });
        split.AddAttribute("axis", -1);
        split.AddAttribute("split", Dims{ 2, 3 });
        builder.AddNode("concat", "Concat", { "p", "q" }, { "y" }).AddAttribute("axis", -1);

        auto                            imported = cinn::tile_compiler::SpineGraphImporter::Import(*builder.Build());
        operator_impl::TensorLayoutPlan plan;
        plan.Analyze(imported, /*parallel_stages=*/true);

        const pir::Operation * split_op  = nullptr;
        const pir::Operation * concat_op = nullptr;
        for (auto & op : *imported.program->block()) {
            if (op.name() == "pd_op.split") {
                split_op = &op;
            } else if (op.name() == "pd_op.concat") {
                concat_op = &op;
            }
        }
        ASSERT_NE(split_op, nullptr);
        ASSERT_NE(concat_op, nullptr);
        EXPECT_TRUE(plan.AliasOnly(split_op));
        EXPECT_FALSE(plan.AliasOnly(concat_op));

        std::vector<operator_impl::TensorLayoutPlan::Resolved> resolved;
        plan.Resolve(resolved);
        const auto & values        = plan.Values();
        const auto   find_resolved = [&](pir::Value v) -> const operator_impl::TensorLayoutPlan::Resolved & {
            for (size_t i = 0; i < values.size(); ++i) {
                if (values[i] == v) {
                    return resolved[i];
                }
            }
            SPINE_THROW_EX("missing value in TensorLayoutPlan");
        };
        const auto & res_p = find_resolved(split_op->result(0));
        const auto & res_q = find_resolved(split_op->result(1));
        const auto & res_y = find_resolved(concat_op->result(0));
        EXPECT_EQ(res_p.root, imported.inputs[0]);
        EXPECT_EQ(res_p.offset, 0);
        EXPECT_EQ(res_q.root, imported.inputs[0]);
        EXPECT_EQ(res_q.offset, static_cast<int64_t>(2 * sizeof(float)));
        EXPECT_EQ(res_y.root, concat_op->result(0));
        EXPECT_NE(res_y.root, imported.inputs[0]);
    }
}
}  // namespace
}  // namespace spacemit::test::internal_layout
