// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/impl/spine_compute_packed_kernels.h"
#include "backend/default/operator_manager.h"
#include "backend/default/runtime_memory_plan.h"
#include "backend/default/spine_default_graph_executor.h"
#include "backend/default/tensor_layout.h"
#include "backend/spine_executor_factory.h"
#include "core/memory.h"
#include "spacemit_ep_core.h"
#include "spert_arch_info.h"
#include "spine_graph_test_builder.h"
#include <algorithm>
#include <cstring>
#include <gtest/gtest.h>
#include <memory>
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

std::unique_ptr<Item> Wire(framework::SpineNode &          node,
                           std::initializer_list<Buffer *> inputs,
                           std::initializer_list<Buffer *> outputs,
                           std::initializer_list<size_t>   constants = {}) {
    auto item = operator_impl::OperatorManager::CreateOperator(&node, operator_impl::IRHandleType::kSpineNode);
    for (auto * buffer : inputs) {
        item->GetInputs().push_back(buffer ? &buffer->view : nullptr);
    }
    for (auto * buffer : outputs) {
        item->GetOutputs().push_back(buffer ? &buffer->view : nullptr);
    }
    item->GetConstantInputs().assign(inputs.size(), false);
    for (auto index : constants) {
        item->GetConstantInputs().at(index) = true;
    }
    return item;
}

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
    std::unique_ptr<void, decltype(&core::SpineMemoryFree)> workspace(
        workspace_bytes ? core::SpineMemoryAlloc(workspace_bytes) : nullptr, &core::SpineMemoryFree);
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
    config.kind             = backend::SpineImplBackendKind::kDefaultImpl;
    config.runtime.allocate = [](void *, size_t bytes) {
        return core::SpineMemoryAlloc(bytes);
    };
    config.runtime.release = [](void *, void * data) {
        core::SpineMemoryFree(data);
    };
    config.runtime.num_threads             = 3;
    const auto options                     = Options();
    config.runtime.core_arch_info.value    = options.arch;
    auto                          executor = backend::CreateSpineGraphExecutor(std::move(graph), config);
    std::vector<const DLTensor *> bindings;
    for (const auto & name : executor->GetOrderedInputs()) {
        const auto found = inputs.find(name);
        bindings.push_back(found == inputs.end() ? nullptr : &found->second->view);
    }
    executor->BindInputs(bindings);
    executor->Compile();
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
        void operator()(uint8_t * p) const { core::SpineMemoryFree(p); }
    };

    constexpr size_t                  guard = 64;
    const auto                        bytes = dispatch.WorkspaceBytes();
    std::unique_ptr<uint8_t, Deleter> storage(static_cast<uint8_t *>(core::SpineMemoryAlloc(bytes + 2 * guard)));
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
    config.kind             = backend::SpineImplBackendKind::kDefaultImpl;
    config.runtime.allocate = [](void *, size_t bytes) {
        return core::SpineMemoryAlloc(bytes);
    };
    config.runtime.release = [](void *, void * data) {
        core::SpineMemoryFree(data);
    };
    auto                  executor = backend::CreateSpineGraphExecutor(builder.Build(), config);
    std::array<float, 64> input{}, output{};
    for (size_t i = 0; i < 24; ++i) {
        input[i] = static_cast<float>(static_cast<int>(i) - 12);
    }
    auto x = core::MakeTensor(input.data(), core::dtype::kFloat32, shape.size(), shape.data(), pitches.data());
    EXPECT_THROW(executor->BindInputs({ &x }), std::exception);
    x.strides = nullptr;
    executor->BindInputs({ &x });
    executor->Compile();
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
    ASSERT_GT(owner.PreparationOperatorCount(), 0u);
    auto alias = x.view;
    alias.data = owner.PreparationOperatorAt(0).GetOutput(0).data;
    executor->BindInputs({ &alias });
    executor->BindOutputs({ &y.view });
    EXPECT_THROW(executor->Predict(), std::exception);
    executor->BindInputs({ &x.view });
    ASSERT_TRUE(executor->Predict().ok());
    for (int64_t i = 0; i < y.Count(); ++i) {
        EXPECT_EQ(y.Get(i), x.Get(i) + (i % 4 < 2 ? 2 : 3));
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
    EXPECT_THROW(executor->Compile(), std::exception);
    EXPECT_THROW(executor->GetOutputInfo(0), std::exception);

    a.Set(0, 3);
    executor->BindInputs({ &a.view, &b.view });
    ASSERT_NO_THROW(executor->Compile());
    executor->BindOutputs({ &y.view });
    ASSERT_TRUE(executor->Predict().ok());
    EXPECT_EQ(y.Get(0), 13);
    EXPECT_EQ(y.Get(1), 22);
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
    size_t       sum = 0, maximum = 0;
    size_t       scratch_users = 0;
    for (size_t i = 0; i < native.OperatorCount(); ++i) {
        const auto bytes = native.OperatorAt(i).WorkspaceBytes();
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
    const auto * stable   = &item.GetInput(0);
    for (int64_t rows : { 2, 2, 3 }) {
        Buffer x(core::dtype::kFloat32, { rows, 2 }), z(core::dtype::kFloat32, { rows, 3 }),
            y(core::dtype::kFloat32, { rows, 5 });
        for (int64_t i = 0; i < x.Count(); ++i) {
            x.Set(i, i - 2);
        }
        for (int64_t i = 0; i < z.Count(); ++i) {
            z.Set(i, i + 1);
        }
        executor->BindInputs({ &x.view, &z.view });
        executor->Compile();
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

TEST(DefaultTensorLayoutPlan, SplitCannotExposeOldSourceToInplaceConvAddWrite) {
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
    const auto & item  = FindItem(*executor, "pd_op.split");
    const auto & fused = FindItem(*executor, "pd_op.conv2d_im2col_mmt4d_with_binary");
    EXPECT_EQ(fused.GetInput(9).data, fused.GetOutput(0).data);
    EXPECT_NE(item.GetOutput(0).data, item.GetInput(0).data);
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
            Buffer  input(dtype, shape), rhs(dtype, rhs_shape), output(dtype, shape), other(dtype, shape);
            Buffer  a(dtype, shape), b(dtype, rhs_shape), u(dtype, shape), y(dtype, shape);
            Builder builder("internal_pitched_pointwise_chain");
            builder.AddInput("x", shape, dtype);
            builder.AddInput("rhs", rhs_shape, dtype);
            for (const auto * name : { "a", "u", "y" }) {
                builder.AddTensor(name, shape, dtype);
            }
            builder.AddTensor("b", rhs_shape, dtype);
            builder.AddOutput("out", shape, dtype);
            builder.AddOutput("other", shape, dtype);
            std::vector<std::unique_ptr<Item>> items;
            items.push_back(Wire(builder.AddNode("copy_x", "pd_op.copy", { "x" }, { "a" }), { &input }, { &a }));
            items.push_back(Wire(builder.AddNode("copy_rhs", "pd_op.copy", { "rhs" }, { "b" }), { &rhs }, { &b }));
            items.push_back(Wire(builder.AddNode("relu", "pd_op.relu", { "a" }, { "u" }), { &a }, { &u }));
            items.push_back(Wire(builder.AddNode("sub", "pd_op.subtract", { "u", "b" }, { "y" }), { &u, &b }, { &y }));
            items.push_back(
                Wire(builder.AddNode("other", "pd_op.add", { "a", "u" }, { "other" }), { &a, &u }, { &other }));
            items.push_back(Wire(builder.AddNode("export", "pd_op.copy", { "y" }, { "out" }), { &y }, { &output }));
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
                Builder builder("internal_pitched_per_axis_qdq");
                builder.AddInput("input", shape, dtype);
                builder.AddTensor("x", shape, dtype);
                builder.AddTensor("q", shape, integer);
                builder.AddTensor("dq", shape, dtype);
                builder.AddInitializer("scale", { channels }, core::dtype::kFloat32);
                builder.AddInitializer("zero", { channels }, integer);
                builder.AddOutput("output", shape, dtype);
                auto & encode = builder.AddNode("q", "pd_op.quantize_linear", { "x", "scale", "zero" }, { "q" });
                encode.AddAttribute("axis", axis);
                auto & decode = builder.AddNode("dq", "pd_op.dequantize_linear", { "q", "scale", "zero" }, { "dq" });
                decode.AddAttribute("axis", axis);
                std::vector<std::unique_ptr<Item>> items;
                items.push_back(Wire(builder.AddNode("in", "pd_op.copy", { "input" }, { "x" }), { &input }, { &x }));
                items.push_back(Wire(encode, { &x, &scale, &zero }, { &q }, { 1, 2 }));
                items.push_back(Wire(decode, { &q, &scale, &zero }, { &dq }, { 1, 2 }));
                items.push_back(
                    Wire(builder.AddNode("out", "pd_op.copy", { "dq" }, { "output" }), { &dq }, { &output }));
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
        Builder builder("requantize_flat_arithmetic");
        builder.AddInput("x", shape, dtype);
        builder.AddOutput("y", shape, dtype);
        for (const auto * name : { "xs", "ys" }) {
            builder.AddInitializer(name, {}, core::dtype::kFloat32);
        }
        for (const auto * name : { "xz", "yz" }) {
            builder.AddInitializer(name, {}, dtype);
        }
        auto & node = builder.AddNode("requant", "pd_op.requantize_linear", { "x", "xs", "xz", "ys", "yz" }, { "y" });
        auto   reference = Wire(node, { &input, &xs, &xz, &ys, &yz }, { &expected }, { 1, 2, 3, 4 });
        auto   item      = Wire(node, { &pitched, &xs, &xz, &ys, &yz }, { &actual }, { 1, 2, 3, 4 });
        auto   options   = Options();
        auto   oracle    = operator_impl::CreateRequantizationDispatch(*reference, Specs(reference->GetInputs()),
                                                                       Spec(&expected.view), options);
        RunDispatch(*oracle, reference->GetInputs(), expected, options);
        // This ratio/zero-point pair distinguishes signed RVV's FP16 four-row
        // mode from its original FP32 single-row mode. Compare against that
        // same architecture's compact flat call, not a different scalar formula.
        for (size_t budget : { size_t(0), size_t(128), size_t(4096) }) {
            SCOPED_TRACE(budget);
            options.shared_mem_bytes = budget;
            auto dispatch            = operator_impl::CreateRequantizationDispatch(*item, Specs(item->GetInputs()),
                                                                                   Spec(&actual.view), options);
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
    Builder builder("internal_permute_expand_pitch");
    builder.AddInput("x", input.Shape(), core::dtype::kInt8);
    builder.AddInitializer("fill", { 1 }, core::dtype::kInt8);
    builder.AddTensor("expanded", internal.Shape(), core::dtype::kInt8);
    builder.AddOutput("y", output.Shape(), core::dtype::kInt8);
    auto & expand = builder.AddNode("expand", "pd_op.permute_expand_single_axis", { "x", "fill" }, { "expanded" });
    expand.AddAttribute("from", 1);
    expand.AddAttribute("to", 3);
    expand.AddAttribute("channel_align", 4);
    expand.AddAttribute("paddings", Dims{ 0, 0, 0, 0 });
    std::vector<std::unique_ptr<Item>> items;
    items.push_back(Wire(expand, { &input, &fill }, { &internal }, { 1 }));
    items.push_back(Wire(builder.AddNode("out", "pd_op.copy", { "expanded" }, { "y" }), { &internal }, { &output }));
    RunItems(items, Options());
    for (int64_t i = 0; i < output.Count(); ++i) {
        EXPECT_EQ(output.Get(i), i % 4 == 0 ? input.Get(i / 4) : -7);
    }
    internal.ExpectGuards();
    output.ExpectGuards();
}

TEST(DefaultInternalLayout, PitchedWhereUsesIndependentBroadcastAndOutputPitches) {
    constexpr auto dtype = core::dtype::kInt32;
    Buffer         condition(core::dtype::kUInt8, { 2, 1, 5 }, 2), x(dtype, { 2, 3, 1 }, 3), y(dtype, { 3, 5 }, 5);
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

    Builder builder("internal_where_pitch");
    builder.AddInput("condition", condition.Shape(), condition.Type());
    builder.AddInput("x", x.Shape(), dtype);
    builder.AddInput("y", y.Shape(), dtype);
    builder.AddOutput("out", output.Shape(), dtype);
    auto & node = builder.AddNode("where", "pd_op.where", { "condition", "x", "y" }, { "out" });
    std::vector<std::unique_ptr<Item>> items;
    items.push_back(Wire(node, { &condition, &x, &y }, { &output }));
    RunItems(items, Options(4));

    const auto width = output.Shape().back();
    const auto plane = y.Count();
    for (int64_t i = 0; i < output.Count(); ++i) {
        const auto mask_index = (i / plane) * width + i % width;
        EXPECT_EQ(output.Get(i), condition.Get(mask_index) ? x.Get(i / width) : y.Get(i % plane));
    }
    output.ExpectGuards();
}

TEST(DefaultInternalLayout, WhereRedispatchPreservesKernelElementWidth) {
    constexpr auto dtype      = core::dtype::kInt32;
    constexpr auto wide_dtype = core::dtype::kInt64;
    const Dims     shape{ 2 };
    Buffer         condition(core::dtype::kUInt8, shape), x(dtype, shape), y(dtype, shape), output(dtype, shape);
    Buffer         wide_x(wide_dtype, shape), wide_y(wide_dtype, shape), wide_output(wide_dtype, shape);

    Builder builder("where_kernel_width");
    builder.AddInput("condition", shape, condition.Type());
    builder.AddInput("x", shape, dtype);
    builder.AddInput("y", shape, dtype);
    builder.AddOutput("out", shape, dtype);
    auto &     node    = builder.AddNode("where", "pd_op.where", { "condition", "x", "y" }, { "out" });
    auto       item    = Wire(node, { &condition, &x, &y }, { &output });
    const auto options = Options();
    item->KernelDispatch(options);

    item->GetInputs()[1]  = &wide_x.view;
    item->GetInputs()[2]  = &wide_y.view;
    item->GetOutputs()[0] = &wide_output.view;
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
            Builder builder("narrow_unary_scratch");
            builder.AddInput("x", shape, dtype);
            builder.AddOutput("y", shape, dtype);
            const bool               quantized = dtype == core::dtype::kInt8;
            std::vector<std::string> names{ "x" };
            if (quantized) {
                for (const auto * name : { "in_scale", "out_scale" }) {
                    builder.AddInitializer(name, {}, core::dtype::kFloat32);
                }
                for (const auto * name : { "in_zero", "out_zero" }) {
                    builder.AddInitializer(name, {}, core::dtype::kInt8);
                }
                names.insert(names.end(), { "in_scale", "in_zero", "out_scale", "out_zero" });
            }
            auto & node = builder.AddNode("unary", "pd_op.swish", names, { "y" });
            auto   item = quantized ? Wire(node, { &input, &in_scale, &in_zero, &out_scale, &out_zero }, { &actual },
                                           { 1, 2, 3, 4 }) :
                                      Wire(node, { &input }, { &actual });
            const auto make_dispatch =
                quantized ? operator_impl::CreateUnaryInt8Dispatch : operator_impl::CreateUnaryDispatch;
            options.shared_mem_bytes = 3 * columns * bytes;
            auto dispatch            = make_dispatch(*item, Specs(item->GetInputs()), Spec(&actual.view), options);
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
                Builder builder("narrow_binary_scratch");
                builder.AddInput("lhs", shape, dtype);
                builder.AddInput("rhs", shape, dtype);
                builder.AddOutput("y", shape, dtype);
                const bool quantized = dtype == core::dtype::kInt8;
                if (quantized) {
                    builder.AddInitializer("scale", {}, core::dtype::kFloat32);
                    builder.AddInitializer("zero", {}, core::dtype::kInt8);
                }
                const std::vector<std::string> names =
                    quantized ?
                        std::vector<std::string>{ "lhs", "rhs", "scale", "zero", "scale", "zero", "scale", "zero" } :
                        std::vector<std::string>{ "lhs", "rhs" };
                auto & node = builder.AddNode("binary", "pd_op.add", names, { "y" });
                auto   item = quantized ? Wire(node, { &lhs, &rhs, &scale, &zero, &scale, &zero, &scale, &zero },
                                               { &actual }, { 2, 3, 4, 5, 6, 7 }) :
                                          Wire(node, { &lhs, &rhs }, { &actual });
                // Split the work into tiles and leave a singleton tail.
                options.shared_mem_bytes = 12 * columns * bytes;
                const auto specs         = Specs(item->GetInputs());
                auto       dispatch      = quantized ?
                                               operator_impl::CreateInt8BinaryDispatch(*item, specs, Spec(&actual.view), options) :
                                               operator_impl::CreateBinaryDispatch("pd_op.add", specs[0], specs[1],
                                                                                   Spec(&actual.view), options);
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
        Builder builder("internal_pitched_int8_pointwise");
        builder.AddInput("input", shape, core::dtype::kInt8);
        builder.AddInput("rhs", rhs_shape, core::dtype::kInt8);
        for (const auto * name : { "x", "u", "y" }) {
            builder.AddTensor(name, shape, core::dtype::kInt8);
        }
        builder.AddTensor("r", rhs_shape, core::dtype::kInt8);
        builder.AddInitializer("s", {}, core::dtype::kFloat32);
        builder.AddInitializer("z", {}, core::dtype::kInt8);
        builder.AddOutput("output", shape, core::dtype::kInt8);
        auto & unary =
            builder.AddNode("unary", nonlinear ? "pd_op.sin" : "pd_op.relu", { "x", "s", "z", "s", "z" }, { "u" });
        auto &                             binary = builder.AddNode("binary", nonlinear ? "pd_op.pow" : "pd_op.add",
                                                                    { "u", "r", "s", "z", "s", "z", "s", "z" }, { "y" });
        std::vector<std::unique_ptr<Item>> items;
        items.push_back(Wire(builder.AddNode("copy_x", "pd_op.copy", { "input" }, { "x" }), { &input }, { &x }));
        items.push_back(Wire(builder.AddNode("copy_r", "pd_op.copy", { "rhs" }, { "r" }), { &rhs }, { &r }));
        items.push_back(Wire(unary, { &x, &scale, &zero, &scale, &zero }, { &u }, { 1, 2, 3, 4 }));
        items.push_back(
            Wire(binary, { &u, &r, &scale, &zero, &scale, &zero, &scale, &zero }, { &y }, { 2, 3, 4, 5, 6, 7 }));
        items.push_back(Wire(builder.AddNode("export", "pd_op.copy", { "y" }, { "output" }), { &y }, { &output }));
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
        Builder builder("internal_pitched_cast");
        builder.AddInput("input", shape, pair.first);
        builder.AddTensor("x", shape, pair.first);
        builder.AddTensor("y", shape, pair.second);
        builder.AddOutput("output", shape, pair.second);
        std::vector<std::unique_ptr<Item>> items;
        items.push_back(Wire(builder.AddNode("in", "pd_op.copy", { "input" }, { "x" }), { &input }, { &x }));
        items.push_back(Wire(builder.AddNode("cast", "pd_op.cast", { "x" }, { "y" }), { &x }, { &y }));
        items.push_back(Wire(builder.AddNode("out", "pd_op.copy", { "y" }, { "output" }), { &y }, { &output }));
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
    const auto kind = item.OpType();
    if (kind == "pd_op.matmul_mmt4d") {
        return CreateMatmulMmt4dDispatch(item, inputs, output, options);
    }
    if (kind == "pd_op.matmul_mmt4d_constant") {
        return CreateMatmulMmt4dConstantDispatch(item, inputs, output, options);
    }
    if (kind == "pd_op.conv1d_direct") {
        return CreateConv1dDirectDispatch(item, inputs, output, options);
    }
    if (kind == "pd_op.conv2d_direct") {
        return CreateConv2dDirectDispatch(item, inputs, output, options);
    }
    if (kind == "pd_op.conv2d_dw") {
        return CreateAlgorithmDepthwiseDispatch(item, inputs, output, options);
    }
    if (kind == "pd_op.conv2d_expand_im2col_mmt4d") {
        return CreateConvExpandMmt4dDispatch(item, inputs, output, options);
    }
    return CreateConvMmt4dDispatch(item, inputs, output, options);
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
                Builder builder("internal_pool_pitches");
                builder.AddInput("input", shape, dtype);
                builder.AddTensor("x", shape, dtype);
                builder.AddTensor("local", shape, dtype);
                builder.AddOutput("global", global_shape, dtype);
                builder.AddInitializer("s", {}, core::dtype::kFloat32);
                builder.AddInitializer("z", {}, core::dtype::kInt8);
                auto & pool =
                    builder.AddNode("pool", "pd_op.pool" + std::to_string(rank) + "d_" + (average ? "avg" : "max"),
                                    { "x", "", "s", "z", "s", "z" }, { "local" });
                pool.AddAttribute("kernel_size", Dims(rank, 3));
                pool.AddAttribute("paddings", Dims(rank * 2, 1));
                pool.AddAttribute("strides", Dims(rank, 1));
                pool.AddAttribute("count_include_pad", 0);
                pool.AddAttribute("mb", 4);
                pool.AddAttribute("nb", 32);
                const auto format = rank == 1 ? "NWC" : rank == 2 ? "NHWC" : "NDHWC";
                pool.AddAttribute("data_format", std::string(format));
                auto & reduce =
                    builder.AddNode("global", average ? "pd_op.poolnd_global_avg" : "pd_op.poolnd_global_max",
                                    { "x", "s", "z", "s", "z" }, { "global" });
                reduce.AddAttribute("data_format", std::string(format));
                std::vector<std::unique_ptr<Item>> items;
                items.push_back(Wire(builder.AddNode("copy", "pd_op.copy", { "input" }, { "x" }), { &input }, { &x }));
                if (dtype == core::dtype::kInt8) {
                    items.push_back(
                        Wire(pool, { &x, nullptr, &scale, &zero, &scale, &zero }, { &local }, { 2, 3, 4, 5 }));
                    items.push_back(Wire(reduce, { &x, &scale, &zero, &scale, &zero }, { &global }, { 1, 2, 3, 4 }));
                } else {
                    items.push_back(Wire(pool, { &x, nullptr, nullptr, nullptr, nullptr, nullptr }, { &local }));
                    items.push_back(Wire(reduce, { &x }, { &global }));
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
            Builder builder("internal_resize_pitches");
            builder.AddInput("input", shape, dtype);
            builder.AddTensor("x", shape, dtype);
            builder.AddOutput("y", result, dtype);
            auto & op = builder.AddNode("resize", "pd_op.resize" + std::to_string(rank) + "d", { "x" }, { "y" });
            op.AddAttribute("mode", std::string("nearest"));
            op.AddAttribute("nearest_mode", std::string("floor"));
            op.AddAttribute("coordinate_transformation_mode", std::string("asymmetric"));
            op.AddAttribute("out_shape", result);
            std::vector<std::unique_ptr<Item>> items;
            items.push_back(Wire(builder.AddNode("copy", "pd_op.copy", { "input" }, { "x" }), { &input }, { &x }));
            items.push_back(Wire(op, { &x }, { &y }));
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
        Builder builder("short_resize_rows");
        builder.AddInput("input", shape, dtype);
        builder.AddTensor("x", shape, dtype);
        builder.AddOutput("y", result, dtype);
        auto & op = builder.AddNode("resize", "pd_op.resize2d", { "x" }, { "y" });
        op.AddAttribute("mode", std::string("nearest"));
        op.AddAttribute("nearest_mode", std::string("floor"));
        op.AddAttribute("coordinate_transformation_mode", std::string("asymmetric"));
        op.AddAttribute("out_shape", result);
        std::vector<std::unique_ptr<Item>> items;
        items.push_back(Wire(builder.AddNode("copy", "pd_op.copy", { "input" }, { "x" }), { &input }, { &x }));
        items.push_back(Wire(op, { &x }, { &y }));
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
    Buffer  input(core::dtype::kFloat32, { 2, 3, 7 }), shape(core::dtype::kInt64, { 3 });
    Builder builder("runtime_shape_metadata");
    builder.AddInput("x", input.Shape(), input.Type());
    builder.AddOutput("shape", shape.Shape(), shape.Type());
    auto &                             op = builder.AddNode("shape", "pd_op.shape64", { "x" }, { "shape" });
    std::vector<std::unique_ptr<Item>> items;
    items.push_back(Wire(op, { &input }, { &shape }));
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
                Builder builder("internal_normalization_pitches");
                builder.AddInput("input", shape, dtype);
                builder.AddTensor("x", shape, dtype);
                builder.AddOutput("y", shape, dtype);
                builder.AddInput("gamma", affine, dtype);
                builder.AddInput("beta", affine, dtype);
                if (mode == 3) {
                    builder.AddTensor("flat_x", collapsed, dtype);
                    builder.AddTensor("flat_y", collapsed, dtype);
                }
                auto & op =
                    builder.AddNode("normalize",
                                    layernorm ? "pd_op.layer_norm" :
                                    mode >= 2 ? "pd_op.log_softmax" :
                                                "pd_op.softmax",
                                    layernorm ? std::vector<std::string>{ "x", "gamma", "beta", "", "", "", "" } :
                                                std::vector<std::string>{ mode == 3 ? "flat_x" : "x" },
                                    { mode == 3 ? "flat_y" : "y" });
                op.AddAttribute("axis", mode == 3 ? -1 : axis);
                op.AddAttribute("epsilon", 1e-5f);
                std::vector<std::unique_ptr<Item>> items;
                items.push_back(Wire(builder.AddNode("copy", "pd_op.copy", { "input" }, { "x" }), { &input }, { &x }));
                if (mode == 3) {
                    auto & before = builder.AddNode("collapse", "pd_op.reshape", { "x" }, { "flat_x" });
                    before.AddAttribute("shape", collapsed);
                    auto & after = builder.AddNode("restore", "pd_op.reshape", { "flat_y" }, { "y" });
                    after.AddAttribute("shape", shape);
                    items.push_back(Wire(before, { &x }, { &flat_x }));
                    items.push_back(Wire(op, { &flat_x }, { &flat_y }));
                    items.push_back(Wire(after, { &flat_y }, { &y }));
                } else {
                    items.push_back(layernorm ?
                                        Wire(op, { &x, &gamma, &beta, nullptr, nullptr, nullptr, nullptr }, { &y }) :
                                        Wire(op, { &x }, { &y }));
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
    Builder builder("lstm_worker_scratch");
    builder.AddInput("xw", xw.Shape(), dtype);
    builder.AddInitializer("r", r.Shape(), dtype);
    builder.AddOutput("y", y.Shape(), dtype);
    builder.AddOutput("yh", yh.Shape(), dtype);
    builder.AddOutput("yc", yc.Shape(), dtype);
    auto & node   = builder.AddNode("recurrence", "pd_op.lstm_recurrence", { "xw", "r" }, { "y", "yh", "yc" });
    auto   item   = Wire(node, { &xw, &r }, { &y, &yh, &yc }, { 1 });
    auto   inputs = Specs(item->GetInputs()), outputs = Specs(item->GetOutputs());
    auto   dispatch = operator_impl::CreateLstmRecurrenceDispatch(*item, inputs, outputs, options);
    std::unique_ptr<void, decltype(&core::SpineMemoryFree)> workspace(
        core::SpineMemoryAlloc(dispatch->WorkspaceBytes()), &core::SpineMemoryFree);
    ASSERT_TRUE(workspace);
    std::vector<DLTensor *> reference{ &ref_y.view, &ref_h.view, &ref_c.view };
    spert::Stream           stream(spert::default_backend(), 1);
    auto                    future = stream.launch(spert::Grid(1), [&](spert::Context * context) {
        dispatch->Run(item->GetInputs(), reference, workspace.get(), 0, 1, nullptr);
        const auto shared = context->shared_buffer();
        ASSERT_TRUE(shared);
        ASSERT_GE(shared.size, total + guard);
        ASSERT_EQ(reinterpret_cast<uintptr_t>(shared.data) % core::kSpineMemoryAlignment, 0u);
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
    Builder builder("lstm_cooperative_scratch");
    builder.AddInput("xw", xw.Shape(), dtype);
    builder.AddInitializer("r", r.Shape(), dtype);
    builder.AddOutput("y", y.Shape(), dtype);
    builder.AddOutput("yh", yh.Shape(), dtype);
    builder.AddOutput("yc", yc.Shape(), dtype);
    auto & node    = builder.AddNode("recurrence", "pd_op.lstm_recurrence", { "xw", "r" }, { "y", "yh", "yc" });
    auto   item    = Wire(node, { &xw, &r }, { &y, &yh, &yc }, { 1 });
    auto   options = Options(3);
    auto   inputs = Specs(item->GetInputs()), outputs = Specs(item->GetOutputs());
    auto   dispatch = operator_impl::CreateLstmRecurrenceDispatch(*item, inputs, outputs, options);
    std::unique_ptr<void, decltype(&core::SpineMemoryFree)> workspace(
        core::SpineMemoryAlloc(dispatch->WorkspaceBytes()), &core::SpineMemoryFree);
    ASSERT_TRUE(workspace);
    std::vector<DLTensor *> reference{ &ref_y.view, &ref_h.view, &ref_c.view };
    spert::Stream           stream(spert::default_backend(), 1);
    const auto              capacity = options.shared_mem_bytes;
    for (size_t budget : { size_t(0), capacity }) {
        options.shared_mem_bytes = budget;
        dispatch->ReDispatch(*item, inputs, outputs, options);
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
    constexpr auto dtype = core::dtype::kFloat32;
    Buffer         xw(dtype, { 3, 2, 8 }), r(dtype, { 8, 2 }), h(dtype, { 1, 2, 2 });
    Buffer         y(dtype, { 3, 1, 2, 2 }), yh(dtype, { 1, 2, 2 }), yc(dtype, { 1, 2, 2 });
    Builder        builder("pitched_lstm_recurrence");
    builder.AddInput("xw", xw.Shape(), dtype);
    builder.AddInitializer("r", r.Shape(), dtype);
    builder.AddInput("h", h.Shape(), dtype);
    builder.AddOutput("y", y.Shape(), dtype);
    builder.AddOutput("yh", yh.Shape(), dtype);
    builder.AddOutput("yc", yc.Shape(), dtype);
    auto & node =
        builder.AddNode("lstm_recurrence", "pd_op.lstm_recurrence", { "xw", "r", "", "h" }, { "y", "yh", "yc" });
    std::vector<std::unique_ptr<Item>> items;
    items.push_back(Wire(node, { &xw, &r, nullptr, &h }, { &y, &yh, &yc }, { 1, 2 }));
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
        Builder builder("pitched_concat_rectangles");
        builder.AddInput("a", a.Shape(), dtype);
        builder.AddInput("b", b.Shape(), dtype);
        builder.AddOutput("y", output.Shape(), dtype);
        auto & node = builder.AddNode("concat", "pd_op.concat", { "a", "b" }, { "y" });
        node.AddAttribute("axis", -1);
        std::vector<std::unique_ptr<Item>> items;
        items.push_back(Wire(node, { &a, &b }, { &output }));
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
        const Dims input_shape{ 2, 65, 67 }, output_shape{ 2, 67, 65 };
        Builder    builder("pitched_matrix_permute");
        builder.AddInput("x", input_shape, dtype);
        builder.AddOutput("y", output_shape, dtype);
        auto & node = builder.AddNode("permute", "pd_op.permute_single_axis", { "x" }, { "y" });
        node.AddAttribute("from", 2);
        node.AddAttribute("to", 1);
        Buffer                             input(dtype, input_shape, 3), output(dtype, output_shape, 7);
        std::vector<std::unique_ptr<Item>> items;
        items.push_back(Wire(node, { &input }, { &output }));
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
        Builder builder("internal_movement_pitches");
        builder.AddInput("input", shape, dtype);
        builder.AddTensor("x", shape, dtype);
        builder.AddTensor("a", first, dtype);
        builder.AddTensor("b", second, dtype);
        builder.AddTensor("joined", shape, dtype);
        builder.AddTensor("sliced", second, dtype);
        builder.AddTensor("moved", permuted, dtype);
        builder.AddOutput("output", permuted, dtype);
        auto & split = builder.AddNode("split", "pd_op.split", { "x" }, { "a", "b" });
        split.AddAttribute("axis", 1);
        auto & concat = builder.AddNode("concat", "pd_op.concat", { "b", "a" }, { "joined" });
        concat.AddAttribute("axis", 1);
        auto & slice = builder.AddNode("slice", "pd_op.slice", { "joined" }, { "sliced" });
        slice.AddAttribute("axes", Dims{ 1 });
        slice.AddAttribute("starts", Dims{ 4 });
        slice.AddAttribute("ends", Dims{ -6 });
        slice.AddAttribute("strides", Dims{ -2 });
        auto & permute = builder.AddNode("permute", "pd_op.permute_single_axis", { "sliced" }, { "moved" });
        permute.AddAttribute("from", 0);
        permute.AddAttribute("to", 1);
        std::vector<std::unique_ptr<Item>> items;
        items.push_back(Wire(builder.AddNode("copy_in", "pd_op.copy", { "input" }, { "x" }), { &input }, { &x }));
        items.push_back(Wire(split, { &x }, { &a, &b }));
        items.push_back(Wire(concat, { &b, &a }, { &joined }));
        items.push_back(Wire(slice, { &joined }, { &sliced }));
        items.push_back(Wire(permute, { &sliced }, { &moved }));
        items.push_back(
            Wire(builder.AddNode("copy_out", "pd_op.copy", { "moved" }, { "output" }), { &moved }, { &output }));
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
        Buffer  q(dtype, { 2, 2, 5, 3 }), k(dtype, { 2, 2, 5, 3 }), v(dtype, { 2, 2, 5, 4 });
        Buffer  mask(dtype, { 1, 2, 5, 5 }), y(dtype, { 2, 2, 5, 4 });
        Builder builder("internal_attention_pitches");
        builder.AddTensor("q", q.Shape(), dtype);
        builder.AddTensor("k", k.Shape(), dtype);
        builder.AddTensor("v", v.Shape(), dtype);
        builder.AddTensor("mask", mask.Shape(), dtype);
        builder.AddTensor("y", y.Shape(), dtype);
        auto & node = builder.AddNode("attention", "pd_op.attention", { "q", "k", "v", "mask" }, { "y" });
        node.AddAttribute("q_num_heads", 2);
        node.AddAttribute("kv_num_heads", 2);
        node.AddAttribute("qk_scale", .5f);
        std::vector<std::unique_ptr<Item>> items;
        items.push_back(Wire(node, { &q, &k, &v, &mask }, { &y }));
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
        Builder builder("internal_decode_pitches");
        for (const auto & [name, buffer] : std::map<std::string, Buffer *>{
                 { "raw",     &raw     },
                 { "weight",  &weight  },
                 { "left",    &left    },
                 { "right",   &right   },
                 { "divisor", &divisor },
                 { "scale",   &scale   },
                 { "y",       &y       }
        }) {
            builder.AddTensor(name, buffer->Shape(), dtype);
        }
        auto & node = builder.AddNode("decode", "pd_op.yolo_decode",
                                      { "raw", "weight", "left", "right", "divisor", "scale" }, { "y" });
        node.AddAttribute("classnum", 3);
        node.AddAttribute("gridnum", 4);
        std::vector<std::unique_ptr<Item>> items;
        items.push_back(Wire(node, { &raw, &weight, &left, &right, &divisor, &scale }, { &y }, { 1 }));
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
        Builder builder("internal_se_pitches");
        for (const auto & [name, buffer] : std::map<std::string, Buffer *>{
                 { "x",  &x  },
                 { "w0", &w0 },
                 { "b0", &b0 },
                 { "w1", &w1 },
                 { "b1", &b1 },
                 { "y",  &y  }
        }) {
            builder.AddTensor(name, buffer->Shape(), buffer->Type());
        }
        std::vector<std::string> names{ "x", "w0", "b0", "w1", "b1" };
        if (dtype == core::dtype::kInt8) {
            for (const auto & [name, buffer] : std::map<std::string, Buffer *>{
                     { "xs", &xs },
                     { "xz", &xz },
                     { "gs", &gs },
                     { "gz", &gz },
                     { "ys", &ys },
                     { "yz", &yz }
            }) {
                builder.AddInitializer(name, buffer->Shape(), buffer->Type());
            }
            names.insert(names.end(), { "xs", "xz", "gs", "gz", "ys", "yz" });
        }
        auto & node = builder.AddNode("se", "pd_op.se_module", names, { "y" });
        node.AddAttribute("c0", 5);
        node.AddAttribute("c1", 7);
        node.AddAttribute("precision", dtype == core::dtype::kInt8 ? "int8" : "float");
        std::vector<std::unique_ptr<Item>> items;
        items.push_back(dtype == core::dtype::kInt8 ?
                            Wire(node, { &x, &w0, &b0, &w1, &b1, &xs, &xz, &gs, &gz, &ys, &yz }, { &y },
                                 { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 }) :
                            Wire(node, { &x, &w0, &b0, &w1, &b1 }, { &y }, { 1, 2, 3, 4 }));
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
        Builder builder("internal_gather_view_pitches");
        builder.AddTensor("x", x.Shape(), dtype);
        builder.AddInitializer("indices", indices.Shape(), indices.Type());
        builder.AddTensor("gathered", gathered.Shape(), dtype);
        builder.AddTensor("y", y.Shape(), dtype);
        auto & gather = builder.AddNode("gather", "pd_op.gather", { "x", "indices" }, { "gathered" });
        gather.AddAttribute("axis", 1);
        auto & reshape = builder.AddNode("reshape", "pd_op.reshape", { "gathered" }, { "y" });
        reshape.AddAttribute("shape", y.Shape());
        std::vector<std::unique_ptr<Item>> items;
        items.push_back(Wire(gather, { &x, &indices }, { &gathered }, { 1 }));
        items.push_back(Wire(reshape, { &gathered }, { &y }));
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
    Builder builder("skip_norm_quantized_layout");
    builder.AddInput("x", original, core::dtype::kInt8);
    builder.AddInput("skip", skip_shape, core::dtype::kInt8);
    builder.AddInput("gamma", affine, core::dtype::kFloat32);
    builder.AddInput("bias", affine, core::dtype::kFloat32);
    builder.AddOutput("y", original, core::dtype::kInt8);
    for (const auto * name : { "xs", "ss", "ys" }) {
        builder.AddInput(name, {}, core::dtype::kFloat32);
    }
    for (const auto * name : { "xz", "sz", "yz" }) {
        builder.AddInput(name, {}, core::dtype::kInt8);
    }
    auto & node = builder.AddNode("normalize", "pd_op.skip_simplified_layer_norm",
                                  { "x", "skip", "gamma", "bias", "xs", "xz", "ss", "sz", "ys", "yz" }, { "y" });
    node.AddAttribute("axis", -1);
    node.AddAttribute("epsilon", 1e-4f);
    node.AddAttribute("precision", std::string("int8"));
    node.AddAttribute("output_mask", 1);
    std::vector<std::unique_ptr<Item>> items;
    items.push_back(
        Wire(node, { &x, &skip, &gamma, &bias, &xs, &xz, &ss, &sz, &ys, &yz }, { &y }, { 4, 5, 6, 7, 8, 9 }));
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
        Builder builder("extended_normalization_layout_refresh");
        builder.AddInput("input", original, test.dtype);
        builder.AddTensor("x", original, test.dtype);
        builder.AddTensor("y", original, test.dtype);
        builder.AddOutput("output", original, test.dtype);
        builder.AddInput("gamma", affine, affine_dtype);
        builder.AddInput("beta", affine, affine_dtype);
        for (const auto name : { "xs", "ys" }) {
            builder.AddInput(name, {}, core::dtype::kFloat32);
        }
        for (const auto name : { "xz", "yz" }) {
            builder.AddInput(name, {}, core::dtype::kInt8);
        }
        const auto operands =
            test.grouped ? (quantized ? std::vector<std::string>{ "x", "gamma", "beta", "xs", "xz", "ys", "yz" } :
                                        std::vector<std::string>{ "x", "gamma", "beta", "", "", "", "" }) :
                           std::vector<std::string>{ "x", "gamma", "", "", "", "" };
        auto & norm =
            builder.AddNode("normalize", test.grouped ? "pd_op.group_norm" : "pd_op.rms_norm", operands, { "y" });
        norm.AddAttribute("axis", 2);
        norm.AddAttribute("epsilon", 1e-4f);
        norm.AddAttribute("stash_type", 1);
        norm.AddAttribute("precision", std::string(quantized ? "int8" : "float"));
        if (test.grouped) {
            norm.AddAttribute("channel_axis", 3);
            norm.AddAttribute("groups", 2);
            norm.AddAttribute("group_affine", 0);
            norm.AddAttribute("round_normalized", 1);
        }
        std::vector<std::unique_ptr<Item>> items;
        items.push_back(Wire(builder.AddNode("copy_in", "pd_op.copy", { "input" }, { "x" }), { &input }, { &x }));
        if (quantized) {
            items.push_back(Wire(norm, { &x, &gamma, &beta, &xs, &xz, &ys, &yz }, { &y }, { 3, 4, 5, 6 }));
        } else if (test.grouped) {
            items.push_back(Wire(norm, { &x, &gamma, &beta, nullptr, nullptr, nullptr, nullptr }, { &y }));
        } else {
            items.push_back(Wire(norm, { &x, &gamma, nullptr, nullptr, nullptr, nullptr }, { &y }));
        }
        items.push_back(Wire(builder.AddNode("copy_out", "pd_op.copy", { "y" }, { "output" }), { &y }, { &output }));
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
            Builder    builder("spatial_norm_plan_refresh");
            builder.AddInput("x", original, dtype);
            builder.AddInput("gamma", { 10 }, dtype);
            builder.AddInput("beta", { 10 }, dtype);
            builder.AddOutput("y", original, dtype);
            auto & node =
                builder.AddNode("norm", "pd_op.instance_norm", { "x", "gamma", "beta", "", "", "", "" }, { "y" });
            node.AddAttribute("channel_axis", channel_last ? -1 : 1);
            node.AddAttribute("epsilon", 1e-5f);
            std::vector<std::unique_ptr<Item>> items;
            items.push_back(Wire(node, { &x, &gamma, &beta, nullptr, nullptr, nullptr, nullptr }, { &y }));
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
        Builder builder("suffix_affine_reuse");
        for (const auto & entry : std::map<std::string, Buffer *>{
                 { "x",        &x        },
                 { "skip",     &skip     },
                 { "gamma",    &gamma    },
                 { "bias",     &bias     },
                 { "y",        &y        },
                 { "mean",     &mean     },
                 { "inverse",  &inverse  },
                 { "residual", &residual }
        }) {
            builder.AddTensor(entry.first, entry.second->Shape(), entry.second->Type());
        }
        auto & node = builder.AddNode("norm", "pd_op.skip_simplified_layer_norm",
                                      { "x", "skip", "gamma", "bias", "", "", "", "", "", "" },
                                      { "y", "mean", "inverse", "residual" });
        node.AddAttribute("axis", -1);
        node.AddAttribute("epsilon", 1e-5f);
        node.AddAttribute("output_mask", 15);
        std::vector<std::unique_ptr<Item>> items;
        items.push_back(Wire(node, { &x, &skip, &gamma, &bias, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr },
                             { &y, &mean, &inverse, &residual }));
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
}  // namespace
}  // namespace spacemit::test::internal_layout
