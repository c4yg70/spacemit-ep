// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/native_kernel.h"
#include "backend/default/operator_manager.h"
#include "backend/default/spine_default_capability.h"
#include "core/memory.h"
#include "paddle/fluid_meta/pir/transforms/general/pass_utils.h"
#include "paddle/frontend/spine_graph_importer.h"
#include "paddle/frontend/utils.h"
#include "spacemit_ep_core.h"
#include "spe_kernel_data_types.h"
#include "spine_arch_info.h"
#include "spine_graph_test_builder.h"
#include <gtest/gtest.h>

namespace spacemit::test {
namespace {
using core::SpineDims;
using onnxruntime::spacemit::SpineGraphTestBuilder;

// Logical elements have independently pitched outer dimensions. Guard bytes
// catch writes into padding; rebinding preserves the descriptor object itself.
template <typename T> class PitchedBuffer {
  public:
    PitchedBuffer(DLDataType type, SpineDims shape, int64_t gap) : dtype_(type) { Reset(std::move(shape), gap); }

    void Reset(SpineDims shape, int64_t gap) {
        shape_ = std::move(shape);
        strides_.resize(shape_.size());
        int64_t span = sizeof(T);
        for (size_t axis = shape_.size(); axis-- > 0;) {
            strides_[axis] = axis + 1 == shape_.size() ? sizeof(T) : span + gap * sizeof(T);
            span += (shape_[axis] - 1) * strides_[axis];
        }
        storage_.assign(32 + span + 32, 0xa5);
        strides_elements_.resize(strides_.size());
        std::transform(strides_.begin(), strides_.end(), strides_elements_.begin(),
                       [](auto pitch) { return pitch / sizeof(T); });
        view = core::MakeTensor(storage_.data() + 32, dtype_, shape_.size(), shape_.data(), strides_elements_.data());
    }

    int64_t Count() const { return core::ShapeSize(shape_); }

    void Set(int64_t index, T value) { std::memcpy(storage_.data() + 32 + Offset(index), &value, sizeof(T)); }

    T Get(int64_t index) const {
        T value;
        std::memcpy(&value, storage_.data() + 32 + Offset(index), sizeof(T));
        return value;
    }

    void ExpectPadding() const {
        std::vector<bool> payload(storage_.size(), false);
        for (int64_t index = 0; index < Count(); ++index) {
            for (size_t byte = 0; byte < sizeof(T); ++byte) {
                payload[32 + Offset(index) + byte] = true;
            }
        }
        for (size_t byte = 0; byte < storage_.size(); ++byte) {
            if (!payload[byte]) {
                ASSERT_EQ(storage_[byte], 0xa5) << "byte " << byte;
            }
        }
    }

    DLTensor view{};

  private:
    int64_t Offset(int64_t index) const {
        int64_t offset = 0;
        for (size_t axis = shape_.size(); axis-- > 0;) {
            offset += (index % shape_[axis]) * strides_[axis];
            index /= shape_[axis];
        }
        return offset;
    }

    DLDataType           dtype_;
    SpineDims            shape_, strides_, strides_elements_;
    std::vector<uint8_t> storage_;
};

operator_impl::NativeKernelOptions NativeOptions(int64_t workers = 4) {
    const auto       info = spert::backend_info(spert::default_backend());
    SpineArchInfoDef arch{};
    SpineCoreInfo::GetSpineCoreArchInfo(arch, SpineCoreArchID(info.core_arch_id));
    return { arch.value, std::max<int64_t>(256, info.vlen * 8), workers, info.shared_mem_size };
}

std::unique_ptr<operator_impl::OperatorItem> WireItem(framework::SpineNode &  node,
                                                      std::vector<DLTensor *> inputs,
                                                      std::vector<DLTensor *> outputs) {
    auto item          = operator_impl::OperatorManager::CreateOperator(&node, operator_impl::IRHandleType::kSpineNode);
    item->GetInputs()  = std::move(inputs);
    item->GetOutputs() = std::move(outputs);
    item->GetConstantInputs().assign(item->InputCount(), false);
    return item;
}

void RunItem(operator_impl::OperatorItem & item, int64_t workers) {
    const auto                                              bytes = item.WorkspaceBytes();
    std::unique_ptr<void, decltype(&core::SpineMemoryFree)> workspace(bytes ? core::SpineMemoryAlloc(bytes) : nullptr,
                                                                      &core::SpineMemoryFree);
    ASSERT_TRUE(!bytes || workspace);
    spert::Stream stream(spert::default_backend(), uint32_t(workers));
    auto          future = stream.launch(spert::Grid(uint32_t(workers)), [&](spert::Context * context) {
        item.Predict(context->program_id(0), workers, context, workspace.get());
    });
    ASSERT_TRUE(future.valid());
    ASSERT_EQ(future.sync(), spert::Status::Ok);
}

void RunOnlyWorker(operator_impl::OperatorItem & item, int64_t workers, int64_t selected) {
    const auto                                              bytes = item.WorkspaceBytes();
    std::unique_ptr<void, decltype(&core::SpineMemoryFree)> workspace(bytes ? core::SpineMemoryAlloc(bytes) : nullptr,
                                                                      &core::SpineMemoryFree);
    ASSERT_TRUE(!bytes || workspace);
    spert::Stream stream(spert::default_backend(), uint32_t(workers));
    auto          future = stream.launch(spert::Grid(uint32_t(workers)), [&](spert::Context * context) {
        const auto worker = context->program_id(0);
        if (worker == selected) {
            item.Predict(worker, workers, context, workspace.get());
        }
    });
    ASSERT_TRUE(future.valid());
    ASSERT_EQ(future.sync(), spert::Status::Ok);
}

TEST(DefaultColumnPreparation, ColSumWorkerOwnsWholePackedBlocks) {
    using namespace core::dtype;
    SpineGraphTestBuilder builder("column_correction_slices");
    builder.AddInput("weight", { 5, 2, 3, 2 }, kInt8);
    builder.AddInput("zp", {}, kInt8);
    builder.AddOutput("correction", { 5, 3 }, kInt32);
    auto & node = builder.AddNode("correction", "pd_op.col_sum", { "weight", "zp" }, { "correction" });
    node.AddAttribute("weight_format", std::string("nc_kc_nb_kb"));
    PitchedBuffer<int8_t>  weight(kInt8, { 5, 2, 3, 2 }, 0), zp(kInt8, {}, 0);
    PitchedBuffer<int32_t> correction(kInt32, { 5, 3 }, 0);
    for (int64_t block = 0; block < 5; ++block) {
        for (int64_t k = 0; k < 2; ++k) {
            for (int64_t column = 0; column < 3; ++column) {
                for (int64_t lane = 0; lane < 2; ++lane) {
                    weight.Set(((block * 2 + k) * 3 + column) * 2 + lane, int8_t(block * 3 + column - 5));
                }
            }
        }
    }
    zp.Set(0, -3);
    for (int64_t i = 0; i < correction.Count(); ++i) {
        correction.Set(i, 999);
    }
    auto item = WireItem(node, { &weight.view, &zp.view }, { &correction.view });
    item->KernelDispatch(NativeOptions(3));
    RunOnlyWorker(*item, 3, 1);
    for (int64_t i = 0; i < correction.Count(); ++i) {
        EXPECT_EQ(correction.Get(i), i >= 6 && i < 12 ? 12 * (i - 5) : 999) << i;
    }
    ASSERT_EQ(item->WorkspaceBytes(), 0u);
    item->Predict(0, 3, nullptr, nullptr);
    for (int64_t i = 0; i < correction.Count(); ++i) {
        EXPECT_EQ(correction.Get(i), 12 * (i - 5)) << i;
    }
    correction.ExpectPadding();
}

TEST(DefaultColumnPreparation, ColScaleWorkerOffsetsPerColumnInputAndOutput) {
    using namespace core::dtype;
    SpineGraphTestBuilder builder("column_scale_slices");
    builder.AddInput("in_scale", {}, kFloat32);
    builder.AddInput("weights", { 7 }, kFloat32);
    builder.AddInput("out_scale", {}, kFloat32);
    builder.AddOutput("scales", { 7 }, kFloat32);
    auto & node = builder.AddNode("scales", "pd_op.col_scale", { "in_scale", "weights", "out_scale" }, { "scales" });
    node.AddAttribute("channels", 7);
    PitchedBuffer<float> input(kFloat32, {}, 0), weights(kFloat32, { 7 }, 0), output(kFloat32, {}, 0);
    PitchedBuffer<float> scales(kFloat32, { 7 }, 0);
    input.Set(0, .5f);
    output.Set(0, .25f);
    for (int64_t i = 0; i < scales.Count(); ++i) {
        weights.Set(i, float(i - 3));
        scales.Set(i, 999);
    }
    auto item = WireItem(node, { &input.view, &weights.view, &output.view }, { &scales.view });
    item->KernelDispatch(NativeOptions(3));
    RunOnlyWorker(*item, 3, 1);
    for (int64_t i = 0; i < scales.Count(); ++i) {
        EXPECT_EQ(scales.Get(i), i >= 3 && i < 5 ? 2.f * (i - 3) : 999.f) << i;
    }
    ASSERT_EQ(item->WorkspaceBytes(), 0u);
    item->Predict(0, 3, nullptr, nullptr);
    for (int64_t i = 0; i < scales.Count(); ++i) {
        EXPECT_EQ(scales.Get(i), 2.f * (i - 3)) << i;
    }
    scales.ExpectPadding();
}

TEST(DefaultColumnPreparation, HpWorkerKeepsLogicalChannelsAcrossPaddedGroups) {
    using namespace core::dtype;
    SpineGraphTestBuilder builder("hp_column_slices");
    builder.AddInput("w", { 2, 3, 1, 3, 2 }, kInt8);
    builder.AddInput("bias", { 14 }, kFloat32);
    builder.AddInput("is", {}, kFloat32);
    builder.AddInput("ws", { 14 }, kFloat32);
    builder.AddInput("os", {}, kFloat32);
    builder.AddInput("iz", {}, kInt8);
    builder.AddInput("oz", {}, kInt8);
    builder.AddOutput("bs", { 14 }, kFloat16);
    builder.AddOutput("sc", { 14 }, kFloat16);
    auto & node = builder.AddNode("hp", "pd_op.colsum_colscale_hp", { "w", "bias", "is", "ws", "os", "iz", "oz" },
                                  { "bs", "sc" });
    node.AddAttribute("weight_format", std::string("nc_kc_nb_kb"));
    node.AddAttribute("channels", 14);
    PitchedBuffer<int8_t> w(kInt8, { 2, 3, 1, 3, 2 }, 0), iz(kInt8, {}, 0), oz(kInt8, {}, 0);
    PitchedBuffer<float>  bias(kFloat32, { 14 }, 0), is(kFloat32, {}, 0), ws(kFloat32, { 14 }, 0), os(kFloat32, {}, 0);
    PitchedBuffer<_spe_fp16_> bs(kFloat16, { 14 }, 0), sc(kFloat16, { 14 }, 0);
    is.Set(0, .5f);
    os.Set(0, 1);
    iz.Set(0, -2);
    oz.Set(0, 1);
    for (int64_t i = 0; i < w.Count(); ++i) {
        w.Set(i, int8_t(i / 6 + 1));
    }
    for (int64_t i = 0; i < 14; ++i) {
        bias.Set(i, float(i));
        ws.Set(i, float(i + 1));
        bs.Set(i, _spe_fp16_(-99.f));
        sc.Set(i, _spe_fp16_(-99.f));
    }
    auto item = WireItem(node, { &w.view, &bias.view, &is.view, &ws.view, &os.view, &iz.view, &oz.view },
                         { &bs.view, &sc.view });
    item->KernelDispatch(NativeOptions(3));
    auto verify = [&](bool all) {
        for (int64_t i = 0; i < 14; ++i) {
            const bool  owned = all || (i >= 6 && i < 10);
            const auto  block = (i / 7) * 3 + (i % 7) / 3;
            const float scale = .5f * (i + 1);
            EXPECT_EQ(float(sc.Get(i)), owned ? scale : -99.f) << i;
            EXPECT_EQ(float(bs.Get(i)), owned ? 4 * (block + 1) * scale + i + 1 : -99.f) << i;
        }
    };
    RunOnlyWorker(*item, 3, 1);
    verify(false);
    ASSERT_EQ(item->WorkspaceBytes(), 0u);
    item->Predict(0, 3, nullptr, nullptr);
    verify(true);
    bs.ExpectPadding();
    sc.ExpectPadding();
}

TEST(DefaultQdqCapability, AdmitsHalfStorageOnlyForImplementedDefaultPairsAndPrecision) {
    for (const bool quantize : { false, true }) {
        for (const auto integer : { core::dtype::kInt8, core::dtype::kUInt8, core::dtype::kInt32 }) {
            SpineGraphTestBuilder builder("qdq_half_admission");
            builder.AddInput("x", { 2, 7 }, quantize ? core::dtype::kFloat16 : integer);
            builder.AddInitializer("scale", {}, core::dtype::kFloat16);
            builder.AddInitializer("zero", {}, integer);
            builder.AddOutput("y", { 2, 7 }, quantize ? integer : core::dtype::kFloat16);
            auto & node = builder.AddNode("qdq", quantize ? "QuantizeLinear" : "DequantizeLinear",
                                          { "x", "scale", "zero" }, { "y" });
            node.SetSinceVersion(23);
            node.AddAttribute("block_size", 0);
            node.AddAttribute("output_dtype", 0);
            if (quantize) {
                node.AddAttribute("precision", 0);
            }
            auto graph = builder.Build();
            EXPECT_EQ(operator_impl::IsDefaultNodeSupported(node, *graph), integer != core::dtype::kInt32);
            EXPECT_FALSE(onnxruntime::spacemit::SupportsQdq(node));
            if (quantize && integer == core::dtype::kInt8) {
                for (const int precision : { int(ONNX_NAMESPACE::TensorProto_DataType_FLOAT),
                                             int(ONNX_NAMESPACE::TensorProto_DataType_FLOAT16) }) {
                    node.Attributes().erase("precision");
                    node.AddAttribute("precision", precision);
                    EXPECT_TRUE(operator_impl::IsDefaultNodeSupported(node, *graph));
                    EXPECT_FALSE(onnxruntime::spacemit::SupportsQdq(node));
                }
                node.Attributes().erase("precision");
                node.AddAttribute("precision", int(ONNX_NAMESPACE::TensorProto_DataType_DOUBLE));
                EXPECT_FALSE(operator_impl::IsDefaultNodeSupported(node, *graph));
                node.Attributes().erase("precision");
                node.AddAttribute("precision", 0);
                node.Attributes().erase("output_dtype");
                node.AddAttribute("output_dtype", int(ONNX_NAMESPACE::TensorProto_DataType_UINT8));
                EXPECT_FALSE(operator_impl::IsDefaultNodeSupported(node, *graph))
                    << "output_dtype must agree with zero point and declared result";
            }
        }
    }
}

TEST(DefaultNormalizationCapability, InfersUnknownResultRankButRejectsConflictingDeclaredShape) {
    for (const int mode : { 0, 1, 2, 3 }) {
        SpineGraphTestBuilder builder("group_shape_admission");
        builder.AddInput("x", { 2, 4, 7 }, core::dtype::kFloat32);
        builder.AddInitializer("scale", { 4 }, core::dtype::kFloat32);
        builder.AddInitializer("bias", { 4 }, core::dtype::kFloat32);
        auto &                    output = builder.AddOutput("y", {}, core::dtype::kFloat32);
        ONNX_NAMESPACE::TypeProto type;
        auto *                    tensor = type.mutable_tensor_type();
        tensor->set_elem_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
        if (mode) {
            auto * shape = tensor->mutable_shape();
            if (mode != 1) {  // mode 1 is explicitly scalar, not unknown rank.
                shape->add_dim()->set_dim_value(2);
                if (mode == 2) {
                    shape->add_dim()->set_dim_param("C");
                } else {
                    shape->add_dim()->set_dim_value(8);
                }
                shape->add_dim()->set_dim_value(7);
            }
        }
        output.SetDeclaredType(std::move(type));
        auto & node = builder.AddNode("group", "GroupNormalization", { "x", "scale", "bias" }, { "y" });
        node.SetSinceVersion(21);
        node.AddAttribute("num_groups", 2);
        auto graph = builder.Build();
        EXPECT_EQ(operator_impl::IsDefaultNodeSupported(node, *graph), mode == 0 || mode == 2);
    }
}

TEST(DefaultReductionCapability, AcceptsKnownRankAndReadsImmutableAxesPayload) {
    for (const std::string kind : { "ReduceMean", "ReduceMax", "ReduceSum" }) {
        for (const bool dynamic : { false, true }) {
            for (const bool duplicate : { false, true }) {
                SCOPED_TRACE(kind + (dynamic ? " dynamic" : " static"));
                SpineGraphTestBuilder builder("reduce_admission");
                builder.AddInput("x", { dynamic ? core::kSpineDynamicDim : 2, 3, 4 }, core::dtype::kFloat32);
                builder.AddInitializer("axes", { 2 }, core::dtype::kInt64);
                builder.AddOutput("y", { 3 }, core::dtype::kFloat32);
                auto & node = builder.AddNode("reduce", kind, { "x", "axes" }, { "y" });
                node.SetSinceVersion(kind == "ReduceSum" ? 13 : 18);
                node.AddAttribute("keepdims", 0);
                auto graph = builder.Build();
                EXPECT_FALSE(operator_impl::IsDefaultNodeSupported(node, *graph))
                    << "constant metadata is not readable axes";
                auto data = std::make_shared<ONNX_NAMESPACE::TensorProto>();
                data->set_name("axes");
                data->set_data_type(ONNX_NAMESPACE::TensorProto_DataType_INT64);
                data->add_dims(2);
                data->add_int64_data(0);
                data->add_int64_data(duplicate ? 0 : -1);
                graph->AddInitializerData(data, true);
                EXPECT_EQ(operator_impl::IsDefaultNodeSupported(node, *graph), !duplicate);
            }
        }
    }
}

TEST(DefaultReductionCapability, DistinguishesLogicalScalarFromUnknownRank) {
    for (const bool known_rank : { false, true }) {
        SpineGraphTestBuilder     builder("reduce_rank");
        auto &                    input = builder.AddInput("x", {}, core::dtype::kFloat32);
        ONNX_NAMESPACE::TypeProto type;
        type.mutable_tensor_type()->set_elem_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
        if (known_rank) {
            type.mutable_tensor_type()->mutable_shape();
        }
        input.SetDeclaredType(std::move(type));
        builder.AddOutput("y", {}, core::dtype::kFloat32);
        auto & node = builder.AddNode("reduce", "ReduceMean", { "x" }, { "y" });
        node.AddAttribute("keepdims", 0);
        auto graph = builder.Build();
        EXPECT_EQ(operator_impl::IsDefaultNodeSupported(node, *graph), known_rank);
    }
}

TEST(DefaultRotaryCapability, RejectsPositionIdsAndInvalidMicrosoftThreeInputSchema) {
    for (const bool microsoft : { false, true }) {
        for (const bool positions : { false, true }) {
            SpineGraphTestBuilder builder("rotary_schema");
            builder.AddInput("x", { 1, 2, 4 }, core::dtype::kFloat32);
            builder.AddInput("cos", { 1, 2, 2 }, core::dtype::kFloat32);
            builder.AddInput("sin", { 1, 2, 2 }, core::dtype::kFloat32);
            builder.AddInput("positions", { 1, 2 }, core::dtype::kInt64);
            builder.AddOutput("y", { 1, 2, 4 }, core::dtype::kFloat32);
            std::vector<std::string> inputs{ "x", "cos", "sin" };
            if (positions) {
                inputs.insert(inputs.begin() + (microsoft ? 1 : 3), "positions");
            }
            auto & node     = builder.AddNode("rotary", "RotaryEmbedding", inputs, { "y" });
            node.OpDomain() = microsoft ? "com.microsoft" : "";
            node.AddAttribute("num_heads", 1);
            auto graph = builder.Build();
            EXPECT_EQ(operator_impl::IsDefaultNodeSupported(node, *graph), !microsoft && !positions);
        }
    }
}

TEST(DefaultModelSupport, ReductionRefreshesPitchesAndShapeWithoutReplacingDescriptors) {
    SpineGraphTestBuilder builder("reduce_layout");
    builder.AddInput("x", { 2, 3, 4, 5 }, core::dtype::kFloat32);
    builder.AddOutput("y", { 3, 5 }, core::dtype::kFloat32);
    auto & node = builder.AddNode("reduce", "pd_op.sum", { "x" }, { "y" });
    node.AddAttribute("axis", std::vector<int64_t>{ 0, 2 });
    node.AddAttribute("keepdim", 0);
    PitchedBuffer<float> x(core::dtype::kFloat32, { 2, 3, 4, 5 }, 3);
    PitchedBuffer<float> y(core::dtype::kFloat32, { 3, 5 }, 5);
    auto                 item    = WireItem(node, { &x.view }, { &y.view });
    const auto           options = NativeOptions();
    for (int frame = 0; frame < 2; ++frame) {
        const int batches = frame ? 3 : 2, width = frame ? 2 : 4;
        x.Reset({ batches, 3, width, 5 }, frame ? 7 : 3);
        y.Reset({ 3, 5 }, frame ? 9 : 5);
        for (int64_t i = 0; i < x.Count(); ++i) {
            x.Set(i, float(i % 29 - 14));
        }
        if (frame) {
            item->KernelReDispatch(options);
        } else {
            item->KernelDispatch(options);
        }
        RunItem(*item, options.workers);
        for (int h = 0; h < 3; ++h) {
            for (int c = 0; c < 5; ++c) {
                float expected = 0;
                for (int b = 0; b < batches; ++b) {
                    for (int w = 0; w < width; ++w) {
                        expected += x.Get(((b * 3 + h) * width + w) * 5 + c);
                    }
                }
                EXPECT_EQ(y.Get(h * 5 + c), expected);
            }
        }
        x.ExpectPadding();
        y.ExpectPadding();
    }
}

TEST(DefaultModelSupport, QuantizedReductionKeepsCompleteDomainAcrossPitchedRedispatch) {
    for (const std::string kind : { "pd_op.mean", "pd_op.sum", "pd_op.max" }) {
        SpineGraphTestBuilder builder("reduce_int8_layout");
        builder.AddInput("x", { 2, 3, 4, 5 }, core::dtype::kInt8);
        builder.AddOutput("y", { 3, 5 }, core::dtype::kInt8);
        std::vector<std::string> names{ "x" };
        if (kind != "pd_op.max") {
            for (const auto name : { "xs", "ys" }) {
                builder.AddInitializer(name, { 1 }, core::dtype::kFloat32);
            }
            for (const auto name : { "xz", "yz" }) {
                builder.AddInitializer(name, { 1 }, core::dtype::kInt8);
            }
            names = { "x", "xs", "xz", "ys", "yz" };
        }
        auto & node = builder.AddNode("reduce", kind, names, { "y" });
        node.AddAttribute("axis", std::vector<int64_t>{ 0, 2 });
        node.AddAttribute("keepdim", 0);
        PitchedBuffer<int8_t> x(core::dtype::kInt8, { 2, 3, 4, 5 }, 3), y(core::dtype::kInt8, { 3, 5 }, 5);
        PitchedBuffer<float>  xs(core::dtype::kFloat32, { 1 }, 0), ys(core::dtype::kFloat32, { 1 }, 0);
        PitchedBuffer<int8_t> xz(core::dtype::kInt8, { 1 }, 0), yz(core::dtype::kInt8, { 1 }, 0);
        xs.Set(0, .125f);
        ys.Set(0, .25f);
        xz.Set(0, -3);
        yz.Set(0, 7);
        std::vector<DLTensor *> inputs{ &x.view };
        if (kind != "pd_op.max") {
            inputs.insert(inputs.end(), { &xs.view, &xz.view, &ys.view, &yz.view });
        }
        auto item = WireItem(node, inputs, { &y.view });
        for (size_t i = 1; i < inputs.size(); ++i) {
            item->GetConstantInputs()[i] = true;
        }
        const auto options = NativeOptions();
        for (int frame = 0; frame < 2; ++frame) {
            int b = frame ? 3 : 2, w = frame ? 2 : 4;
            x.Reset({ b, 3, w, 5 }, frame ? 7 : 3);
            y.Reset({ 3, 5 }, frame ? 9 : 5);
            for (int64_t i = 0; i < x.Count(); ++i) {
                x.Set(i, int8_t(i % 103 - 51));
            }
            if (frame) {
                item->KernelReDispatch(options);
            } else {
                item->KernelDispatch(options);
            }
            RunItem(*item, options.workers);
            for (int h = 0; h < 3; ++h) {
                for (int c = 0; c < 5; ++c) {
                    double value = kind == "pd_op.max" ? -128 : 0;
                    for (int n = 0; n < b; ++n) {
                        for (int k = 0; k < w; ++k) {
                            const double code = x.Get(((n * 3 + h) * w + k) * 5 + c);
                            value             = kind == "pd_op.max" ? std::max(value, code) : value + (code + 3) * .125;
                        }
                    }
                    if (kind == "pd_op.mean") {
                        value /= b * w;
                    }
                    if (kind != "pd_op.max") {
                        value = std::clamp(std::nearbyint(value / .25) + 7, -128., 127.);
                    }
                    EXPECT_EQ(y.Get(h * 5 + c), value);
                }
            }
            x.ExpectPadding();
            y.ExpectPadding();
        }
    }
}

TEST(DefaultModelSupport, ArgLastTieHonorsPitchedInputAndInt64Output) {
    SpineGraphTestBuilder builder("arg_layout");
    builder.AddInput("x", { 2, 3, 5 }, core::dtype::kFloat32);
    builder.AddOutput("y", { 2, 5 }, core::dtype::kInt64);
    auto & node = builder.AddNode("arg", "pd_op.argmax", { "x" }, { "y" });
    node.AddAttribute("axis", 1);
    node.AddAttribute("keepdims", 0);
    node.AddAttribute("select_last_index", 1);
    PitchedBuffer<float>   x(core::dtype::kFloat32, { 2, 3, 5 }, 3);
    PitchedBuffer<int64_t> y(core::dtype::kInt64, { 2, 5 }, 7);
    for (int64_t i = 0; i < x.Count(); ++i) {
        x.Set(i, (i / 5) % 3 == 0 ? -1 : 2);
    }
    auto       item    = WireItem(node, { &x.view }, { &y.view });
    const auto options = NativeOptions();
    item->KernelDispatch(options);
    RunItem(*item, options.workers);
    for (int64_t i = 0; i < y.Count(); ++i) {
        EXPECT_EQ(y.Get(i), 2);
    }
    x.ExpectPadding();
    y.ExpectPadding();
}

template <typename T> void DynamicQuantizePitched() {
    const auto            dtype = std::is_same_v<T, float> ? core::dtype::kFloat32 : core::dtype::kFloat16;
    SpineGraphTestBuilder builder("dynamic_quantize_layout");
    builder.AddInput("x", { 2, 3 }, dtype);
    builder.AddOutput("y", { 2, 3 }, core::dtype::kUInt8);
    builder.AddOutput("scale", {}, core::dtype::kFloat32);
    builder.AddOutput("zp", {}, core::dtype::kUInt8);
    auto & node = builder.AddNode("quantize", "pd_op.dynamic_quantize_linear", { "x" }, { "y", "scale", "zp" });
    PitchedBuffer<T>       x(dtype, { 2, 3 }, 5);
    PitchedBuffer<float>   scale(core::dtype::kFloat32, {}, 0);
    PitchedBuffer<uint8_t> y(core::dtype::kUInt8, { 2, 3 }, 7), zp(core::dtype::kUInt8, {}, 0);
    auto                   item    = WireItem(node, { &x.view }, { &y.view, &scale.view, &zp.view });
    const auto             options = NativeOptions();
    item->KernelDispatch(options);
    // Encoding must be recomputed per frame even though metadata does not change.
    for (const float factor : { 1.f, 2.f }) {
        for (int i = 0; i < 6; ++i) {
            x.Set(i, T(factor * (i * 51.f - 102.f)));
        }
        RunItem(*item, options.workers);
        EXPECT_EQ(scale.Get(0), factor);
        EXPECT_EQ(zp.Get(0), 102);
        for (int i = 0; i < 6; ++i) {
            EXPECT_EQ(y.Get(i), i * 51);
        }
        x.ExpectPadding();
        y.ExpectPadding();
        scale.ExpectPadding();
        zp.ExpectPadding();
    }
}

TEST(DefaultModelSupport, DynamicQuantizePublishesEncodingAcrossWorkersWithPitchedStorage) {
    DynamicQuantizePitched<float>();
    DynamicQuantizePitched<_spe_fp16_>();
}

TEST(DefaultModelSupport, DynamicQuantizePrerunNeedsNoRuntimeContext) {
    SpineGraphTestBuilder builder("dynamic_quantize_prerun");
    builder.AddInitializer("x", { 3 }, core::dtype::kFloat32);
    builder.AddOutput("y", { 3 }, core::dtype::kUInt8);
    builder.AddOutput("scale", {}, core::dtype::kFloat32);
    builder.AddOutput("zp", {}, core::dtype::kUInt8);
    auto & node = builder.AddNode("quantize", "pd_op.dynamic_quantize_linear", { "x" }, { "y", "scale", "zp" });
    PitchedBuffer<float>   x(core::dtype::kFloat32, { 3 }, 0), scale(core::dtype::kFloat32, {}, 0);
    PitchedBuffer<uint8_t> y(core::dtype::kUInt8, { 3 }, 0), zp(core::dtype::kUInt8, {}, 0);
    x.Set(0, 0);
    x.Set(1, 0.5f);
    x.Set(2, 255);
    auto item                    = WireItem(node, { &x.view }, { &y.view, &scale.view, &zp.view });
    item->GetConstantInputs()[0] = true;
    item->Prerun(NativeOptions());
    EXPECT_EQ(scale.Get(0), 1);
    EXPECT_EQ(zp.Get(0), 0);
    EXPECT_EQ(y.Get(0), 0);
    EXPECT_EQ(y.Get(1), 0);
    EXPECT_EQ(y.Get(2), 255);
    x.ExpectPadding();
    y.ExpectPadding();
    scale.ExpectPadding();
    zp.ExpectPadding();
}

TEST(DefaultModelSupport, DynamicQuantizeReportsInvalidEncodingToEveryWorker) {
    SpineGraphTestBuilder builder("dynamic_quantize_invalid_encoding");
    builder.AddInput("x", { 2 }, core::dtype::kFloat32);
    builder.AddOutput("y", { 2 }, core::dtype::kUInt8);
    builder.AddOutput("scale", {}, core::dtype::kFloat32);
    builder.AddOutput("zp", {}, core::dtype::kUInt8);
    auto & node = builder.AddNode("quantize", "pd_op.dynamic_quantize_linear", { "x" }, { "y", "scale", "zp" });
    PitchedBuffer<float>   x(core::dtype::kFloat32, { 2 }, 0), scale(core::dtype::kFloat32, {}, 0);
    PitchedBuffer<uint8_t> y(core::dtype::kUInt8, { 2 }, 0), zp(core::dtype::kUInt8, {}, 0);
    x.Set(0, -std::numeric_limits<float>::max());
    x.Set(1, std::numeric_limits<float>::max());
    auto       item    = WireItem(node, { &x.view }, { &y.view, &scale.view, &zp.view });
    const auto options = NativeOptions();
    item->KernelDispatch(options);
    // The finite input range overflows F32 scale computation. Empty workers
    // must reach both barriers and observe the same failure, without hanging.
    std::atomic<int>                                        rejected{ 0 };
    std::unique_ptr<void, decltype(&core::SpineMemoryFree)> workspace(core::SpineMemoryAlloc(item->WorkspaceBytes()),
                                                                      &core::SpineMemoryFree);
    ASSERT_NE(workspace, nullptr);
    spert::Stream stream(spert::default_backend(), uint32_t(options.workers));
    auto          future = stream.launch(spert::Grid(uint32_t(options.workers)), [&](spert::Context * context) {
        try {
            item->Predict(context->program_id(0), options.workers, context, workspace.get());
        } catch (const std::exception &) {
            rejected.fetch_add(1, std::memory_order_relaxed);
        }
    });
    ASSERT_TRUE(future.valid());
    ASSERT_EQ(future.sync(), spert::Status::Ok);
    EXPECT_EQ(rejected.load(), options.workers);
    x.ExpectPadding();
    y.ExpectPadding();
    scale.ExpectPadding();
    zp.ExpectPadding();
}

TEST(DefaultModelSupport, RotaryUsesIndependentCacheAndOutputPitchesAndCanPrerun) {
    for (bool prerun : { false, true }) {
        SpineGraphTestBuilder builder("rotary_layout");
        builder.AddInput("x", { 2, 3, 8 }, core::dtype::kFloat32);
        builder.AddInput("cos", { 2, 3, 1 }, core::dtype::kFloat32);
        builder.AddInput("sin", { 2, 3, 1 }, core::dtype::kFloat32);
        builder.AddOutput("y", { 2, 3, 8 }, core::dtype::kFloat32);
        auto & node = builder.AddNode("rotary", "pd_op.rotary_embedding", { "x", "cos", "sin" }, { "y" });
        node.AddAttribute("num_heads", 2);
        node.AddAttribute("rotary_embedding_dim", 2);
        node.AddAttribute("interleaved", 0);
        PitchedBuffer<float> x(core::dtype::kFloat32, { 2, 3, 8 }, prerun ? 0 : 3);
        PitchedBuffer<float> cos(core::dtype::kFloat32, { 2, 3, 1 }, prerun ? 0 : 5);
        PitchedBuffer<float> sin(core::dtype::kFloat32, { 2, 3, 1 }, prerun ? 0 : 7);
        PitchedBuffer<float> y(core::dtype::kFloat32, { 2, 3, 8 }, 9);
        for (int64_t i = 0; i < x.Count(); ++i) {
            x.Set(i, float(i - 24));
        }
        for (int64_t i = 0; i < cos.Count(); ++i) {
            cos.Set(i, 0);
            sin.Set(i, i % 2 ? -1 : 1);
        }
        auto       item    = WireItem(node, { &x.view, &cos.view, &sin.view }, { &y.view });
        const auto options = NativeOptions();
        if (prerun) {
            item->GetConstantInputs().assign(3, true);
            item->Prerun(options);
        } else {
            item->KernelDispatch(options);
            RunItem(*item, options.workers);
        }
        for (int row = 0; row < 6; ++row) {
            for (int h = 0; h < 2; ++h) {
                const auto base = row * 8 + h * 4;
                EXPECT_EQ(y.Get(base), -x.Get(base + 1) * sin.Get(row));
                EXPECT_EQ(y.Get(base + 1), x.Get(base) * sin.Get(row));
                EXPECT_EQ(y.Get(base + 2), x.Get(base + 2));
                EXPECT_EQ(y.Get(base + 3), x.Get(base + 3));
            }
        }
        x.ExpectPadding();
        cos.ExpectPadding();
        sin.ExpectPadding();
        y.ExpectPadding();
    }
}

TEST(DefaultModelSupport, DepthToSpaceCopiesOnlyLogicalElementsBetweenPitchedRows) {
    SpineGraphTestBuilder builder("depth_layout");
    builder.AddInput("x", { 2, 2, 3, 12 }, core::dtype::kInt32);
    builder.AddOutput("y", { 2, 4, 6, 3 }, core::dtype::kInt32);
    auto & node = builder.AddNode("depth", "pd_op.depth_to_space", { "x" }, { "y" });
    node.AddAttribute("blocksize", 2);
    node.AddAttribute("mode", std::string("DCR"));
    node.AddAttribute("data_format", std::string("NHWC"));
    PitchedBuffer<int32_t> x(core::dtype::kInt32, { 2, 2, 3, 12 }, 3);
    PitchedBuffer<int32_t> y(core::dtype::kInt32, { 2, 4, 6, 3 }, 5);
    for (int64_t i = 0; i < x.Count(); ++i) {
        x.Set(i, int32_t(0x7f000001u + uint32_t(i)));
    }
    auto       item    = WireItem(node, { &x.view }, { &y.view });
    const auto options = NativeOptions();
    item->KernelDispatch(options);
    RunItem(*item, options.workers);
    for (int b = 0; b < 2; ++b) {
        for (int h = 0; h < 4; ++h) {
            for (int w = 0; w < 6; ++w) {
                for (int c = 0; c < 3; ++c) {
                    const auto input_channel = ((h % 2) * 2 + w % 2) * 3 + c;
                    EXPECT_EQ(y.Get(((b * 4 + h) * 6 + w) * 3 + c),
                              x.Get(((b * 2 + h / 2) * 3 + w / 2) * 12 + input_channel));
                }
            }
        }
    }
    x.ExpectPadding();
    y.ExpectPadding();
}
}  // namespace
}  // namespace spacemit::test
