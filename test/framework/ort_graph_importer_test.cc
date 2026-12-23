// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include <cmath>
#include <cstdlib>
#include <optional>

#include <gtest/gtest.h>

#include "frontend/onnxruntime/ort_graph_importer.h"
#include "frontend/onnxruntime/spacemit_ep.h"
#include "spine_graph_test_builder.h"

namespace onnxruntime::spacemit {
namespace {

const OrtApi & Api() {
    return *OrtGetApiBase()->GetApi(ORT_API_VERSION);
}

void CheckApi(OrtStatus * status) {
    if (status) {
        const std::string error = Api().GetErrorMessage(status);
        Api().ReleaseStatus(status);
        throw std::runtime_error(error);
    }
}

// Only the public graph accessors are controlled here. Tensor/type decoding
// uses real ORT objects so ownership and scalar metadata exercise the SDK.
struct ImportValue {
    std::string    name;
    OrtTypeInfo *  type{ nullptr };
    OrtValue *     initializer{ nullptr };
    bool           constant{ false };
    mutable size_t reads{ 0 };

    ~ImportValue() {
        Api().ReleaseTypeInfo(type);
        Api().ReleaseValue(initializer);
    }
};

struct ImportNode {
    size_t                     id{ 0 };
    std::string                name, op{ "Add" }, domain;
    int                        version{ 13 };
    std::vector<ImportValue *> inputs, outputs;
};

struct ImportGraph {
    std::vector<ImportValue *> inputs, outputs, initializers;
    std::vector<ImportNode *>  nodes;
};

template <typename Source, typename Target>
OrtStatus * CopyHandles(const std::vector<Source *> & values, const Target ** out, size_t count) {
    if (count != values.size()) {
        return Api().CreateStatus(ORT_INVALID_ARGUMENT, "Wrong handle array size");
    }
    for (size_t i = 0; i < count; ++i) {
        out[i] = reinterpret_cast<const Target *>(values[i]);
    }
    return nullptr;
}

class OrtGraphImportTest : public testing::Test {
  protected:
    OrtApi                                    api{ Api() };
    ImportGraph                               graph;
    std::vector<std::unique_ptr<ImportValue>> values;
    std::vector<std::unique_ptr<ImportNode>>  nodes;

    void SetUp() override {
        api.Graph_GetName = [](const OrtGraph *, const char ** name) noexcept -> OrtStatus * {
            *name = "import";
            return nullptr;
        };
        api.Graph_GetOnnxIRVersion = [](const OrtGraph *, int64_t * value) noexcept -> OrtStatus * {
            *value = 8;
            return nullptr;
        };
        api.Graph_GetNumOperatorSets = [](const OrtGraph *, size_t * count) noexcept -> OrtStatus * {
            *count = 1;
            return nullptr;
        };
        api.Graph_GetOperatorSets = [](const OrtGraph *, const char ** domains, int64_t * versions,
                                       size_t) noexcept -> OrtStatus * {
            domains[0]  = "";
            versions[0] = 18;
            return nullptr;
        };
        api.Graph_GetNumInputs = [](const OrtGraph * g, size_t * n) noexcept -> OrtStatus * {
            *n = reinterpret_cast<const ImportGraph *>(g)->inputs.size();
            return nullptr;
        };
        api.Graph_GetInputs = [](const OrtGraph * g, const OrtValueInfo ** v, size_t n) noexcept {
            return CopyHandles(reinterpret_cast<const ImportGraph *>(g)->inputs, v, n);
        };
        api.Graph_GetNumOutputs = [](const OrtGraph * g, size_t * n) noexcept -> OrtStatus * {
            *n = reinterpret_cast<const ImportGraph *>(g)->outputs.size();
            return nullptr;
        };
        api.Graph_GetOutputs = [](const OrtGraph * g, const OrtValueInfo ** v, size_t n) noexcept {
            return CopyHandles(reinterpret_cast<const ImportGraph *>(g)->outputs, v, n);
        };
        api.Graph_GetNumInitializers = [](const OrtGraph * g, size_t * n) noexcept -> OrtStatus * {
            *n = reinterpret_cast<const ImportGraph *>(g)->initializers.size();
            return nullptr;
        };
        api.Graph_GetInitializers = [](const OrtGraph * g, const OrtValueInfo ** v, size_t n) noexcept {
            return CopyHandles(reinterpret_cast<const ImportGraph *>(g)->initializers, v, n);
        };
        api.Graph_GetNumNodes = [](const OrtGraph * g, size_t * n) noexcept -> OrtStatus * {
            *n = reinterpret_cast<const ImportGraph *>(g)->nodes.size();
            return nullptr;
        };
        api.Graph_GetNodes = [](const OrtGraph * g, const OrtNode ** v, size_t n) noexcept {
            return CopyHandles(reinterpret_cast<const ImportGraph *>(g)->nodes, v, n);
        };
        api.GetValueInfoName = [](const OrtValueInfo * v, const char ** name) noexcept -> OrtStatus * {
            *name = reinterpret_cast<const ImportValue *>(v)->name.c_str();
            return nullptr;
        };
        api.GetValueInfoTypeInfo = [](const OrtValueInfo * v, const OrtTypeInfo ** type) noexcept -> OrtStatus * {
            *type = reinterpret_cast<const ImportValue *>(v)->type;
            return nullptr;
        };
        api.ValueInfo_GetInitializerValue = [](const OrtValueInfo * v,
                                               const OrtValue **    value) noexcept -> OrtStatus * {
            const auto * source = reinterpret_cast<const ImportValue *>(v);
            ++source->reads;
            *value = source->initializer;
            return nullptr;
        };
        api.ValueInfo_IsConstantInitializer = [](const OrtValueInfo * v, bool * value) noexcept -> OrtStatus * {
            *value = reinterpret_cast<const ImportValue *>(v)->constant;
            return nullptr;
        };
        api.Node_GetName = [](const OrtNode * n, const char ** value) noexcept -> OrtStatus * {
            *value = reinterpret_cast<const ImportNode *>(n)->name.c_str();
            return nullptr;
        };
        api.Node_GetOperatorType = [](const OrtNode * n, const char ** value) noexcept -> OrtStatus * {
            *value = reinterpret_cast<const ImportNode *>(n)->op.c_str();
            return nullptr;
        };
        api.Node_GetDomain = [](const OrtNode * n, const char ** value) noexcept -> OrtStatus * {
            *value = reinterpret_cast<const ImportNode *>(n)->domain.c_str();
            return nullptr;
        };
        api.Node_GetSinceVersion = [](const OrtNode * n, int * value) noexcept -> OrtStatus * {
            *value = reinterpret_cast<const ImportNode *>(n)->version;
            return nullptr;
        };
        api.Node_GetId = [](const OrtNode * n, size_t * value) noexcept -> OrtStatus * {
            *value = reinterpret_cast<const ImportNode *>(n)->id;
            return nullptr;
        };
        api.Node_GetNumInputs = [](const OrtNode * n, size_t * count) noexcept -> OrtStatus * {
            *count = reinterpret_cast<const ImportNode *>(n)->inputs.size();
            return nullptr;
        };
        api.Node_GetNumImplicitInputs = [](const OrtNode *, size_t * count) noexcept -> OrtStatus * {
            *count = 0;
            return nullptr;
        };
        api.Node_GetInputs = [](const OrtNode * n, const OrtValueInfo ** v, size_t count) noexcept {
            return CopyHandles(reinterpret_cast<const ImportNode *>(n)->inputs, v, count);
        };
        api.Node_GetNumOutputs = [](const OrtNode * n, size_t * count) noexcept -> OrtStatus * {
            *count = reinterpret_cast<const ImportNode *>(n)->outputs.size();
            return nullptr;
        };
        api.Node_GetOutputs = [](const OrtNode * n, const OrtValueInfo ** v, size_t count) noexcept {
            return CopyHandles(reinterpret_cast<const ImportNode *>(n)->outputs, v, count);
        };
        api.Node_GetNumAttributes = [](const OrtNode *, size_t * count) noexcept -> OrtStatus * {
            *count = 0;
            return nullptr;
        };
    }

    ImportValue * Value(std::string                  name,
                        const std::vector<int64_t> & dims    = { 1 },
                        std::vector<const char *>    symbols = {},
                        ONNXTensorElementDataType    dtype   = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
        auto value                       = std::make_unique<ImportValue>();
        value->name                      = std::move(name);
        OrtTensorTypeAndShapeInfo * info = nullptr;
        CheckApi(Api().CreateTensorTypeAndShapeInfo(&info));
        CheckApi(Api().SetTensorElementType(info, dtype));
        CheckApi(Api().SetDimensions(info, dims.data(), dims.size()));
        if (!symbols.empty()) {
            CheckApi(Api().SetSymbolicDimensions(info, symbols.data(), symbols.size()));
        }
        CheckApi(Api().GetModelEditorApi()->CreateTensorTypeInfo(info, &value->type));
        Api().ReleaseTensorTypeAndShapeInfo(info);
        auto * raw = value.get();
        values.push_back(std::move(value));
        return raw;
    }

    void Initializer(ImportValue & value, bool constant) {
        const float scalar = 2.0f;
        TypedInitializer(value, { 1 }, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &scalar, sizeof(scalar), constant);
    }

    void TypedInitializer(ImportValue &                value,
                          const std::vector<int64_t> & dims,
                          ONNXTensorElementDataType    dtype,
                          const void *                 bytes,
                          size_t                       byte_count,
                          bool                         constant) {
        OrtAllocator * allocator = nullptr;
        CheckApi(Api().GetAllocatorWithDefaultOptions(&allocator));
        CheckApi(Api().CreateTensorAsOrtValue(allocator, dims.empty() ? nullptr : dims.data(), dims.size(), dtype,
                                              &value.initializer));
        if (byte_count > 0) {
            void * data = nullptr;
            CheckApi(Api().GetTensorMutableData(value.initializer, &data));
            std::memcpy(data, bytes, byte_count);
        }
        value.constant = constant;
    }

    ImportNode * Node(size_t id, std::vector<ImportValue *> inputs, std::vector<ImportValue *> outputs) {
        auto node     = std::make_unique<ImportNode>();
        node->id      = id;
        node->inputs  = std::move(inputs);
        node->outputs = std::move(outputs);
        auto * raw    = node.get();
        nodes.push_back(std::move(node));
        graph.nodes.push_back(raw);
        return raw;
    }

    void ExpectSingleNodeAdmissionAcrossBackends(const ImportNode * node) {
        OrtEpApi ep_api{};
        ep_api.EpGraphSupportInfo_AddNodesToFuse = [](OrtEpGraphSupportInfo * support, const OrtNode * const * selected,
                                                      size_t count,
                                                      const OrtNodeFusionOptions *) noexcept -> OrtStatus * {
            auto & claimed = *reinterpret_cast<std::vector<const OrtNode *> *>(support);
            claimed.insert(claimed.end(), selected, selected + count);
            return nullptr;
        };
        for (const auto * backend : { "default", "tile_compiler" }) {
            SCOPED_TRACE(backend);
            SpaceMITExecutionProviderInfo info({
                { "SPACEMIT_EP_IMPL_BACKEND", backend }
            });
            SpacemitEp                    provider(api, ep_api, info);
            std::vector<const OrtNode *>  claimed;
            CheckApi(provider.GetCapability(&provider, reinterpret_cast<const OrtGraph *>(&graph),
                                            reinterpret_cast<OrtEpGraphSupportInfo *>(&claimed)));
            EXPECT_EQ(claimed, std::vector<const OrtNode *>{ reinterpret_cast<const OrtNode *>(node) });
        }
    }

    frontend::OrtGraphImportResult Import() {
        frontend::OrtGraphImportResult result;
        CheckApi(frontend::OrtGraphImporter::Import(api, *reinterpret_cast<const OrtGraph *>(&graph), result));
        return result;
    }
};

TEST_F(OrtGraphImportTest, UnionAdmissionDoesNotDependOnSelectedBackend) {
    auto * x      = Value("x", { 2, 3 });
    auto * y      = Value("y", { 2, 3 });
    auto * result = Value("result", { 2, 3 }, {}, ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL);
    graph.inputs  = { x, y };
    graph.outputs = { result };
    auto * equal  = Node(0, { x, y }, { result });
    equal->op     = "Equal";
    equal->name   = "equal";
    ExpectSingleNodeAdmissionAcrossBackends(equal);
}

TEST_F(OrtGraphImportTest, DeformConvUsesDefaultAdmissionAcrossBackends) {
    api.Graph_GetOperatorSets = [](const OrtGraph *, const char ** domains, int64_t * versions,
                                   size_t) noexcept -> OrtStatus * {
        domains[0]  = "";
        versions[0] = 22;
        return nullptr;
    };
    auto *      x      = Value("x", { 1, 1, 2, 2 });
    auto *      w      = Value("w", { 1, 1, 1, 1 });
    auto *      offset = Value("offset", { 1, 2, 2, 2 });
    auto *      y      = Value("y", { 1, 1, 2, 2 });
    const float weight = 1.f;
    TypedInitializer(*w, { 1, 1, 1, 1 }, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &weight, sizeof(weight), true);
    graph.inputs       = { x, offset };
    graph.initializers = { w };
    graph.outputs      = { y };
    auto * conv        = Node(0, { x, w, offset }, { y });
    conv->op           = "DeformConv";
    conv->name         = "deform";
    conv->version      = 22;

    // TileCompiler rejects this node at Compile, after the common partitioning step.
    ExpectSingleNodeAdmissionAcrossBackends(conv);
}

TEST_F(OrtGraphImportTest, DefaultUnsupportedNodesFallBackInGetCapability) {
    OrtEpApi ep_api{};
    ep_api.EpGraphSupportInfo_AddNodesToFuse = [](OrtEpGraphSupportInfo * support, const OrtNode * const * selected,
                                                  size_t count, const OrtNodeFusionOptions *) noexcept -> OrtStatus * {
        auto & claimed = *reinterpret_cast<std::vector<const OrtNode *> *>(support);
        claimed.insert(claimed.end(), selected, selected + count);
        return nullptr;
    };

    // IsNaN is not supported by Default and must fall back in GetCapability regardless of selected backend.
    {
        graph         = {};
        auto * in     = Value("in", { 2, 3 });
        auto * w      = Value("w", { 3, 3 });
        auto * mm_out = Value("mm", { 2, 3 });
        auto * is_nan = Value("is_nan", { 2, 3 }, {}, ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL);
        graph.inputs  = { in, w };
        graph.outputs = { is_nan };
        auto * matmul = Node(0, { in, w }, { mm_out });
        matmul->op    = "MatMul";
        matmul->name  = "mm";
        auto * nan_op = Node(1, { mm_out }, { is_nan });
        nan_op->op    = "IsNaN";
        nan_op->name  = "nan";
        for (const auto * backend : { "default", "tile_compiler" }) {
            SCOPED_TRACE(backend);
            SpaceMITExecutionProviderInfo info({
                { "SPACEMIT_EP_IMPL_BACKEND", backend }
            });
            SpacemitEp                    provider(api, ep_api, info);
            std::vector<const OrtNode *>  claimed;
            CheckApi(provider.GetCapability(&provider, reinterpret_cast<const OrtGraph *>(&graph),
                                            reinterpret_cast<OrtEpGraphSupportInfo *>(&claimed)));
            EXPECT_EQ(claimed, (std::vector<const OrtNode *>{ reinterpret_cast<const OrtNode *>(matmul) }));
        }
    }

    // 4-input sizes-based Resize is not supported by Default and must fall back in GetCapability.
    {
        graph                  = {};
        auto *        x        = Value("x", { 1, 2, 4, 4 });
        auto *        w        = Value("w", { 1, 2, 4, 4 });
        auto *        mm_out   = Value("mm_out", { 1, 2, 4, 4 });
        auto *        sizes    = Value("sizes", { 4 }, {}, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64);
        const int64_t sz_val[] = { 1, 2, 8, 8 };
        TypedInitializer(*sizes, { 4 }, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, sz_val, sizeof(sz_val), true);
        auto * out         = Value("out", { 1, 2, 8, 8 });
        graph.inputs       = { x, w };
        graph.initializers = { sizes };
        graph.outputs      = { out };
        auto * matmul      = Node(0, { x, w }, { mm_out });
        matmul->op         = "MatMul";
        matmul->name       = "mm_before_resize";
        auto * resize      = Node(1, { mm_out, nullptr, nullptr, sizes }, { out });
        resize->op         = "Resize";
        resize->name       = "sizes_resize";
        resize->version    = 11;
        SpaceMITExecutionProviderInfo info({
            { "SPACEMIT_EP_IMPL_BACKEND", "default" }
        });
        SpacemitEp                    provider(api, ep_api, info);
        std::vector<const OrtNode *>  claimed;
        CheckApi(provider.GetCapability(&provider, reinterpret_cast<const OrtGraph *>(&graph),
                                        reinterpret_cast<OrtEpGraphSupportInfo *>(&claimed)));
        EXPECT_EQ(claimed, (std::vector<const OrtNode *>{ reinterpret_cast<const OrtNode *>(matmul) }));
    }
}

TEST_F(OrtGraphImportTest, WhereUnionAdmissionDoesNotDependOnSelectedBackend) {
    OrtEpApi ep_api{};
    ep_api.EpGraphSupportInfo_AddNodesToFuse = [](OrtEpGraphSupportInfo * support, const OrtNode * const * selected,
                                                  size_t count, const OrtNodeFusionOptions *) noexcept -> OrtStatus * {
        auto & claimed = *reinterpret_cast<std::vector<const OrtNode *> *>(support);
        claimed.insert(claimed.end(), selected, selected + count);
        return nullptr;
    };
    constexpr size_t where_count = 10;
    for (const auto dtype : { ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16,
                              ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 }) {
        SCOPED_TRACE(dtype);
        graph            = {};
        auto * condition = Value("condition", { 2 }, {}, ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL);
        auto * x         = Value("x", { 2 }, {}, dtype);
        auto * y         = Value("y", { 2 }, {}, dtype);
        graph.inputs     = { condition, x, y };
        // Each Where has score one. A connected chain reaches the partition
        // threshold without depending on another operator's admission.
        std::vector<const OrtNode *> chain;
        for (size_t i = 0; i < where_count; ++i) {
            const auto name = "where_" + std::to_string(i);
            auto *     next = Value(name + "_out", { 2 }, {}, dtype);
            auto *     node = Node(i, { condition, x, y }, { next });
            node->name      = name;
            node->op        = "Where";
            node->version   = 16;
            chain.push_back(reinterpret_cast<const OrtNode *>(node));
            x = next;
        }
        graph.outputs = { x };
        for (const auto * backend : { "default", "tile_compiler" }) {
            SCOPED_TRACE(backend);
            SpaceMITExecutionProviderInfo info({
                { "SPACEMIT_EP_IMPL_BACKEND", backend }
            });
            SpacemitEp                    provider(api, ep_api, info);
            std::vector<const OrtNode *>  claimed;
            CheckApi(provider.GetCapability(&provider, reinterpret_cast<const OrtGraph *>(&graph),
                                            reinterpret_cast<OrtEpGraphSupportInfo *>(&claimed)));
            EXPECT_EQ(claimed, chain);
        }
    }
}

TEST_F(OrtGraphImportTest, PartitionSelfContainmentExcludesBoundaryBrokenNodes) {
    // DQ(const) -> w feeds IsNaN (unsupported on default) -> Where -> {Conv(w), MatMul}.
    // Because IsNaN sits between DQ and Where/Conv, DQ cannot merge into Conv's
    // partition without creating a cycle. In the split partition, Conv loses its
    // DQ weight producer and must be excluded in GetCapability instead of crashing Compile.
    auto *       x         = Value("x", { 1, 1, 2, 2 });
    auto *       rhs       = Value("rhs", { 1, 1, 2, 2 });
    auto *       w_q       = Value("w_q", { 1, 1, 1, 1 }, {}, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8);
    auto *       w_scale   = Value("w_scale", {}, {}, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
    auto *       w_zp      = Value("w_zp", {}, {}, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8);
    const int8_t q_val     = 2;
    const float  scale_val = 0.5f;
    const int8_t zp_val    = 0;
    TypedInitializer(*w_q, { 1, 1, 1, 1 }, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8, &q_val, sizeof(q_val), true);
    TypedInitializer(*w_scale, {}, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &scale_val, sizeof(scale_val), true);
    TypedInitializer(*w_zp, {}, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8, &zp_val, sizeof(zp_val), true);

    auto * w       = Value("w", { 1, 1, 1, 1 });
    auto * mask    = Value("mask", { 1, 1, 1, 1 }, {}, ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL);
    auto * where_y = Value("where_y", { 1, 1, 2, 2 });
    auto * conv_y  = Value("conv_y", { 1, 1, 2, 2 });
    auto * mm_y    = Value("mm_y", { 1, 1, 2, 2 });

    graph.inputs       = { x, rhs };
    graph.initializers = { w_q, w_scale, w_zp };
    graph.outputs      = { conv_y, mm_y };

    auto * dq      = Node(0, { w_q, w_scale, w_zp }, { w });
    dq->op         = "DequantizeLinear";
    dq->name       = "dq_w";
    auto * is_nan  = Node(1, { w }, { mask });
    is_nan->op     = "IsNaN";
    is_nan->name   = "cpu_isnan";
    auto * where   = Node(2, { mask, x, x }, { where_y });
    where->op      = "Where";
    where->name    = "where_node";
    where->version = 16;
    auto * conv    = Node(3, { where_y, w }, { conv_y });
    conv->op       = "Conv";
    conv->name     = "split_conv";
    auto * matmul  = Node(4, { where_y, rhs }, { mm_y });
    matmul->op     = "MatMul";
    matmul->name   = "keep_matmul";

    OrtEpApi ep_api{};
    ep_api.EpGraphSupportInfo_AddNodesToFuse = [](OrtEpGraphSupportInfo * support, const OrtNode * const * selected,
                                                  size_t count, const OrtNodeFusionOptions *) noexcept -> OrtStatus * {
        auto & claimed = *reinterpret_cast<std::vector<const OrtNode *> *>(support);
        claimed.insert(claimed.end(), selected, selected + count);
        return nullptr;
    };
    SpaceMITExecutionProviderInfo info({
        { "SPACEMIT_EP_IMPL_BACKEND", "default" }
    });
    SpacemitEp                    provider(api, ep_api, info);
    std::vector<const OrtNode *>  claimed;
    CheckApi(provider.GetCapability(&provider, reinterpret_cast<const OrtGraph *>(&graph),
                                    reinterpret_cast<OrtEpGraphSupportInfo *>(&claimed)));
    // split_conv must be excluded while {where_node, keep_matmul} stays claimed.
    EXPECT_EQ(std::find(claimed.begin(), claimed.end(), reinterpret_cast<const OrtNode *>(conv)), claimed.end());
    EXPECT_NE(std::find(claimed.begin(), claimed.end(), reinterpret_cast<const OrtNode *>(where)), claimed.end());
    EXPECT_NE(std::find(claimed.begin(), claimed.end(), reinterpret_cast<const OrtNode *>(matmul)), claimed.end());
}

TEST_F(OrtGraphImportTest, UnsupportedOnnxDtypeFallsBackCleanlyInGetCapability) {
    auto * x      = Value("x", { 2, 3 }, {}, ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16);
    auto * y      = Value("y", { 2, 3 }, {}, ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16);
    auto * out    = Value("out", { 2, 3 }, {}, ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16);
    graph.inputs  = { x, y };
    graph.outputs = { out };
    auto * add    = Node(0, { x, y }, { out });
    add->op       = "Add";
    add->name     = "bf16_add";
    OrtEpApi ep_api{};
    ep_api.EpGraphSupportInfo_AddNodesToFuse = [](OrtEpGraphSupportInfo * support, const OrtNode * const * selected,
                                                  size_t count, const OrtNodeFusionOptions *) noexcept -> OrtStatus * {
        auto & claimed = *reinterpret_cast<std::vector<const OrtNode *> *>(support);
        claimed.insert(claimed.end(), selected, selected + count);
        return nullptr;
    };
    for (const auto * backend : { "default", "tile_compiler" }) {
        SCOPED_TRACE(backend);
        SpaceMITExecutionProviderInfo info({
            { "SPACEMIT_EP_IMPL_BACKEND", backend }
        });
        SpacemitEp                    provider(api, ep_api, info);
        std::vector<const OrtNode *>  claimed;
        CheckApi(provider.GetCapability(&provider, reinterpret_cast<const OrtGraph *>(&graph),
                                        reinterpret_cast<OrtEpGraphSupportInfo *>(&claimed)));
        EXPECT_TRUE(claimed.empty());
    }
}

TEST_F(OrtGraphImportTest, StandaloneGluNodesJoinMatMulPartition) {
    auto * x      = Value("x", { 2, 4 });
    auto * w      = Value("w", { 4, 7 });
    auto * b      = Value("b", { 2, 7 });
    auto * a      = Value("a", { 2, 7 });
    auto * s      = Value("s", { 2, 7 });
    auto * y      = Value("y", { 2, 7 });
    graph.inputs  = { x, w, b };
    graph.outputs = { y };
    auto * mm     = Node(0, { x, w }, { a });
    mm->op        = "MatMul";
    auto * swi    = Node(1, { a, b }, { s });
    swi->op       = "SwiGLU";
    swi->version  = 28;
    auto * ge     = Node(2, { s, b }, { y });
    ge->op        = "GeGLU";
    ge->version   = 29;

    OrtEpApi ep_api{};
    ep_api.EpGraphSupportInfo_AddNodesToFuse = [](OrtEpGraphSupportInfo * support, const OrtNode * const * selected,
                                                  size_t count, const OrtNodeFusionOptions *) noexcept -> OrtStatus * {
        auto & claimed = *reinterpret_cast<std::vector<const OrtNode *> *>(support);
        claimed.insert(claimed.end(), selected, selected + count);
        return nullptr;
    };
    SpaceMITExecutionProviderInfo info;
    SpacemitEp                    provider(api, ep_api, info);
    std::vector<const OrtNode *>  claimed;
    CheckApi(provider.GetCapability(&provider, reinterpret_cast<const OrtGraph *>(&graph),
                                    reinterpret_cast<OrtEpGraphSupportInfo *>(&claimed)));
    EXPECT_EQ(claimed, (std::vector<const OrtNode *>{ reinterpret_cast<const OrtNode *>(mm),
                                                      reinterpret_cast<const OrtNode *>(swi),
                                                      reinterpret_cast<const OrtNode *>(ge) }));
}

TEST_F(OrtGraphImportTest, ReductionsWithInitializerAxesAdmittedInGetCapabilityAcrossBackends) {
    auto *        x      = Value("x", { 2, 4 });
    auto *        w      = Value("w", { 4, 4 });
    auto *        mm_out = Value("mm_out", { 2, 4 });
    auto *        axes   = Value("axes", { 1 }, {}, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64);
    const int64_t ax     = 1;
    TypedInitializer(*axes, { 1 }, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, &ax, sizeof(ax), true);
    auto * y           = Value("y", { 2, 1 });
    graph.inputs       = { x, w };
    graph.initializers = { axes };
    graph.outputs      = { y };
    auto * mm          = Node(0, { x, w }, { mm_out });
    mm->op             = "MatMul";
    mm->name           = "mm";
    auto * reduce      = Node(1, { mm_out, axes }, { y });
    reduce->name       = "reduce";

    OrtEpApi ep_api{};
    ep_api.EpGraphSupportInfo_AddNodesToFuse = [](OrtEpGraphSupportInfo * support, const OrtNode * const * selected,
                                                  size_t count, const OrtNodeFusionOptions *) noexcept -> OrtStatus * {
        auto & claimed = *reinterpret_cast<std::vector<const OrtNode *> *>(support);
        claimed.insert(claimed.end(), selected, selected + count);
        return nullptr;
    };
    for (const auto * op : { "ReduceSum", "ReduceL2" }) {
        SCOPED_TRACE(op);
        reduce->op      = op;
        reduce->version = reduce->op == "ReduceSum" ? 13 : 18;
        for (const auto * backend : { "default", "tile_compiler" }) {
            SCOPED_TRACE(backend);
            SpaceMITExecutionProviderInfo info({
                { "SPACEMIT_EP_IMPL_BACKEND", backend }
            });
            SpacemitEp                    provider(api, ep_api, info);
            std::vector<const OrtNode *>  claimed;
            CheckApi(provider.GetCapability(&provider, reinterpret_cast<const OrtGraph *>(&graph),
                                            reinterpret_cast<OrtEpGraphSupportInfo *>(&claimed)));
            EXPECT_EQ(claimed, (std::vector<const OrtNode *>{ reinterpret_cast<const OrtNode *>(mm),
                                                              reinterpret_cast<const OrtNode *>(reduce) }));
        }
    }
}

TEST_F(OrtGraphImportTest, UnionNodeUnsupportedByBackendFailsDuringCompile) {
    struct Case {
        const char *              backend;
        const char *              op;
        ONNXTensorElementDataType out_type;
    };

    const std::vector<Case> cases{
        { "default",       "IsNaN", ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL },
        { "tile_compiler", "Equal", ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL },
    };
    for (const auto & test : cases) {
        SCOPED_TRACE(test.backend);
        graph               = {};
        auto *       x      = Value("x", { 2, 3 });
        auto *       result = Value("result", { 2, 3 }, {}, test.out_type);
        ImportNode * node   = nullptr;
        if (std::string(test.op) == "Equal") {
            auto * y     = Value("y", { 2, 3 });
            graph.inputs = { x, y };
            node         = Node(0, { x, y }, { result });
        } else {
            graph.inputs = { x };
            node         = Node(0, { x }, { result });
        }
        graph.outputs = { result };
        node->op      = test.op;
        node->name    = std::string("rejected_") + test.op;
        ImportNode fused;
        fused.name    = std::string("fused_") + test.op;
        fused.inputs  = graph.inputs;
        fused.outputs = graph.outputs;
        const OrtGraph *              graphs[]{ reinterpret_cast<const OrtGraph *>(&graph) };
        const OrtNode *               fused_nodes[]{ reinterpret_cast<const OrtNode *>(&fused) };
        SpaceMITExecutionProviderInfo info({
            { "SPACEMIT_EP_IMPL_BACKEND", test.backend }
        });
        OrtEpApi                      ep_api{};
        SpacemitEp                    provider(api, ep_api, info);
        OrtNodeComputeInfo *          compute_info = nullptr;
        auto * status = provider.Compile(&provider, graphs, fused_nodes, 1, &compute_info, nullptr);
        ASSERT_NE(status, nullptr);
        const auto        code    = Api().GetErrorCode(status);
        const std::string message = Api().GetErrorMessage(status);
        Api().ReleaseStatus(status);
        EXPECT_EQ(code, ORT_EP_FAIL);
        EXPECT_NE(message.find(test.backend), std::string::npos);
        EXPECT_NE(message.find(node->name), std::string::npos);
        EXPECT_NE(message.find(test.op), std::string::npos);
        EXPECT_EQ(compute_info, nullptr);
    }
}

TEST_F(OrtGraphImportTest, SparseIdsAndOptionalPortsKeepExactEdges) {
    auto * x        = Value("x");
    auto * a        = Value("a");
    auto * b        = Value("b");
    auto * y        = Value("y");
    graph.inputs    = { x };
    graph.outputs   = { y };
    auto * split    = Node(97, { x }, { nullptr, a, b });
    auto * add      = Node(4, { b, nullptr, b }, { y });
    auto   imported = Import();
    EXPECT_EQ(imported.nodes_by_spine_index[0], reinterpret_cast<const OrtNode *>(split));
    EXPECT_EQ(imported.nodes_by_spine_index[1], reinterpret_cast<const OrtNode *>(add));
    EXPECT_EQ(imported.graph->GetSpineNode(0)->Outputs()[0], nullptr);
    EXPECT_EQ(imported.graph->GetSpineNode(1)->Inputs()[1], nullptr);
    const auto * tensor = imported.graph->GetSpineTensor("b");
    EXPECT_EQ(tensor->GetProducer().GetIndex(), 2U);
    auto consumers = imported.graph->GetSpineTensor("b")->GetConsumers();
    ASSERT_EQ(consumers.size(), 2U);
    EXPECT_EQ(consumers[0].GetIndex(), 0U);
    EXPECT_EQ(consumers[1].GetIndex(), 2U);
    EXPECT_EQ(imported.graph->GetSpineNode(0)->SinceVersion(), 13);
    EXPECT_EQ(imported.graph->GetSpineNode(0)->Name(), "node_0");
    EXPECT_EQ(imported.graph->GetSpineNode(1)->Name(), "node_1");
    EXPECT_EQ(imported.graph->Source().operator_sets.at(""), 18);
}

TEST_F(OrtGraphImportTest, UnknownRankIsNotScalarAndMetadataIsOwned) {
    graph.inputs                    = { Value("x", {}), Value("dims", { 0, -1 }, { "", "batch" }) };
    api.TensorTypeAndShape_HasShape = [](const OrtTensorTypeAndShapeInfo *) noexcept {
        return false;
    };
    auto   unknown = Import();
    auto * x       = unknown.graph->GetSpineTensor("x");
    ASSERT_NE(x, nullptr);
    EXPECT_EQ(x->GetShape(), nullptr);
    EXPECT_FALSE(x->HasKnownRank());
    EXPECT_TRUE(x->IsDynamic());
    ONNX_NAMESPACE::GraphProto dumped;
    unknown.graph->ToProto(dumped);
    EXPECT_FALSE(dumped.input(0).type().tensor_type().has_shape());
    x->SetRuntimeMeta({}, ::spacemit::core::dtype::kFloat32);
    EXPECT_TRUE(x->HasKnownRank());
    EXPECT_FALSE(x->IsDynamic());
    x->ClearRuntimeMeta();
    EXPECT_FALSE(x->HasKnownRank());
    api.TensorTypeAndShape_HasShape = Api().TensorTypeAndShape_HasShape;
    auto scalar                     = Import();
    values.clear();
    ASSERT_NE(scalar.graph->GetSpineTensor("x")->GetShape(), nullptr);
    EXPECT_EQ(scalar.graph->GetSpineTensor("x")->GetShape()->dim_size(), 0);
    EXPECT_EQ(scalar.graph->GetSpineTensor("x")->Name(), "x");
    EXPECT_TRUE(scalar.graph->GetSpineTensor("x")->HasKnownRank());
    EXPECT_TRUE(scalar.graph->GetSpineTensor("x")->Dim().empty());
    EXPECT_FALSE(scalar.graph->GetSpineTensor("x")->IsDynamic());
    EXPECT_TRUE(scalar.graph->GetSpineTensor("dims")->HasKnownRank());
    EXPECT_TRUE(scalar.graph->GetSpineTensor("dims")->IsDynamic());
    const auto & dims = *scalar.graph->GetSpineTensor("dims")->GetShape();
    EXPECT_EQ(dims.dim(0).dim_value(), 0);
    EXPECT_EQ(dims.dim(1).dim_param(), "batch");
}

TEST_F(OrtGraphImportTest, AxisQueriesFollowShapeOverridesWithoutKeepingStaleMetadata) {
    graph.inputs    = { Value("x", { 0, -1, 7 }, { "", "batch", "" }) };
    auto   imported = Import();
    auto * x        = imported.graph->GetSpineTensor("x");
    ASSERT_NE(x, nullptr);
    const auto check = [&](const SpineDims & dims) {
        EXPECT_EQ(x->Dim(), dims);
        ASSERT_EQ(x->Rank(), dims.size());
        for (size_t axis = 0; axis < dims.size(); ++axis) {
            EXPECT_EQ(x->DimAt(axis), dims[axis]);
        }
        EXPECT_THROW(x->DimAt(dims.size()), std::runtime_error);
    };
    check({ 0, ::spacemit::core::kSpineDynamicDim, 7 });
    x->SetDim({ 2, 5 });
    check({ 2, 5 });
    x->SetRuntimeMeta({ 3 }, ::spacemit::core::dtype::kFloat32);
    check({ 3 });
    x->ClearRuntimeMeta();
    check({ 2, 5 });
    x->SetDim({});
    check({});
}

TEST_F(OrtGraphImportTest, KeepsLogicalBoolScalarAndByteVectorDistinct) {
    namespace dtype = ::spacemit::core::dtype;
    using ::spacemit::framework::SpineTensorInfo;
    graph.inputs                               = { Value("flag", {}, {}, ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL),
                                                   Value("byte", { 1 }, {}, ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8),
                                                   Value("empty", { 0 }, {}, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64), Value("zero_axis", { 2, 0, 3 }) };
    auto                              imported = Import();
    ::spacemit::framework::SpineGraph copy(*imported.graph);
    ONNX_NAMESPACE::ModelProto        model;
    copy.ToProto(*model.mutable_graph());
    auto roundtrip = SpineGraphTestBuilder(model).Build();
    for (auto * current : { imported.graph.get(), &copy, roundtrip.get() }) {
        EXPECT_FALSE(current->IsDynamic());
        const auto * flag = current->GetSpineTensor("flag");
        const auto * byte = current->GetSpineTensor("byte");
        ASSERT_NE(flag, nullptr);
        ASSERT_NE(byte, nullptr);
        EXPECT_EQ(flag->Type(), dtype::kBool);
        EXPECT_TRUE(flag->HasKnownRank());
        EXPECT_TRUE(flag->Dim().empty());
        EXPECT_FALSE(flag->IsDynamic());
        EXPECT_EQ(SpineTensorInfo(flag->Type(), flag->Dim()).ElementCount(), 1);
        EXPECT_EQ(byte->Type(), dtype::kUInt8);
        EXPECT_EQ(byte->Dim(), (SpineDims{ 1 }));
        EXPECT_EQ(current->GetSpineTensor("empty")->Dim(), (SpineDims{ 0 }));
        EXPECT_EQ(current->GetSpineTensor("zero_axis")->Dim(), (SpineDims{ 2, 0, 3 }));
        for (const auto * name : { "empty", "zero_axis" }) {
            const auto * tensor = current->GetSpineTensor(name);
            EXPECT_EQ(SpineTensorInfo(tensor->Type(), tensor->Dim()).ElementCount(), 0);
        }
    }
}

TEST_F(OrtGraphImportTest, ComputeAllocatesRankZeroBoolOutput) {
    auto * input  = Value("input", {}, {}, ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL);
    auto * result = Value("result", {}, {}, ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL);
    graph.inputs  = { input };
    graph.outputs = { result };
    auto * node   = Node(0, graph.inputs, graph.outputs);
    node->op      = "Not";
    node->name    = "scalar_not";

    // Use real OrtValues and let the EP provide the output rank to the allocator.
    struct Context {
        OrtAllocator * allocator{};
        OrtValue *     input{};
        OrtValue *     output{};

        ~Context() {
            Api().ReleaseValue(input);
            Api().ReleaseValue(output);
        }
    } ctx;

    CheckApi(Api().GetAllocatorWithDefaultOptions(&ctx.allocator));
    CheckApi(Api().CreateTensorAsOrtValue(ctx.allocator, nullptr, 0, ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL, &ctx.input));
    void * data = nullptr;
    CheckApi(Api().GetTensorMutableData(ctx.input, &data));
    *static_cast<bool *>(data)      = false;
    api.KernelContext_GetInputCount = [](const OrtKernelContext *, size_t * count) noexcept -> OrtStatus * {
        *count = 1;
        return nullptr;
    };
    api.KernelContext_GetOutputCount = api.KernelContext_GetInputCount;
    api.KernelContext_GetInput       = [](const OrtKernelContext * context, size_t,
                                    const OrtValue **        value) noexcept -> OrtStatus * {
        *value = reinterpret_cast<const Context *>(context)->input;
        return nullptr;
    };
    api.KernelContext_GetOutput = [](OrtKernelContext * context, size_t, const int64_t * dims, size_t rank,
                                     OrtValue ** value) noexcept -> OrtStatus * {
        auto & frame  = *reinterpret_cast<Context *>(context);
        auto * status = Api().CreateTensorAsOrtValue(frame.allocator, dims, rank, ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL,
                                                     &frame.output);
        *value        = frame.output;
        return status;
    };
    const OrtGraph *              graphs[]{ reinterpret_cast<const OrtGraph *>(&graph) };
    const OrtNode *               fused_nodes[]{ reinterpret_cast<const OrtNode *>(node) };
    SpaceMITExecutionProviderInfo info({
        { "SPACEMIT_EP_IMPL_BACKEND",     "default" },
        { "SPACEMIT_EP_INTRA_THREAD_NUM", "1"       }
    });
    OrtEpApi                      ep_api{};
    SpacemitEp                    provider(api, ep_api, info);
    OrtNodeComputeInfo *          compute = nullptr;
    CheckApi(provider.Compile(&provider, graphs, fused_nodes, 1, &compute, nullptr));
    ASSERT_NE(compute, nullptr);
    void * state = nullptr;
    CheckApi(compute->CreateState(compute, nullptr, &state));
    CheckApi(compute->Compute(compute, state, reinterpret_cast<OrtKernelContext *>(&ctx)));
    compute->ReleaseState(compute, state);
    provider.ReleaseNodeComputeInfos(&provider, &compute, 1);
    ASSERT_NE(ctx.output, nullptr);
    OrtTensorTypeAndShapeInfo * metadata = nullptr;
    CheckApi(Api().GetTensorTypeAndShape(ctx.output, &metadata));
    size_t rank = 1;
    CheckApi(Api().GetDimensionsCount(metadata, &rank));
    Api().ReleaseTensorTypeAndShapeInfo(metadata);
    EXPECT_EQ(rank, 0U);
    CheckApi(Api().GetTensorMutableData(ctx.output, &data));
    EXPECT_TRUE(*static_cast<const bool *>(data));
}

TEST_F(OrtGraphImportTest, CapabilityDefersOuterWeightsAndSharesParameterReads) {
    auto *      x     = Value("x", { 1, 2 });
    auto *      w     = Value("w", { 2, 2 });
    auto *      bias  = Value("bias");
    auto *      y     = Value("y", { 1, 2 });
    const float raw[] = { 1, 2, 3, 4 };
    TypedInitializer(*w, { 2, 2 }, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, raw, sizeof(raw), true);
    Initializer(*bias, true);
    graph.inputs                       = { x };
    graph.outputs                      = { y };
    graph.initializers                 = { bias };
    Node(0, { x, w, bias }, { y })->op = "Gemm";
    frontend::OrtGraphImportResult imported;
    CheckApi(frontend::OrtGraphImporter::Import(api, *reinterpret_cast<const OrtGraph *>(&graph), imported,
                                                frontend::OrtImportMode::Capability));
    EXPECT_TRUE(imported.graph->IsConstantInitializer("w"));
    EXPECT_EQ(w->reads, 0u);
    EXPECT_EQ(bias->reads, 0u);
    ::spacemit::framework::SpineGraph partition(*imported.graph);
    const auto *                      param = partition.GetConstantInitializer("bias");
    ASSERT_NE(param, nullptr);
    EXPECT_EQ(imported.graph->GetConstantInitializer("bias"), param);
    EXPECT_EQ(bias->reads, 1u);
    EXPECT_EQ(w->reads, 0u);
}

TEST_F(OrtGraphImportTest, DefaultDropsOnlyImmutableWeightsAndDetachesAllReplicas) {
    auto *      input    = Value("x", { 1, 1 });
    auto *      w        = Value("w", { 1, 1 });
    auto *      fallback = Value("b", { 1, 1 });
    auto *      sum      = Value("sum", { 1, 1 });
    auto *      y        = Value("y", { 1, 1 });
    const float scalar   = 2.f;
    TypedInitializer(*w, { 1, 1 }, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &scalar, sizeof(scalar), true);
    TypedInitializer(*fallback, { 1, 1 }, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &scalar, sizeof(scalar), false);
    graph.inputs                            = { input, fallback };
    graph.initializers                      = { w, fallback };
    graph.outputs                           = { y };
    auto * matmul                           = Node(0, { input, w }, { sum });
    matmul->op                              = "MatMul";
    matmul->name                            = "weighted";
    Node(1, { sum, fallback }, { y })->name = "biased";
    const auto * source                     = reinterpret_cast<const OrtGraph *>(&graph);
    OrtEpApi     ep_api{};
    ep_api.EpGraphSupportInfo_AddNodesToFuse = [](OrtEpGraphSupportInfo *      support, const OrtNode * const *,
                                                  size_t                       count,
                                                  const OrtNodeFusionOptions * options) noexcept -> OrtStatus * {
        if (options && options->ort_version_supported == ORT_API_VERSION && options->drop_constant_initializers) {
            *reinterpret_cast<size_t *>(support) += count;
        }
        return nullptr;
    };
    SpaceMITExecutionProviderInfo info({
        { "SPACEMIT_EP_IMPL_BACKEND",     "default" },
        { "SPACEMIT_EP_INTRA_THREAD_NUM", "1"       },
        { "SPACEMIT_EP_INTER_THREAD_NUM", "2"       }
    });
    SpacemitEp                    provider(api, ep_api, info);
    size_t                        dropped = 0;
    CheckApi(provider.GetCapability(&provider, source, reinterpret_cast<OrtEpGraphSupportInfo *>(&dropped)));
    EXPECT_EQ(dropped, 2u);
    EXPECT_EQ(w->reads, 0u);

    // The actual fused port list excludes w and is not in source input order.
    ImportNode fused;
    fused.name                      = "unit";
    fused.inputs                    = { fallback, input };
    fused.outputs                   = { y };
    const auto *         fused_node = reinterpret_cast<const OrtNode *>(&fused);
    OrtNodeComputeInfo * handle     = nullptr;
    CheckApi(provider.Compile(&provider, &source, &fused_node, 1, &handle, nullptr));
    ASSERT_NE(handle, nullptr);
    EXPECT_EQ(w->reads, 1u);
    void * state = nullptr;
    CheckApi(handle->CreateState(handle, nullptr, &state));
    auto & executors = static_cast<SpacemitEp::NodeFunctionState *>(state)->subgraphs_executors;
    ASSERT_EQ(executors.size(), 2u);
    void * raw = nullptr;
    CheckApi(api.GetTensorMutableData(w->initializer, &raw));
    *static_cast<float *>(raw) = -100;
    values.clear();
    for (auto & executor : executors) {
        const auto * entry = executor->GetGraph().GetInitializer("w");
        ASSERT_NE(entry, nullptr);
        EXPECT_FALSE(entry->data || entry->borrowed || entry->read);
        EXPECT_EQ(executor->GetOrderedInputs(), (std::vector<std::string>{ "b", "x" }));
        for (bool override_bias : { false, true, false }) {
            int64_t dims[] = { 1, 1 };
            float   x = 3, b = -1, result = 0;
            auto    in   = ::spacemit::core::MakeTensor(&x, ::spacemit::core::dtype::kFloat32, 2, dims);
            auto    bias = in, out = in;
            bias.data = &b;
            out.data  = &result;
            executor->BindInputs({ override_bias ? &bias : nullptr, &in });
            executor->PrepareForRun();
            executor->BindOutputs({ &out });
            ASSERT_TRUE(executor->Predict().ok());
            EXPECT_EQ(result, override_bias ? 5.f : 8.f);
        }
    }
    handle->ReleaseState(handle, state);
    provider.ReleaseNodeComputeInfos(&provider, &handle, 1);
}

TEST_F(OrtGraphImportTest, BorrowedFingerprintPreservesTheOwnedWireEncoding) {
    // A raw_data length of 128 needs another varint byte. The enclosing
    // decimal field length must also include this extra byte.
    for (int64_t size : { 127, 128 }) {
        SCOPED_TRACE(size);
        auto *                    weight = Value("w", { size }, {}, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8);
        const std::vector<int8_t> bytes(size, -7);
        TypedInitializer(*weight, { size }, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8, bytes.data(), bytes.size(), true);
        graph.initializers       = { weight };
        auto       owned         = Import();
        const auto reference     = GraphModelHash(*owned.graph);
        const auto borrowed_hash = [&] {
            frontend::OrtGraphImportResult result;
            CheckApi(frontend::OrtGraphImporter::Import(api, *reinterpret_cast<const OrtGraph *>(&graph), result,
                                                        frontend::OrtImportMode::BorrowForCompile));
            const auto hash = GraphModelHash(*result.graph);
            EXPECT_FALSE(result.graph->Initializers().at("w").data->has_raw_data());
            return hash;
        };
        EXPECT_EQ(borrowed_hash(), reference);
        void * raw = nullptr;
        CheckApi(api.GetTensorMutableData(weight->initializer, &raw));
        static_cast<int8_t *>(raw)[size - 1] = 3;
        const auto changed                   = borrowed_hash();
        EXPECT_NE(changed, reference);
        EXPECT_EQ(changed, GraphModelHash(*Import().graph));
    }
}

TEST_F(OrtGraphImportTest, CompileBorrowsAlignedNumericBytesWithoutMaterializingAProto) {
    auto * weight = Value("weight");
    Initializer(*weight, true);
    graph.initializers   = { weight };
    const void * address = nullptr;
    CheckApi(api.GetTensorData(weight->initializer, &address));
    frontend::OrtGraphImportResult result;
    CheckApi(frontend::OrtGraphImporter::Import(api, *reinterpret_cast<const OrtGraph *>(&graph), result,
                                                frontend::OrtImportMode::BorrowForCompile));
    const auto & entry = result.graph->Initializers().at("weight");
    EXPECT_EQ(entry.RawData().data(), address);
    EXPECT_FALSE(entry.data->has_raw_data());
    // Reading as a shape/encoding TensorProto is lazy, and leaves the view valid.
    ASSERT_EQ(result.graph->GetConstantInitializer("weight")->raw_data().size(), sizeof(float));
    EXPECT_EQ(entry.RawData().data(), address);
}

TEST_F(OrtGraphImportTest, OuterWeightsAreOwnedButDefaultsStayMutable) {
    auto * input  = Value("input", { -1 });
    auto * weight = Value("outer_weight");
    auto * y      = Value("y");
    Initializer(*input, false);
    Initializer(*weight, true);
    graph.inputs  = { input };
    graph.outputs = { y };
    // The outer weight is intentionally absent from Graph_GetInitializers.
    Node(0, { input, weight }, { y });
    auto imported = Import();
    values.clear();
    EXPECT_TRUE(imported.graph->HasInitializer("input"));
    EXPECT_FALSE(imported.graph->IsConstantInitializer("input"));
    EXPECT_EQ(imported.graph->GetGraphInitializers(),
              (std::vector<::spacemit::framework::SpineTensor *>{ imported.graph->GetSpineTensor("outer_weight") }));
    // The default's stored shape must not specialize the overridable input.
    EXPECT_FALSE(imported.graph->GetSpineTensor("input")->GetShape()->dim(0).has_dim_value());
    ASSERT_TRUE(imported.graph->IsConstantInitializer("outer_weight"));
    const auto &                                     entry    = imported.graph->Initializers().at("outer_weight");
    std::weak_ptr<const ONNX_NAMESPACE::TensorProto> lifetime = entry.data;
    ::spacemit::framework::SpineGraph                clone(*imported.graph);
    EXPECT_EQ(clone.GetConstantInitializer("outer_weight"), entry.data.get());
    imported.graph->ReleaseCompileTimeInitializerData();
    EXPECT_FALSE(lifetime.expired());
    EXPECT_TRUE(imported.graph->IsConstantInitializer("outer_weight"));
    clone.ReleaseCompileTimeInitializerData();
    EXPECT_TRUE(lifetime.expired());
    EXPECT_TRUE(clone.HasInitializer("input"));
    EXPECT_FALSE(clone.IsInitializer("input"));
    EXPECT_TRUE(clone.IsInitializer("outer_weight"));
}

TEST_F(OrtGraphImportTest, MissingPayloadFailsWithoutPublishingPartialGraph) {
    auto * weight = Value("weight");
    Initializer(*weight, true);
    graph.initializers = { weight };
    api.GetTensorData  = [](const OrtValue *, const void ** out) noexcept -> OrtStatus * {
        *out = nullptr;
        return nullptr;
    };
    frontend::OrtGraphImportResult result;
    result.graph = std::make_unique<::spacemit::framework::SpineGraph>();
    result.graph->SetName("keep");
    auto * status = frontend::OrtGraphImporter::Import(api, *reinterpret_cast<const OrtGraph *>(&graph), result);
    ASSERT_NE(status, nullptr);
    EXPECT_NE(std::string(Api().GetErrorMessage(status)).find("no tensor data"), std::string::npos);
    Api().ReleaseStatus(status);
    EXPECT_EQ(result.graph->Name(), "keep");
}

TEST_F(OrtGraphImportTest, TensorAttributesOwnScalarAndEmptyPayloads) {
    Node(0, {}, { Value("scalar", {}) });
    Node(1, {}, { Value("empty", { 0 }) });
    api.Node_GetNumAttributes = [](const OrtNode *, size_t * count) noexcept -> OrtStatus * {
        *count = 1;
        return nullptr;
    };
    api.Node_GetAttributes = [](const OrtNode * n, const OrtOpAttr ** attrs, size_t) noexcept -> OrtStatus * {
        attrs[0] = reinterpret_cast<const OrtOpAttr *>(n);
        return nullptr;
    };
    api.OpAttr_GetName = [](const OrtOpAttr *, const char ** name) noexcept -> OrtStatus * {
        *name = "value";
        return nullptr;
    };
    api.OpAttr_GetType = [](const OrtOpAttr *, OrtOpAttrType * type) noexcept -> OrtStatus * {
        *type = ORT_OP_ATTR_TENSOR;
        return nullptr;
    };
    api.OpAttr_GetTensorAttributeAsOrtValue = [](const OrtOpAttr * attr, OrtValue ** value) noexcept -> OrtStatus * {
        OrtAllocator * allocator = nullptr;
        if (auto * status = Api().GetAllocatorWithDefaultOptions(&allocator)) {
            return status;
        }
        const int64_t zero   = 0;
        const bool    scalar = reinterpret_cast<const ImportNode *>(attr)->id == 0;
        if (auto * status = Api().CreateTensorAsOrtValue(allocator, &zero, scalar ? 0 : 1,
                                                         ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, value)) {
            return status;
        }
        if (scalar) {
            void * data = nullptr;
            if (auto * status = Api().GetTensorMutableData(*value, &data)) {
                return status;
            }
            *static_cast<float *>(data) = 3.25f;
        }
        return nullptr;
    };
    auto imported = Import();
    nodes.clear();
    values.clear();
    const auto & scalar = imported.graph->GetSpineNode(0)->Attributes().at("value").t();
    EXPECT_EQ(scalar.data_type(), ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
    EXPECT_EQ(scalar.dims_size(), 0);
    const float expected = 3.25f;
    EXPECT_EQ(scalar.raw_data(), std::string(reinterpret_cast<const char *>(&expected), sizeof(expected)));
    const auto & empty = imported.graph->GetSpineNode(1)->Attributes().at("value").t();
    ASSERT_EQ(empty.dims_size(), 1);
    EXPECT_EQ(empty.dims(0), 0);
    EXPECT_TRUE(empty.raw_data().empty());
}

TEST_F(OrtGraphImportTest, OriginalQuantizationFactOutlivesGraphRewrites) {
    auto * x                                  = Value("x");
    auto * y                                  = Value("y");
    graph.inputs                              = { x };
    graph.outputs                             = { y };
    Node(0, { x }, { y })->op                 = "DynamicQuantizeMatMul";
    auto imported                             = Import();
    imported.graph->GetSpineNode(0)->OpType() = "MatMul";
    EXPECT_TRUE(imported.graph->Source().has_activation_quant);
}

TEST_F(OrtGraphImportTest, BindingOrderComesFromTheFusedNode) {
    auto * a      = Value("a");
    auto * b      = Value("b");
    auto * y      = Value("y");
    graph.inputs  = { a, b };
    graph.outputs = { y };
    Node(0, { a, b }, { y });
    auto       imported = Import();
    ImportNode fused;
    fused.inputs  = { b, a };
    fused.outputs = { y };
    frontend::OrtGraphBindings bindings;
    CheckApi(frontend::OrtGraphImporter::ReadBindings(api, *reinterpret_cast<const OrtNode *>(&fused), *imported.graph,
                                                      bindings));
    EXPECT_EQ(bindings.inputs, (std::vector<std::string>{ "b", "a" }));
    EXPECT_EQ(bindings.outputs, (std::vector<std::string>{ "y" }));
}

TEST_F(OrtGraphImportTest, ImplicitDependenciesCannotProduceAnIncompletePartitionGraph) {
    auto * x      = Value("x");
    auto * a      = Value("a");
    auto * y      = Value("y");
    graph.inputs  = { x };
    graph.outputs = { y };
    Node(0, { x }, { a });
    Node(1, { a }, { y });
    api.Node_GetNumImplicitInputs = [](const OrtNode * n, size_t * count) noexcept -> OrtStatus * {
        *count = reinterpret_cast<const ImportNode *>(n)->id == 1 ? 1 : 0;
        return nullptr;
    };
    auto imported = Import();
    // Until the engine represents capture edges, claiming even the adjacent
    // ordinary node could introduce a cycle across an ORT control-flow node.
    EXPECT_EQ(imported.unsupported_nodes.size(), 2U);
}

TEST_F(OrtGraphImportTest, DisableQuickGeluPlumbingViaEnvAndProviderOption) {
    struct ScopedEnv {
        const char *               name;
        std::optional<std::string> previous;

        ScopedEnv(const char * n, const char * v) : name(n) {
            if (const char * old = std::getenv(n)) {
                previous = old;
            }
            if (v) {
                setenv(n, v, 1);
            } else {
                unsetenv(n);
            }
        }

        ~ScopedEnv() {
            if (previous) {
                setenv(name, previous->c_str(), 1);
            } else {
                unsetenv(name);
            }
        }
    };

    constexpr auto key  = "SPACEMIT_EP_DISABLE_QUICK_GELU";
    auto *         x    = Value("x", { 1, 4 });
    auto *         y    = Value("y", { 1, 4 });
    graph.inputs        = { x };
    graph.outputs       = { y };
    auto * gelu         = Node(0, { x }, { y });
    gelu->op            = "Gelu";
    gelu->name          = "gelu_node";
    const auto * source = reinterpret_cast<const OrtGraph *>(&graph);
    OrtEpApi     ep_api{};
    ImportNode   fused;
    fused.name              = "gelu_unit";
    fused.inputs            = { x };
    fused.outputs           = { y };
    const auto * fused_node = reinterpret_cast<const OrtNode *>(&fused);

    const std::vector<float> input_vals{ -1.0f, 1.0f, 2.0f, -2.0f };
    const auto               run_with = [&](const char * env_val, std::unordered_map<std::string, std::string> opts) {
        ScopedEnv env(key, env_val);
        opts["SPACEMIT_EP_IMPL_BACKEND"]     = "default";
        opts["SPACEMIT_EP_INTRA_THREAD_NUM"] = "1";
        SpaceMITExecutionProviderInfo info(opts);
        SpacemitEp                    provider(api, ep_api, info);
        OrtNodeComputeInfo *          handle = nullptr;
        CheckApi(provider.Compile(&provider, &source, &fused_node, 1, &handle, nullptr));
        EXPECT_NE(handle, nullptr);
        void * state = nullptr;
        CheckApi(handle->CreateState(handle, nullptr, &state));
        auto &             executors = static_cast<SpacemitEp::NodeFunctionState *>(state)->subgraphs_executors;
        auto &             executor = *executors.at(0);
        int64_t            dims[]   = { 1, 4 };
        std::vector<float> in_buf   = input_vals;
        std::vector<float> out_buf(4, 0.0f);
        auto in_t = ::spacemit::core::MakeTensor(in_buf.data(), ::spacemit::core::dtype::kFloat32, 2, dims);
        auto out_t = ::spacemit::core::MakeTensor(out_buf.data(), ::spacemit::core::dtype::kFloat32, 2, dims);
        executor.BindInputs({ &in_t });
        executor.PrepareForRun();
        executor.BindOutputs({ &out_t });
        EXPECT_TRUE(executor.Predict().ok());
        handle->ReleaseState(handle, state);
        provider.ReleaseNodeComputeInfos(&provider, &handle, 1);
        return out_buf;
    };

    const auto check_mode = [&](const std::vector<float> & actual, bool expect_quick) {
        for (size_t i = 0; i < input_vals.size(); ++i) {
            const float v     = input_vals[i];
            const float quick = static_cast<float>(v / (1.0 + std::exp(-1.702 * v)));
            const float exact = static_cast<float>(0.5 * v * (1.0 + std::erf(v / std::sqrt(2.0))));
            EXPECT_NEAR(actual[i], expect_quick ? quick : exact, 2e-5f) << "i=" << i;
            EXPECT_GT(std::abs(actual[i] - (expect_quick ? exact : quick)), 3e-3f) << "i=" << i;
        }
    };

    // Default (unset env, empty PO) -> QuickGelu
    check_mode(run_with(nullptr, {}), true);
    // Env var "1" -> exact GeluErf
    check_mode(run_with("1", {}), false);
    // Provider option "1" -> exact GeluErf
    check_mode(run_with(nullptr,
                        {
                            { key, "1" }
    }),
               false);
    // Provider option "0" overrides env var "1" -> QuickGelu
    check_mode(run_with("1",
                        {
                            { key, "0" }
    }),
               true);
}

}  // namespace
}  // namespace onnxruntime::spacemit
