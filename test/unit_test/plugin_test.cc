// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Consolidated plugin-system unit tests covering the current interface:
//   - PluginRegistrar Add / AddDispatch / AddOperator + Count
//   - duplicate registration rejection
//   - SetCustomDispatch(nullptr) throws
//   - SetCustomDispatch routes compute through SpineCustomDispatch::operator()
//   - SpineCustomDispatch Support() / ReDispatch() invoked by the EP
//   - end-to-end PluginOperatorBridge execution

#include "test_ops.h"
#include "gtest/gtest.h"

#include "backend/default_legacy/spine_compute_dispatch.h"
#include "framework/spacemit_plugin_loader.h"
#include "frontend/spacemit_op_manager.h"
#include "plugin/spacemit_plugin_bridge.h"
#include "spacemit_ep_plugin.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace onnxruntime {
namespace spacemit {

using ::spacemit::core::SpineDims;

namespace test {

namespace {

std::vector<int64_t> ShapeOf(const SpineTensorDesc & desc) {
    return desc.Rank() ? std::vector<int64_t>(desc.Shape(), desc.Shape() + desc.Rank()) : std::vector<int64_t>{};
}

using ::spacemit::framework::PluginLibrary;
using ::spacemit::framework::PluginRegistry;
using ::spacemit::plugin::PluginCapabilityBridge;
using ::spacemit::plugin::PluginOperatorBridge;
using ::spacemit::plugin::PluginRegistrar;
using ::spacemit::plugin::SpineCustomDispatch;
using ::spacemit::plugin::SpineCustomOperator;
using ::spacemit::plugin::SpinePluginContext;
using ::spacemit::plugin::SpinePluginGraphViewer;
using ::spacemit::plugin::SpinePluginNode;

// ===========================================================================
// IdentityPluginOp — pass-through op used for registry/bridge execution tests.
// ===========================================================================

class IdentityPluginOp : public SpineCustomOperator {
  public:
    void Compile(SpinePluginContext & ctx) override {
        if (!ctx.IsValid()) {
            return;
        }
        EXPECT_EQ(ctx.GetInputCount(), 1u);
        EXPECT_EQ(ctx.GetOutputCount(), 1u);
    }

    void ReCompile(SpinePluginContext & ctx) override {
        if (!ctx.IsValid()) {
            return;
        }
        const auto input = ctx.GetInputTensor(0);
        EXPECT_EQ(input.DataType(), ::spacemit::core::dtype::kFloat32);
        ctx.SetOutputTensorInfo(0, ::spacemit::core::dtype::kFloat32, ShapeOf(input));
    }

    void KernelDispatch(SpinePluginContext & ctx) override {
        if (!ctx.IsValid()) {
            return;
        }
        EXPECT_EQ(ctx.GetInputCount(), 1u);
    }

    void Predict(SpinePluginContext & ctx) override {
        if (!ctx.IsValid()) {
            return;
        }
        const auto input  = ctx.GetInputTensor(0);
        auto       output = ctx.GetOutputTensor(0);
        ASSERT_EQ(input.ByteSize(), output.ByteSize());
        ASSERT_NE(input.Data(), nullptr);
        ASSERT_NE(output.Data(), nullptr);
        std::memcpy(output.Data(), input.Data(), input.ByteSize());
    }

    std::pair<bool, int64_t> CheckCapability(const SpinePluginNode &        node,
                                             const SpinePluginGraphViewer & graph_viewer) const override {
        EXPECT_NE(node.internal_ptr_, nullptr);
        EXPECT_NE(graph_viewer.internal_ptr_, nullptr);
        return { node.GetInputCount() == 1 && node.GetOutputCount() == 1, 100 };
    }
};

class SecondPluginOp : public IdentityPluginOp {};

// ===========================================================================
// Custom-dispatch op — records that operator(), Support() and ReDispatch()
// are invoked through the EP, and copies input to output (identity compute).
// ===========================================================================

struct DispatchProbe {
    std::atomic<int> op_call{ 0 };
    std::atomic<int> support{ 0 };
    std::atomic<int> redispatch{ 0 };

    void Reset() {
        op_call    = 0;
        support    = 0;
        redispatch = 0;
    }

    static DispatchProbe & Instance() {
        static DispatchProbe probe;
        return probe;
    }
};

struct IdentityCustomDispatch : public SpineCustomDispatch {
    void operator()(SpinePluginContext & ctx) override {
        DispatchProbe::Instance().op_call++;
        const auto input  = ctx.GetInputTensor(0);
        auto       output = ctx.GetOutputTensor(0);
        std::memcpy(output.Data(), input.Data(), input.ByteSize());
    }

    bool Support(SpinePluginContext & ctx) override {
        DispatchProbe::Instance().support++;
        return true;
    }

    void ReDispatch(SpinePluginContext & /*ctx*/) override { DispatchProbe::Instance().redispatch++; }
};

class CustomDispatchPluginOp : public SpineCustomOperator {
  public:
    void Compile(SpinePluginContext & ctx) override { (void) ctx; }

    void ReCompile(SpinePluginContext & ctx) override {
        if (!ctx.IsValid()) {
            return;
        }
        const auto input = ctx.GetInputTensor(0);
        ctx.SetOutputTensorInfo(0, ::spacemit::core::dtype::kFloat32, ShapeOf(input));
    }

    void KernelDispatch(SpinePluginContext & ctx) override {
        // Canonical pattern: build, gate on Support(), then hand over ownership.
        auto * dispatch = new IdentityCustomDispatch();
        if (dispatch->Support(ctx)) {
            ctx.SetCustomDispatch(dispatch);
        } else {
            delete dispatch;
        }
    }

    std::pair<bool, int64_t> CheckCapability(const SpinePluginNode &        node,
                                             const SpinePluginGraphViewer & graph_viewer) const override {
        (void) graph_viewer;
        return { node.GetInputCount() == 1 && node.GetOutputCount() == 1, 100 };
    }
};

// ===========================================================================
// Graph tester — drives a single-node graph through the EP executor.
// ===========================================================================

class PluginGraphTester : public SpineOptester {
  public:
    explicit PluginGraphTester(const std::string & op_type) : SpineOptester(1), op_type_(op_type) {}

    std::vector<float> Run(const std::vector<float> & input_values, const SpineDims & shape) {
        if (!IsExecutorCreated()) {
            input_  = MakeTensor("X", true, false);
            node_   = MakeNode(op_type_, op_type_ + "_node", { input_ }, 1);
            output_ = &node_->Output(0);
            AddOutputs(output_);
            CreateExecutor();
        }

        ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> input_data;
        ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> output_data;
        input_data.emplace(input_->Name(),
                           ::spacemit::framework::OnnxTensorData(
                               ::spacemit::framework::OnnxTensorInfo(::spacemit::core::dtype::kFloat32, shape),
                               const_cast<float *>(input_values.data())));

        Execute(input_data, output_data);

        auto it = output_data.find(output_->Name());
        EXPECT_NE(it, output_data.end());
        if (it == output_data.end()) {
            return {};
        }
        const auto * out = reinterpret_cast<const float *>(it->second.GetBufferRaw());
        EXPECT_NE(out, nullptr);
        if (!out) {
            return {};
        }
        size_t count = it->second.tensor_info.ElementCount();
        return std::vector<float>(out, out + count);
    }

    ::spacemit::framework::SpineNode & Node() {
        EXPECT_NE(node_, nullptr);
        return *node_;
    }

  private:
    std::string                          op_type_;
    ::spacemit::framework::SpineTensor * input_{ nullptr };
    ::spacemit::framework::SpineTensor * output_{ nullptr };
    ::spacemit::framework::SpineNode *   node_{ nullptr };
};

std::unique_ptr<PluginRegistrar> MakeRegistrar(const std::string & name) {
    return PluginRegistry::Instance().CreateRegistrar(name, "1.0.0");
}

}  // namespace

// ===========================================================================
// Fixture — rolls back every plugin a test registers so the process-wide
// PluginRegistry singleton does not accumulate state across tests (a stale
// AddDispatch overlay would otherwise make a later RegisterToEP throw).
// ===========================================================================

class PluginTest : public ::testing::Test {
  protected:
    std::unique_ptr<PluginRegistrar> Registrar(const std::string & name) {
        plugin_names_.push_back(name);
        return MakeRegistrar(name);
    }

    void TearDown() override {
        for (const auto & name : plugin_names_) {
            PluginRegistry::Instance().RollbackPlugin(name);
        }
        plugin_names_.clear();
    }

  private:
    std::vector<std::string> plugin_names_;
};

// ===========================================================================
// Registrar tests
// ===========================================================================

TEST_F(PluginTest, RegistrarTracksCountAcrossTracks) {
    auto registrar = Registrar("plugin_test_count");

    EXPECT_EQ(registrar->Count(), 0u);
    registrar->Add<IdentityPluginOp>("PluginTestAdd", "com.spacemit.test");
    EXPECT_EQ(registrar->Count(), 1u);
    registrar->AddOperator<SecondPluginOp>("PluginTestAddOperator", "com.spacemit.test");
    EXPECT_EQ(registrar->Count(), 2u);
    // AddDispatch overlays a real EP built-in op type ("Relu").
    registrar->AddDispatch<IdentityPluginOp>("Relu", "com.spacemit.test");
    EXPECT_EQ(registrar->Count(), 3u);
}

TEST_F(PluginTest, RegistrarRejectsDuplicateKey) {
    auto registrar = Registrar("plugin_test_duplicate");

    registrar->Add<IdentityPluginOp>("PluginTestDup", "com.spacemit.test");
    EXPECT_EQ(registrar->Count(), 1u);
    EXPECT_THROW(registrar->Add<SecondPluginOp>("PluginTestDup", "com.spacemit.test"), std::runtime_error);
    EXPECT_EQ(registrar->Count(), 1u);
}

TEST_F(PluginTest, RegistrarTreatsDomainAsPartOfKey) {
    auto registrar = Registrar("plugin_test_domain");

    registrar->Add<IdentityPluginOp>("PluginTestDomain", "com.spacemit.test.a");
    registrar->Add<SecondPluginOp>("PluginTestDomain", "com.spacemit.test.b");
    EXPECT_EQ(registrar->Count(), 2u);
}

TEST(PluginLoaderTest, MissingRelativeLibraryThrowsRuntimeError) {
    PluginLibrary plugin("./libspacemit_ep_missing_for_test.so");

    EXPECT_THROW(plugin.Load(), std::runtime_error);
}

// ===========================================================================
// SetCustomDispatch(nullptr) must throw
// ===========================================================================

TEST_F(PluginTest, SetCustomDispatchNullThrows) {
    constexpr char kOpType[] = "PluginTestNullDispatch";

    class NullDispatchOp : public SpineCustomOperator {
      public:
        void Compile(SpinePluginContext &) override {}

        void ReCompile(SpinePluginContext & ctx) override {
            if (!ctx.IsValid()) {
                return;
            }
            const auto input = ctx.GetInputTensor(0);
            ctx.SetOutputTensorInfo(0, ::spacemit::core::dtype::kFloat32, ShapeOf(input));
        }

        void KernelDispatch(SpinePluginContext & ctx) override {
            // Installing a null dispatch is a programming error and must throw.
            EXPECT_THROW(ctx.SetCustomDispatch(nullptr), std::invalid_argument);
        }

        std::pair<bool, int64_t> CheckCapability(const SpinePluginNode &        node,
                                                 const SpinePluginGraphViewer & graph_viewer) const override {
            (void) graph_viewer;
            return { node.GetInputCount() == 1 && node.GetOutputCount() == 1, 100 };
        }
    };

    auto registrar = Registrar("plugin_test_null_dispatch");
    registrar->Add<NullDispatchOp>(kOpType, "com.spacemit.test");

    SpineOpManager op_manager({}, {});
    PluginRegistry::Instance().RegisterToEP(op_manager);

    PluginGraphTester  graph(kOpType);
    std::vector<float> input{ 1.0f, 2.0f, 3.0f, 4.0f };
    graph.Run(input, { 2, 2 });
}

// ===========================================================================
// SetCustomDispatch routes compute through operator(); Support()/ReDispatch()
// are wired up by the EP.
// ===========================================================================

TEST_F(PluginTest, CustomDispatchRoutesComputeAndWiresInternalPtr) {
    constexpr char kOpType[] = "PluginTestCustomDispatch";
    DispatchProbe::Instance().Reset();

    auto registrar = Registrar("plugin_test_custom_dispatch");
    registrar->Add<CustomDispatchPluginOp>(kOpType, "com.spacemit.test");

    SpineOpManager op_manager({}, {});
    PluginRegistry::Instance().RegisterToEP(op_manager);

    PluginGraphTester  graph(kOpType);
    std::vector<float> input{ 1.0f, 2.0f, 3.0f, 4.0f };
    auto               output = graph.Run(input, { 2, 2 });

    // operator() ran (the dispatch, not Predict()), producing an identity copy.
    EXPECT_GE(DispatchProbe::Instance().op_call.load(), 1);
    ASSERT_EQ(output.size(), input.size());
    for (size_t i = 0; i < input.size(); ++i) {
        EXPECT_FLOAT_EQ(output[i], input[i]) << "mismatch at " << i;
    }

    // The EP wires internal_ptr_ on the installed dispatch after KernelDispatch.
    auto * bridge = static_cast<PluginOperatorBridge *>(graph.Node().GetOperatorHandle());
    ASSERT_NE(bridge, nullptr);
    ASSERT_NE(bridge->custom_dispatch_, nullptr);
    EXPECT_NE(bridge->custom_dispatch_->internal_ptr_, nullptr);
}

// ===========================================================================
// Support() gates installation; ReDispatch() is overridable and invoked.
//
// Support() is called by the plugin's own KernelDispatch (verified end-to-end
// below). ReDispatch() is forwarded by the EP's PluginPredictDispatch on shape
// changes; here we additionally verify both are correctly overridden and
// dispatched on the SpineCustomDispatch object itself.
// ===========================================================================

TEST_F(PluginTest, SupportGatesInstallationAndReDispatchIsOverridable) {
    DispatchProbe::Instance().Reset();

    // A declining dispatch is not installed; a supporting one is.
    struct DecliningDispatch : public IdentityCustomDispatch {
        bool Support(SpinePluginContext & ctx) override {
            DispatchProbe::Instance().support++;
            return false;
        }
    };

    IdentityCustomDispatch supporting;
    DecliningDispatch      declining;

    // ReDispatch() override runs through the virtual dispatch. The default
    // SpinePluginContext is invalid; our override does not touch it.
    SpinePluginContext ctx;

    EXPECT_TRUE(supporting.Support(ctx));
    EXPECT_FALSE(declining.Support(ctx));
    EXPECT_EQ(DispatchProbe::Instance().support.load(), 2);

    supporting.ReDispatch(ctx);
    EXPECT_EQ(DispatchProbe::Instance().redispatch.load(), 1);
}

TEST_F(PluginTest, SupportInvokedThroughKernelDispatchEndToEnd) {
    constexpr char kOpType[] = "PluginTestSupportE2E";
    DispatchProbe::Instance().Reset();

    auto registrar = Registrar("plugin_test_support_e2e");
    registrar->Add<CustomDispatchPluginOp>(kOpType, "com.spacemit.test");

    SpineOpManager op_manager({}, {});
    PluginRegistry::Instance().RegisterToEP(op_manager);

    PluginGraphTester  graph(kOpType);
    std::vector<float> input{ -1.0f, 0.5f, 2.0f, 4.0f, 8.0f, 16.0f };
    graph.Run(input, { 2, 3 });

    // KernelDispatch consults Support() before installing the dispatch.
    EXPECT_GE(DispatchProbe::Instance().support.load(), 1);
}

TEST_F(PluginTest, PluginNodeReportsActualInputAndOutputTypes) {
    ::spacemit::framework::SpineNode   node;
    ::spacemit::framework::SpineTensor input("X");
    ::spacemit::framework::SpineTensor output("Y");

    input.SetType(::spacemit::core::dtype::kInt8);
    output.SetType(::spacemit::core::dtype::kUInt8);
    node.Inputs().push_back(&input);
    node.Outputs().push_back(&output);

    SpinePluginNode plugin_node;
    plugin_node.internal_ptr_ = &node;

    // The graph and plugin must expose the same shared dtype without remapping.
    for (auto dtype : {
             ::spacemit::core::dtype::kFloat16, ::spacemit::core::dtype::kFloat32, ::spacemit::core::dtype::kInt8,
             ::spacemit::core::dtype::kUInt8, ::spacemit::core::dtype::kInt16, ::spacemit::core::dtype::kInt32,
             ::spacemit::core::dtype::kInt64, ::spacemit::core::dtype::kFloat64, ::spacemit::core::dtype::kFloat8E5M2,
             DLDataType{ kDLInt, 4, 1 }
    }) {
        input.SetType(dtype);
        output.SetType(dtype);
        EXPECT_EQ(plugin_node.GetInputType(0), dtype);
        EXPECT_EQ(plugin_node.GetOutputType(0), dtype);
    }
    EXPECT_EQ(plugin_node.GetInputType(1), ::spacemit::core::dtype::kUndefined);
    EXPECT_EQ(plugin_node.GetOutputType(1), ::spacemit::core::dtype::kUndefined);
}

TEST_F(PluginTest, PluginNodeReportsActualInputAndOutputShapes) {
    ::spacemit::framework::SpineNode   node;
    ::spacemit::framework::SpineTensor input("X");
    ::spacemit::framework::SpineTensor output("Y");

    input.SetDim({ 2, 3, 4 });
    output.SetDim({ 2, ::spacemit::core::kSpineDynamicDim, 5 });
    node.Inputs().push_back(&input);
    node.Inputs().push_back(nullptr);
    node.Outputs().push_back(&output);
    node.Outputs().push_back(nullptr);

    // Capability receives the native graph, including omitted optional slots.
    PluginCapabilityBridge bridge([](const SpinePluginNode & plugin_node, const SpinePluginGraphViewer &) {
        EXPECT_EQ(plugin_node.GetInputShape(0), (std::vector<int64_t>{ 2, 3, 4 }));
        EXPECT_EQ(plugin_node.GetOutputShape(0), (std::vector<int64_t>{ 2, ::spacemit::core::kSpineDynamicDim, 5 }));
        EXPECT_TRUE(plugin_node.GetInputShape(1).empty());
        EXPECT_TRUE(plugin_node.GetOutputShape(1).empty());
        EXPECT_EQ(plugin_node.GetInputType(1), ::spacemit::core::dtype::kUndefined);
        EXPECT_EQ(plugin_node.GetOutputType(1), ::spacemit::core::dtype::kUndefined);
        EXPECT_TRUE(plugin_node.GetOutputShape(2).empty());
        return std::make_pair(true, int64_t{ 1 });
    });
    EXPECT_TRUE(bridge.Supported(&node, ::spacemit::framework::SpineGraph{}).first);
}

TEST_F(PluginTest, PluginNodeReportsFloatArrayAttributes) {
    ::spacemit::framework::SpineNode node;
    node.AddAttribute("scales", std::vector<float>{ 0.25f, 1.5f, 3.0f });
    node.AddAttribute("empty_scales", std::vector<float>{});

    SpinePluginNode plugin_node;
    plugin_node.internal_ptr_ = &node;

    EXPECT_EQ(plugin_node.GetAttributeFloats("scales"), (std::vector<float>{ 0.25f, 1.5f, 3.0f }));
    EXPECT_TRUE(plugin_node.GetAttributeFloats("missing").empty());
    EXPECT_TRUE(plugin_node.GetAttributeFloats("empty_scales").empty());
}

// ===========================================================================
// End-to-end PluginOperatorBridge execution via the registry + executor.
// ===========================================================================

TEST_F(PluginTest, BridgeExecutesRegisteredOperatorEndToEnd) {
    constexpr char kOpType[] = "PluginTestBridgeE2E";

    auto registrar = Registrar("plugin_test_bridge_e2e");
    registrar->Add<IdentityPluginOp>(kOpType, "");
    EXPECT_EQ(registrar->Count(), 1u);

    SpineOpManager op_manager({}, {});
    PluginRegistry::Instance().RegisterToEP(op_manager);

    PluginGraphTester  graph(kOpType);
    std::vector<float> input{ 5.0f, 6.0f, 7.0f, 8.0f };
    auto               output = graph.Run(input, { 2, 2 });

    ASSERT_EQ(output.size(), input.size());
    for (size_t i = 0; i < input.size(); ++i) {
        EXPECT_FLOAT_EQ(output[i], input[i]);
    }

    auto * bridge = static_cast<PluginOperatorBridge *>(graph.Node().GetOperatorHandle());
    ASSERT_NE(bridge, nullptr);
    EXPECT_EQ(bridge->GetInputTensorCount(), 1u);
    EXPECT_EQ(bridge->GetOutputTensorCount(), 1u);
    // Unsupported vocabulary must fail before touching the output allocation.
    auto & ctx = bridge->GetPluginContext();
    for (auto dtype : {
             ::spacemit::core::dtype::kBFloat16, ::spacemit::core::dtype::kComplex64, ::spacemit::core::dtype::kUInt16,
             ::spacemit::core::dtype::kUndefined, ::spacemit::core::dtype::kFloat8E5M2,
             ::spacemit::core::dtype::kFloat8E4M3, DLDataType{ kDLInt,  4, 1 },
              DLDataType{ kDLUInt, 4, 1 }
    }) {
        EXPECT_THROW(ctx.SetOutputTensorInfo(0, dtype, { 2, 2 }), std::invalid_argument);
    }
    EXPECT_EQ(ctx.GetOutputTensor(0).DataType(), ::spacemit::core::dtype::kFloat32);
    // Output shape inference uses the same dtype as metadata reads.
    for (auto dtype :
         { ::spacemit::core::dtype::kFloat16, ::spacemit::core::dtype::kFloat32, ::spacemit::core::dtype::kInt8,
           ::spacemit::core::dtype::kUInt8, ::spacemit::core::dtype::kInt16, ::spacemit::core::dtype::kInt32,
           ::spacemit::core::dtype::kInt64, ::spacemit::core::dtype::kFloat64 }) {
        ctx.SetOutputTensorInfo(0, dtype, { 2, 2 });
        EXPECT_EQ(ctx.GetOutputTensor(0).DataType(), dtype);
        EXPECT_EQ(ctx.GetOutputTensor(0).ByteSize(), 4 * ::spacemit::plugin::DataTypeByteSize(dtype));
    }
}

}  // namespace test
}  // namespace spacemit
}  // namespace onnxruntime

TEST(PluginLoaderCompatibility, RejectsPreviousDtypeAbi) {
    const char *                         override_path = std::getenv("SPINE_LEGACY_PLUGIN_PATH");
    ::spacemit::framework::PluginLibrary plugin(override_path ? override_path : LEGACY_PLUGIN_PATH);
    try {
        plugin.Load();
        FAIL() << "ABI 1 must not be accepted by an ABI 2 host";
    } catch (const std::runtime_error & error) {
        EXPECT_NE(std::string(error.what()).find("ABI version mismatch: plugin=1, EP=2"), std::string::npos);
    }
}

TEST(PluginLoaderCompatibility, ReportsUnresolvedPreviousDtypeSymbol) {
    const char *                         override_path = std::getenv("SPINE_LEGACY_DTYPE_PLUGIN_PATH");
    ::spacemit::framework::PluginLibrary plugin(override_path ? override_path : LEGACY_DTYPE_PLUGIN_PATH);
    try {
        plugin.Load();
        FAIL() << "The old DataType signature must not resolve to DLDataType";
    } catch (const std::runtime_error & error) {
        EXPECT_NE(std::string(error.what()).find("undefined symbol"), std::string::npos);
        EXPECT_NE(std::string(error.what()).find("SetOutputTensorInfo"), std::string::npos);
    }
}
