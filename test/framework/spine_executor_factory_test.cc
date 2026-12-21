// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include <gtest/gtest.h>

#include "backend/default/spine_default_executor_options.h"
#include "backend/spine_executor_factory.h"
#include "backend/tile_compiler/spine_tile_compiler_capability.h"
#include "backend/tile_compiler/spine_tile_compiler_executor_options.h"
#include "epc_cli/spine_epc_sink.h"
#include "frontend/onnxruntime/spacemit_provider_factory_creator.h"
#include "spine_graph_test_builder.h"
#include <cstdlib>
#include <optional>

#ifdef SPACEMIT_EP_BUILD_WITH_SPINE_MLIR
#include "backend/mlir/spine_mlir_env.h"
#endif

namespace onnxruntime::spacemit {
namespace {
using ::spacemit::backend::CheckAndLegalizeGraph;
using Kind = ::spacemit::backend::SpineImplBackendKind;

TEST(SpineExecutorFactoryTest, BoolPortsAcceptByteCarriersWithoutLosingScalarRank) {
    namespace core = ::spacemit::core;
    SpineGraphTestBuilder builder("logical_port");
    builder.AddInput("flag", {}, core::dtype::kBool);
    builder.AddOutput("result", {}, core::dtype::kBool);
    builder.AddNode("copy", "Identity", { "flag" }, { "result" });
    auto executor = ::spacemit::backend::CreateSpineGraphExecutor(builder.Build(), {});
    executor->Compile();
    uint8_t in = 1, out = 0;
    auto    input = core::MakeTensor(&in, core::dtype::kUInt8, 0, nullptr);
    executor->BindInputs({ &input });
    EXPECT_EQ(executor->Input("flag").Info().dtype, core::dtype::kBool);
    EXPECT_EQ(input.dtype, core::dtype::kUInt8);
    executor->PrepareForRun();
    const auto & result = executor->GetOutputInfo(0);
    EXPECT_EQ(result.dtype, core::dtype::kBool);
    EXPECT_EQ(result.ndim, 0);
    int64_t one    = 1;
    auto    vector = core::MakeTensor(&out, core::dtype::kUInt8, 1, &one);
    EXPECT_THROW(executor->BindOutputs({ &vector }), std::runtime_error);
    auto output = core::MakeTensor(&out, core::dtype::kUInt8, 0, nullptr);
    executor->BindOutputs({ &output });
    EXPECT_EQ(executor->GetOutputInfo(0).dtype, core::dtype::kBool);
    ASSERT_TRUE(executor->Predict().ok());
    EXPECT_EQ(out, 1);
}

TEST(SpineExecutorFactoryTest, BytePortsRejectBoolCarriers) {
    namespace core = ::spacemit::core;
    SpineGraphTestBuilder builder("byte_port");
    builder.AddInput("byte", {}, core::dtype::kUInt8);
    builder.AddOutput("result", {}, core::dtype::kUInt8);
    builder.AddNode("copy", "Identity", { "byte" }, { "result" });
    auto executor = ::spacemit::backend::CreateSpineGraphExecutor(builder.Build(), {});
    executor->Compile();
    uint8_t in = 42, out = 0;
    auto    input = core::MakeTensor(&in, core::dtype::kBool, 0, nullptr);
    EXPECT_THROW(executor->BindInputs({ &input }), std::runtime_error);
    input.dtype = core::dtype::kUInt8;
    executor->BindInputs({ &input });
    executor->PrepareForRun();
    auto output = core::MakeTensor(&out, core::dtype::kBool, 0, nullptr);
    EXPECT_THROW(executor->BindOutputs({ &output }), std::runtime_error);
}

TEST(SpineExecutorFactoryTest, EpcCannotUseOverridableReshapeTargetAsStaticData) {
    struct Sink final : ::spacemit::epc::SpineEpcSink {
        void Export(const ::spacemit::epc::SpineEpcArtifacts &) override {
            FAIL() << "A runtime shape dependency must prevent export";
        }
    } sink;
    namespace core = ::spacemit::core;
    for (const auto kind : { Kind::kTileCompiler, Kind::kSpineMLIRCompiler }) {
        if (!::spacemit::backend::IsSpineBackendBuilt(kind)) {
            continue;
        }
        SCOPED_TRACE(::spacemit::backend::SpineBackendName(kind));
        SpineGraphTestBuilder builder("epc_runtime_shape");
        builder.AddInput("x", { 6 }, core::dtype::kFloat32);
        builder.AddInput("dims", { 2 }, core::dtype::kInt64);
        builder.AddOutput("y", { 2, 3 }, core::dtype::kFloat32);
        builder.AddNode("reshape", "Reshape", { "x", "dims" }, { "y" }).SetSinceVersion(14);
        auto graph = builder.Build();
        auto dims  = std::make_shared<ONNX_NAMESPACE::TensorProto>();
        dims->set_name("dims");
        dims->set_data_type(ONNX_NAMESPACE::TensorProto_DataType_INT64);
        dims->add_dims(2);
        dims->add_int64_data(2);
        dims->add_int64_data(3);
        // The default agrees with the output declaration but can be overridden by {3, 2}.
        graph->AddInitializerData(dims, false);
        ::spacemit::backend::SpineExecutorConfiguration config;
        config.kind                   = kind;
        config.tile_compiler.epc_sink = &sink;
        config.mlir.epc_sink          = &sink;
        auto executor                 = ::spacemit::backend::CreateSpineGraphExecutor(std::move(graph), config);
        try {
            executor->Compile();
            FAIL() << "EPC cannot infer a runtime shape from the default value";
        } catch (const std::exception & error) {
            const std::string message = error.what();
            const auto        reason  = kind == Kind::kTileCompiler ? "requires a resolved I32/I64 vector" :
                                                                      "shape input 1 payload is unavailable";
            EXPECT_NE(message.find(reason), std::string::npos) << message;
        }
    }
}

TEST(SpineExecutorFactoryTest, TileCompilerMaterializesConstantAxesBeforeChecking) {
    for (const auto & [op_type, version] : std::vector<std::pair<const char *, int>>{
             { "ReduceMean", 18 },
             { "ReduceSum",  13 },
    }) {
        SCOPED_TRACE(op_type);
        SpineGraphTestBuilder builder(std::string("constant_axes_") + op_type);
        builder.AddInput("x", { 2, 3 }, ::spacemit::core::dtype::kFloat32);
        builder.AddInitializer("axes", { 1 }, ::spacemit::core::dtype::kInt64);
        builder.AddOutput("y", { 1, 3 }, ::spacemit::core::dtype::kFloat32);
        auto & node = builder.AddNode("reduce", op_type, { "x", "axes" }, { "y" });
        node.SetSinceVersion(version);
        auto graph = builder.Build();
        auto axes  = std::make_shared<ONNX_NAMESPACE::TensorProto>();
        axes->set_name("axes");
        axes->set_data_type(ONNX_NAMESPACE::TensorProto_DataType_INT64);
        axes->add_dims(1);
        axes->add_int64_data(0);
        graph->AddInitializerData(axes, true);
        // TC cannot accept this input-based form until its immutable axes have
        // been materialized. Default reads the initializer directly.
        EXPECT_FALSE(::spacemit::backend::SpineTileCompilerCapability::Support(node));
        auto source = std::make_unique<::spacemit::framework::SpineGraph>(*graph);
        EXPECT_NO_THROW(CheckAndLegalizeGraph(Kind::kDefaultImpl, *source));
        EXPECT_EQ(source->GetSpineNodes().front()->Attributes().count("axes"), 0U);
        EXPECT_NO_THROW(CheckAndLegalizeGraph(Kind::kTileCompiler, *graph));
        ASSERT_EQ(node.Attributes().count("axes"), 1U);
        ASSERT_EQ(node.Attributes().at("axes").ints_size(), 1);
        EXPECT_EQ(node.Attributes().at("axes").ints(0), 0);
    }
}

TEST(SpineExecutorFactoryTest, ReportsUnsupportedNodeAfterSupportedPrefix) {
    for (const auto kind : { Kind::kDefaultImpl, Kind::kTileCompiler }) {
        SCOPED_TRACE(::spacemit::backend::SpineBackendName(kind));
        SpineGraphTestBuilder builder("rejected_graph");
        builder.AddInput("x", { 1, 4, 2, 2 }, ::spacemit::core::dtype::kFloat32);
        builder.AddTensor("mid", { 1, 4, 2, 2 }, ::spacemit::core::dtype::kFloat32);
        builder.AddOutput("y", { 1, 1, 4, 4 }, ::spacemit::core::dtype::kFloat32);
        builder.AddNode("accepted", "Relu", { "x" }, { "mid" });
        builder.AddNode("rejected", "DepthToSpace", { "mid" }, { "y" }).OpDomain() = "invalid.domain";
        auto graph                                                                 = builder.Build();
        try {
            CheckAndLegalizeGraph(kind, *graph);
            FAIL() << "The complete graph must be checked before executor creation";
        } catch (const std::exception & error) {
            const std::string message = error.what();
            EXPECT_NE(message.find(::spacemit::backend::SpineBackendName(kind)), std::string::npos);
            EXPECT_NE(message.find("rejected"), std::string::npos);
            EXPECT_NE(message.find("invalid.domain::DepthToSpace"), std::string::npos);
            EXPECT_NE(message.find("rejected_graph"), std::string::npos);
        }
    }
}

TEST(SpineExecutorFactoryTest, SourceLayoutChecksPreserveGraphMetadata) {
    for (const auto kind : { Kind::kDefaultImpl, Kind::kTileCompiler }) {
        SpineGraphTestBuilder builder("source_layout");
        auto &                input  = builder.AddInput("x", { 1, 8, 5, 7 }, ::spacemit::core::dtype::kFloat32);
        auto &                scales = builder.AddInitializer("scales", { 4 }, ::spacemit::core::dtype::kFloat32);
        auto &                output = builder.AddOutput("y", { 1, 8, 10, 14 }, ::spacemit::core::dtype::kFloat32);
        auto &                node   = builder.AddNode("resize", "Resize", { "x", "", "scales" }, { "y" });
        node.AddAttribute("data_format", std::string("NCHW"));
        auto graph = builder.Build();
        EXPECT_NO_THROW(CheckAndLegalizeGraph(kind, *graph));
        EXPECT_EQ(node.OpDomain(), "");
        EXPECT_EQ(node.Attributes().at("data_format").s(), "NCHW");
        EXPECT_EQ(node.InputPtr(0), &input);
        EXPECT_EQ(node.InputPtr(2), &scales);
        EXPECT_TRUE(graph->IsConstantInitializer(scales.Name()));
        EXPECT_EQ(node.OutputPtr(0), &output);
        EXPECT_EQ(input.Dim(), (SpineDims{ 1, 8, 5, 7 }));
        EXPECT_EQ(output.Dim(), (SpineDims{ 1, 8, 10, 14 }));
    }
}

class ScopedEnvironment {
  public:
    ScopedEnvironment(const char * name, const char * value) : name_(name) {
        if (const char * old = std::getenv(name)) {
            previous_ = old;
        }
        if (value) {
            setenv(name, value, 1);
        } else {
            unsetenv(name);
        }
    }

    ~ScopedEnvironment() {
        if (previous_) {
            setenv(name_, previous_->c_str(), 1);
        } else {
            unsetenv(name_);
        }
    }

  private:
    const char *               name_;
    std::optional<std::string> previous_;
};

TEST(SpineExecutorFactoryTest, RejectsRemovedBackendInsteadOfRunningDefault) {
    const std::unordered_map<std::string, std::string> options{
        { "SPACEMIT_EP_IMPL_BACKEND", "default_legacy" }
    };
    EXPECT_THROW(SpaceMITExecutionProviderInfo{ options }, std::runtime_error);
    constexpr auto removed_kind = static_cast<Kind>(100);
    EXPECT_FALSE(::spacemit::backend::IsSpineBackendBuilt(removed_kind));
}

TEST(SpineExecutorFactoryTest, RejectsOperatorPluginsBeforeOpeningLibraries) {
    constexpr auto    key = "SPACEMIT_EP_PLUGIN_LIB";
    ScopedEnvironment process(key, "custom.so");
    EXPECT_THROW(SpaceMITExecutionProviderInfo{}, std::runtime_error);
    const std::unordered_map<std::string, std::string> disabled{
        { key, "" }
    };
    EXPECT_NO_THROW(SpaceMITExecutionProviderInfo{ disabled });

    ScopedEnvironment                                  clear(key, nullptr);
    const std::unordered_map<std::string, std::string> options{
        { key, "custom.so" }
    };
    EXPECT_THROW(SpaceMITExecutionProviderInfo{ options }, std::runtime_error);
}

TEST(DefaultShapeBucketOptions, ExplicitSessionCapacityOverridesProcessDefault) {
    constexpr auto    key = "SPACEMIT_SHAPE_BUCKET_SIZE";
    ScopedEnvironment clear(key, nullptr);
    EXPECT_EQ(SpaceMITExecutionProviderInfo{}.shape_bucket_size, 5);
    ScopedEnvironment process(key, "2");
    for (const auto * backend : { "default", "tile_compiler" }) {
        SCOPED_TRACE(backend);
        std::unordered_map<std::string, std::string> options{
            { "SPACEMIT_EP_IMPL_BACKEND", backend }
        };
        EXPECT_EQ(SpaceMITExecutionProviderInfo(options).shape_bucket_size, 2);
        options[key] = "10";
        const SpaceMITExecutionProviderInfo session(options);
        EXPECT_EQ(SpaceMITExecutionProviderInfo::ToProviderOptions(session).at(key), "10");
    }
}

TEST(DefaultShapeBucketOptions, RejectsUnboundedOrMalformedCapacity) {
    for (const auto * value : { "0", "-1", "2x" }) {
        SCOPED_TRACE(value);
        EXPECT_THROW(SpaceMITExecutionProviderInfo({
                         { "SPACEMIT_SHAPE_BUCKET_SIZE", value }
        }),
                     std::exception);
    }
}

TEST(DisableQuickGeluOptions, DefaultsToFalseAndHonorsEnvAndProviderOverride) {
    constexpr auto    key = "SPACEMIT_EP_DISABLE_QUICK_GELU";
    ScopedEnvironment clear(key, nullptr);
    EXPECT_FALSE(SpaceMITExecutionProviderInfo{}.disable_quick_gelu);
    EXPECT_FALSE(::spacemit::operator_impl::SpineDefaultExecutorOptions{}.disable_quick_gelu);
    EXPECT_FALSE(::spacemit::backend::SpineTileCompilerExecutorOptions{}.disable_quick_gelu);
    EXPECT_EQ(SpaceMITExecutionProviderInfo::ToProviderOptions(SpaceMITExecutionProviderInfo{}).at(key), "false");

    // Provider option "1" overrides unset env.
    const SpaceMITExecutionProviderInfo po_enable({
        { key, "1" }
    });
    EXPECT_TRUE(po_enable.disable_quick_gelu);
    EXPECT_EQ(SpaceMITExecutionProviderInfo::ToProviderOptions(po_enable).at(key), "true");

    // Env "1" sets disable_quick_gelu, and provider option "0" overrides env "1".
    ScopedEnvironment env_one(key, "1");
    EXPECT_TRUE(SpaceMITExecutionProviderInfo{}.disable_quick_gelu);
    EXPECT_EQ(SpaceMITExecutionProviderInfo::ToProviderOptions(SpaceMITExecutionProviderInfo{}).at(key), "true");
    const SpaceMITExecutionProviderInfo po_override_off({
        { key, "0" }
    });
    EXPECT_FALSE(po_override_off.disable_quick_gelu);
    EXPECT_EQ(SpaceMITExecutionProviderInfo::ToProviderOptions(po_override_off).at(key), "false");

    // Env "0" keeps QuickGelu enabled, and provider option "1" overrides env "0".
    ScopedEnvironment env_zero(key, "0");
    EXPECT_FALSE(SpaceMITExecutionProviderInfo{}.disable_quick_gelu);
    EXPECT_TRUE(SpaceMITExecutionProviderInfo({
                                                  { key, "1" }
    })
                    .disable_quick_gelu);
}

TEST(DenseAccuracyLevelOptions, DefaultsToOneAndHonorsEnvAndProviderOverride) {
    constexpr auto    key = "SPACEMIT_EP_DENSE_ACCURACY_LEVEL";
    ScopedEnvironment clear(key, nullptr);
    EXPECT_EQ(SpaceMITExecutionProviderInfo{}.dense_accuracy_level, 1);
    EXPECT_EQ(::spacemit::operator_impl::SpineDefaultExecutorOptions{}.dense_accuracy_level, 1);
    EXPECT_EQ(::spacemit::backend::SpineTileCompilerExecutorOptions{}.dense_accuracy_level, 1);
    // Provider option "0" overrides unset env.
    EXPECT_EQ(SpaceMITExecutionProviderInfo({
                                                { key, "0" }
    })
                  .dense_accuracy_level,
              0);
    ScopedEnvironment env_one(key, "1");
    EXPECT_EQ(SpaceMITExecutionProviderInfo{}.dense_accuracy_level, 1);
    // Provider option "0" overrides env "1".
    EXPECT_EQ(SpaceMITExecutionProviderInfo({
                                                { key, "0" }
    })
                  .dense_accuracy_level,
              0);
    ScopedEnvironment process(key, "0");
    EXPECT_EQ(SpaceMITExecutionProviderInfo{}.dense_accuracy_level, 0);
    const SpaceMITExecutionProviderInfo session({
        { key, "1" }
    });
    EXPECT_EQ(session.dense_accuracy_level, 1);
    EXPECT_EQ(SpaceMITExecutionProviderInfo::ToProviderOptions(session).at(key), "1");

    for (const auto * invalid : { "", "-1", "2", "0abc" }) {
        SCOPED_TRACE(invalid);
        EXPECT_THROW(SpaceMITExecutionProviderInfo({
                         { key, invalid }
        }),
                     std::exception);
    }
}

TEST(SpineExecutorFactoryTest, ResolvesSpertBackendDirectlyFromRuntime) {
    constexpr auto    key = "SPERT_BACKEND";
    ScopedEnvironment clear(key, nullptr);

    const SpaceMITExecutionProviderInfo default_info{};
    EXPECT_TRUE(default_info.backend_handle.valid());
    EXPECT_TRUE(default_info.spert_backend.empty());
    EXPECT_NE(*spert::backend_name(default_info.backend_handle), '\0');

    for (const char * name : { "spacemit-k1", "spacemit-k3", "spacemit-k3-x100" }) {
        SCOPED_TRACE(name);
        const SpaceMITExecutionProviderInfo info({
            { key, name }
        });
        ASSERT_TRUE(info.backend_handle.valid());
        EXPECT_EQ(info.spert_backend, name);
        EXPECT_STREQ(spert::backend_name(info.backend_handle), name);
        EXPECT_EQ(static_cast<int64_t>(info.core_arch_info.fields.core_arch_id),
                  spert::backend_info(info.backend_handle).core_arch_id);
    }

    const SpaceMITExecutionProviderInfo alias_info({
        { key, "spacemit" }
    });
    ASSERT_TRUE(alias_info.backend_handle.valid());
    EXPECT_EQ(alias_info.spert_backend, "spacemit-k3");
    EXPECT_STREQ(spert::backend_name(alias_info.backend_handle), "spacemit-k3");

    EXPECT_THROW(SpaceMITExecutionProviderInfo({
                     { key, "spacemit-unknown" }
    }),
                 std::exception);
}

#ifdef SPACEMIT_EP_BUILD_WITH_SPINE_MLIR
TEST(SpineExecutorFactoryTest, MlirCompilerReceivesSelectedDeviceTarget) {
    using namespace ::spacemit::backend;
    // Stop at the subprocess boundary. The exception reports the actual argv;
    // no host execution of the generated RISC-V module is needed.
    ScopedEnvironment compiler(SPACEMIT_EP_MLIR_GRAPH_OPT, "false");
    ScopedEnvironment cache(SPACEMIT_EP_MLIR_CACHE_DIR, testing::TempDir().c_str());
    ScopedEnvironment pipeline(SPACEMIT_EP_MLIR_PIPELINE, nullptr);
    for (const char * target_name : { "spacemit-k1", "spacemit-k3", "spacemit-k3-x100" }) {
        SCOPED_TRACE(target_name);
        SpineGraphTestBuilder builder("mlir_target");
        builder.AddInput("x", { 4 }, ::spacemit::core::dtype::kFloat32);
        builder.AddOutput("y", { 4 }, ::spacemit::core::dtype::kFloat32);
        builder.AddNode("relu", "Relu", { "x" }, { "y" });
        SpineExecutorConfiguration configuration;
        configuration.kind                   = Kind::kSpineMLIRCompiler;
        configuration.runtime.backend_handle = spert::backend(target_name);
        ASSERT_TRUE(configuration.runtime.backend_handle.valid());
        const auto core_arch_id =
            static_cast<SpineCoreArchID>(spert::backend_info(configuration.runtime.backend_handle).core_arch_id);
        SpineCoreInfo::GetSpineCoreArchInfo(configuration.runtime.core_arch_info, core_arch_id);
        auto     executor = CreateSpineGraphExecutor(builder.Build(), configuration);
        float    data[4]{};
        int64_t  shape[]{ 4 };
        DLTensor input{
            data, { kDLCPU, 0 },
             1, ::spacemit::core::dtype::kFloat32, shape, nullptr, 0
        };
        executor->BindInputs({ &input });
        try {
            executor->Compile();
            FAIL() << "The compiler stub must stop compilation";
        } catch (const std::exception & error) {
            const std::string message = error.what();
            EXPECT_NE(message.find("failed to lower MLIR module"), std::string::npos) << message;
            EXPECT_NE(message.find("--spine-graph-e2e-ref-pipeline"), std::string::npos) << message;
            EXPECT_NE(message.find("-mtarget=" + std::string(target_name)), std::string::npos) << message;
        }
    }
}
#else
TEST(SpineExecutorFactoryTest, UnavailableMlirFailsWithoutCreatingExecutor) {
    SpineGraphTestBuilder builder("unavailable_mlir");
    auto                  graph = builder.Build();
    EXPECT_THROW(CheckAndLegalizeGraph(Kind::kSpineMLIRCompiler, *graph), std::exception);
}
#endif
}  // namespace
}  // namespace onnxruntime::spacemit
