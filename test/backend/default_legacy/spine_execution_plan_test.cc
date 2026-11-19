// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "backend/default/operator_item.h"
#include "backend/default/spine_default_operator.h"
#include "backend/default_legacy_backend.h"
#include "backend/spine_graph_backend_partitioner.h"
#include "core/memory.h"
#include "executor/spine_execution_plan.h"
#include "executor/spine_legacy_execution_plan.h"
#include "executor/spine_onnx_graph_executor.h"
#include "spine_arch_info.h"
#include "spine_graph_test_builder.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <mutex>
#include <set>
#include <vector>

namespace onnxruntime {
namespace spacemit {
namespace {

/// A fake Legacy item for testing that doesn't need real SpineOperator
/// or spert::Stream.  It overrides Launch to record events and
/// optionally defer "completion" to Sync.
class FakeLegacyItem : public ::spacemit::framework::ExecutionPlanItem {
  public:
    using WorkFn = std::function<bool()>;

    explicit FakeLegacyItem(WorkFn work, std::string label = {}) : work_(std::move(work)) {
        set_label(std::move(label));
    }

    /// Launch records the launch event.  The work result is stored
    /// for Sync to return.
    void Launch(spert::Stream * /*stream*/,
                ::spacemit::framework::SpineComputeContext * /*contexts*/,
                uint32_t /*num_threads*/) override {
        bool ok   = work_ ? work_() : true;
        // Store result for Sync to read.  Since we have no real Future,
        // we record the status and have Sync return it.
        launched_ = true;
        work_ok_  = ok;
    }

    void OnCompleted() override {}

    // Override Sync to return the stored result instead of using spert::Future.
    spert::Status Sync() override {
        if (!launched_) {
            return spert::Status::Ok;
        }
        return work_ok_ ? spert::Status::Ok : spert::Status::Failed;
    }

  private:
    WorkFn work_;
    bool   launched_{ false };
    bool   work_ok_{ true };
};

struct EventLog {
    std::mutex               mtx;
    std::vector<std::string> events;

    void record(const std::string & ev) {
        std::lock_guard<std::mutex> lock(mtx);
        events.push_back(ev);
    }

    size_t count(const std::string & needle) {
        std::lock_guard<std::mutex> lock(mtx);
        return std::count(events.begin(), events.end(), needle);
    }
};

static std::unique_ptr<FakeLegacyItem> MakeLegacy(std::string label, EventLog * log, bool succeed = true) {
    auto * log_ptr = log;
    auto   name    = label;
    auto   ok      = succeed;
    return std::make_unique<FakeLegacyItem>(
        [log_ptr, name, ok]() {
            log_ptr->record(name + ":launch");
            log_ptr->record(name + ":complete");
            return ok;
        },
        name);
}

// ---------------------------------------------------------------------------
// State machine tests
// ---------------------------------------------------------------------------

TEST(SpineExecutionPlanTest, StateMachine_PendingToLaunched) {
    EventLog log;
    auto     item = MakeLegacy("A", &log);
    EXPECT_EQ(item->state(), ::spacemit::framework::ExecutionPlanState::kPending);

    EXPECT_TRUE(item->TryLaunch());
    item->Launch(nullptr, nullptr, 0);
    auto status = item->Sync();
    item->Complete(status == spert::Status::Ok);
    EXPECT_EQ(item->state(), ::spacemit::framework::ExecutionPlanState::kCompleted);

    EXPECT_FALSE(item->TryLaunch());
}

TEST(SpineExecutionPlanTest, StateMachine_FailedTransition) {
    EventLog log;
    auto     item = MakeLegacy("A", &log, /*succeed=*/false);
    EXPECT_TRUE(item->TryLaunch());
    item->Launch(nullptr, nullptr, 0);
    auto status = item->Sync();
    item->Complete(status == spert::Status::Ok);
    EXPECT_EQ(item->state(), ::spacemit::framework::ExecutionPlanState::kFailed);
}

TEST(SpineExecutionPlanTest, LegacyPlan_IdempotentComplete) {
    std::atomic<int> count{ 0 };
    FakeLegacyItem   item([&]() {
        count.fetch_add(1);
        return true;
    });

    EXPECT_TRUE(item.TryLaunch());
    item.Launch(nullptr, nullptr, 0);
    auto status = item.Sync();
    item.Complete(status == spert::Status::Ok);
    EXPECT_EQ(item.state(), ::spacemit::framework::ExecutionPlanState::kCompleted);

    item.Complete(true);
    EXPECT_EQ(count.load(), 1);
}

// ---------------------------------------------------------------------------
// DAG + scheduler tests
// ---------------------------------------------------------------------------

TEST(SpineExecutionPlanTest, DAG_RootLaunchesBeforeDependency) {
    EventLog                                  log;
    ::spacemit::framework::SpineExecutionPlan plan;

    auto * a = plan.AddItem(MakeLegacy("A", &log));
    auto * b = plan.AddItem(MakeLegacy("B", &log));
    a->AddSuccessor(b);
    b->AddPredecessor(a);

    plan.Execute(nullptr, nullptr, 0);

    auto a_pos = std::find(log.events.begin(), log.events.end(), "A:launch");
    auto b_pos = std::find(log.events.begin(), log.events.end(), "B:launch");
    ASSERT_NE(a_pos, log.events.end());
    ASSERT_NE(b_pos, log.events.end());
    EXPECT_LT(a_pos, b_pos);
}

TEST(SpineExecutionPlanTest, DAG_MultiInputSuccessorLaunchesOnce) {
    EventLog                                  log;
    ::spacemit::framework::SpineExecutionPlan plan;

    auto * a = plan.AddItem(MakeLegacy("A", &log));
    auto * b = plan.AddItem(MakeLegacy("B", &log));
    auto * c = plan.AddItem(MakeLegacy("C", &log));
    a->AddSuccessor(c);
    b->AddSuccessor(c);
    c->AddPredecessor(a);
    c->AddPredecessor(b);

    plan.Execute(nullptr, nullptr, 0);

    EXPECT_EQ(log.count("C:launch"), 1u);
}

TEST(SpineExecutionPlanTest, DAG_ForkJoinGraph) {
    EventLog                                  log;
    ::spacemit::framework::SpineExecutionPlan plan;

    auto * a = plan.AddItem(MakeLegacy("A", &log));
    auto * b = plan.AddItem(MakeLegacy("B", &log));
    auto * c = plan.AddItem(MakeLegacy("C", &log));
    auto * d = plan.AddItem(MakeLegacy("DLDataType", &log));

    a->AddSuccessor(b);
    a->AddSuccessor(c);
    b->AddPredecessor(a);
    c->AddPredecessor(a);
    b->AddSuccessor(d);
    c->AddSuccessor(d);
    d->AddPredecessor(b);
    d->AddPredecessor(c);

    plan.Execute(nullptr, nullptr, 0);

    EXPECT_EQ(log.count("DLDataType:launch"), 1u);
    auto d_pos = std::find(log.events.begin(), log.events.end(), "DLDataType:launch");
    auto b_pos = std::find(log.events.begin(), log.events.end(), "B:complete");
    auto c_pos = std::find(log.events.begin(), log.events.end(), "C:complete");
    ASSERT_NE(d_pos, log.events.end());
    ASSERT_NE(b_pos, log.events.end());
    ASSERT_NE(c_pos, log.events.end());
    EXPECT_LT(b_pos, d_pos);
    EXPECT_LT(c_pos, d_pos);
}

TEST(SpineExecutionPlanTest, Scheduler_AllItemsComplete) {
    EventLog                                  log;
    ::spacemit::framework::SpineExecutionPlan plan;
    for (int i = 0; i < 10; ++i) {
        plan.AddItem(MakeLegacy("N" + std::to_string(i), &log));
    }
    EXPECT_TRUE(plan.Execute(nullptr, nullptr, 0));
    EXPECT_FALSE(plan.HasFailure());
    for (int i = 0; i < 10; ++i) {
        EXPECT_EQ(log.count("N" + std::to_string(i) + ":complete"), 1u);
    }
}

TEST(SpineExecutionPlanTest, Scheduler_FailureStopsAdmission) {
    EventLog                                  log;
    ::spacemit::framework::SpineExecutionPlan plan;

    auto * a = plan.AddItem(MakeLegacy("A", &log, /*succeed=*/false));
    auto * b = plan.AddItem(MakeLegacy("B", &log));
    a->AddSuccessor(b);
    b->AddPredecessor(a);

    EXPECT_FALSE(plan.Execute(nullptr, nullptr, 0));
    EXPECT_EQ(log.count("B:launch"), 0u);
}

TEST(SpineExecutionPlanTest, Scheduler_DrainsInFlightOnFailure) {
    EventLog                                  log;
    ::spacemit::framework::SpineExecutionPlan plan;

    auto * a = plan.AddItem(MakeLegacy("A", &log, /*succeed=*/false));
    auto * b = plan.AddItem(MakeLegacy("B", &log));
    auto * c = plan.AddItem(MakeLegacy("C", &log));
    a->AddSuccessor(c);
    c->AddPredecessor(a);

    EXPECT_FALSE(plan.Execute(nullptr, nullptr, 0));
    EXPECT_EQ(log.count("B:complete"), 1u);
    EXPECT_EQ(log.count("C:launch"), 0u);
}

TEST(SpineExecutionPlanTest, Scheduler_EmptyPlanSucceeds) {
    ::spacemit::framework::SpineExecutionPlan plan;
    EXPECT_TRUE(plan.Execute(nullptr, nullptr, 0));
}

TEST(SpineExecutionPlanTest, Scheduler_TwelveNodeMixedDAG) {
    EventLog                                  log;
    ::spacemit::framework::SpineExecutionPlan plan;

    std::vector<::spacemit::framework::ExecutionPlanItem *> items;
    for (int i = 0; i < 12; ++i) {
        items.push_back(plan.AddItem(MakeLegacy("L" + std::to_string(i), &log)));
    }

    items[0]->AddSuccessor(items[1]);
    items[0]->AddSuccessor(items[3]);
    items[1]->AddPredecessor(items[0]);
    items[3]->AddPredecessor(items[0]);
    items[1]->AddSuccessor(items[4]);
    items[4]->AddPredecessor(items[1]);
    items[2]->AddSuccessor(items[5]);
    items[5]->AddPredecessor(items[2]);
    items[3]->AddSuccessor(items[5]);
    items[4]->AddSuccessor(items[6]);
    items[6]->AddPredecessor(items[4]);
    items[5]->AddSuccessor(items[7]);
    items[7]->AddPredecessor(items[5]);
    items[6]->AddSuccessor(items[8]);
    items[7]->AddSuccessor(items[8]);
    items[8]->AddPredecessor(items[6]);
    items[8]->AddPredecessor(items[7]);
    items[8]->AddSuccessor(items[9]);
    items[9]->AddPredecessor(items[8]);
    items[9]->AddSuccessor(items[10]);
    items[10]->AddPredecessor(items[9]);
    items[10]->AddSuccessor(items[11]);
    items[11]->AddPredecessor(items[10]);

    EXPECT_TRUE(plan.Execute(nullptr, nullptr, 0));
    for (int i = 0; i < 12; ++i) {
        EXPECT_EQ(log.count("L" + std::to_string(i) + ":complete"), 1u);
    }
}

TEST(SpineExecutionPlanTest, Negative_DuplicateLaunchPrevented) {
    EventLog log;
    auto     item = MakeLegacy("A", &log);
    EXPECT_TRUE(item->TryLaunch());
    item->Launch(nullptr, nullptr, 0);
    auto status = item->Sync();
    item->Complete(status == spert::Status::Ok);
    EXPECT_FALSE(item->TryLaunch());
    EXPECT_EQ(log.count("A:launch"), 1u);
}

// ---------------------------------------------------------------------------
// Integration tests
// ---------------------------------------------------------------------------

TEST(SpineExecutionPlanIntegrationTest, ForkJoinFiveNodeDAG) {
    ::spacemit::framework::SpineExecutionPlan plan;
    std::atomic<int>                          launched{ 0 };

    auto make = [&](std::string) {
        auto * ctr = &launched;
        return std::make_unique<FakeLegacyItem>([ctr]() {
            ctr->fetch_add(1);
            return true;
        });
    };

    auto * a = plan.AddItem(make("A"));
    auto * b = plan.AddItem(make("B"));
    auto * c = plan.AddItem(make("C"));
    auto * d = plan.AddItem(make("DLDataType"));
    auto * e = plan.AddItem(make("E"));

    a->AddSuccessor(b);
    a->AddSuccessor(c);
    b->AddPredecessor(a);
    c->AddPredecessor(a);
    b->AddSuccessor(d);
    c->AddSuccessor(d);
    d->AddPredecessor(b);
    d->AddPredecessor(c);
    d->AddSuccessor(e);
    e->AddPredecessor(d);

    EXPECT_TRUE(plan.Execute(nullptr, nullptr, 0));
    EXPECT_EQ(launched.load(), 5);
}

TEST(SpineExecutionPlanIntegrationTest, FailureCascadePreservesIndependents) {
    ::spacemit::framework::SpineExecutionPlan plan;
    std::atomic<int>                          success_count{ 0 };

    auto make_ok = [&](std::string) {
        auto * ctr = &success_count;
        return std::make_unique<FakeLegacyItem>([ctr]() {
            ctr->fetch_add(1);
            return true;
        });
    };
    auto make_fail = [](std::string) {
        return std::make_unique<FakeLegacyItem>([]() { return false; });
    };

    auto * a = plan.AddItem(make_fail("A"));
    auto * b = plan.AddItem(make_ok("B"));
    auto * c = plan.AddItem(make_ok("C"));
    auto * d = plan.AddItem(make_ok("DLDataType"));
    a->AddSuccessor(b);
    b->AddPredecessor(a);
    c->AddSuccessor(d);
    d->AddPredecessor(c);

    EXPECT_FALSE(plan.Execute(nullptr, nullptr, 0));
    EXPECT_EQ(success_count.load(), 2);
    EXPECT_EQ(b->state(), ::spacemit::framework::ExecutionPlanState::kFailed);
    EXPECT_EQ(c->state(), ::spacemit::framework::ExecutionPlanState::kCompleted);
    EXPECT_EQ(d->state(), ::spacemit::framework::ExecutionPlanState::kCompleted);
}

void CheckSharedMemrefLifecycle(bool expose_views) {
    namespace engine = ::spacemit;
    using Dims       = engine::core::SpineDims;

    struct DefaultScope {
        std::optional<std::string> previous;

        DefaultScope() {
            if (const auto * value = std::getenv("SPACEMIT_EP_DEBUG_DEFAULT_V2")) {
                previous = value;
            }
            SPINE_EXPECT(setenv("SPACEMIT_EP_DEBUG_DEFAULT_V2", "1", 1) == 0, "cannot enable Default");
        }

        ~DefaultScope() {
            if (previous) {
                setenv("SPACEMIT_EP_DEBUG_DEFAULT_V2", previous->c_str(), 1);
            } else {
                unsetenv("SPACEMIT_EP_DEBUG_DEFAULT_V2");
            }
        }
    } scope;

    const Dims            symbolic{ engine::core::kSpineDynamicDim, 4 };
    SpineGraphTestBuilder builder("shared_memref_lifecycle");
    builder.AddInput("x", symbolic, ::spacemit::core::dtype::kFloat32);
    builder.AddInitializer("bias", { 4 }, ::spacemit::core::dtype::kFloat32);
    builder.AddInitializer("factor", {}, ::spacemit::core::dtype::kFloat32);
    builder.AddInitializer("reshape_shape", { 2 }, ::spacemit::core::dtype::kInt64);
    builder.AddTensor("sum", symbolic, ::spacemit::core::dtype::kFloat32);
    const Dims view_shape{ engine::core::kSpineDynamicDim, 2 };
    builder.AddTensor("view", view_shape, ::spacemit::core::dtype::kFloat32);
    builder.AddTensor("scaled", view_shape, ::spacemit::core::dtype::kFloat32);
    builder.AddTensor("shifted", view_shape, ::spacemit::core::dtype::kFloat32);
    for (const auto * name : { "y", "duplicate", "forwarded" }) {
        builder.AddOutput(name, std::string(name) == "forwarded" ? symbolic : view_shape,
                          ::spacemit::core::dtype::kFloat32);
    }
    builder.AddOutput("prepared", { 4 }, ::spacemit::core::dtype::kFloat32);
    builder.AddNode("add", "Add", { "x", "bias" }, { "sum" });
    builder.AddNode("view", "Reshape", { "sum", "reshape_shape" }, { "view" });
    builder.AddNode("mul", "Mul", { "view", "factor" }, { "scaled" });
    builder.AddNode("shift", "Add", { "scaled", "factor" }, { "shifted" });
    builder.AddNode("result", "Mul", { "shifted", "factor" }, { "y" });
    builder.AddNode("duplicate", "Identity", { "y" }, { "duplicate" });
    builder.AddNode("forward", "Identity", { "x" }, { "forwarded" });
    builder.AddNode("constant", "Identity", { "bias" }, { "prepared" });
    if (expose_views) {
        builder.AddOutput("viewed", view_shape, ::spacemit::core::dtype::kFloat32);
        builder.AddOutput("sum_output", symbolic, ::spacemit::core::dtype::kFloat32);
        builder.AddOutput("input_view", view_shape, ::spacemit::core::dtype::kFloat32);
        builder.AddNode("viewed", "Identity", { "view" }, { "viewed" });
        builder.AddNode("sum_output", "Identity", { "sum" }, { "sum_output" });
        builder.AddNode("input_view", "Reshape", { "x", "reshape_shape" }, { "input_view" });
    }
    auto                                          graph = builder.Build();
    engine::backend::DefaultImplBackend           backend;
    engine::backend::SpineGraphBackendPartitioner partitioner({ &backend });
    partitioner.Apply(*graph);
    const auto nodes = graph->GetSpineNodes();
    ASSERT_EQ(nodes.size(), 1u);
    ASSERT_EQ(nodes[0]->GetImplBackend(), engine::backend::SpineImplBackendKind::kDefaultImpl);
    engine::framework::SpineONNXGraphExecutor executor(*graph);
    executor.SetAllocator([](void *, size_t bytes) { return engine::core::SpineMemoryAlloc(bytes); },
                          [](void *, void * data) { engine::core::SpineMemoryFree(data); }, nullptr);
    executor.SetThreadNum(3);
    executor.SetOrderedInputs({ "x" });
    executor.SetOrderedOutputs(expose_views ? std::vector<std::string>{ "y", "duplicate", "forwarded", "prepared",
                                                                        "viewed", "sum_output", "input_view" } :
                                              std::vector<std::string>{ "y", "duplicate", "forwarded", "prepared" });
    const std::array<float, 4> bias{ 1, 2, 3, 4 };
    const float                factor = 2;
    const auto own = [&](const std::string & name, const Dims & shape, const void * data, size_t bytes) {
        const auto * source = static_cast<const uint8_t *>(data);
        executor.BindOwnedInitializerData(name,
                                          engine::framework::OnnxTensorInfo(::spacemit::core::dtype::kFloat32, shape),
                                          std::vector<uint8_t>(source, source + bytes));
    };
    own("bias", { 4 }, bias.data(), sizeof(bias));
    own("factor", {}, &factor, sizeof(factor));
    const std::array<int64_t, 2> reshape_shape{ -1, 2 };
    const auto *                 shape_bytes = reinterpret_cast<const uint8_t *>(reshape_shape.data());
    executor.BindOwnedInitializerData("reshape_shape",
                                      engine::framework::OnnxTensorInfo(::spacemit::core::dtype::kInt64, { 2 }),
                                      std::vector<uint8_t>(shape_bytes, shape_bytes + sizeof(reshape_shape)));
    engine::framework::SpineGraphExecutor::CompileOptions options;
    options.backend_handle = spert::default_backend();
    const auto arch        = SpineCoreArchID(spert::backend_info(options.backend_handle).core_arch_id);
    SpineCoreInfo::GetSpineCoreArchInfo(options.core_arch_info, arch);
    executor.SetCompileOptions(options);

    // Keep all previous allocations alive: rebinding must not accidentally
    // succeed by allocator address reuse. Exercise same-shape and A->B->A runs.
    const std::array<int64_t, 4>                             batches{ 2, 2, 5, 2 };
    std::array<std::vector<float>, 4>                        inputs;
    std::array<std::map<std::string, std::vector<float>>, 4> outputs;
    std::vector<const DLTensor *>                            descriptors;
    std::vector<const void *>                                lists;
    for (size_t invocation = 0; invocation < batches.size(); ++invocation) {
        SCOPED_TRACE(invocation);
        const Dims shape{ batches[invocation], 4 };
        auto &     input = inputs[invocation];
        input.resize(static_cast<size_t>(batches[invocation] * 4));
        for (size_t i = 0; i < input.size(); ++i) {
            input[i] = float(int(i) - 7 + 13 * int(invocation));
        }
        engine::utils::spine_hash_map<std::string, engine::framework::OnnxTensorData> bindings;
        bindings.emplace(
            "x", engine::framework::OnnxTensorData(
                     engine::framework::OnnxTensorInfo(::spacemit::core::dtype::kFloat32, shape), input.data()));
        if (invocation) {
            executor.SetInputShape("x", shape);
            executor.SetInputBuffer("x", input.data());
        }
        executor.Compile(bindings);
        auto * composite = static_cast<engine::operator_impl::SpineDefaultOperator *>(nodes[0]->GetOperatorHandle());
        ASSERT_NE(composite, nullptr);
        std::vector<const DLTensor *> current_descriptors;
        std::vector<const void *>     current_lists;
        for (size_t i = 0; i < composite->OperatorCount(); ++i) {
            const auto & item = composite->OperatorAt(i);
            current_lists.push_back(item.GetInputs().data());
            current_lists.push_back(item.GetOutputs().data());
            current_descriptors.insert(current_descriptors.end(), item.GetInputs().begin(), item.GetInputs().end());
            current_descriptors.insert(current_descriptors.end(), item.GetOutputs().begin(), item.GetOutputs().end());
        }
        if (!invocation) {
            descriptors = current_descriptors;
            lists       = current_lists;
        } else {
            EXPECT_EQ(current_descriptors, descriptors);
            EXPECT_EQ(current_lists, lists);
        }
        auto & storage = outputs[invocation];
        for (const auto & name : executor.GetOrderedOutputs()) {
            auto & values = storage[name];
            values.assign(static_cast<size_t>(executor.GetOutputInfo(name).GetMemSize() / sizeof(float)), -999);
            void * destination = values.data();
            // Preserve exact input forwarding and duplicate-output aliases.
            if (invocation == 1 && name == "forwarded") {
                destination = input.data();
            }
            if (invocation == 1 && name == "duplicate") {
                destination = storage["y"].data();
            }
            if (invocation == 1 && name == "sum_output") {
                destination = storage["viewed"].data();
            }
            if (invocation == 1 && name == "input_view") {
                destination = input.data();
            }
            executor.GetOutput(name)->SetBufferRaw(destination, values.size() * sizeof(float));
        }
        ASSERT_TRUE(executor.Predict().ok());
        bool found_view = false;
        for (size_t i = 0; i < composite->OperatorCount(); ++i) {
            const auto & item = composite->OperatorAt(i);
            if (item.OpType() != "pd_op.reshape") {
                continue;
            }
            found_view = true;
            // A view changes metadata, not storage. Rebinding and A->B->A
            // reshaping must preserve both this alias and descriptor identity.
            EXPECT_EQ(item.GetInput(0).data, item.GetOutput(0).data);
            EXPECT_NE(&item.GetInput(0), &item.GetOutput(0));
            EXPECT_EQ(item.GetInput(0).shape[1], 4);
            EXPECT_EQ(item.GetOutput(0).shape[1], 2);
        }
        EXPECT_TRUE(found_view);
        const auto alignment     = engine::core::kSpineMemoryAlignment;
        const auto aligned_bytes = (input.size() * sizeof(float) + alignment - 1) / alignment * alignment;
        // At most two materialized intermediates are simultaneously live:
        // a consumer cannot overwrite its input, but the next item can reuse it.
        EXPECT_LE(composite->TemporaryBytes(), 2 * aligned_bytes);
        for (const auto & name : executor.GetOrderedOutputs()) {
            const auto * actual = static_cast<const float *>(executor.GetOutput(name)->GetBufferRaw());
            for (size_t i = 0; i < storage[name].size(); ++i) {
                const auto expected =
                    name == "prepared"                            ? bias[i] :
                    (name == "forwarded" || name == "input_view") ? input[i] :
                    (name == "viewed" || name == "sum_output")    ? input[i] + bias[i % 4] :
                                                                    ((input[i] + bias[i % 4]) * factor + factor) * factor;
                EXPECT_FLOAT_EQ(actual[i], expected) << name << " element " << i;
            }
        }
    }
}

TEST(SpineExecutionPlanIntegrationTest, SharedMemrefsFollowInvocationBuffersAndShapes) {
    CheckSharedMemrefLifecycle(false);
}

TEST(RuntimeMemoryPlan, ViewOutputsKeepCallerStorageAndReadonlyInputOwnership) {
    CheckSharedMemrefLifecycle(true);
}

}  // anonymous namespace
}  // namespace spacemit
}  // namespace onnxruntime
