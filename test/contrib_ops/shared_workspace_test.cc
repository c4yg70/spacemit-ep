// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "contrib_ops/attention_impl.h"
#include "contrib_ops/grid_sample.h"
#include "contrib_ops/rotary_embedding_internal.h"
#include "contrib_ops/whole_operator_workspace.h"
#include "sched/internal.h"
#include "spacemit_ep_core.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <gtest/gtest.h>
#include <limits>
#include <map>
#include <vector>

namespace mlir::speir::speoperator {
int32_t SwinAttentionPrepare(SpineCompilerRuntimeContext *,
                             int64_t,
                             const DLTensor *,
                             int64_t,
                             const DLTensor *,
                             int64_t,
                             const char *);
void    SwinAttentionForward(spert::Context *, void *, const DLTensor *, int64_t, const DLTensor *, int64_t);
int32_t RotaryEmbeddingPrepare(SpineCompilerRuntimeContext *,
                               int64_t,
                               const DLTensor *,
                               int64_t,
                               const DLTensor *,
                               int64_t,
                               const char *);
void    RotaryEmbeddingForward(spert::Context *, void *, const DLTensor *, int64_t, const DLTensor *, int64_t);
}  // namespace mlir::speir::speoperator

namespace {
namespace whole     = mlir::speir::speoperator;
namespace attention = whole::detail;
namespace rotary    = whole::rotary_detail;
namespace workspace = whole::workspace_detail;

// Deliberately only naturally aligned hooks prove that the owned site's slack
// aligns scratch independently of malloc's stronger incidental alignment.
struct Owner {
    struct Block {
        uint8_t * raw;
        size_t    bytes;
    };

    std::map<void *, Block>                  blocks;
    void *                                   slot{};
    bool                                     fail{};
    int                                      allocations{}, frees{};
    mlir::speir::SpineCompilerRuntimeContext runtime{};

    explicit Owner(uint32_t workers) {
        runtime.executor_handle            = reinterpret_cast<int64_t>(this);
        runtime.num_threads                = workers;
        runtime.contrib_operator_ctx       = &slot;
        runtime.contrib_operator_ctx_count = 1;
        runtime.alloc_fn                   = [](int64_t handle, int64_t bytes, int64_t) noexcept -> void * {
            auto & owner = *reinterpret_cast<Owner *>(handle);
            ++owner.allocations;
            if (owner.fail) {
                return nullptr;
            }
            auto * raw = static_cast<uint8_t *>(std::malloc(size_t(bytes) + 256));
            if (!raw) {
                return nullptr;
            }
            auto * data = reinterpret_cast<uint8_t *>((reinterpret_cast<uintptr_t>(raw + 64) + 63) / 64 * 64 + 16);
            std::memset(data - 64, 0xa5, size_t(bytes) + 128);
            try {
                owner.blocks.emplace(data, Block{ raw, size_t(bytes) });
            } catch (...) {
                std::free(raw);
                return nullptr;
            }
            return data;
        };
        runtime.free_fn = [](int64_t handle, void * data, int64_t) noexcept {
            auto & owner = *reinterpret_cast<Owner *>(handle);
            auto   found = owner.blocks.find(data);
            if (found == owner.blocks.end()) {
                ADD_FAILURE() << "unowned or repeated site release";
                return;
            }
            auto * bytes = static_cast<uint8_t *>(data);
            EXPECT_TRUE(std::all_of(bytes - 64, bytes, [](auto v) { return v == 0xa5; }));
            EXPECT_TRUE(std::all_of(bytes + found->second.bytes, bytes + found->second.bytes + 64,
                                    [](auto v) { return v == 0xa5; }));
            std::free(found->second.raw);
            owner.blocks.erase(found);
            ++owner.frees;
        };
    }

    ~Owner() {
        if (slot) {
            runtime.free_fn(runtime.executor_handle, slot, 0);
        }
        EXPECT_TRUE(blocks.empty());
    }
};

spert::Context * Worker(spert::detail::Tile & tile, int64_t id, int64_t workers) {
    tile.pid[0]  = id;
    tile.gdim[0] = workers;
    tile.gdim[1] = tile.gdim[2] = 1;
    return reinterpret_cast<spert::Context *>(&tile);
}

// Kernel selection describes backend compute cores. Even an explicit no-TCM
// invocation must execute on those real workers, rather than the host thread.
template <typename Function> bool LaunchWorkers(spert::Stream & stream, uint32_t workers, Function function) {
    auto future = stream.launch(spert::Grid{ workers }, function);
    return future.valid() && future.sync() == spert::Status::Ok;
}

template <typename T> constexpr DLDataType Dtype() {
    return sizeof(T) == 2 ? ::spacemit::core::dtype::kFloat16 : ::spacemit::core::dtype::kFloat32;
}

TEST(SharedGridSample, UsesEachDescriptorsStridesAndPreservesOutputHoles) {
    int64_t            x_shape[]{ 1, 1, 3, 2 }, grid_shape[]{ 1, 1, 2, 2 }, y_shape[]{ 1, 1, 2, 2 };
    int64_t            x_step[]{ 10, 10, -1, 5 }, grid_step[]{ 8, 8, 1, 3 }, y_step[]{ 9, 9, 5, 2 };
    DLTensor           inputs[]{ ::spacemit::core::MakeTensor(nullptr, Dtype<float>(), 4, x_shape, x_step),
                                 ::spacemit::core::MakeTensor(nullptr, Dtype<float>(), 4, grid_shape, grid_step) };
    auto               output  = ::spacemit::core::MakeTensor(nullptr, Dtype<float>(), 4, y_shape, y_step);
    constexpr uint32_t workers = 3;
    Owner              owner(workers);
    ASSERT_EQ(whole::GridSamplePrepare(&owner.runtime, 0, inputs, 2, &output, 1,
                                       "align_corners=true;data_format=NHWC;mode=bilinear;padding_mode=zeros"),
              0);

    float                x[]{ 3, 2, 1, 0, 0, 13, 12, 11 };
    float                grid[]{ 0, -1, 42, 0, 0 };
    std::array<float, 8> values;
    values.fill(-99);
    inputs[0].data = x + 2;  // Logical column zero of a reversed row.
    inputs[1].data = grid;
    output.data    = values.data();
    spert::Stream stream(spert::default_backend(), workers);
    ASSERT_TRUE(stream.valid());
    ASSERT_TRUE(LaunchWorkers(stream, workers, [&](spert::Context * worker) {
        whole::GridSampleForward(worker, owner.slot, inputs, 2, &output, 1);
    }));
    const std::array<float, 8> expected{ 2, -99, 12, -99, -99, 1, -99, 11 };
    EXPECT_EQ(values, expected);
}

std::string Inventory(const attention::AttentionContext & context) {
    const auto & k = *context.kernels;
    return "mb=" + std::to_string(k.mb) + " nb=" + std::to_string(k.nb) + " gemm=" + std::to_string(bool(k.gemm)) +
           " pack_a=" + std::to_string(bool(k.pack_a)) + " pack_k=" + std::to_string(bool(k.pack_k)) +
           " pack_v=" + std::to_string(bool(k.pack_v)) + " softmax=" + std::to_string(bool(k.softmax)) +
           " scale=" + std::to_string(bool(k.scale)) + " copy=" + std::to_string(bool(k.copy));
}

TEST(SharedAttentionWorkspace, KernelBlockPlanKeepsLargeKvPackedWithoutQuadraticScores) {
    for (int64_t vector_bits : { 128, 1024 }) {
        SCOPED_TRACE(vector_bits);
        int64_t  shape[]{ 2, 4, 512, 64 }, strides[]{ 4 * 512 * 64, 512 * 64, 64, 1 };
        DLTensor view = ::spacemit::core::MakeTensor(nullptr, ::spacemit::core::dtype::kFloat16, 4, shape, strides);
        DLTensor inputs[]{ view, view, view };
        attention::AttentionContext context{};
        ASSERT_EQ(attention::ConfigureAttention(inputs, 3, &view, 1, "q_num_heads=4", false, 0, vector_bits, &context),
                  nullptr);
        const auto plan = attention::PlanAttention(context, context.kernels->mb);
        ASSERT_GT(plan.rows, 0) << Inventory(context);
        EXPECT_LE(plan.rows, context.kernels->mb);
        EXPECT_GT(plan.bytes, size_t(128 * 1024));
        EXPECT_EQ(attention::PlanAttention(context, context.sequence, 64 * 1024).rows, 0);
        auto incomplete     = *context.kernels;
        incomplete.copy     = {};
        auto unavailable    = context;
        unavailable.kernels = &incomplete;
        EXPECT_EQ(attention::PlanAttention(unavailable, incomplete.mb).rows, 0)
            << "packed execution requires a complete tuple even with unity scales";
        const size_t original = plan.bytes;
        shape[2] *= 2;
        strides[0] *= 2;
        strides[1] *= 2;
        ASSERT_EQ(attention::ConfigureAttention(inputs, 3, &view, 1, "q_num_heads=4", false, 0, vector_bits, &context),
                  nullptr);
        EXPECT_LT(attention::PlanAttention(context, context.kernels->mb).bytes, original * 3)
            << "doubling sequence must not create a full score matrix";
    }
}

TEST(SharedAttentionWorkspace, PackedExtentOverflowFailsInsteadOfSilentlyUsingReference) {
    const int64_t sequence = std::numeric_limits<ptrdiff_t>::max() / 128;
    int64_t       shape[]{ 1, 1, sequence, 64 }, strides[]{ sequence * 64, sequence * 64, 64, 1 };
    DLTensor      view = ::spacemit::core::MakeTensor(nullptr, ::spacemit::core::dtype::kFloat16, 4, shape, strides),
             inputs[]{ view, view, view };
    attention::AttentionContext context{};
    ASSERT_EQ(attention::ConfigureAttention(inputs, 3, &view, 1, "q_num_heads=1", false, 0, 128, &context), nullptr);
    EXPECT_TRUE(attention::PlanAttention(context, context.kernels->mb).overflow);
    EXPECT_EQ(attention::AttentionWorkspaceBytes(context), 0u);
    Owner owner(2);
    EXPECT_EQ(whole::AttentionPrepare(&owner.runtime, 0, inputs, 3, &view, 1, "q_num_heads=1"), -1);
    EXPECT_EQ(owner.slot, nullptr);
    EXPECT_EQ(owner.allocations, 0);
}

template <typename T> void CheckAttention(uint32_t capacity, bool reverse_mask_rows = false) {
    constexpr int64_t             B = 2, H = 2, S = 17, D = 5;
    int64_t                       shape[]{ B, H, S, D }, strides[]{ H * S * D, S * D, D, 1 };
    int64_t                       mask_shape[]{ S, S }, mask_strides[]{ reverse_mask_rows ? -S : S, 1 };
    std::array<std::vector<T>, 3> data;
    for (int operand = 0; operand < 3; ++operand) {
        data[operand].resize(B * H * S * D);
        for (size_t i = 0; i < data[operand].size(); ++i) {
            data[operand][i] = T(float(int((i * 7 + operand * 3) % 23) - 11) * .05f);
        }
    }
    std::vector<T> output(B * H * S * D + 2, T(-999)), masks(S * S);
    for (int64_t q = 0; q < S; ++q) {
        for (int64_t k = 0; k < S; ++k) {
            masks[q * S + k] = T(-2048.f + float((q + k) % 3));
        }
    }
    T                       scalar = T(2048);
    std::array<DLTensor, 5> inputs;
    for (int i = 0; i < 3; ++i) {
        inputs[i] = ::spacemit::core::MakeTensor(nullptr, Dtype<T>(), 4, shape, strides);
    }
    inputs[3]       = ::spacemit::core::MakeTensor(nullptr, Dtype<T>(), 0, nullptr, nullptr);
    inputs[4]       = ::spacemit::core::MakeTensor(nullptr, Dtype<T>(), 2, mask_shape, mask_strides);
    DLTensor result = ::spacemit::core::MakeTensor(nullptr, Dtype<T>(), 4, shape, strides);
    Owner    owner(capacity);
    ASSERT_EQ(whole::SwinAttentionPrepare(&owner.runtime, 0, inputs.data(), 5, &result, 1,
                                          "q_num_heads=2;q_scale=0.75;k_scale=1.25;v_scale=-0.5;qk_scale=0.25"),
              0);
    const auto & site = *static_cast<workspace::Site<attention::AttentionContext> *>(owner.slot);
    if (capacity) {
        ASSERT_GT(attention::PlanAttention(site.context, site.context.kernels->mb, site.worker_bytes).rows, 0)
            << Inventory(site.context);
        EXPECT_EQ(reinterpret_cast<uintptr_t>(workspace::Worker(site, 0).data) % workspace::kAlignment, 0u);
        EXPECT_LE(site.scratch_offset + site.worker_bytes * capacity, site.allocation_bytes);
    }
    for (int i = 0; i < 3; ++i) {
        inputs[i].data = data[i].data();
    }
    inputs[3].data                 = &scalar;
    inputs[4].data                 = masks.data() + (reverse_mask_rows ? (S - 1) * S : 0);
    result.data                    = output.data() + 1;
    const auto         original    = data;
    const int          allocations = owner.allocations, frees = owner.frees;
    constexpr uint32_t workers = 3;
    {
        spert::Stream stream(spert::default_backend(), workers);
        ASSERT_TRUE(stream.valid());
        for (bool public_wrapper : { true, false }) {
            SCOPED_TRACE(public_wrapper ? "public wrapper with actual worker TCM" : "private executor without TCM");
            std::fill(output.begin(), output.end(), T(-999));
            if (public_wrapper) {
                ASSERT_TRUE(LaunchWorkers(stream, workers, [&](spert::Context * worker) {
                    whole::SwinAttentionForward(worker, owner.slot, inputs.data(), 5, &result, 1);
                }));
            } else {
                // Each launch activates only one row owner. A neighbour's slice must
                // remain untouched; concurrent legitimate writes cannot mask a spill.
                for (uint32_t id = 0; id < workers; ++id) {
                    std::vector<uint8_t> other;
                    if (capacity && id + 1 < workers) {
                        const auto view = workspace::Worker(site, id + 1);
                        other.assign(static_cast<uint8_t *>(view.data), static_cast<uint8_t *>(view.data) + view.size);
                    }
                    ASSERT_TRUE(LaunchWorkers(stream, workers, [&](spert::Context * worker) {
                        if (worker->program_id(0) != id) {
                            return;
                        }
                        attention::ExecuteAttention(site.context, inputs.data(), 5, &result, 1, id, workers, {},
                                                    workspace::Worker(site, id), true);
                    }));
                    if (!other.empty()) {
                        EXPECT_EQ(std::memcmp(workspace::Worker(site, id + 1).data, other.data(), other.size()), 0)
                            << "a worker must not modify the next worker's scratch slice";
                    }
                }
            }
            EXPECT_EQ(owner.allocations, allocations);
            EXPECT_EQ(owner.frees, frees);
            EXPECT_EQ(data, original);
            EXPECT_EQ(float(output.front()), -999);
            EXPECT_EQ(float(output.back()), -999);
            for (int64_t head = 0; head < B * H; ++head) {
                for (int64_t q = 0; q < S; ++q) {
                    const int64_t        mask_row = reverse_mask_rows ? S - 1 - q : q;
                    std::array<float, S> scores{};
                    float                maximum = -INFINITY;
                    for (int64_t k = 0; k < S; ++k) {
                        float dot = 0;
                        for (int64_t d = 0; d < D; ++d) {
                            dot += float(T(float(data[0][(head * S + q) * D + d]) * float(T(.75f)))) *
                                   float(T(float(data[1][(head * S + k) * D + d]) * float(T(1.25f))));
                        }
                        T score   = T(float(T(dot)) * float(T(.25f)));
                        score     = T(float(score) + float(scalar));
                        score     = T(float(score) + float(masks[mask_row * S + k]));
                        scores[k] = float(score);
                        maximum   = std::max(maximum, scores[k]);
                    }
                    float sum = 0;
                    for (auto & score : scores) {
                        score = std::exp(score - maximum);
                        sum += score;
                    }
                    for (int64_t d = 0; d < D; ++d) {
                        float value = 0;
                        for (int64_t k = 0; k < S; ++k) {
                            value += float(T(scores[k] / sum)) *
                                     float(T(float(data[2][(head * S + k) * D + d]) * float(T(-.5f))));
                        }
                        EXPECT_NEAR(float(output[1 + (head * S + q) * D + d]), float(T(value)),
                                    sizeof(T) == 2 ? .002f : 2e-4f);
                    }
                }
            }
        }
    }
    if (capacity) {
        GTEST_FLAG_SET(death_test_style, "threadsafe");
        spert::detail::Tile tile{};
        EXPECT_DEATH(
            whole::SwinAttentionForward(Worker(tile, 0, capacity + 1), owner.slot, inputs.data(), 5, &result, 1),
            "prepared capacity");
    }
}

TEST(SharedAttentionWorkspace, NoTcmPackedWorkersRetainOrderedMaskAndScaleBoundaries) {
    CheckAttention<float>(3);
    CheckAttention<_Float16>(3);
}

TEST(SharedAttentionWorkspace, ConsecutiveQueriesReadMaskRowsInReverseStorageOrder) {
    CheckAttention<float>(3, true);
    CheckAttention<_Float16>(3, true);
}

TEST(SharedAttentionWorkspace, UnspecifiedWorkerCapacityRetainsLegacyReference) {
    CheckAttention<float>(0);
}

TEST(SharedAttentionWorkspace, FailedGrowthPreservesPublishedMetadataAndSuccessfulGrowthReleasesOldBlock) {
    int64_t  shape[]{ 1, 1, 17, 8 }, strides[]{ 17 * 8, 17 * 8, 8, 1 };
    DLTensor view = ::spacemit::core::MakeTensor(nullptr, ::spacemit::core::dtype::kFloat32, 4, shape, strides),
             inputs[]{ view, view, view };
    Owner owner(2);
    auto  prepare = [&] {
        return whole::AttentionPrepare(&owner.runtime, 0, inputs, 3, &view, 1, "q_num_heads=1");
    };
    ASSERT_EQ(prepare(), 0);
    void * old = owner.slot;
    shape[2]   = 129;
    strides[0] = strides[1] = 129 * 8;
    owner.fail              = true;
    EXPECT_EQ(prepare(), -2);
    EXPECT_EQ(owner.slot, old);
    EXPECT_EQ(static_cast<workspace::Site<attention::AttentionContext> *>(old)->context.sequence, 17);
    EXPECT_EQ(owner.frees, 0);
    owner.fail = false;
    ASSERT_EQ(prepare(), 0);
    EXPECT_NE(owner.slot, old);
    EXPECT_EQ(owner.frees, 1);
    EXPECT_EQ(owner.blocks.size(), 1u);
    old        = owner.slot;
    shape[2]   = 1;
    strides[0] = strides[1] = 8;
    ASSERT_EQ(prepare(), 0);
    EXPECT_EQ(owner.slot, old);
    EXPECT_EQ(owner.frees, 1);
    shape[3] = 0;
    EXPECT_EQ(prepare(), -1);
    EXPECT_EQ(owner.slot, old);
    EXPECT_EQ(static_cast<workspace::Site<attention::AttentionContext> *>(old)->context.sequence, 1);
}

TEST(SharedRotaryWorkspace, PlannerUsesBoundedMultipleRowsAndAllCachePlanes) {
    int64_t  shape[]{ 2, 2, 19, 64 }, strides[]{ 2 * 19 * 64, 19 * 64, 64, 1 };
    int64_t  cache_shape[]{ 2, 19, 32 }, cache_strides[]{ 19 * 32, 32, 1 };
    DLTensor data  = ::spacemit::core::MakeTensor(nullptr, ::spacemit::core::dtype::kFloat16, 4, shape, strides);
    DLTensor cache = ::spacemit::core::MakeTensor(nullptr, ::spacemit::core::dtype::kFloat16, 3, cache_shape,
                                                  cache_strides),
             inputs[]{ data, cache, cache };
    rotary::RotaryContext context{};
    ASSERT_EQ(rotary::Configure(inputs, 3, &data, 1, { 2, 1, 0 }, &context), nullptr);
    const auto dense = rotary::PlanWorkspace(context, 13);
    EXPECT_EQ(dense.rows, 13);
    EXPECT_EQ(dense.bytes, 5 * dense.plane_bytes);
    const auto limited = rotary::PlanWorkspace(context, 13, dense.bytes / 2);
    EXPECT_GT(limited.rows, 1);
    EXPECT_LT(limited.rows, dense.rows);
    EXPECT_EQ(rotary::PlanWorkspace(context, 13, 1).rows, 0);
    EXPECT_GT(rotary::WorkspaceBytes(context, 13, 1), 0u) << "preferred budget retains one complete row";
    cache_strides[1] += 8;
    cache_strides[0] = 19 * cache_strides[1];
    ASSERT_EQ(rotary::Configure(inputs, 3, &data, 1, { 2, 1, 0 }, &context), nullptr);
    const auto gathered = rotary::PlanWorkspace(context, 13);
    EXPECT_EQ(gathered.rows, 13);
    EXPECT_EQ(gathered.bytes, 7 * gathered.plane_bytes);
}

template <typename T> void CheckRotaryExternal(uint32_t capacity) {
    constexpr int64_t B = 2, H = 2, S = 7, D = 12, R = 8;
    int64_t           shape[]{ B, H, S, D }, strides[]{ H * S * D, S * D, D, 1 };
    int64_t           cache_shape[]{ B, S, R / 2 }, cache_strides[]{ S * 8, 8, 1 };
    std::vector<T>    x(B * H * S * D), cos(B * S * 8, T(-999)), sin(cos), y(x.size() + 2, T(-999));
    for (size_t i = 0; i < x.size(); ++i) {
        x[i] = T(float(int(i % 37) - 18) * .125f);
    }
    for (int64_t b = 0; b < B; ++b) {
        for (int64_t s = 0; s < S; ++s) {
            for (int64_t p = 0; p < R / 2; ++p) {
                cos[(b * S + s) * 8 + p] = T(std::cos(float((b * S + s) * R + p) * .03f));
                sin[(b * S + s) * 8 + p] = T(std::sin(float((b * S + s) * R + p) * .03f));
            }
        }
    }
    DLTensor inputs[]{ ::spacemit::core::MakeTensor(nullptr, Dtype<T>(), 4, shape, strides),
                       ::spacemit::core::MakeTensor(nullptr, Dtype<T>(), 3, cache_shape, cache_strides),
                       ::spacemit::core::MakeTensor(nullptr, Dtype<T>(), 3, cache_shape, cache_strides) };
    DLTensor output = ::spacemit::core::MakeTensor(nullptr, Dtype<T>(), 4, shape, strides);
    Owner    owner(capacity);
    ASSERT_EQ(whole::RotaryEmbeddingPrepare(&owner.runtime, 0, inputs, 3, &output, 1,
                                            "num_heads=2;interleaved=1;rotary_embedding_dim=8"),
              0);
    const auto & site = *static_cast<workspace::Site<rotary::RotaryContext> *>(owner.slot);
    ASSERT_TRUE(site.context.kernels->multiply);
    ASSERT_TRUE(site.context.kernels->add);
    ASSERT_TRUE(site.context.kernels->subtract);
    ASSERT_TRUE(site.context.kernels->permute);
    if (capacity) {
        EXPECT_GT(rotary::PlanWorkspace(site.context, S, site.worker_bytes).rows, 1);
    }
    inputs[0].data                 = x.data();
    inputs[1].data                 = cos.data();
    inputs[2].data                 = sin.data();
    output.data                    = y.data() + 1;
    const int          allocations = owner.allocations, frees = owner.frees;
    constexpr uint32_t workers = 3;
    spert::Stream      stream(spert::default_backend(), workers);
    ASSERT_TRUE(stream.valid());
    for (bool public_wrapper : { true, false }) {
        SCOPED_TRACE(public_wrapper ? "public wrapper with actual worker TCM" : "private executor without TCM");
        std::fill(y.begin(), y.end(), T(-999));
        ASSERT_TRUE(LaunchWorkers(stream, workers, [&](spert::Context * worker) {
            if (public_wrapper) {
                whole::RotaryEmbeddingForward(worker, owner.slot, inputs, 3, &output, 1);
            } else {
                const int64_t total = B * H * S, id = worker->program_id(0);
                const int64_t quotient = total / workers, remainder = total % workers;
                const int64_t begin = id * quotient + std::min(id, remainder);
                const int64_t end   = begin + quotient + (id < remainder);
                DLTensor *    views[]{ &inputs[0], &inputs[1], &inputs[2] };
                rotary::ExecuteRows(site.context, views, output, begin, end, workspace::Worker(site, id));
            }
        }));
        EXPECT_EQ(owner.allocations, allocations);
        EXPECT_EQ(owner.frees, frees);
        for (int64_t b = 0; b < B; ++b) {
            for (int64_t h = 0; h < H; ++h) {
                for (int64_t s = 0; s < S; ++s) {
                    const auto offset = ((b * H + h) * S + s) * D;
                    for (int64_t p = 0; p < R / 2; ++p) {
                        const float    c = float(cos[(b * S + s) * 8 + p]), t = float(sin[(b * S + s) * 8 + p]);
                        volatile float ac = float(T(float(x[offset + 2 * p]) * c));
                        volatile float zs = float(T(float(x[offset + 2 * p + 1]) * t));
                        volatile float zc = float(T(float(x[offset + 2 * p + 1]) * c));
                        volatile float as = float(T(float(x[offset + 2 * p]) * t));
                        EXPECT_FLOAT_EQ(float(y[1 + offset + 2 * p]), float(T(ac - zs)));
                        EXPECT_FLOAT_EQ(float(y[1 + offset + 2 * p + 1]), float(T(zc + as)));
                    }
                    for (int64_t d = R; d < D; ++d) {
                        EXPECT_FLOAT_EQ(y[1 + offset + d], x[offset + d]);
                    }
                }
            }
        }
        EXPECT_EQ(y.front(), -999);
        EXPECT_EQ(y.back(), -999);
    }
}

TEST(SharedRotaryWorkspace, NoTcmExternalChunksRespectCachePitchHeadsAndSuffix) {
    CheckRotaryExternal<float>(3);
    CheckRotaryExternal<_Float16>(3);
}

TEST(SharedRotaryWorkspace, UnspecifiedWorkerCapacityRetainsLegacyScalar) {
    CheckRotaryExternal<_Float16>(0);
}

}  // namespace
