// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/impl/spine_compute_conv_mmt4d_schedule.h"
#include "backend/default/impl/spine_compute_dense_analysis.h"
#include "backend/default/impl/spine_compute_dense_schedule.h"
#include "core/core.h"
#include "pir_item_fixture.h"
#include "spacemit_ep_core.h"
#include <algorithm>
#include <cstring>
#include <gtest/gtest.h>
#include <vector>

namespace {

TEST(SharedGridSampleWorkspace, DefaultAccumulatesHalfInputsWithZeroWorkspace) {
    namespace impl = spacemit::operator_impl;
    using Half     = _spe_fp16_;

    const auto dtype = spacemit::core::dtype::kFloat16;
    int64_t    x_shape[]{ 1, 1, 2, 2 }, grid_shape[]{ 1, 1, 1, 2 }, y_shape[]{ 1, 1, 1, 1 };
    Half x[]{ Half(2048.f), Half(1.f), Half(-2048.f), Half(3.f) }, grid[]{ Half(0.f), Half(0.f) }, y[]{ Half(-1.f) };
    auto image       = spacemit::core::MakeTensor(x, dtype, 4, x_shape);
    auto coordinates = spacemit::core::MakeTensor(grid, dtype, 4, grid_shape);
    auto output      = spacemit::core::MakeTensor(y, dtype, 4, y_shape);
    spacemit::test::PirItems  ops;
    auto                      item = ops.Wire("pd_op.grid_sample", { &image, &coordinates }, { &output });
    impl::NativeKernelOptions options;
    item->KernelDispatch(options);
    ASSERT_EQ(item->WorkspaceBytes(), 0u);
    // Four equally weighted taps sum to one in FP32; rounding each tap sum to FP16 loses 0.25.
    item->Predict(0, 1, nullptr, nullptr);
    EXPECT_EQ(static_cast<float>(y[0]), 1.f);
}

TEST(SharedAttentionWorkspace, DefaultBorrowsPlannedScratchWithoutAWorkerContext) {
    namespace impl = spacemit::operator_impl;
    const spacemit::core::SpineDims shape{ 1, 1, 9, 4 };
    int64_t                         dims[]{ 1, 1, 9, 4 }, strides[]{ 36, 36, 4, 1 };
    std::vector<float>              q(36, 0), k(q), v(36), y(36, -999);
    for (size_t i = 0; i < v.size(); ++i) {
        v[i] = float(i);
    }
    DLTensor views[]{ ::spacemit::core::MakeTensor(q.data(), ::spacemit::core::dtype::kFloat32, 4, dims, strides),
                      ::spacemit::core::MakeTensor(k.data(), ::spacemit::core::dtype::kFloat32, 4, dims, strides),
                      ::spacemit::core::MakeTensor(v.data(), ::spacemit::core::dtype::kFloat32, 4, dims, strides),
                      ::spacemit::core::MakeTensor(y.data(), ::spacemit::core::dtype::kFloat32, 4, dims, strides) };
    spacemit::test::PirItems ops;
    const pir::AttributeMap  attrs{
         { "q_num_heads", ops.builder.int64_attr(1) }
    };
    auto item = ops.Wire("pd_op.attention", { &views[0], &views[1], &views[2] }, { &views[3] }, {}, attrs);
    impl::NativeKernelOptions options;
    options.workers     = 3;
    options.vector_bits = 128;
    const impl::SpineTensorInfo              spec{ ::spacemit::core::dtype::kFloat32, shape };
    const std::vector<impl::SpineTensorInfo> specs{ spec, spec, spec };
    auto                                     dispatch = impl::CreateAttentionDispatch(*item, specs, spec, options);
    dispatch->ReDispatch(*item, specs, spec, options);
    ASSERT_GT(dispatch->WorkspaceBytes(), 0u);
    auto * scratch = static_cast<uint8_t *>(spert::Alloc(dispatch->WorkspaceBytes() + 128));
    ASSERT_NE(scratch, nullptr);
    std::memset(scratch, 0xa5, dispatch->WorkspaceBytes() + 128);
    for (int id = 0; id < 3; ++id) {
        dispatch->Run(item->GetInputs(), item->GetOutputs(), scratch + 64, id, 3, nullptr);
    }
    for (size_t i = 0; i < y.size(); ++i) {
        EXPECT_NEAR(y[i], 16.f + float(i % 4), 2e-5);
    }
    EXPECT_TRUE(std::all_of(scratch, scratch + 64, [](auto v) { return v == 0xa5; }));
    EXPECT_TRUE(std::all_of(scratch + 64 + dispatch->WorkspaceBytes(), scratch + 128 + dispatch->WorkspaceBytes(),
                            [](auto v) { return v == 0xa5; }));
    spert::Free(scratch);
}

TEST(DenseSchedule, SelectsTargetAwareSchedulesAcrossK3K1AndK3X100) {
    namespace detail              = spacemit::operator_impl::detail;
    constexpr int64_t kK3TcmBytes = 384 * 1024;
    constexpr int64_t mb = 16, nb = 32, kb = 32;
    auto              analyze_k3 = [&](int64_t m, int64_t n, int64_t k, int64_t threads, bool allow_shared_a,
                          bool allow_2d_grid = true, bool with_im2col = false) {
        const int64_t k_aligned = detail::Multiply(detail::CeilDivide(k, kb), kb);
        auto          a_size    = [=](int64_t mt, int64_t) {
            return detail::Align(mt * k_aligned);
        };
        auto b_size = [=](int64_t nt, int64_t) {
            return detail::Align(detail::CeilDivide(nt, nb) * nb * k_aligned);
        };
        auto meta = [=](int64_t, int64_t) {
            return detail::Align(n * 12);
        };
        detail::DenseAnalysisOptions opts;
        opts.element_bytes         = 1;
        opts.ops_per_mnk           = 2.0;
        opts.allow_shared_packed_a = allow_shared_a;
        opts.allow_2d_grid         = allow_2d_grid;
        opts.with_im2col           = with_im2col;
        detail::MatMulTileAnalysis analysis(m, n, k_aligned, threads, a_size, b_size, kK3TcmBytes,
                                                         SpineCoreArchID::CoreArchA100, meta, {}, opts);
        detail::MatMulTileConfig   cfg{ mb, nb, kb, 1, 1 };
        analysis.BestTileConfig(cfg);
        return cfg;
    };

    const auto qkv = analyze_k3(128, 896, 896, 8, /*allow_shared_a=*/true);
    EXPECT_EQ(qkv.m_thread * qkv.n_thread, 8);
    EXPECT_GE(qkv.n_thread, 4);

    const auto fc1 = analyze_k3(128, 3584, 896, 8, /*allow_shared_a=*/true);
    EXPECT_EQ(fc1.m_thread, 1);
    EXPECT_EQ(fc1.n_thread, 8);

    const auto fc2 = analyze_k3(128, 896, 3584, 8, /*allow_shared_a=*/true);
    EXPECT_EQ(fc2.m_thread * fc2.n_thread, 8);
    EXPECT_GE(fc2.n_thread, 4);

    const auto large_fc2 = analyze_k3(65, 2048, 8192, 8, /*allow_shared_a=*/true);
    EXPECT_EQ(large_fc2.m_thread, 1);
    EXPECT_EQ(large_fc2.n_thread, 8);

    const auto conv_big_m = analyze_k3(3136, 256, 64, 8, /*allow_shared_a=*/false, /*allow_2d_grid=*/false);
    EXPECT_EQ(conv_big_m.m_thread, 8);
    EXPECT_EQ(conv_big_m.n_thread, 1);

    const auto conv_im2col_1d =
        analyze_k3(4096, 128, 1152, 8, /*allow_shared_a=*/false, /*allow_2d_grid=*/false, /*with_im2col=*/true);
    EXPECT_EQ(conv_im2col_1d.m_thread, 8);
    EXPECT_EQ(conv_im2col_1d.n_thread, 1);

    // K1 (CoreArchA60, 128 KB TCM, 6 GB/s DDR, 25 GB/s TCM): physical-time Roofline
    // naturally keeps DirectConv A+B resident inside 128 KB TCM and avoids N-split
    // duplicate A packing on large K layers.
    auto analyze_k1_direct_conv = [&](int64_t oh, int64_t ow, int64_t sh, int64_t sw, int64_t ic, int64_t oc,
                                      int64_t threads) {
        constexpr int64_t kTcmK1 = 128 * 1024;
        constexpr int64_t kMb = 8, kNb = 16, kKb = 8;
        const int64_t     kc    = detail::CeilDivide(ic, kKb);
        const int64_t     width = detail::CeilDivide(ow * sw, kMb) * kMb;
        auto              a_sz  = [=](int64_t mt, int64_t) {
            return detail::Align(((mt - 1) * sh + 3) * width * kc * kKb) + 64;
        };
        auto b_sz = [=](int64_t nt, int64_t) {
            return detail::Align(detail::CeilDivide(nt, kNb) * kNb * kc * kKb * 9);
        };
        auto meta = [=](int64_t, int64_t) {
            return detail::Align(oc * 12);
        };
        detail::DenseAnalysisOptions opts;
        opts.element_bytes       = 1;
        opts.ops_per_mnk         = 2.0 * static_cast<double>(ow) * 9.0;
        opts.b_reuse_per_m_block = detail::CeilDivide(ow, kMb);
        detail::MatMulTileAnalysis analysis(oh, oc, kc * kKb, threads, a_sz, b_sz, kTcmK1, SpineCoreArchID::CoreArchA60,
                                            meta, {}, opts);
        detail::MatMulTileConfig   cfg{ 1, kNb, kKb, 1, 1 };
        analysis.BestTileConfig(cfg);
        return cfg;
    };
    const auto k1_conv2d2 = analyze_k1_direct_conv(32, 25, 2, 2, 480, 480, 4);
    EXPECT_EQ(k1_conv2d2.m_thread, 4);
    EXPECT_EQ(k1_conv2d2.n_thread, 1);

    const auto k1_rn50_l3    = analyze_k1_direct_conv(14, 14, 2, 2, 256, 256, 4);
    const auto k1_rn50_place = detail::PlaceDenseStorage(
        detail::Align(((k1_rn50_l3.m_tile - 1) * 2 + 3) * 32 * 256) + 64, detail::Align(k1_rn50_l3.n_tile * 256 * 9),
        detail::Align(256 * 12), 128 * 1024, SpineCoreArchID::CoreArchA60);
    EXPECT_GE(k1_rn50_place.a_offset, 0);
    EXPECT_GE(k1_rn50_place.b_offset, 0);
    EXPECT_TRUE(k1_rn50_place.has_hardware_tcm);

    // K1 general-purpose core (CoreArchX60) has no dedicated hardware TCM.
    const auto x60_place =
        detail::PlaceDenseStorage(64 * 1024, 64 * 1024, 4096, 128 * 1024, SpineCoreArchID::CoreArchX60);
    EXPECT_FALSE(x60_place.has_hardware_tcm);
    EXPECT_EQ(x60_place.b_offset, -1);
    EXPECT_EQ(x60_place.a_offset, 0);

    // K3-X100 (CoreArchX100, 384 KB cacheable scratch, 64 KB private L1D,
    // 4 MB shared L2, has_hardware_tcm=false) skips redundant weight copies into
    // cacheable scratch and bounds B tiles to its 64 KB private L1D (or 1 panel).
    {
        const auto x100_place =
            detail::PlaceDenseStorage(64 * 1024, 64 * 1024, 4096, 384 * 1024, SpineCoreArchID::CoreArchX100);
        EXPECT_FALSE(x100_place.has_hardware_tcm);
        EXPECT_EQ(x100_place.b_offset, -1);
        EXPECT_EQ(x100_place.a_offset, 0);

        // MatMul where one B panel (16 * 7680 = 120 KB) exceeds 64 KB L1D:
        // stays at single-panel B tile (120 KB) instead of streaming multi-panel B.
        constexpr int64_t kMb = 8, kNb = 16, kKb = 8;
        auto              a_sz = [](int64_t mt, int64_t k) {
            return detail::Align(mt * k);
        };
        auto b_sz = [](int64_t nt, int64_t k) {
            return detail::Align(detail::CeilDivide(nt, kNb) * kNb * k);
        };
        auto meta = [](int64_t, int64_t) {
            return detail::Align(896 * 12);
        };
        detail::DenseAnalysisOptions opts;
        opts.element_bytes         = 1;
        opts.ops_per_mnk           = 2.0;
        opts.allow_shared_packed_a = true;
        opts.allow_2d_grid         = true;
        detail::MatMulTileAnalysis analysis(25, 896, 7680, 4, a_sz, b_sz, 384 * 1024, SpineCoreArchID::CoreArchX100,
                                            meta, {}, opts);
        detail::MatMulTileConfig   cfg{ kMb, kNb, kKb, 1, 1 };
        analysis.BestTileConfig(cfg);
        EXPECT_EQ(cfg.m_thread * cfg.n_thread, 4);
        EXPECT_LE(b_sz(cfg.n_tile, 7680), 128 * 1024);

        // DirectConv2D (20x20 s1 128->128) where each B panel is 18 KB:
        // keeps B tile within 64 KB private L1D to avoid shared-L2 contention.
        auto conv_a_sz = [](int64_t mt, int64_t) {
            return detail::Align((mt + 2) * 24 * 128) + 4096;
        };
        auto conv_b_sz = [](int64_t nt, int64_t) {
            return detail::Align(detail::CeilDivide(nt, kNb) * kNb * 128 * 9);
        };
        detail::DenseAnalysisOptions conv_opts;
        conv_opts.element_bytes       = 1;
        conv_opts.ops_per_mnk         = 2.0 * 20.0 * 9.0;
        conv_opts.b_reuse_per_m_block = detail::CeilDivide(20, kMb);
        detail::MatMulTileAnalysis conv_analysis(20, 128, 128, 4, conv_a_sz, conv_b_sz, 384 * 1024,
                                                 SpineCoreArchID::CoreArchX100, meta, {}, conv_opts);
        detail::MatMulTileConfig   conv_cfg{ 1, kNb, kKb, 1, 1 };
        conv_analysis.BestTileConfig(conv_cfg);
        EXPECT_LE(conv_b_sz(conv_cfg.n_tile, 128), 64 * 1024);
    }
}

TEST(DenseSchedule, TwoDimensionalWorkerRangePartitionsWithoutOverlapAndIdlesExcessWorkers) {
    namespace detail = spacemit::operator_impl::detail;
    detail::DenseSchedule sched;
    sched.m            = 128;
    sched.n            = 896;
    sched.groups       = 1;
    sched.workers      = 8;
    sched.group_teams  = 1;
    sched.team_workers = 8;
    sched.mb           = 16;
    sched.nb           = 32;
    sched.m_tile       = 32;
    sched.n_tile       = 128;
    sched.m_threads    = 2;
    sched.n_threads    = 4;

    std::vector<int> covered(static_cast<size_t>(sched.m * sched.n), 0);
    for (int64_t w = 0; w < sched.workers; ++w) {
        const auto r = detail::GetDenseWorkerRange(sched, w);
        ASSERT_EQ(r.group_begin, 0);
        // Neighboring workers in the same 4-core cluster share N slices.
        if (w % 2 == 0) {
            const auto sibling = detail::GetDenseWorkerRange(sched, w + 1);
            EXPECT_EQ(r.n_begin, sibling.n_begin);
            EXPECT_EQ(r.n_end, sibling.n_end);
        }
        for (int64_t m = r.m_begin; m < r.m_end; ++m) {
            for (int64_t n = r.n_begin; n < r.n_end; ++n) {
                ++covered[static_cast<size_t>(m * sched.n + n)];
            }
        }
    }
    EXPECT_TRUE(std::all_of(covered.begin(), covered.end(), [](int c) { return c == 1; }));

    // Partial grid (2x3 = 6 active workers out of 8): workers 6 and 7 must be idle.
    sched.m         = 32;
    sched.n         = 96;
    sched.m_threads = 2;
    sched.n_threads = 3;
    std::vector<int> partial(static_cast<size_t>(sched.m * sched.n), 0);
    for (int64_t w = 0; w < 8; ++w) {
        const auto r = detail::GetDenseWorkerRange(sched, w);
        if (w >= 6) {
            EXPECT_EQ(r.group_begin, sched.groups);
            continue;
        }
        ASSERT_EQ(r.group_begin, 0);
        for (int64_t m = r.m_begin; m < r.m_end; ++m) {
            for (int64_t n = r.n_begin; n < r.n_end; ++n) {
                ++partial[static_cast<size_t>(m * sched.n + n)];
            }
        }
    }
    EXPECT_TRUE(std::all_of(partial.begin(), partial.end(), [](int c) { return c == 1; }));
}

TEST(DenseSchedule, PlaceDenseStorageAllowsResidentAWhenBExceedsCapacity) {
    namespace detail = spacemit::operator_impl::detail;
    const auto layout =
        detail::PlaceDenseStorage(/*a_bytes=*/128 * 1024, /*b_bytes=*/256 * 1024,
                                  /*bias_bytes=*/24 * 1024, /*capacity=*/256 * 1024, SpineCoreArchID::CoreArchA100);
    EXPECT_TRUE(layout.has_hardware_tcm);
    EXPECT_EQ(layout.b_offset, -1);
    EXPECT_EQ(layout.a_offset, 0);
    EXPECT_GE(layout.bias_offset, 128 * 1024);

    // Zero capacity leaves all buffers spilled; negative sizes/capacity reject cleanly.
    const auto zero_cap = detail::PlaceDenseStorage(64, 64, 64, 0, SpineCoreArchID::CoreArchA100);
    EXPECT_EQ(zero_cap.a_offset, -1);
    EXPECT_EQ(zero_cap.b_offset, -1);
    EXPECT_EQ(zero_cap.bias_offset, -1);
    EXPECT_THROW(detail::PlaceDenseStorage(-1, 64, 0, 1024, SpineCoreArchID::CoreArchA100), std::invalid_argument);
    EXPECT_THROW(detail::PlaceDenseStorage(64, 64, 0, -1, SpineCoreArchID::CoreArchA100), std::invalid_argument);
}

TEST(DenseSchedule, BoundedSearchAndOptionContractsAcrossEdgeCases) {
    namespace detail   = spacemit::operator_impl::detail;
    // Small-K, large-M/N layer must stay strictly O(log(limit/step)) without blowing up.
    int64_t size_evals = 0;
    auto    a_size     = [&](int64_t mt, int64_t k) {
        ++size_evals;
        return detail::Align(mt * k);
    };
    auto b_size = [&](int64_t nt, int64_t k) {
        ++size_evals;
        return detail::Align(detail::CeilDivide(nt, 32) * 32 * k);
    };
    auto meta = [](int64_t, int64_t) {
        return detail::Align(4096 * 12);
    };
    detail::DenseAnalysisOptions opts;
    opts.element_bytes = 1;
    opts.allow_2d_grid = true;
    opts.allow_nm      = false;
    detail::MatMulTileAnalysis large_small_k(65536, 4096, 16, 8, a_size, b_size, 384 * 1024,
                                             SpineCoreArchID::CoreArchA100, meta, {}, opts);
    detail::MatMulTileConfig   cfg{ 16, 32, 16, 1, 1 };
    large_small_k.BestTileConfig(cfg);
    EXPECT_FALSE(cfg.prefer_nm);
    EXPECT_LT(size_evals, 50000);

    // Boundary/zero inputs and tcm_size == 0 must return valid fallback config without UB.
    {
        detail::MatMulTileAnalysis zero_m(0, 128, 64, 4, a_size, b_size, 384 * 1024, SpineCoreArchID::CoreArchNone,
                                          meta, {}, opts);
        detail::MatMulTileConfig   zcfg{ 16, 32, 16, 1, 1 };
        zero_m.BestTileConfig(zcfg);
        EXPECT_EQ(zcfg.m_thread, 1);
        EXPECT_EQ(zcfg.n_thread, 4);
        EXPECT_FALSE(zcfg.prefer_nm);
    }
    {
        auto custom_profile             = ::spacemit::core::kK1HardwareProfile;
        custom_profile.has_hardware_tcm = false;
        detail::DenseAnalysisOptions no_tcm;
        no_tcm.profile = &custom_profile;
        detail::MatMulTileAnalysis zero_tcm(64, 128, 64, 4, a_size, b_size, 0, SpineCoreArchID::CoreArchA60, meta, {},
                                            no_tcm);
        detail::MatMulTileConfig   tcfg{ 8, 16, 8, 1, 1 };
        zero_tcm.BestTileConfig(tcfg);
        EXPECT_GE(tcfg.m_tile, 8);
        EXPECT_GE(tcfg.n_tile, 16);
    }

    // Active-N == 1 (n <= nb) must not allocate shared_a or trigger OutLoop im2col,
    // and allow_a_cache == false must keep a_cache_bytes == 0.
    spacemit::operator_impl::ConvKernelConfig kcfg;
    kcfg.mb = 16;
    kcfg.nb = 32;
    kcfg.kb = 16;
    spacemit::operator_impl::NativeKernelOptions kopts;
    kopts.workers          = 8;
    kopts.shared_mem_bytes = 384 * 1024;
    SpineArchInfoDef k3_arch{ 0 };
    k3_arch.fields.core_arch_id = SpineCoreArchID::CoreArchA100;
    kopts.arch                  = k3_arch.value;

    const auto narrow_n = detail::MakeDenseSchedule(
        128, 16, 256, /*groups=*/1, /*element_bytes=*/1, [](int64_t, int64_t) { return int64_t{ 256 }; },
        /*with_im2col=*/false, kcfg, kopts, /*allow_shared_packed_a=*/true, /*allow_a_cache=*/false);
    EXPECT_EQ(narrow_n.shared_a_bytes, 0);
    EXPECT_EQ(narrow_n.a_cache_bytes, 0);

    const auto multi_group = detail::MakeDenseSchedule(
        128, 256, 256, /*groups=*/2, /*element_bytes=*/1, [](int64_t, int64_t) { return int64_t{ 256 }; },
        /*with_im2col=*/false, kcfg, kopts, /*allow_shared_packed_a=*/true, /*allow_a_cache=*/false);
    EXPECT_EQ(multi_group.shared_a_bytes, 0);
    EXPECT_EQ(multi_group.a_cache_bytes, 0);

    detail::DenseSchedule im2col_narrow;
    im2col_narrow.m         = 128;
    im2col_narrow.n         = 16;
    im2col_narrow.nb        = 32;
    im2col_narrow.n_tile    = 32;
    im2col_narrow.n_threads = 8;
    EXPECT_EQ(detail::SelectConvIm2colPlacement(im2col_narrow, /*with_im2col=*/true),
              detail::ConvIm2colPlacement::InLoop);
}

TEST(DenseSchedule, ConvExpandSchedulePricesCompleteRowsAndAvoidsTileCollapse) {
    namespace detail = spacemit::operator_impl::detail;
    // SqueezeNet first Conv on K3 (CoreArchA100, 384 KB TCM, mb=32, nb=32, kb=16):
    // [1, 3, 224, 224] with k=3, s=2, p=0, oc=64 -> expanded k=4*(3*4)=48, output 111x111.
    spacemit::operator_impl::ConvKernelConfig kcfg;
    kcfg.mb = 32;
    kcfg.nb = 32;
    kcfg.kb = 16;

    auto make_k3_options = [](int64_t workers) {
        spacemit::operator_impl::NativeKernelOptions opts;
        opts.workers          = workers;
        opts.shared_mem_bytes = 384 * 1024;
        SpineArchInfoDef k3_arch{ 0 };
        k3_arch.fields.core_arch_id = SpineCoreArchID::CoreArchA100;
        opts.arch                   = k3_arch.value;
        return opts;
    };

    // t1: ceiling row pricing avoids collapsing m_tile to 1 row; multi-tile
    // execution snaps full tiles to row_step = 32 / gcd(111, 32) = 32 for the
    // zero-copy pack fast path while keeping A and B resident in TCM.
    const auto t1 = detail::MakeConvExpandSchedule(
        /*batch=*/1, /*output_height=*/111, /*output_width=*/111, /*n=*/64, /*k=*/48, /*bias_bytes=*/256,
        /*compact_output=*/true, /*compact_input_channels=*/true, kcfg, make_k3_options(1));
    EXPECT_EQ(t1.m_threads, 1);
    EXPECT_EQ(t1.n_threads, 1);
    EXPECT_GE(t1.m_tile, 32);
    EXPECT_EQ((t1.m_tile * 111) % kcfg.mb, 0);
    EXPECT_GE(t1.tcm.a_offset, 0);
    EXPECT_GE(t1.tcm.b_offset, 0);

    // t4: CeilDivide(111, 4) = 28 rows per worker; m_tile must be 28 (not floored
    // to 27) so workers 0..2 finish in a single tile without a 1-row tail split.
    const auto t4 = detail::MakeConvExpandSchedule(
        /*batch=*/1, /*output_height=*/111, /*output_width=*/111, /*n=*/64, /*k=*/48, /*bias_bytes=*/256,
        /*compact_output=*/true, /*compact_input_channels=*/true, kcfg, make_k3_options(4));
    EXPECT_EQ(t4.m_threads, 4);
    EXPECT_EQ(t4.n_threads, 1);
    EXPECT_EQ(t4.m_tile, 28);
    EXPECT_GE(t4.tcm.a_offset, 0);
    EXPECT_GE(t4.tcm.b_offset, 0);
    for (int64_t w = 0; w < 4; ++w) {
        const auto r = detail::GetDenseWorkerRange(t4, w);
        EXPECT_LE(r.m_end - r.m_begin, t4.m_tile);
    }

    // t8: clamped to per-worker row count CeilDivide(111, 8) = 14.
    const auto t8 = detail::MakeConvExpandSchedule(
        /*batch=*/1, /*output_height=*/111, /*output_width=*/111, /*n=*/64, /*k=*/48, /*bias_bytes=*/256,
        /*compact_output=*/true, /*compact_input_channels=*/true, kcfg, make_k3_options(8));
    EXPECT_EQ(t8.m_threads, 8);
    EXPECT_EQ(t8.n_threads, 1);
    EXPECT_EQ(t8.m_tile, 14);
    EXPECT_GE(t8.tcm.a_offset, 0);
    EXPECT_GE(t8.tcm.b_offset, 0);

    // Non-compact output forces single-row execution and recomputes a_bytes consistently.
    const auto non_compact = detail::MakeConvExpandSchedule(
        /*batch=*/1, /*output_height=*/111, /*output_width=*/111, /*n=*/64, /*k=*/48, /*bias_bytes=*/256,
        /*compact_output=*/false, /*compact_input_channels=*/true, kcfg, make_k3_options(1));
    EXPECT_EQ(non_compact.m_tile, 1);
    EXPECT_EQ(non_compact.a_bytes, detail::Align(detail::CeilDivide(111, kcfg.mb) * kcfg.mb * 48));
    EXPECT_GE(non_compact.tcm.a_offset, 0);

    // Multi-batch at t4: CeilDivide(222, 4) = 56 rows per worker; keeps single-tile
    // workers unsplit and stays within TCM capacity.
    const auto batch2 = detail::MakeConvExpandSchedule(
        /*batch=*/2, /*output_height=*/111, /*output_width=*/111, /*n=*/64, /*k=*/48, /*bias_bytes=*/256,
        /*compact_output=*/true, /*compact_input_channels=*/true, kcfg, make_k3_options(4));
    EXPECT_EQ(batch2.m_threads, 4);
    EXPECT_EQ(batch2.n_threads, 1);
    EXPECT_EQ(batch2.m_tile, 56);
    EXPECT_GE(batch2.tcm.a_offset, 0);
    EXPECT_GE(batch2.tcm.b_offset, 0);
}
}  // namespace
