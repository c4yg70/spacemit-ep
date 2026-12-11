// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <vector>

#include "spe_kernel_ext.h"

namespace {

namespace ext = mlir::speir::spekernel_ext;

template <typename T> float Tol() {
    return std::is_same_v<T, float> ? 1.0e-5f : 2.0e-2f;
}

template <typename T> void ExpectValNear(T actual, T expected, float tol, const char * tag, int64_t idx) {
    if constexpr (std::is_same_v<T, int8_t>) {
        EXPECT_EQ(actual, expected) << tag << " idx=" << idx;
    } else {
        const float a = static_cast<float>(actual);
        const float e = static_cast<float>(expected);
        if (std::isnan(e)) {
            EXPECT_TRUE(std::isnan(a)) << tag << " idx=" << idx;
        } else if (std::isinf(e)) {
            EXPECT_TRUE(std::isinf(a) && std::signbit(a) == std::signbit(e)) << tag << " idx=" << idx;
        } else {
            const float abs_tol = std::max(tol, std::fabs(e) * (std::is_same_v<T, float> ? 1.0e-5f : 5.0e-3f));
            EXPECT_NEAR(a, e, abs_tol) << tag << " idx=" << idx;
        }
    }
}

template <typename T, bool is_avg, bool is_nc> void TestSumAvg(int64_t c, int64_t n, bool use_clip) {
    const int64_t  outer    = is_nc ? n : c;
    const int64_t  inner    = is_nc ? c : n;
    const int64_t  pitch    = inner + 3;
    const int64_t  in_off   = 1;
    const int64_t  out_off  = 1;
    const T        sentinel = static_cast<T>(-77.0f);
    std::vector<T> input(in_off + outer * pitch, static_cast<T>(-99.0f));
    for (int64_t r = 0; r < outer; ++r) {
        for (int64_t col = 0; col < inner; ++col) {
            const float v                   = static_cast<float>(((r * 17 + col * 31) % 41) - 20) * 0.25f;
            input[in_off + r * pitch + col] = static_cast<T>(v);
        }
    }
    // Exercise NaN and +/-inf propagation on the first few outputs when n >= 3.
    if (n >= 3) {
        if constexpr (is_nc) {
            input[in_off + 0 * pitch + 0] = static_cast<T>(std::numeric_limits<float>::quiet_NaN());
            input[in_off + 1 * pitch + 0] = static_cast<T>(std::numeric_limits<float>::infinity());
            input[in_off + 2 * pitch + 0] = static_cast<T>(-std::numeric_limits<float>::infinity());
        } else {
            input[in_off + 0 * pitch + 0] = static_cast<T>(std::numeric_limits<float>::quiet_NaN());
            input[in_off + 0 * pitch + 1] = static_cast<T>(std::numeric_limits<float>::infinity());
            input[in_off + 0 * pitch + 2] = static_cast<T>(-std::numeric_limits<float>::infinity());
        }
    }

    mlir::speir::spekernel::spe_epilogue_params_t<float> clip{};
    clip.parameters.MinMaxClip.f_min_value = -1.5f;
    clip.parameters.MinMaxClip.f_max_value = 1.5f;
    void * epilogue                        = use_clip ? static_cast<void *>(&clip) : nullptr;

    std::vector<T> expected(n);
    for (int64_t ni = 0; ni < n; ++ni) {
        double acc = 0.0;
        for (int64_t ci = 0; ci < c; ++ci) {
            const int64_t idx = is_nc ? (in_off + ni * pitch + ci) : (in_off + ci * pitch + ni);
            acc += static_cast<double>(input[idx]);
        }
        double val = is_avg ? (acc / static_cast<double>(c)) : acc;
        if (use_clip && !std::isnan(val)) {
            val = std::clamp(val, -1.5, 1.5);
        }
        expected[ni] = static_cast<T>(val);
    }

    const auto run = [&](auto kernel, const char * tag) {
        std::vector<T> output(out_off + n + 1, sentinel);
        kernel(input.data(), in_off * static_cast<int64_t>(sizeof(T)),
               std::array<int64_t, 2>{ pitch * static_cast<int64_t>(sizeof(T)), static_cast<int64_t>(sizeof(T)) },
               output.data(), out_off * static_cast<int64_t>(sizeof(T)),
               std::array<int64_t, 2>{ static_cast<int64_t>(sizeof(T)), static_cast<int64_t>(sizeof(T)) }, c, n, 0,
               epilogue);
        EXPECT_EQ(output.front(), sentinel) << tag;
        EXPECT_EQ(output.back(), sentinel) << tag;
        for (int64_t ni = 0; ni < n; ++ni) {
            ExpectValNear(output[out_off + ni], expected[ni], Tol<T>(), tag, ni);
        }
    };

    if constexpr (is_avg && is_nc) {
        run(ext::scalar::spe_reduce_avg_nc<T, T, EPILOGUE_TYPE_MINMAXCLIP>, "scalar_avg_nc");
#if defined(SPINE_KERNEL_EXT_REDUCE_TEST_RVV)
        run(ext::rvv::spe_reduce_avg_nc<T, T, EPILOGUE_TYPE_MINMAXCLIP>, "rvv_avg_nc");
#endif
    } else if constexpr (is_avg && !is_nc) {
        run(ext::scalar::spe_reduce_avg_cn<T, T, EPILOGUE_TYPE_MINMAXCLIP>, "scalar_avg_cn");
#if defined(SPINE_KERNEL_EXT_REDUCE_TEST_RVV)
        run(ext::rvv::spe_reduce_avg_cn<T, T, EPILOGUE_TYPE_MINMAXCLIP>, "rvv_avg_cn");
#endif
    } else if constexpr (!is_avg && is_nc) {
        run(ext::scalar::spe_reduce_sum_nc<T, T, EPILOGUE_TYPE_MINMAXCLIP>, "scalar_sum_nc");
#if defined(SPINE_KERNEL_EXT_REDUCE_TEST_RVV)
        run(ext::rvv::spe_reduce_sum_nc<T, T, EPILOGUE_TYPE_MINMAXCLIP>, "rvv_sum_nc");
#endif
    } else {
        run(ext::scalar::spe_reduce_sum_cn<T, T, EPILOGUE_TYPE_MINMAXCLIP>, "scalar_sum_cn");
#if defined(SPINE_KERNEL_EXT_REDUCE_TEST_RVV)
        run(ext::rvv::spe_reduce_sum_cn<T, T, EPILOGUE_TYPE_MINMAXCLIP>, "rvv_sum_cn");
#endif
    }
}

template <typename T, bool is_max, bool is_nc> void TestMaxMin(int64_t c, int64_t n) {
    const int64_t  outer    = is_nc ? n : c;
    const int64_t  inner    = is_nc ? c : n;
    const int64_t  pitch    = inner + 3;
    const int64_t  in_off   = 1;
    const int64_t  out_off  = 1;
    const T        sentinel = static_cast<T>(77);
    std::vector<T> input(in_off + outer * pitch, static_cast<T>(127));
    for (int64_t r = 0; r < outer; ++r) {
        for (int64_t col = 0; col < inner; ++col) {
            const int v                     = static_cast<int>(((r * 23 + col * 37) % 251) - 125);
            input[in_off + r * pitch + col] = static_cast<T>(std::is_same_v<T, int8_t> ? v : v * 0.5f);
        }
    }
    if constexpr (!std::is_same_v<T, int8_t>) {
        if (n >= 4) {
            const float inf = is_max ? -std::numeric_limits<float>::infinity() : std::numeric_limits<float>::infinity();
            const float nan = std::numeric_limits<float>::quiet_NaN();
            for (int64_t ci = 0; ci < c; ++ci) {
                auto at = [&](int64_t ni) -> T & {
                    return input[is_nc ? (in_off + ni * pitch + ci) : (in_off + ci * pitch + ni)];
                };
                at(0) = static_cast<T>(inf);                       // all -inf (max) or all +inf (min)
                at(1) = static_cast<T>(nan);                       // all NaN
                at(2) = static_cast<T>(ci == c - 1 ? 3.5f : nan);  // isolated finite at tail
                at(3) = static_cast<T>(ci == 0 ? -4.5f : nan);     // isolated finite at head
            }
        }
    }

    std::vector<T> expected(n);
    for (int64_t ni = 0; ni < n; ++ni) {
        auto acc = input[is_nc ? (in_off + ni * pitch) : (in_off + ni)];
        for (int64_t ci = 1; ci < c; ++ci) {
            const auto val = input[is_nc ? (in_off + ni * pitch + ci) : (in_off + ci * pitch + ni)];
            if constexpr (std::is_same_v<T, int8_t>) {
                acc = is_max ? std::max(acc, val) : std::min(acc, val);
            } else {
                const float fa = static_cast<float>(acc);
                const float fv = static_cast<float>(val);
                acc            = static_cast<T>(is_max ? std::fmax(fa, fv) : std::fmin(fa, fv));
            }
        }
        expected[ni] = acc;
    }

    const auto run = [&](auto kernel, const char * tag) {
        std::vector<T> output(out_off + n + 1, sentinel);
        kernel(input.data(), in_off * static_cast<int64_t>(sizeof(T)),
               std::array<int64_t, 2>{ pitch * static_cast<int64_t>(sizeof(T)), static_cast<int64_t>(sizeof(T)) },
               output.data(), out_off * static_cast<int64_t>(sizeof(T)),
               std::array<int64_t, 2>{ static_cast<int64_t>(sizeof(T)), static_cast<int64_t>(sizeof(T)) }, c, n, 0,
               nullptr);
        EXPECT_EQ(output.front(), sentinel) << tag;
        EXPECT_EQ(output.back(), sentinel) << tag;
        for (int64_t ni = 0; ni < n; ++ni) {
            ExpectValNear(output[out_off + ni], expected[ni], 0.0f, tag, ni);
        }
    };

    if constexpr (is_max && is_nc) {
        run(ext::scalar::spe_reduce_max_nc<T, T, EPILOGUE_TYPE_NONE>, "scalar_max_nc");
#if defined(SPINE_KERNEL_EXT_REDUCE_TEST_RVV)
        run(ext::rvv::spe_reduce_max_nc<T, T, EPILOGUE_TYPE_NONE>, "rvv_max_nc");
#endif
    } else if constexpr (is_max && !is_nc) {
        run(ext::scalar::spe_reduce_max_cn<T, T, EPILOGUE_TYPE_NONE>, "scalar_max_cn");
#if defined(SPINE_KERNEL_EXT_REDUCE_TEST_RVV)
        run(ext::rvv::spe_reduce_max_cn<T, T, EPILOGUE_TYPE_NONE>, "rvv_max_cn");
#endif
    } else if constexpr (!is_max && is_nc) {
        run(ext::scalar::spe_reduce_min_nc<T, T, EPILOGUE_TYPE_NONE>, "scalar_min_nc");
#if defined(SPINE_KERNEL_EXT_REDUCE_TEST_RVV)
        run(ext::rvv::spe_reduce_min_nc<T, T, EPILOGUE_TYPE_NONE>, "rvv_min_nc");
#endif
    } else {
        run(ext::scalar::spe_reduce_min_cn<T, T, EPILOGUE_TYPE_NONE>, "scalar_min_cn");
#if defined(SPINE_KERNEL_EXT_REDUCE_TEST_RVV)
        run(ext::rvv::spe_reduce_min_cn<T, T, EPILOGUE_TYPE_NONE>, "rvv_min_cn");
#endif
    }
}

TEST(SpeReduceAllTest, SumNcAndCnCoverFloatAndFp16) {
    for (int64_t c : { 1, 3, 7, 16, 33, 80 }) {
        for (int64_t n : { 1, 4, 17, 65 }) {
            for (bool clip : { false, true }) {
                TestSumAvg<float, false, true>(c, n, clip);
                TestSumAvg<float, false, false>(c, n, clip);
                TestSumAvg<_spe_fp16_, false, true>(c, n, clip);
                TestSumAvg<_spe_fp16_, false, false>(c, n, clip);
            }
        }
    }
}

TEST(SpeReduceAllTest, AvgNcAndCnCoverFloatAndFp16) {
    for (int64_t c : { 1, 3, 7, 16, 33, 80 }) {
        for (int64_t n : { 1, 4, 17, 65 }) {
            for (bool clip : { false, true }) {
                TestSumAvg<float, true, true>(c, n, clip);
                TestSumAvg<float, true, false>(c, n, clip);
                TestSumAvg<_spe_fp16_, true, true>(c, n, clip);
                TestSumAvg<_spe_fp16_, true, false>(c, n, clip);
            }
        }
    }
}

TEST(SpeReduceAllTest, AvgFp16DoesNotOverflowIntermediateSum) {
    // 200 * 500.0 = 100000 > 65504 (FP16 max), but the average is 500.0.
    constexpr int64_t       c = 200;
    constexpr int64_t       n = 19;
    std::vector<_spe_fp16_> input(c * n, static_cast<_spe_fp16_>(500.0f));
    const auto              check = [&](auto kernel, int64_t stride0) {
        std::vector<_spe_fp16_> output(n, static_cast<_spe_fp16_>(0.0f));
        kernel(input.data(), 0, std::array<int64_t, 2>{ stride0, 2 }, output.data(), 0, std::array<int64_t, 2>{ 2, 2 },
                            c, n, 0, nullptr);
        for (int64_t ni = 0; ni < n; ++ni) {
            EXPECT_NEAR(static_cast<float>(output[ni]), 500.0f, 1.0f);
        }
    };
    check(ext::scalar::spe_reduce_avg_nc<_spe_fp16_, _spe_fp16_, EPILOGUE_TYPE_MINMAXCLIP>, c * 2);
    check(ext::scalar::spe_reduce_avg_cn<_spe_fp16_, _spe_fp16_, EPILOGUE_TYPE_MINMAXCLIP>, n * 2);
#if defined(SPINE_KERNEL_EXT_REDUCE_TEST_RVV)
    check(ext::rvv::spe_reduce_avg_nc<_spe_fp16_, _spe_fp16_, EPILOGUE_TYPE_MINMAXCLIP>, c * 2);
    check(ext::rvv::spe_reduce_avg_cn<_spe_fp16_, _spe_fp16_, EPILOGUE_TYPE_MINMAXCLIP>, n * 2);
#endif
}

TEST(SpeReduceAllTest, MaxNcAndCnCoverFloatFp16AndInt8) {
    for (int64_t c : { 1, 2, 7, 17, 65 }) {
        for (int64_t n : { 1, 4, 19, 129 }) {
            TestMaxMin<float, true, true>(c, n);
            TestMaxMin<float, true, false>(c, n);
            TestMaxMin<_spe_fp16_, true, true>(c, n);
            TestMaxMin<_spe_fp16_, true, false>(c, n);
            TestMaxMin<int8_t, true, true>(c, n);
            TestMaxMin<int8_t, true, false>(c, n);
        }
    }
}

TEST(SpeReduceAllTest, MinNcAndCnCoverFloatFp16AndInt8) {
    for (int64_t c : { 1, 2, 7, 17, 65 }) {
        for (int64_t n : { 1, 4, 19, 129 }) {
            TestMaxMin<float, false, true>(c, n);
            TestMaxMin<float, false, false>(c, n);
            TestMaxMin<_spe_fp16_, false, true>(c, n);
            TestMaxMin<_spe_fp16_, false, false>(c, n);
            TestMaxMin<int8_t, false, true>(c, n);
            TestMaxMin<int8_t, false, false>(c, n);
        }
    }
}

}  // namespace
