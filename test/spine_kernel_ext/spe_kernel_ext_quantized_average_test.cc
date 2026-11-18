// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "spe_kernel_ext.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <gtest/gtest.h>
#include <limits>
#include <type_traits>
#include <vector>
#if defined(SPINE_KERNEL_EXT_AVERAGE_TEST_RVV)
#include "spert.hpp"
#endif

namespace {
namespace ext = mlir::speir::spekernel_ext;

template <typename Fn> void Run(Fn fn) {
#if defined(SPINE_KERNEL_EXT_AVERAGE_TEST_RVV)
    spert::Stream stream{ 1 };
    ASSERT_TRUE(stream.valid());
    auto future = stream.launch(spert::Grid{ 1 }, [&](spert::Context *) { fn(); });
    ASSERT_TRUE(future.valid());
    ASSERT_EQ(future.sync(), spert::Status::Ok);
#else
    fn();
#endif
}

int8_t Encode(float normalized, int32_t zp) {
    return static_cast<int8_t>(std::clamp(std::nearbyint(normalized) + zp, -128.0f, 127.0f));
}

template <typename O> void CheckReduce() {
    for (int64_t n : { 1, 2, 7, 49, 196, 1024 }) {
        for (int64_t c : { 1, 31, 129, 257 }) {
            for (int32_t zp : { -128, -17, 0, 127 }) {
                for (int64_t stride : { 1, 2 }) {
                    SCOPED_TRACE(::testing::Message() << n << "/" << c << "/" << zp << "/" << stride);
                    const int64_t       pitch = c * stride + 7;
                    std::vector<int8_t> input(3 + n * pitch, 99);
                    std::vector<O>      expected(2 * c + 2, static_cast<O>(77));
                    std::vector<O>      actual = expected;
                    const int32_t       ozp    = -3;
                    const float         iscale = 0.125f, oscale = 0.25f;
                    for (int64_t ch = 0; ch < c; ++ch) {
                        int64_t sum = 0;
                        for (int64_t i = 0; i < n; ++i) {
                            int8_t v                           = static_cast<int8_t>((i * 37 + ch * 13) % 256 - 128);
                            input[3 + i * pitch + ch * stride] = v;
                            sum += int64_t(v) - zp;
                        }
                        // Independent centered-sum oracle; powers-of-two scales
                        // also exercise exact half ties with an odd output zp.
                        const float scale = (iscale / float(n)) / (std::is_same_v<O, int8_t> ? oscale : 1.0f);
                        float       value = float(sum) * scale;
                        if constexpr (std::is_same_v<O, int8_t>) {
                            expected[1 + ch * stride] = Encode(value, ozp);
                        } else {
                            expected[1 + ch * stride] = static_cast<O>(value);
                        }
                    }
                    auto check = [&](auto kernel) {
                        std::fill(actual.begin(), actual.end(), static_cast<O>(77));
                        Run([&] {
                            kernel(input.data(), 3, std::array<int64_t, 2>{ pitch, stride }, actual.data(), sizeof(O),
                                   std::array<int64_t, 2>{ stride * sizeof(O), sizeof(O) }, n, c, 11, iscale, zp,
                                   oscale, ozp, nullptr);
                        });
                        EXPECT_EQ(actual, expected);
                    };
                    check(ext::scalar::spe_reduce_avg_quantize_nc<int8_t, O,
                                                                  (std::is_same_v<O, int8_t> ?
                                                                       EPILOGUE_TYPE_MINMAXCLIP_REQUANT :
                                                                       EPILOGUE_TYPE_MINMAXCLIP_DEQUANT)>);
#if defined(SPINE_KERNEL_EXT_AVERAGE_TEST_RVV)
                    check(ext::rvv::spe_reduce_avg_quantize_nc<int8_t, O,
                                                               (std::is_same_v<O, int8_t> ?
                                                                    EPILOGUE_TYPE_MINMAXCLIP_REQUANT :
                                                                    EPILOGUE_TYPE_MINMAXCLIP_DEQUANT)>);
#endif
                }
            }
        }
    }
}

TEST(QuantizedAverageTest, ReduceInt8RoundingSaturationAndByteStrides) {
    CheckReduce<int8_t>();
}

TEST(QuantizedAverageTest, ReduceFloat32ChannelsAndWindows) {
    CheckReduce<float>();
}

TEST(QuantizedAverageTest, ReduceFloat16ChannelsAndWindows) {
    CheckReduce<_spe_fp16_>();
}

// Clipping is in real units for both epilogues, before the output encoding.
template <typename O, size_t EPI> void CheckReduceClip() {
    int8_t                                               input[] = { -10, -2, 6, -6, 2, 10 };
    mlir::speir::spekernel::spe_epilogue_params_t<float> clip{};
    clip.parameters.MinMaxClip.f_min_value = -1.0f;
    clip.parameters.MinMaxClip.f_max_value = 1.0f;
    auto check                             = [&](auto kernel) {
        O output[3];
        Run([&] {
            kernel(input, 0, { 3, 1 }, output, 0, { sizeof(O), sizeof(O) }, 2, 3, 0, 0.5f, 0, 0.25f, 3, &clip);
        });
        for (int c = 0; c < 3; ++c) {
            const float real     = static_cast<float>(c - 1);
            const O     expected = std::is_same_v<O, int8_t> ? static_cast<O>(real / 0.25f + 3) : static_cast<O>(real);
            EXPECT_EQ(output[c], expected);
        }
    };
    check(ext::scalar::spe_reduce_avg_quantize_nc<int8_t, O, EPI>);
#if defined(SPINE_KERNEL_EXT_AVERAGE_TEST_RVV)
    check(ext::rvv::spe_reduce_avg_quantize_nc<int8_t, O, EPI>);
#endif
}

TEST(QuantizedAverageTest, ClipsRealAverageBeforeRequantizationOrDequantization) {
    CheckReduceClip<int8_t, EPILOGUE_TYPE_MINMAXCLIP_REQUANT>();
    CheckReduceClip<float, EPILOGUE_TYPE_MINMAXCLIP_DEQUANT>();
    CheckReduceClip<_spe_fp16_, EPILOGUE_TYPE_MINMAXCLIP_DEQUANT>();
}

template <int NB, int KH, int KW, int SH, int SW, int DH, int DW, size_t EPI> void CheckPool() {
    constexpr int64_t oh = 4, ow = 5, rows_count = (oh - 1) * SH + (KH - 1) * DH + 1;
    constexpr int64_t width = (ow - 1) * SW + (KW - 1) * DW + 1;
    for (int64_t channels : { 1, 31, 129, 257 }) {
        const int64_t       pitch = channels + 5, out_pitch = channels + 3;
        std::vector<int8_t> input(rows_count * width * pitch);
        for (size_t i = 0; i < input.size(); ++i) {
            input[i] = static_cast<int8_t>((i * 19) % 256 - 128);
        }
        for (bool edges : { false, true }) {
            std::array<const int8_t *, rows_count> rows;
            for (int64_t i = 0; i < rows_count; ++i) {
                rows[i] = edges && (i == 0 || i == rows_count - 1) ? nullptr : input.data() + i * width * pitch;
            }
            const int64_t begin = edges ? 2 : 0, end = edges ? width - 1 : width;
            for (bool include_pad : { false, true }) {
                for (int32_t zp : { -128, -17, 0, 127 }) {
                    SCOPED_TRACE(::testing::Message() << channels << "/" << edges << "/" << include_pad << "/" << zp);
                    std::vector<int8_t> expected(oh * ow * out_pitch + 2, 77), actual(expected);
                    for (int64_t h = 0; h < oh; ++h) {
                        for (int64_t w = 0; w < ow; ++w) {
                            for (int64_t c = 0; c < channels; ++c) {
                                int64_t sum = 0, count = 0;
                                for (int y = 0; y < KH; ++y) {
                                    for (int x = 0; x < KW; ++x) {
                                        const auto *  row = rows[h * SH + y * DH];
                                        const int64_t col = w * SW + x * DW;
                                        if (row && col >= begin && col < end) {
                                            sum += int64_t(row[(col - begin) * pitch + c]) - zp;
                                            ++count;
                                        }
                                    }
                                }
                                const int64_t divisor = include_pad ? KH * KW : count;
                                const float   scale   = divisor ? (0.125f / float(divisor)) / 0.25f : 0.0f;
                                float         value   = float(sum) * scale;
                                if constexpr (EPI == EPILOGUE_TYPE_MINMAXCLIP) {
                                    value = std::max(value, 0.0f);
                                }
                                expected[1 + (h * ow + w) * out_pitch + c] = Encode(value, 3);
                            }
                        }
                    }
                    auto check = [&](auto kernel) {
                        std::fill(actual.begin(), actual.end(), 77);
                        Run([&] {
                            kernel(rows.data(), actual.data() + 1, rows_count, begin, end, pitch, channels, oh, ow,
                                   ow * out_pitch, out_pitch, include_pad, 0.125f, zp, 0.25f, 3);
                        });
                        EXPECT_EQ(actual, expected);
                    };
                    check(ext::scalar::spe_pool2d_avg_quantize_nc<int8_t, NB, KH, KW, SH, SW, DH, DW, EPI>);
#if defined(SPINE_KERNEL_EXT_AVERAGE_TEST_RVV)
                    check(ext::rvv::spe_pool2d_avg_quantize_nc<int8_t, NB, KH, KW, SH, SW, DH, DW, EPI>);
#endif
                }
            }
        }
    }
}

TEST(QuantizedAverageTest, PoolK2S2D1PaddingAndChannelTail) {
    CheckPool<32, 2, 2, 2, 2, 1, 1, EPILOGUE_TYPE_NONE>();
    CheckPool<32, 2, 2, 2, 2, 1, 1, EPILOGUE_TYPE_MINMAXCLIP>();
    CheckPool<128, 2, 2, 2, 2, 1, 1, EPILOGUE_TYPE_NONE>();
    CheckPool<128, 2, 2, 2, 2, 1, 1, EPILOGUE_TYPE_MINMAXCLIP>();
}

TEST(QuantizedAverageTest, PoolK3S1D1PaddingAndChannelTail) {
    CheckPool<32, 3, 3, 1, 1, 1, 1, EPILOGUE_TYPE_NONE>();
    CheckPool<32, 3, 3, 1, 1, 1, 1, EPILOGUE_TYPE_MINMAXCLIP>();
    CheckPool<128, 3, 3, 1, 1, 1, 1, EPILOGUE_TYPE_NONE>();
    CheckPool<128, 3, 3, 1, 1, 1, 1, EPILOGUE_TYPE_MINMAXCLIP>();
}

TEST(QuantizedAverageTest, PoolK3S2D1PaddingAndChannelTail) {
    CheckPool<32, 3, 3, 2, 2, 1, 1, EPILOGUE_TYPE_NONE>();
    CheckPool<32, 3, 3, 2, 2, 1, 1, EPILOGUE_TYPE_MINMAXCLIP>();
    CheckPool<128, 3, 3, 2, 2, 1, 1, EPILOGUE_TYPE_NONE>();
    CheckPool<128, 3, 3, 2, 2, 1, 1, EPILOGUE_TYPE_MINMAXCLIP>();
}

TEST(QuantizedAverageTest, PoolK5S1D1PaddingAndChannelTail) {
    CheckPool<32, 5, 5, 1, 1, 1, 1, EPILOGUE_TYPE_NONE>();
    CheckPool<32, 5, 5, 1, 1, 1, 1, EPILOGUE_TYPE_MINMAXCLIP>();
    CheckPool<128, 5, 5, 1, 1, 1, 1, EPILOGUE_TYPE_NONE>();
    CheckPool<128, 5, 5, 1, 1, 1, 1, EPILOGUE_TYPE_MINMAXCLIP>();
}

TEST(QuantizedAverageTest, PoolK5S2D1PaddingAndChannelTail) {
    CheckPool<32, 5, 5, 2, 2, 1, 1, EPILOGUE_TYPE_NONE>();
    CheckPool<32, 5, 5, 2, 2, 1, 1, EPILOGUE_TYPE_MINMAXCLIP>();
    CheckPool<128, 5, 5, 2, 2, 1, 1, EPILOGUE_TYPE_NONE>();
    CheckPool<128, 5, 5, 2, 2, 1, 1, EPILOGUE_TYPE_MINMAXCLIP>();
}

TEST(QuantizedAverageTest, PoolK7S2D1PaddingAndChannelTail) {
    CheckPool<32, 7, 7, 2, 2, 1, 1, EPILOGUE_TYPE_NONE>();
    CheckPool<32, 7, 7, 2, 2, 1, 1, EPILOGUE_TYPE_MINMAXCLIP>();
    CheckPool<128, 7, 7, 2, 2, 1, 1, EPILOGUE_TYPE_NONE>();
    CheckPool<128, 7, 7, 2, 2, 1, 1, EPILOGUE_TYPE_MINMAXCLIP>();
}

TEST(QuantizedAverageTest, PoolK3S1D2PaddingAndChannelTail) {
    CheckPool<32, 3, 3, 1, 1, 2, 2, EPILOGUE_TYPE_NONE>();
    CheckPool<32, 3, 3, 1, 1, 2, 2, EPILOGUE_TYPE_MINMAXCLIP>();
    CheckPool<128, 3, 3, 1, 1, 2, 2, EPILOGUE_TYPE_NONE>();
    CheckPool<128, 3, 3, 1, 1, 2, 2, EPILOGUE_TYPE_MINMAXCLIP>();
}
}  // namespace
