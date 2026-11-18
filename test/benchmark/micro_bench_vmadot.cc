// Copyright (c) 2023 SpacemiT. All rights reserved.
// Licensed under the MIT License

#include "bench_util.h"
#include "core/core.h"
#include "core/env.h"
#include "utils/utils.h"

#include "spert.hpp"

static const std::vector<std::string> benchtcm_arg_names = { "Threads", "K" };

namespace {
#define KERNELS16x32x16_M2                  \
    "vmadot         v16, v4, v12, i8  \n\t" \
    "vle32.v        v11, (s4)         \n\t" \
                                            \
    "vmadot         v18, v5, v12, i8  \n\t" \
    "vle32.v        v2, (t1)          \n\t" \
    "vmadot         v20, v4, v13, i8  \n\t" \
    "vle32.v        v3, (t2)          \n\t" \
    "vmadot         v22, v5, v13, i8  \n\t" \
    "vle32.v        v6, (t3)          \n\t" \
    "vmadot         v24, v4, v14, i8  \n\t" \
    "vle32.v        v7, (t4)          \n\t" \
                                            \
    "vmadot         v26, v5, v14, i8  \n\t" \
    "vle32.v        v12, (s5)         \n\t" \
    "vmadot         v28, v4, v15, i8  \n\t" \
    "vle32.v        v13, (s6)         \n\t" \
    "vmadot         v30, v5, v15, i8  \n\t" \
    "vle32.v        v14, (s7)         \n\t"

#define KERNELS16x32x16_M3                  \
    "vmadot         v16, v2, v8, i8   \n\t" \
    "vle32.v        v15, (s8)         \n\t" \
                                            \
    "vmadot         v18, v3, v8, i8   \n\t" \
    "vmadot         v20, v2, v9, i8   \n\t" \
    "vmadot         v22, v3, v9, i8   \n\t" \
    "vmadot         v24, v2, v10, i8  \n\t" \
                                            \
    "vmadot         v26, v3, v10, i8  \n\t" \
    "vle32.v        v8, (s1)          \n\t" \
    "vmadot         v28, v2, v11, i8  \n\t" \
    "vle32.v        v9, (s2)          \n\t" \
    "vmadot         v30, v3, v11, i8  \n\t" \
    "vle32.v        v10, (s3)         \n\t"

#define KERNELS16x32x16_M4                  \
    "vmadot         v16, v6, v12, i8  \n\t" \
    "vle32.v        v11, (s4)         \n\t" \
                                            \
    "vmadot         v18, v7, v12, i8  \n\t" \
    "vle32.v        v2, (t1)          \n\t" \
    "vmadot         v20, v6, v13, i8  \n\t" \
    "vle32.v        v3, (t2)          \n\t" \
    "vmadot         v22, v7, v13, i8  \n\t" \
    "vle32.v        v4, (t3)          \n\t" \
    "vmadot         v24, v6, v14, i8  \n\t" \
    "vle32.v        v5, (t4)          \n\t" \
                                            \
    "vmadot         v26, v7, v14, i8  \n\t" \
    "vle32.v        v12, (s5)         \n\t" \
    "vmadot         v28, v6, v15, i8  \n\t" \
    "vle32.v        v13, (s6)         \n\t" \
    "vmadot         v30, v7, v15, i8  \n\t" \
    "vle32.v        v14, (s7)         \n\t"

#define KERNELS16x32x16_M1                  \
    "vmadot         v16, v2, v8, i8   \n\t" \
    "vle32.v        v15, (s8)         \n\t" \
                                            \
    "vmadot         v18, v3, v8, i8   \n\t" \
    "vmadot         v20, v2, v9, i8   \n\t" \
    "vmadot         v22, v3, v9, i8   \n\t" \
    "vmadot         v24, v2, v10, i8  \n\t" \
    "vmadot         v26, v3, v10, i8  \n\t" \
    "vle32.v        v8, (s1)          \n\t" \
    "vmadot         v28, v2, v11, i8  \n\t" \
    "vle32.v        v9, (s2)          \n\t" \
    "vmadot         v30, v3, v11, i8  \n\t" \
    "vle32.v        v10, (s3)         \n\t"

}  // namespace

void BENCHVMADOT(benchmark::State & state, int64_t vmadot_type) {
    int intra_thread_num = static_cast<int>(state.range(0));
    int K                = static_cast<int>(state.range(1));

    auto backend_handle = spert::default_backend();
    auto num_cores      = spert::backend_info(backend_handle).num_cores;

    intra_thread_num = std::max(int{ 1 }, intra_thread_num);
    intra_thread_num = std::min(intra_thread_num, static_cast<int>(num_cores));
    spert::Stream stream(static_cast<uint32_t>(intra_thread_num));

    constexpr int64_t M = 16, N = 32;
    constexpr int64_t test_loop = 100;
    int16_t           min_i     = -128;
    int16_t           max_i     = 127;

    for (auto _ : state) {
        auto future = stream.launch(spert::Grid(static_cast<uint32_t>(intra_thread_num)), [&](spert::Context * ctx) {
#if defined(__riscv)
            auto   shared_buffer = ctx->shared_buffer();
            auto * tcm_buffer    = shared_buffer.data;

            if (!tcm_buffer)
                throw std::runtime_error("TCM buffer is null");

            for (int i = 0; i < test_loop; i++) {
                auto * src0 = reinterpret_cast<char *>(tcm_buffer);
                auto * src1 = src0 + M * K;

                asm volatile(
                    // load w to s1-s8
                    "addi           s1, %[b], 0         \n\t"
                    "addi           s2, %[b], 128       \n\t"
                    "addi           s3, %[b], 2*128     \n\t"
                    "addi           s4, %[b], 3*128     \n\t"
                    "addi           s5, %[b], 4*128     \n\t"
                    "addi           s6, %[b], 5*128     \n\t"
                    "addi           s7, %[b], 6*128     \n\t"
                    "addi           s8, %[b], 7*128     \n\t"

                    // load a to t1-t4
                    "addi           t1, %[a], 0         \n\t"
                    "addi           t2, %[a], 128       \n\t"
                    "add            t3, %[a], 2*128     \n\t"
                    "addi           t4, %[a], 3*128     \n\t"

                    "vsetvli        t0, x0, e32, m1,tu,mu   \n\t"
                    "addi           t0, %[ksize], 0         \n\t"

                    "LOOP0%=:                               \n\t"

                    KERNELS16x32x16_M2

                        KERNELS16x32x16_M3

                            KERNELS16x32x16_M4

                    KERNELS16x32x16_M1

                    "addi           t0, t0, -1          \n\t"
                    "bgtz           t0, LOOP0%=         \n\t"

                    "vfcvt.f.x.v    v0, v16             \n\t"
                    "vfcvt.f.x.v    v1, v17             \n\t"
                    "vfcvt.f.x.v    v2, v18             \n\t"
                    "vfcvt.f.x.v    v3, v19             \n\t"
                    "vfcvt.f.x.v    v4, v20             \n\t"
                    "vfcvt.f.x.v    v5, v21             \n\t"
                    "vfcvt.f.x.v    v6, v22             \n\t"
                    "vfcvt.f.x.v    v7, v23             \n\t"
                    "vfcvt.f.x.v    v8, v24             \n\t"
                    "vfcvt.f.x.v    v9, v25             \n\t"
                    //"vle32.v        v16, (%[scale])     \n\t"   // abcd
                    "vfcvt.f.x.v    v10, v26            \n\t"
                    "vfcvt.f.x.v    v11, v27            \n\t"
                    "vfcvt.f.x.v    v12, v28            \n\t"
                    "vfcvt.f.x.v    v13, v29            \n\t"
                    "vfcvt.f.x.v    v14, v30            \n\t"
                    "vfcvt.f.x.v    v15, v31            \n\t"

                    // prepare the scale
                    "vwaddu.vx      v18, v16, x0        \n\t"  // 0a0b, 0c0d
                    "vnpack.vv      v20, v18, v18, 3    \n\t"  // aabb
                    "vnpack.vv      v21, v19, v19, 3    \n\t"  // ccdd
                    "vwaddu.vx      v22, v20, x0        \n\t"  // 0a0a,0b0b
                    "vwaddu.vx      v24, v21, x0        \n\t"  // 0c0c,0d0d
                    //"vfmv.v.f       v30, %[zp]          \n\t"
                    "vnpack.vv      v26, v22, v22, 3    \n\t"  // aaaa
                    "vnpack.vv      v27, v23, v23, 3    \n\t"  // bbbb
                    "vnpack.vv      v28, v24, v24, 3    \n\t"  // cccc
                    "vnpack.vv      v29, v25, v25, 3    \n\t"  // dddd

                    // mul scale and add zp
                    "vfmadd.vv      v0, v26, v30        \n\t"
                    "vfmadd.vv      v1, v26, v30        \n\t"
                    "vfmadd.vv      v2, v26, v30        \n\t"
                    "vfmadd.vv      v3, v26, v30        \n\t"
                    "vfmadd.vv      v4, v27, v30        \n\t"
                    "vfmadd.vv      v5, v27, v30        \n\t"
                    "vfmadd.vv      v6, v27, v30        \n\t"
                    "vfmadd.vv      v7, v27, v30        \n\t"
                    "vfmadd.vv      v8, v28, v30        \n\t"
                    "vfmadd.vv      v9, v28, v30        \n\t"
                    "vfmadd.vv      v10, v28, v30       \n\t"
                    "vfmadd.vv      v11, v28, v30       \n\t"
                    "vfmadd.vv      v12, v29, v30       \n\t"
                    "vfmadd.vv      v13, v29, v30       \n\t"
                    "vfmadd.vv      v14, v29, v30       \n\t"
                    "vfmadd.vv      v15, v29, v30       \n\t"

                    // add bias

                    // prepare the bias
                    "vwaddu.vx      v18, v16, x0        \n\t"  // 0a0b, 0c0d
                    "vnpack.vv      v20, v18, v18, 3    \n\t"  // aabb
                    "vnpack.vv      v21, v19, v19, 3    \n\t"  // ccdd
                    "vwaddu.vx      v22, v20, x0        \n\t"  // 0a0a,0b0b
                    "vwaddu.vx      v24, v21, x0        \n\t"  // 0c0c,0d0d
                    "vnpack.vv      v26, v22, v22, 3    \n\t"  // aaaa
                    "vnpack.vv      v27, v23, v23, 3    \n\t"  // bbbb
                    "vnpack.vv      v28, v24, v24, 3    \n\t"  // cccc
                    "vnpack.vv      v29, v25, v25, 3    \n\t"  // dddd

                    "vfadd.vv       v0, v26, v0        \n\t"
                    "vfadd.vv       v1, v26, v1        \n\t"
                    "vfadd.vv       v2, v26, v2        \n\t"
                    "vfadd.vv       v3, v26, v3        \n\t"
                    "vfadd.vv       v4, v27, v4        \n\t"
                    "vfadd.vv       v5, v27, v5        \n\t"
                    "vfadd.vv       v6, v27, v6        \n\t"
                    "vfadd.vv       v7, v27, v7        \n\t"
                    "vfadd.vv       v8, v28, v8        \n\t"
                    "vfadd.vv       v9, v28, v9        \n\t"
                    "vfadd.vv       v10, v28, v10      \n\t"
                    "vfadd.vv       v11, v28, v11      \n\t"
                    "vfadd.vv       v12, v29, v12      \n\t"
                    "vfadd.vv       v13, v29, v13      \n\t"
                    "vfadd.vv       v14, v29, v14      \n\t"
                    "vfadd.vv       v15, v29, v15      \n\t"

                    // cvt t0 i16
                    "vsetvli         t0, zero, e16, m1,tu,mu  \n\t"
                    "vfncvt.x.f.w    v16, v0                  \n\t"
                    "vfncvt.x.f.w    v17, v2                  \n\t"
                    "vfncvt.x.f.w    v18, v4                  \n\t"
                    "vfncvt.x.f.w    v19, v6                  \n\t"
                    "vfncvt.x.f.w    v20, v8                  \n\t"
                    "vfncvt.x.f.w    v21, v10                 \n\t"
                    "vfncvt.x.f.w    v22, v12                 \n\t"
                    "vfncvt.x.f.w    v23, v14                 \n\t"

                    // clip
                    "vmax.vx        v16, v16, %[min]    \n\t"
                    "vmax.vx        v17, v17, %[min]    \n\t"
                    "vmax.vx        v18, v18, %[min]    \n\t"
                    "vmax.vx        v19, v19, %[min]    \n\t"
                    "vmax.vx        v20, v20, %[min]    \n\t"
                    "vmax.vx        v21, v21, %[min]    \n\t"
                    "vmax.vx        v22, v22, %[min]    \n\t"
                    "vmax.vx        v23, v23, %[min]    \n\t"

                    "vmin.vx        v16, v16, %[max]    \n\t"
                    "vmin.vx        v17, v17, %[max]    \n\t"
                    "vmin.vx        v18, v18, %[max]    \n\t"
                    "vmin.vx        v19, v19, %[max]    \n\t"
                    "vmin.vx        v20, v20, %[max]    \n\t"
                    "vmin.vx        v21, v21, %[max]    \n\t"
                    "vmin.vx        v22, v22, %[max]    \n\t"
                    "vmin.vx        v23, v23, %[max]    \n\t"

                    // narrow and tranform layout
                    "vsetvli        t0, zero, e8, m1,tu,mu    \n\t"
                    "vnclip.wi      v24, v16, 0               \n\t"
                    "vnclip.wi      v25, v18, 0               \n\t"
                    "vnclip.wi      v26, v20, 0               \n\t"
                    "vnclip.wi      v27, v22, 0               \n\t"
                    :
                    : [a] "r"(src0), [b] "r"(src1), [min] "r"(min_i), [max] "r"(max_i), [ksize] "r"(K / 64)
                    : "t0", "t1", "t2", "t3", "t4", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8");
            }
#endif
        });
        auto status = future.sync();
        if (status != spert::Status::Ok) {
            throw std::runtime_error(std::string("spert launch failed: ") + spert::to_string(status));
        }
    }

    state.counters["GOPS"] =
        benchmark::Counter(uint64_t(state.iterations()) * test_loop * M * N * K * 2 * intra_thread_num / 1e09,
                           benchmark::Counter::kIsRate);
}

static void BENCHVMADOTSize(benchmark::internal::Benchmark * b) {
    b->ArgNames(benchtcm_arg_names);

    std::vector<int> k_canditates = { 256, 512, 1024, 1536 };

    for (auto k : k_canditates) {
        b->Args({ 1, k });
        b->Args({ 4, k });
        b->Args({ 6, k });
        b->Args({ 7, k });
        b->Args({ 8, k });
    }
}

#if defined(__riscv)
BENCHMARK_CAPTURE(BENCHVMADOT, VMADOT, 0)->Apply(BENCHVMADOTSize)->UseRealTime();
#endif
