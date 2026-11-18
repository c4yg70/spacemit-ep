// Copyright (c) 2023 SpacemiT. All rights reserved.
// Licensed under the MIT License

#include "../bench_util.h"
#include "core/core.h"
#include "core/env.h"
#include "unit_test/test_ops.h"
#include "utils/utils.h"

#include "spert.hpp"

using namespace onnxruntime;

static const std::vector<std::string> bench_mem_arg_names = { "Threads" };

template <int64_t test_mode> void Memperf(benchmark::State & state, int64_t read_write_size) {
    int intra_thread_num = static_cast<int>(state.range(0));

    auto backend_handle = spert::default_backend();
    auto num_cores      = spert::backend_info(backend_handle).num_cores;

    intra_thread_num = std::max(int{ 1 }, intra_thread_num);
    intra_thread_num = std::min(intra_thread_num, static_cast<int>(num_cores));

    spert::Stream stream(static_cast<uint32_t>(intra_thread_num));

    const int32_t read_write_loop     = 1000;
    const int32_t read_write_tcm_size = spert::backend_info(backend_handle).shared_mem_size;

    if constexpr (test_mode == 0) {
        // Read from TCM
        for (auto _ : state) {
            auto future =
                stream.launch(spert::Grid(static_cast<uint32_t>(intra_thread_num)), [&](spert::Context * ctx) {
#if defined(__riscv)
                    size_t  vlen          = __riscv_vlenb() * 8;
                    int32_t test_rw_loop  = read_write_loop;
                    auto    shared_buffer = ctx->shared_buffer();
                    auto *  tcm_buffer    = shared_buffer.data;

                    if (!tcm_buffer)
                        throw std::runtime_error("TCM buffer is null");

                    if (vlen == 256) {
                        while (test_rw_loop-- > 0) {
                            int32_t  tcm_size    = read_write_tcm_size;
                            int8_t * copy_buffer = (int8_t *) tcm_buffer;
                            asm volatile(
                                "srli       t0, %[n], 10                  \n\t"
                                "blez       t0, TAIL%=                    \n\t"
                                "vsetvli    t1, x0, e8, m8,tu,mu                \n\t"
                                "LOOP%=:                                  \n\t"
                                "addi       t0, t0, -1                    \n\t"
                                "vle8.v     v0, (%[input])                \n\t"
                                "addi       %[input], %[input], 256       \n\t"
                                "vle8.v     v8, (%[input])                \n\t"
                                "addi       %[input], %[input], 256       \n\t"
                                "vle8.v     v16, (%[input])               \n\t"
                                "addi       %[input], %[input], 256       \n\t"
                                "vle8.v     v24, (%[input])               \n\t"
                                "addi       %[input], %[input], 256       \n\t"
                                "bnez       t0, LOOP%=                    \n\t"
                                "TAIL%=:                                  \n\t"
                                "andi       t1, %[n], 1023                \n\t"
                                "TAIL_LOOP%=:                             \n\t"
                                "vsetvli    t0, t1, e8, m8,tu,mu                \n\t"
                                "sub        t1, t1, t0                    \n\t"
                                "vle8.v     v0, (%[input])                \n\t"
                                "add        %[input], %[input], t0        \n\t"
                                "bnez       t1, TAIL_LOOP%=               \n\t"
                                : [n] "+r"(tcm_size), [input] "+r"(copy_buffer)
                                :
                                : "cc", "t0");
                        }
                    } else if (vlen == 1024) {
                        while (test_rw_loop-- > 0) {
                            int32_t  tcm_size    = read_write_tcm_size;
                            int8_t * copy_buffer = (int8_t *) tcm_buffer;
                            asm volatile(
                                "srli       t0, %[n], 11                  \n\t"
                                "blez       t0, TAIL%=                    \n\t"
                                "vsetvli    t1, x0, e8, m8,tu,mu                \n\t"
                                "LOOP%=:                                  \n\t"
                                "addi       t0, t0, -1                    \n\t"
                                "vle8.v     v0, (%[input])                \n\t"
                                "addi       %[input], %[input], 1024      \n\t"
                                "vle8.v     v8, (%[input])                \n\t"
                                "addi       %[input], %[input], 1024      \n\t"
                                "bnez       t0, LOOP%=                    \n\t"
                                "TAIL%=:                                  \n\t"
                                "andi       t1, %[n], 2047                \n\t"
                                "TAIL_LOOP%=:                             \n\t"
                                "vsetvli    t0, t1, e8, m8,tu,mu                \n\t"
                                "sub        t1, t1, t0                    \n\t"
                                "vle8.v     v0, (%[input])                \n\t"
                                "add        %[input], %[input], t0        \n\t"
                                "bnez       t1, TAIL_LOOP%=               \n\t"
                                : [n] "+r"(tcm_size), [input] "+r"(copy_buffer)
                                :
                                : "cc", "t0");
                        }
                    }
#endif
                });
            auto status = future.sync();
            if (status != spert::Status::Ok) {
                throw std::runtime_error(std::string("spert launch failed: ") + spert::to_string(status));
            }
        }
    } else if constexpr (test_mode == 1) {
        // Read from DDR
        auto   L2Buffer                   = std::make_unique<int8_t[]>(read_write_size);
        auto * l2_buffer_ptr              = L2Buffer.get();
        auto   per_thread_read_write_size = read_write_size / intra_thread_num;
        for (auto _ : state) {
            auto future =
                stream.launch(spert::Grid(static_cast<uint32_t>(intra_thread_num)), [&](spert::Context * ctx) {
#if defined(__riscv)
                    const auto tid          = static_cast<ptrdiff_t>(ctx->program_id(0));
                    size_t     vlen         = __riscv_vsetvlmax_e8m1() * 8;
                    int32_t    test_rw_loop = read_write_loop;

                    if (vlen == 256) {
                        while (test_rw_loop-- > 0) {
                            int32_t  tcm_size    = per_thread_read_write_size;
                            int8_t * dst_buffer  = nullptr;
                            int8_t * copy_buffer = (int8_t *) l2_buffer_ptr + tid * per_thread_read_write_size;
                            asm volatile(
                                "srli       t0, %[n], 10                  \n\t"
                                "blez       t0, TAIL%=                    \n\t"
                                "vsetvli    t1, x0, e8, m8,tu,mu          \n\t"
                                "LOOP%=:                                  \n\t"
                                "addi       t0, t0, -1                    \n\t"
                                "vle8.v     v0, (%[input])                \n\t"
                                "addi       %[input], %[input], 256       \n\t"
                                "vle8.v     v8, (%[input])                \n\t"
                                "addi       %[input], %[input], 256       \n\t"
                                "vle8.v     v16, (%[input])               \n\t"
                                "addi       %[input], %[input], 256       \n\t"
                                "vle8.v     v24, (%[input])               \n\t"
                                "addi       %[input], %[input], 256       \n\t"

                                "bnez       t0, LOOP%=                    \n\t"
                                "TAIL%=:                                  \n\t"
                                "andi       t1, %[n], 1023                \n\t"
                                "TAIL_LOOP%=:                             \n\t"
                                "vsetvli    t0, t1, e8, m8,tu,mu          \n\t"
                                "sub        t1, t1, t0                    \n\t"
                                "vle8.v     v0, (%[input])                \n\t"
                                "add        %[input], %[input], t0        \n\t"
                                "bnez       t1, TAIL_LOOP%=               \n\t"
                                : [n] "+r"(tcm_size), [input] "+r"(copy_buffer), [output] "+r"(dst_buffer)
                                :
                                : "cc", "t0");
                        }
                    } else if (vlen == 1024) {
                        while (test_rw_loop-- > 0) {
                            int32_t  tcm_size    = per_thread_read_write_size;
                            int8_t * dst_buffer  = nullptr;
                            int8_t * copy_buffer = (int8_t *) l2_buffer_ptr + tid * per_thread_read_write_size;
                            asm volatile(
                                "srli       t0, %[n], 11                  \n\t"
                                "blez       t0, TAIL%=                    \n\t"
                                "vsetvli    t1, x0, e8, m8,tu,mu          \n\t"
                                "LOOP%=:                                  \n\t"
                                "addi       t0, t0, -1                    \n\t"
                                "vle8.v     v0, (%[input])                \n\t"
                                "addi       %[input], %[input], 1024      \n\t"
                                "vle8.v     v8, (%[input])                \n\t"
                                "addi       %[input], %[input], 1024      \n\t"

                                "bnez       t0, LOOP%=                    \n\t"
                                "TAIL%=:                                  \n\t"
                                "andi       t1, %[n], 2047                \n\t"
                                "TAIL_LOOP%=:                             \n\t"
                                "vsetvli    t0, t1, e8, m8,tu,mu          \n\t"
                                "sub        t1, t1, t0                    \n\t"
                                "vle8.v     v0, (%[input])                \n\t"
                                "add        %[input], %[input], t0        \n\t"
                                "bnez       t1, TAIL_LOOP%=               \n\t"
                                : [n] "+r"(tcm_size), [input] "+r"(copy_buffer), [output] "+r"(dst_buffer)
                                :
                                : "cc", "t0");
                        }
                    }
#endif
                });
            auto status = future.sync();
            if (status != spert::Status::Ok) {
                throw std::runtime_error(std::string("spert launch failed: ") + spert::to_string(status));
            }
        }
    }

    if constexpr (test_mode == 0) {
        state.counters["GBs"] = benchmark::Counter(
            uint64_t(state.iterations()) * read_write_loop * read_write_tcm_size * intra_thread_num / 1e09,
            benchmark::Counter::kIsRate);
    } else if constexpr (test_mode == 1) {
        state.counters["GBs"] = benchmark::Counter(
            uint64_t(state.iterations()) * read_write_loop * read_write_size / 1e09, benchmark::Counter::kIsRate);
    }
}

static void memory_perf_args(benchmark::internal::Benchmark * b) {
    b->ArgNames(bench_mem_arg_names);

    b->Args({ 1 });

    b->Args({ 4 });

    b->Args({ 8 });
}

#if defined(__riscv)
#define MemperfTCMRead Memperf<0>
#define MemperfDDRRead Memperf<1>

BENCHMARK_CAPTURE(MemperfTCMRead, 32MB, 32 * 1024 * 1024)->Apply(memory_perf_args)->UseRealTime();
BENCHMARK_CAPTURE(MemperfDDRRead, 128MB, 128 * 1024 * 1024)->Apply(memory_perf_args)->UseRealTime();
BENCHMARK_CAPTURE(MemperfDDRRead, 32MB, 32 * 1024 * 1024)->Apply(memory_perf_args)->UseRealTime();
BENCHMARK_CAPTURE(MemperfDDRRead, 4MB, 4 * 1024 * 1024)->Apply(memory_perf_args)->UseRealTime();
BENCHMARK_CAPTURE(MemperfDDRRead, 1MB, 1 * 1024 * 1024)->Apply(memory_perf_args)->UseRealTime();
BENCHMARK_CAPTURE(MemperfDDRRead, 512KB, 512 * 1024)->Apply(memory_perf_args)->UseRealTime();
#endif
