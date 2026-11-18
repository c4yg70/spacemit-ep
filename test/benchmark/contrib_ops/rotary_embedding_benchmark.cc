// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
// Whole-operator RotaryEmbedding with the FP16 LightGlue prepared ABI and grid.
#include <benchmark/benchmark.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "spert.hpp"
#include "spine_compiler_runtime_context.h"

// Contrib declarations are also emitted inline by the tile compiler.
namespace mlir::speir::speoperator {
using ::spacemit::core::SpineDType;
using ::spacemit::core::SpineMemref;
int32_t RotaryEmbeddingPrepare(SpineCompilerRuntimeContext *,
                               int64_t,
                               const SpineMemref *,
                               int64_t,
                               const SpineMemref *,
                               int64_t,
                               const char *);
void    RotaryEmbeddingForward(spert::Context *, void *, SpineMemref *, int64_t, SpineMemref *, int64_t);
}  // namespace mlir::speir::speoperator

namespace {
using namespace mlir::speir;
using namespace mlir::speir::speoperator;

// All 18 RotaryEmbedding sites in the FP16 LightGlue QKV-split model use
// X[B,S,H]=[2,512,256], caches[B,S,D/2]=[2,512,32], and interleaved full-head rotation.
constexpr int64_t kBatch = 2, kSequence = 512, kHidden = 256, kHeads = 4;
constexpr int64_t kHeadDim = kHidden / kHeads, kHalf = kHeadDim / 2, kBytes = sizeof(_Float16);

void * Allocate(int64_t, int64_t bytes, int64_t) noexcept {
    return std::malloc(bytes);
}

void Release(int64_t, void * pointer, int64_t) noexcept {
    std::free(pointer);
}

class Fixture {
  public:
    explicit Fixture(uint32_t workers) {
        data_[0].resize(kBatch * kSequence * kHidden);
        data_[1].resize(kBatch * kSequence * kHalf);
        data_[2].resize(data_[1].size());
        data_[3].resize(data_[0].size());
        for (size_t i = 0; i < data_[0].size(); ++i) {
            data_[0][i] = static_cast<_Float16>(0.8f * std::sin(float(i * 17 + 1) * 0.01f));
        }
        for (size_t i = 0; i < data_[1].size(); ++i) {
            const float angle = float(i / kHalf) * 0.013f + float(i % kHalf) * 0.017f;
            data_[1][i]       = static_cast<_Float16>(std::cos(angle));
            data_[2][i]       = static_cast<_Float16>(std::sin(angle));
        }
        for (int operand = 0; operand < 3; ++operand) {
            inputs_[operand] = Descriptor(operand != 0);
        }
        output_ = Descriptor(false);
        SpineCompilerRuntimeContext runtime{};
        runtime.abi_version                = kSpineCompilerRuntimeABIVersion;
        runtime.struct_size                = sizeof(runtime);
        runtime.num_threads                = workers;
        runtime.alloc_fn                   = Allocate;
        runtime.free_fn                    = Release;
        void * slot                        = nullptr;
        runtime.contrib_operator_ctx       = &slot;
        runtime.contrib_operator_ctx_count = 1;
        // The model omits rotary_embedding_dim, so Prepare uses the full head.
        const auto status =
            RotaryEmbeddingPrepare(&runtime, 0, inputs_.data(), 3, &output_, 1, "num_heads=4;interleaved=1");
        site_.reset(slot);
        if (status != 0) {
            throw std::runtime_error("RotaryEmbeddingPrepare rejected benchmark metadata");
        }
        for (int operand = 0; operand < 3; ++operand) {
            inputs_[operand].base = data_[operand].data();
        }
        output_.base = data_[3].data();
        Reference();
    }

    Fixture(const Fixture &)             = delete;
    Fixture & operator=(const Fixture &) = delete;

    void Forward(spert::Context * ctx) { RotaryEmbeddingForward(ctx, site_.get(), inputs_.data(), 3, &output_, 1); }

    void PoisonOutput() {
        std::fill(data_[3].begin(), data_[3].end(), static_cast<_Float16>(std::numeric_limits<float>::quiet_NaN()));
    }

    std::string Check() const {
        for (size_t i = 0; i < expected_.size(); ++i) {
            const float actual = float(data_[3][i]), expected = float(expected_[i]);
            if (!std::isfinite(actual) || !std::isfinite(expected) || actual != expected) {
                return "output[" + std::to_string(i) + "]=" + std::to_string(actual) +
                       ", reference=" + std::to_string(expected) + " (exact FP16 comparison)";
            }
        }
        return {};
    }

  private:
    SpineMemref Descriptor(bool cache) const {
        return { nullptr,
                 cache ? cache_shape_.data() : data_shape_.data(),
                 cache ? cache_strides_.data() : data_strides_.data(),
                 3,
                 SpineDType::kFloat16,
                 0 };
    }

    void Reference() {
        expected_.resize(data_[3].size());
        for (int64_t b = 0; b < kBatch; ++b) {
            for (int64_t s = 0; s < kSequence; ++s) {
                for (int64_t h = 0; h < kHeads; ++h) {
                    for (int64_t p = 0; p < kHalf; ++p) {
                        const int64_t     index = (b * kSequence + s) * kHidden + h * kHeadDim + 2 * p;
                        const int64_t     cache = (b * kSequence + s) * kHalf + p;
                        const float       real = float(data_[0][index]), imag = float(data_[0][index + 1]);
                        const float       cosine = float(data_[1][cache]), sine = float(data_[2][cache]);
                        // Match separate FP16 MUL then ADD/SUB rounding. Volatile
                        // materializes each product independently of FMA settings.
                        volatile _Float16 ac = static_cast<_Float16>(real * cosine);
                        volatile _Float16 zs = static_cast<_Float16>(imag * sine);
                        volatile _Float16 zc = static_cast<_Float16>(imag * cosine);
                        volatile _Float16 as = static_cast<_Float16>(real * sine);
                        expected_[index]     = static_cast<_Float16>(float(ac) - float(zs));
                        expected_[index + 1] = static_cast<_Float16>(float(zc) + float(as));
                    }
                }
            }
        }
    }

    std::array<int64_t, 3>                      data_shape_{ kBatch, kSequence, kHidden };
    std::array<int64_t, 3>                      data_strides_{ kSequence * kHidden * kBytes, kHidden * kBytes, kBytes };
    std::array<int64_t, 3>                      cache_shape_{ kBatch, kSequence, kHalf };
    std::array<int64_t, 3>                      cache_strides_{ kSequence * kHalf * kBytes, kHalf * kBytes, kBytes };
    std::array<std::vector<_Float16>, 4>        data_;
    std::vector<_Float16>                       expected_;
    std::array<SpineMemref, 3>                  inputs_;
    SpineMemref                                 output_;
    std::unique_ptr<void, decltype(&std::free)> site_{ nullptr, &std::free };
};

struct Timing {
    int64_t kernel_ns, launch_ns;
    bool    ok;
};

Timing Launch(spert::Stream & stream, Fixture & fixture, int cores) {
    std::atomic<int64_t> slowest{ 0 };
    const auto           start  = std::chrono::steady_clock::now();
    auto                 future = stream.launch(spert::Grid{ static_cast<uint32_t>(cores) }, [&](spert::Context * ctx) {
        const auto begin = std::chrono::steady_clock::now();
        fixture.Forward(ctx);
        const auto ns =
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - begin).count();
        int64_t seen = slowest.load(std::memory_order_relaxed);
        while (seen < ns && !slowest.compare_exchange_weak(seen, ns, std::memory_order_relaxed)) {
        }
    });
    const bool           ok     = future.valid() && future.sync() == spert::Status::Ok;
    const auto           ns =
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count();
    return { slowest.load(), ns, ok };
}

void Register(spert::Stream & stream, const std::vector<int> & core_counts, bool & failed) {
    // Listing/filtering does not prepare data. Calibration and all core counts
    // reuse the same immutable inputs, prepared site, and scalar reference.
    auto              fixture = std::make_shared<std::unique_ptr<Fixture>>();
    const std::string name    = "rotary_embedding/LightGlue/B2_S512_H256_heads4_interleaved1/f16";
    for (int cores : core_counts) {
        benchmark::RegisterBenchmark((name + "/cores" + std::to_string(cores)).c_str(),
                                     [&, fixture, cores, capacity = core_counts.back()](benchmark::State & state) {
                                         const auto fail = [&](const std::string & message) {
                                             failed = true;
                                             state.SkipWithError(message.c_str());
                                         };
                                         try {
                                             if (!*fixture) {
                                                 *fixture = std::make_unique<Fixture>(capacity);
                                             }
                                             auto & data = **fixture;
                                             data.PoisonOutput();
                                             if (!Launch(stream, data, cores).ok) {
                                                 fail("correctness launch failed");
                                                 return;
                                             }
                                             const auto error = data.Check();
                                             if (!error.empty()) {
                                                 fail(error);
                                                 return;
                                             }
                                             int64_t iterations = 0, kernel_ns = 0, launch_ns = 0;
                                             for (auto _ : state) {
                                                 (void) _;
                                                 const auto time = Launch(stream, data, cores);
                                                 if (!time.ok || time.kernel_ns <= 0) {
                                                     fail("timed launch failed");
                                                     return;
                                                 }
                                                 state.SetIterationTime(time.kernel_ns * 1e-9);
                                                 kernel_ns += time.kernel_ns;
                                                 launch_ns += time.launch_ns;
                                                 ++iterations;
                                             }
                                             if (iterations) {
                                                 state.counters["kernel_us"] = kernel_ns * 1e-3 / iterations;
                                                 state.counters["launch_us"] = launch_ns * 1e-3 / iterations;
                                                 state.counters["cores"]     = cores;
                                             }
                                         } catch (const std::exception & error) {
                                             fail(error.what());
                                         }
                                     })
            ->UseManualTime()
            ->Unit(benchmark::kMicrosecond);
    }
}
}  // namespace

int main(int argc, char ** argv) {
    benchmark::Initialize(&argc, argv);
    if (benchmark::ReportUnrecognizedArguments(argc, argv)) {
        return 1;
    }
    const auto info = spert::backend_info();
    if (!info.num_cores) {
        std::fprintf(stderr, "spert backend has no cores\n");
        return 1;
    }
    spert::Stream stream{ 0 };
    if (!stream.valid() || !stream.core_count()) {
        std::fprintf(stderr, "spert stream could not acquire cores\n");
        return 1;
    }
    const size_t available = std::min<size_t>(info.num_cores, stream.core_count());
    std::printf("spert backend: cores=%zu granted=%u tcm=%zu vlen=%zu; LightGlue BSH, FP16 interleaved\n",
                info.num_cores, stream.core_count(), info.shared_mem_size, info.vlen);
    std::vector<int> cores;
    for (int requested : { 1, 2, 4, 8 }) {
        const int count = std::min<size_t>(requested, available);
        if (cores.empty() || count != cores.back()) {
            cores.push_back(count);
        }
    }
    bool failed = false;
    Register(stream, cores, failed);
    benchmark::RunSpecifiedBenchmarks();
    benchmark::Shutdown();
    return failed ? 1 : 0;
}
