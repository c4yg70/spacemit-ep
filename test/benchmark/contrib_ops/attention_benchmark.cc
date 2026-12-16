// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
// Whole-operator Attention, using the same prepared ABI and worker grid as EPC.
#include "spacemit_ep_core.h"
#include <benchmark/benchmark.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <limits>
#include <locale>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/core.h"
#include "spacemit_epc_core.h"

// Contrib declarations are also emitted inline by the tile compiler.
namespace mlir::speir::speoperator {
int32_t AttentionPrepare(SpineCompilerRuntimeContext *,
                         int64_t,
                         const DLTensor *,
                         int64_t,
                         const DLTensor *,
                         int64_t,
                         const char *);
void    AttentionForward(spert::Context *, void *, const DLTensor *, int64_t, const DLTensor *, int64_t);
}  // namespace mlir::speir::speoperator

namespace {
using namespace mlir::speir;
using namespace mlir::speir::speoperator;

struct Shape {
    int64_t batch, sequence, hidden, heads;
};

constexpr Shape kShapes[] = {
    { 1,  197, 768, 12 },
    { 2,  512, 256, 4  },
    { 64, 49,  96,  3  }
};

void * Allocate(int64_t, int64_t bytes, int64_t) noexcept {
    return std::malloc(bytes);
}

void * AllocateWithId(int64_t handle, int64_t, int64_t bytes, int64_t) noexcept {
    auto * holder = reinterpret_cast<std::unique_ptr<void, decltype(&std::free)> *>(handle);
    void * ptr    = bytes > 0 ? std::malloc(static_cast<size_t>(bytes)) : nullptr;
    holder->reset(ptr);
    return ptr;
}

void Release(int64_t, void * pointer, int64_t) noexcept {
    std::free(pointer);
}

template <typename T> class Fixture {
  public:
    explicit Fixture(Shape shape, uint32_t workers) : spec(shape), shape_{ shape.batch, shape.sequence, shape.hidden } {
        const int64_t count = spec.batch * spec.sequence * spec.hidden;
        strides_            = { spec.sequence * spec.hidden, spec.hidden, 1 };
        for (int operand = 0; operand < 4; ++operand) {
            data_[operand].resize(count);
            if (operand < 3) {
                // Distinct batch/head/token payloads prevent uniform attention
                // from hiding indexing errors. Generation is outside timing.
                for (int64_t i = 0; i < count; ++i) {
                    data_[operand][i] = static_cast<T>(0.6f * std::sin(float(i * 17 + operand * 101 + 1)));
                }
                inputs[operand] = Descriptor(nullptr);
            }
        }
        output                   = Descriptor(nullptr);
        const float        scale = 1.0f / std::sqrt(float(spec.hidden / spec.heads));
        std::ostringstream attributes;
        attributes.imbue(std::locale::classic());
        attributes << "q_num_heads=" << spec.heads
                   << ";q_scale=" << std::setprecision(std::numeric_limits<float>::max_digits10) << scale;
        SpineCompilerRuntimeContext runtime{};
        runtime.abi_version                = kSpineCompilerRuntimeABIVersion;
        runtime.struct_size                = sizeof(runtime);
        runtime.executor_handle            = reinterpret_cast<int64_t>(&workspace_);
        runtime.num_threads                = workers;
        runtime.alloc_with_id_fn           = AllocateWithId;
        runtime.alloc_fn                   = Allocate;
        runtime.free_fn                    = Release;
        void * slot                        = nullptr;
        runtime.contrib_operator_ctx       = &slot;
        runtime.contrib_operator_ctx_count = 1;
        const auto status = AttentionPrepare(&runtime, 0, inputs.data(), 3, &output, 1, attributes.str().c_str());
        site_.reset(slot);
        if (status != 0) {
            throw std::runtime_error("AttentionPrepare rejected benchmark metadata");
        }
        if (BindContribOperatorWorkspace(&runtime, 6000) != 0) {
            throw std::runtime_error("BindContribOperatorWorkspace failed for benchmark");
        }
        for (int operand = 0; operand < 3; ++operand) {
            inputs[operand].data = data_[operand].data();
        }
        output.data = data_[3].data();
        Reference(static_cast<T>(scale));
    }

    Fixture(const Fixture &)             = delete;
    Fixture & operator=(const Fixture &) = delete;

    void Forward(spert::Context * ctx) { AttentionForward(ctx, site_.get(), inputs.data(), 3, &output, 1); }

    void PoisonOutput() {
        std::fill(data_[3].begin(), data_[3].end(), static_cast<T>(std::numeric_limits<float>::quiet_NaN()));
    }

    std::string Check() const {
        // Preserve the established numerical bounds. FP32 allows the
        // public RVV Softmax exp approximation; no performance-specific widening.
        const float tolerance = sizeof(T) == 2 ? 0.002f : 2e-4f;
        for (size_t i = 0; i < expected_.size(); ++i) {
            const float actual = static_cast<float>(data_[3][i]);
            if (!std::isfinite(actual) || !std::isfinite(expected_[i]) || std::abs(actual - expected_[i]) > tolerance) {
                return "output[" + std::to_string(i) + "]=" + std::to_string(actual) +
                       ", reference=" + std::to_string(expected_[i]) + ", atol=" + std::to_string(tolerance);
            }
        }
        return {};
    }

    const Shape             spec;
    std::array<DLTensor, 3> inputs;
    DLTensor                output;

  private:
    DLTensor Descriptor(void * base) const {
        const auto dtype = sizeof(T) == 2 ? ::spacemit::core::dtype::kFloat16 : ::spacemit::core::dtype::kFloat32;
        return ::spacemit::core::MakeTensor(base, dtype, shape_.size(), shape_.data(), strides_.data());
    }

    void Reference(T scale) {
        const int64_t S = spec.sequence, H = spec.hidden, D = H / spec.heads;
        expected_.resize(data_[3].size());
        std::vector<T> scaled_q(data_[0].size());
        for (size_t i = 0; i < scaled_q.size(); ++i) {
            scaled_q[i] = static_cast<T>(float(data_[0][i]) * float(scale));
        }
        std::vector<T> scores(S), probabilities(S);
        for (int64_t b = 0; b < spec.batch; ++b) {
            for (int64_t h = 0; h < spec.heads; ++h) {
                const auto index = [&](int64_t s, int64_t d) {
                    return (b * S + s) * H + h * D + d;
                };
                for (int64_t q = 0; q < S; ++q) {
                    for (int64_t k = 0; k < S; ++k) {
                        float dot = 0;
                        for (int64_t d = 0; d < D; ++d) {
                            dot += float(scaled_q[index(q, d)]) * float(data_[1][index(k, d)]);
                        }
                        scores[k] = static_cast<T>(dot);
                    }
                    const float maximum     = float(*std::max_element(scores.begin(), scores.end()));
                    float       denominator = 0;
                    for (T score : scores) {
                        denominator += std::exp(float(score) - maximum);
                    }
                    for (int64_t k = 0; k < S; ++k) {
                        probabilities[k] = static_cast<T>(std::exp(float(scores[k]) - maximum) / denominator);
                    }
                    for (int64_t d = 0; d < D; ++d) {
                        float sum = 0;
                        for (int64_t k = 0; k < S; ++k) {
                            sum += float(probabilities[k]) * float(data_[2][index(k, d)]);
                        }
                        expected_[index(q, d)] = float(static_cast<T>(sum));
                    }
                }
            }
        }
    }

    std::array<int64_t, 3>                      shape_, strides_;
    std::array<std::vector<T>, 4>               data_;
    std::vector<float>                          expected_;
    std::unique_ptr<void, decltype(&std::free)> site_{ nullptr, &std::free };
    std::unique_ptr<void, decltype(&std::free)> workspace_{ nullptr, &std::free };
};

struct Timing {
    int64_t kernel_ns, launch_ns;
    bool    ok;
};

template <typename T> Timing Launch(spert::Stream & stream, Fixture<T> & fixture, int cores) {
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

template <typename T>
void Register(spert::Stream & stream, Shape shape, const std::vector<int> & core_counts, bool & failed) {
    // Lazy and shared across core counts/calibration: --benchmark_filter and
    // --benchmark_list_tests do not construct unrelated tensors or references.
    auto              fixture = std::make_shared<std::unique_ptr<Fixture<T>>>();
    const std::string name    = "attention/B" + std::to_string(shape.batch) + "_S" + std::to_string(shape.sequence) +
                             "_H" + std::to_string(shape.hidden) + "_heads" + std::to_string(shape.heads) +
                             (sizeof(T) == 2 ? "/f16" : "/f32");
    for (int cores : core_counts) {
        benchmark::RegisterBenchmark(
            (name + "/cores" + std::to_string(cores)).c_str(),
            [&, shape, fixture, cores, capacity = core_counts.back()](benchmark::State & state) {
                const auto fail = [&](const std::string & message) {
                    failed = true;
                    state.SkipWithError(message.c_str());
                };
                try {
                    if (!*fixture) {
                        *fixture = std::make_unique<Fixture<T>>(shape, capacity);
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
                        const double flops = 4.0 * shape.batch * shape.sequence * shape.sequence * shape.hidden;
                        state.counters["GEMM_GFLOP/s"] = flops * iterations / kernel_ns;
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
    std::printf("spert backend: cores=%zu tcm=%zu vlen=%zu; BSH, query scale=1/sqrt(head_dim)\n", info.num_cores,
                info.shared_mem_size, info.vlen);
    if (!info.num_cores) {
        return 1;
    }
    spert::Stream stream{ 0 };
    if (!stream.valid()) {
        return 1;
    }
    std::vector<int> cores{ 1 };
    for (int requested : { 2, 4, 8 }) {
        const int count = std::min<size_t>(requested, info.num_cores);
        if (count != cores.back()) {
            cores.push_back(count);
        }
    }
    bool failed = false;
    for (Shape shape : kShapes) {
        Register<float>(stream, shape, cores, failed);
        Register<_Float16>(stream, shape, cores, failed);
    }
    benchmark::RunSpecifiedBenchmarks();
    benchmark::Shutdown();
    return failed ? 1 : 0;
}
