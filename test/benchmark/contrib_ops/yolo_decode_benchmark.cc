// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Benchmark for the whole-operator YoloDecodeForward contrib op (the tile
// compiler's `pd_op.yolo_decode` ABI, see doc/tile_compiler/operator_call.md).
//
// The op is launched through the Spert runtime exactly as the JIT'd region
// launches it -- one grid covering the worker cores, each worker decoding its
// own slice of the N*F plane -- so the numbers include the real partition and
// the real per-worker scratch, not a single-core rendering of the loop.
//
// Two rows are reported per case: the current operator and the pre-vectorization
// element-wise reference (`baseline`, kept here as the "before" number). Both
// write the same DDR tensors and read the same TCM/scratch budget; the baseline
// is the scalar implementation this op shipped with, so the ratio is the win the
// vectorized path buys at detector shapes -- shapes the small end-to-end
// fixture cannot represent (N*F = 8400 positions, not 14).
//
// Every case also checks the two implementations against each other before it
// is timed, so a vector-path regression at production shapes fails here rather
// than silently reporting a fast wrong answer.

#include "spacemit_ep_core.h"
#include <benchmark/benchmark.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "core/core.h"
#include "spacemit_epc_core.h"

// The ABI the tile compiler emits calls to (namespace and all). It has no shared
// header by design -- codegen inlines the declarations into each generated unit --
// so the benchmark restates both entry points; getting either wrong is a link
// error, not a silent divergence.
namespace mlir::speir::speoperator {
int32_t YoloDecodePrepare(mlir::speir::SpineCompilerRuntimeContext * rt_ctx,
                          int64_t                                    site,
                          const DLTensor *                           inputs,
                          int64_t                                    input_size,
                          const DLTensor *                           outputs,
                          int64_t                                    output_size,
                          const char *                               attributes);
void    YoloDecodeForward(spert::Context * ctx,
                          void *           operator_ctx,
                          const DLTensor * inputs,
                          int64_t          input_size,
                          const DLTensor * outputs,
                          int64_t          output_size);
}  // namespace mlir::speir::speoperator

namespace {

constexpr int64_t kCacheLine = 64;

// ------------------------------------------------------------------------- //
// Host tensors
// ------------------------------------------------------------------------- //

// Owns one cache-line aligned DDR allocation addressed by the NCW element strides
// the operator ABI uses.
class Tensor {
  public:
    Tensor(std::vector<int64_t> shape, int64_t element_bytes) :
        shape_(std::move(shape)),
        element_bytes_(element_bytes) {
        strides_.resize(shape_.size());
        int64_t stride = 1;
        for (size_t axis = shape_.size(); axis-- > 0;) {
            strides_[axis] = stride;
            stride *= shape_[axis];
        }
        bytes_      = static_cast<size_t>(stride) * element_bytes_;
        // The operator never requires alignment, but unaligned DDR reads would
        // measure the host allocator instead of the op.
        void * data = nullptr;
        if (posix_memalign(&data, kCacheLine, std::max<size_t>(bytes_, kCacheLine)) != 0) {
            throw std::bad_alloc();
        }
        data_ = static_cast<unsigned char *>(data);
        std::memset(data_, 0, std::max<size_t>(bytes_, kCacheLine));
    }

    ~Tensor() { std::free(data_); }

    Tensor(const Tensor &)             = delete;
    Tensor & operator=(const Tensor &) = delete;

    DLTensor Memref(DLDataType dtype) const {
        return ::spacemit::core::MakeTensor(data_, dtype, shape_.size(), shape_.data(), strides_.data());
    }

    size_t Bytes() const { return bytes_; }

    // Deterministic payload: the decode stages are all monotone in their
    // inputs, so a spread that covers both signs exercises every branch
    // (max/exp/normalize, both sigmoid arms) without needing a real detector.
    // The values are written in the tensor's own dtype -- bit-casting a float
    // pattern into fp16 would hand the operator NaN/Inf/subnormal lanes, which
    // no real detector produces and which the two implementations are allowed to
    // disagree about.
    void Fill(int64_t salt) {
        const size_t elements = bytes_ / static_cast<size_t>(element_bytes_);
        for (size_t i = 0; i < elements; ++i) {
            const int64_t pattern = static_cast<int64_t>(i) + salt;
            const float   value   = -0.6f + 1.2f * static_cast<float>((pattern * 7) % 23) / 22.0f;
            if (element_bytes_ == 2) {
                reinterpret_cast<_Float16 *>(data_)[i] = static_cast<_Float16>(value);
            } else {
                reinterpret_cast<float *>(data_)[i] = value;
            }
        }
    }

    unsigned char * Raw() { return data_; }

  private:
    std::vector<int64_t> shape_;
    std::vector<int64_t> strides_;
    int64_t              element_bytes_;
    size_t               bytes_ = 0;
    unsigned char *      data_  = nullptr;
};

// ------------------------------------------------------------------------- //
// Cases
// ------------------------------------------------------------------------- //

struct Case {
    const char * name;
    int64_t      batch;
    int64_t      features;  // F, the decoded position count
    int64_t      bins;      // X, DFL projection bins
    int64_t      classes;   // C
    int64_t      half;      // G/2 box coordinate pairs
    bool         fp16;
    // Raw layout: false is NCW [N, G*X+C, F], true is NWC [N, F, G*X+C]. The two
    // are the same logical tensor in a different order, so the same payload
    // covers both and the results must agree.
    bool         position_major{ false };
};

// yolov8n/s/m share [1, 4X + C, 8400]; the batched entry exercises the
// N-partition the operator owns rather than the per-worker one. The small entry
// is a shape a person can reproduce by hand, which makes a failure it reports
// directly attributable rather than "somewhere in 8400 positions".
constexpr Case kCases[] = {
    { "yolov8/f16",     1, 8400, 16, 80, 2, true,  false },
    { "yolov8/f32",     1, 8400, 16, 80, 2, false, false },
    { "yolov8_nwc/f16", 1, 8400, 16, 80, 2, true,  true  },
    { "yolov8_nwc/f32", 1, 8400, 16, 80, 2, false, true  },
    { "yolov8_n4/f16",  4, 8400, 16, 80, 2, true,  false },
    { "small/f16",      1, 32,   4,  3,  2, true,  false },
    { "small/f32",      1, 32,   4,  3,  2, false, false },
    { "small_nwc/f16",  1, 32,   4,  3,  2, true,  true  },
    { "small_nwc/f32",  1, 32,   4,  3,  2, false, true  },
};

DLDataType DTypeOf(const Case & c) {
    return c.fp16 ? ::spacemit::core::dtype::kFloat16 : ::spacemit::core::dtype::kFloat32;
}

int64_t ElementBytes(const Case & c) {
    return c.fp16 ? 2 : 4;
}

// The memory the op is obliged to touch: raw in, output out. Offsets, divisor
// and scale are tensor operands but negligible in size.
double MandatoryBytes(const Case & c) {
    const int64_t grid  = 2 * c.half;
    const int64_t bytes = ElementBytes(c);
    return static_cast<double>(c.batch * c.features * (grid * c.bins + c.classes + grid + c.classes) * bytes);
}

// ------------------------------------------------------------------------- //
// Pre-vectorization reference
// ------------------------------------------------------------------------- //
//
// The element-wise implementation this operator shipped with. It is the
// correctness oracle for the current one and the "before" row of the benchmark,
// so it is deliberately left in the shape it had: per element std::exp, three
// passes over the DFL bins, and no worker scratch.
namespace baseline {

template <typename T> float Round(float value) {
    return static_cast<float>(static_cast<T>(value));
}

template <typename T> float Load(const DLTensor & value, int64_t offset) {
    T result;
    std::memcpy(&result, static_cast<const T *>(value.data) + offset, sizeof(T));
    return static_cast<float>(result);
}

template <typename T> void Store(const DLTensor & value, int64_t offset, float result) {
    const T narrowed = static_cast<T>(result);
    std::memcpy(static_cast<T *>(value.data) + offset, &narrowed, sizeof(T));
}

int64_t Offset3(const DLTensor & value, int64_t n, int64_t c, int64_t f) {
    return n * value.strides[0] + c * value.strides[1] + f * value.strides[2];
}

int64_t BroadcastOffset3(const DLTensor & value, int64_t n, int64_t c, int64_t f) {
    return Offset3(value, value.shape[0] == 1 ? 0 : n, c, value.shape[2] == 1 ? 0 : f);
}

template <typename T>
float Project(const DLTensor & input, const DLTensor & weight, int64_t n, int64_t side, int64_t f) {
    const int64_t bins    = weight.shape[1];
    const int64_t base    = Offset3(input, n, side * bins, f);
    float         maximum = -std::numeric_limits<float>::infinity();
    for (int64_t r = 0; r < bins; ++r) {
        const float value = Load<T>(input, base + r * input.strides[1]);
        if (std::isnan(value)) {
            return std::numeric_limits<float>::quiet_NaN();
        }
        maximum = std::max(maximum, value);
    }
    float denominator = 0.0f;
    for (int64_t r = 0; r < bins; ++r) {
        denominator += std::exp(Load<T>(input, base + r * input.strides[1]) - maximum);
    }
    float result = 0.0f;
    for (int64_t r = 0; r < bins; ++r) {
        const float probability =
            Round<T>(std::exp(Load<T>(input, base + r * input.strides[1]) - maximum) / denominator);
        result += probability * Load<T>(weight, r * weight.strides[1]);
    }
    return Round<T>(result);
}

template <typename T> void Run(const DLTensor * inputs, DLTensor & output, int64_t begin, int64_t end) {
    const auto &  input       = inputs[0];
    const int64_t half        = inputs[2].shape[1];
    const int64_t grid        = 2 * half;
    const int64_t classes     = output.shape[1] - grid;
    const int64_t fm          = input.shape[2];
    const int64_t class_start = grid * inputs[1].shape[1];
    const float   divisor     = Load<T>(inputs[4], 0);
    for (int64_t point = begin; point < end; ++point) {
        const int64_t n     = point / fm;
        const int64_t f     = point % fm;
        const float   scale = Load<T>(inputs[5], (inputs[5].shape[1] == 1 ? 0 : f) * inputs[5].strides[1]);
        for (int64_t axis = 0; axis < half; ++axis) {
            const float d_first  = Project<T>(input, inputs[1], n, axis, f);
            const float d_second = Project<T>(input, inputs[1], n, half + axis, f);
            const float a        = Round<T>(Load<T>(inputs[2], BroadcastOffset3(inputs[2], n, axis, f)) - d_first);
            const float b        = Round<T>(Load<T>(inputs[3], BroadcastOffset3(inputs[3], n, axis, f)) + d_second);
            const float width    = Round<T>(b - a);
            const float sum      = Round<T>(a + b);
            const float center   = Round<T>(sum / divisor);
            Store<T>(output, Offset3(output, n, axis, f), center * scale);
            Store<T>(output, Offset3(output, n, half + axis, f), width * scale);
        }
        for (int64_t c = 0; c < classes; ++c) {
            const float value       = Load<T>(input, Offset3(input, n, class_start + c, f));
            const float exponential = std::exp(value >= 0.0f ? -value : value);
            const float sigmoid     = value >= 0.0f ? 1.0f / (1.0f + exponential) : exponential / (1.0f + exponential);
            Store<T>(output, Offset3(output, n, grid + c, f), sigmoid);
        }
    }
}

void Decode(const DLTensor * inputs, DLTensor & output, int64_t begin, int64_t end, DLDataType dtype) {
    if (dtype == ::spacemit::core::dtype::kFloat16) {
        Run<_Float16>(inputs, output, begin, end);
    } else {
        Run<float>(inputs, output, begin, end);
    }
}

}  // namespace baseline

// ------------------------------------------------------------------------- //
// Fixture
// ------------------------------------------------------------------------- //

// One case's DDR tensors plus the descriptors handed to the operator. The
// worker scratch stays the runtime's: the operator must fit its DFL staging in
// the shared buffer it is given, and that budget is part of what is measured.
class Fixture {
  public:
    explicit Fixture(const Case & spec) :
        spec_(spec),
        raw_(RawShape(spec), ElementBytes(spec)),
        weight_({ 1, spec.bins, 1, 1 }, ElementBytes(spec)),
        left_({ 1, spec.half, spec.features }, ElementBytes(spec)),
        right_({ spec.batch, spec.half, 1 }, ElementBytes(spec)),
        divisor_({ 1 }, ElementBytes(spec)),
        scale_({ 1, spec.features }, ElementBytes(spec)),
        output_({ spec.batch, 2 * spec.half + spec.classes, spec.features }, ElementBytes(spec)) {
        raw_.Fill(1);
        weight_.Fill(2);
        left_.Fill(3);
        right_.Fill(4);
        // The divisor must not be zero; the payload generator can produce one.
        if (spec.fp16) {
            *reinterpret_cast<_Float16 *>(divisor_.Raw()) = static_cast<_Float16>(2.0f);
        } else {
            *reinterpret_cast<float *>(divisor_.Raw()) = 2.0f;
        }
        scale_.Fill(6);
        const auto dtype = DTypeOf(spec);
        inputs_          = { raw_.Memref(dtype),   weight_.Memref(dtype),  left_.Memref(dtype),
                             right_.Memref(dtype), divisor_.Memref(dtype), scale_.Memref(dtype) };
        oracle_raw_      = std::make_unique<Tensor>(OracleView(spec), ElementBytes(spec));
        if (spec.position_major) {
            // Element (n, c, f) of the channel-major copy is element (n, f, c) of
            // the position-major raw: the same logical tensor, addressed the way
            // the reference implementation reads it.
            const int64_t channels = 2 * spec.half * spec.bins + spec.classes;
            for (int64_t n = 0; n < spec.batch; ++n) {
                for (int64_t c = 0; c < channels; ++c) {
                    for (int64_t f = 0; f < spec.features; ++f) {
                        CopyElement(raw_, (n * spec.features + f) * channels + c, *oracle_raw_,
                                    (n * channels + c) * spec.features + f, ElementBytes(spec));
                    }
                }
            }
        } else {
            CopyElement(raw_, 0, *oracle_raw_, -1, ElementBytes(spec));
        }
        oracle_inputs_ = { oracle_raw_->Memref(dtype), weight_.Memref(dtype),  left_.Memref(dtype),
                           right_.Memref(dtype),       divisor_.Memref(dtype), scale_.Memref(dtype) };
    }

    // The raw in the case's own layout. The oracle reads a channel-major copy of
    // the same values, so a mismatch can only come from the operator.
    static std::vector<int64_t> RawShape(const Case & spec) {
        const int64_t channels = 2 * spec.half * spec.bins + spec.classes;
        return spec.position_major ? std::vector<int64_t>{ spec.batch, spec.features, channels } :
                                     std::vector<int64_t>{ spec.batch, channels, spec.features };
    }

    DLTensor * Inputs() { return inputs_.data(); }

    // The descriptors the element-wise reference reads. Only the raw differs:
    // the reference is channel-major, so a position-major case hands it the copy.
    DLTensor * OracleInputs() { return oracle_inputs_.data(); }

    DLTensor Output() { return output_.Memref(DTypeOf(spec_)); }

    size_t OutputBytes() const { return output_.Bytes(); }

    // The output is compared element by element, so it is read in its own dtype;
    // sizing the vector as bytes / sizeof(float) would silently check only half
    // of an fp16 tensor.
    std::vector<float> OutputFloats() {
        const size_t       elements = output_.Bytes() / static_cast<size_t>(ElementBytes(spec_));
        std::vector<float> values(elements);
        for (size_t i = 0; i < elements; ++i) {
            values[i] = spec_.fp16 ? static_cast<float>(reinterpret_cast<const _Float16 *>(output_.Raw())[i]) :
                                     reinterpret_cast<const float *>(output_.Raw())[i];
        }
        return values;
    }

    // A worker's slice of the N*F plane: the same quotient/remainder partition
    // both implementations own.
    static void SliceOf(int64_t total, int64_t worker, int64_t workers, int64_t * begin, int64_t * end) {
        const int64_t quotient  = total / workers;
        const int64_t remainder = total % workers;
        *begin                  = worker * quotient + std::min(worker, remainder);
        *end                    = *begin + quotient + (worker < remainder ? 1 : 0);
    }

    double MandatoryBytes() const { return ::MandatoryBytes(spec_); }

    const Case & Spec() const { return spec_; }

  private:
    // The channel-major shape a case is compared in: the raw's own shape unless
    // it is stored position-major.
    static std::vector<int64_t> OracleView(const Case & spec) {
        const int64_t channels = 2 * spec.half * spec.bins + spec.classes;
        return { spec.batch, channels, spec.features };
    }

    // One element in the tensor's own dtype. A negative `target` copies the whole
    // tensor; otherwise element `index` of `from` lands at element `target` of
    // `to`, which is how a position-major payload is handed to the channel-major
    // reference.
    static void CopyElement(Tensor & from, int64_t index, Tensor & to, int64_t target, int64_t element_bytes) {
        if (target < 0) {
            std::memcpy(to.Raw(), from.Raw(), from.Bytes());
            return;
        }
        std::memcpy(to.Raw() + static_cast<size_t>(target) * element_bytes,
                    from.Raw() + static_cast<size_t>(index) * element_bytes, static_cast<size_t>(element_bytes));
    }

    Case                    spec_;
    Tensor                  raw_, weight_, left_, right_, divisor_, scale_, output_;
    std::unique_ptr<Tensor> oracle_raw_;
    std::vector<DLTensor>   inputs_, oracle_inputs_;
};

// The region executor normally supplies the allocation hooks and owns the site
// table; there is no executor in a standalone benchmark, so this is the smallest
// host that satisfies the contract: one site, one slot, host-heap allocation.
// Prepare is called once, on this thread, exactly as the generated ForwardPrepare
// calls it, and the timed loop then only reads the slot.
class PreparedSite {
  public:
    explicit PreparedSite(Fixture & fixture) {
        for (int64_t i = 0; i < kInputCount; ++i) {
            metadata_[i]      = fixture.Inputs()[i];
            metadata_[i].data = nullptr;
        }
        metadata_output_                    = fixture.Output();
        metadata_output_.data               = nullptr;
        slots_[0]                           = nullptr;
        runtime_                            = {};
        runtime_.abi_version                = mlir::speir::kSpineCompilerRuntimeABIVersion;
        runtime_.struct_size                = sizeof(runtime_);
        runtime_.executor_handle            = reinterpret_cast<int64_t>(this);
        runtime_.alloc_fn                   = &Allocate;
        runtime_.free_fn                    = &Release;
        runtime_.contrib_operator_ctx       = slots_;
        runtime_.contrib_operator_ctx_count = 1;
        // The benchmarks drive the ABI directly, so they pass the same
        // serialized attribute text the generated unit bakes in for this case.
        const Case &      spec              = fixture.Spec();
        const std::string attributes        = "classnum=" + std::to_string(spec.classes) +
                                       ";data_format=" + (spec.position_major ? "NWC" : "NCW") +
                                       ";gridnum=" + std::to_string(2 * spec.half) + ";out_format=NCW";
        prepared_ = mlir::speir::speoperator::YoloDecodePrepare(&runtime_, 0, metadata_, kInputCount, &metadata_output_,
                                                                1, attributes.c_str()) == 0;
    }

    ~PreparedSite() { Release(reinterpret_cast<int64_t>(this), slots_[0], 0); }

    bool Prepared() const { return prepared_; }

    void * Context() const { return slots_[0]; }

  private:
    static constexpr int64_t kInputCount = 6;

    static void * Allocate(int64_t, int64_t size, int64_t) noexcept {
        void * result = nullptr;
        return ::posix_memalign(&result, kCacheLine, static_cast<size_t>(size)) == 0 ? result : nullptr;
    }

    static void Release(int64_t, void * buffer, int64_t) noexcept { std::free(buffer); }

    DLTensor                                 metadata_[kInputCount];
    DLTensor                                 metadata_output_;
    void *                                   slots_[1];
    mlir::speir::SpineCompilerRuntimeContext runtime_;
    bool                                     prepared_{ false };
};

// Runs one launch on `cores` workers and returns the slowest tile's kernel time
// plus the whole launch's wall time.
struct LaunchTime {
    int64_t kernel_ns = 0;
    int64_t wall_ns   = 0;
    bool    ok        = true;
};

template <typename Body> LaunchTime TimeLaunch(spert::Stream & stream, int64_t cores, Body body) {
    std::atomic<int64_t> slowest{ 0 };
    bool                 failed = false;
    const auto           start  = std::chrono::steady_clock::now();
    auto                 future = stream.launch(spert::Grid{ static_cast<uint32_t>(cores) }, [&](spert::Context * ctx) {
        const auto tile_start = std::chrono::steady_clock::now();
        body(ctx);
        const auto tile_end = std::chrono::steady_clock::now();
        const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(tile_end - tile_start).count();
        int64_t    seen = slowest.load(std::memory_order_relaxed);
        while (seen < ns && !slowest.compare_exchange_weak(seen, ns)) {
        }
    });
    if (!future.valid()) {
        return { 0, 0, false };
    }
    failed         = future.sync() != spert::Status::Ok;
    const auto end = std::chrono::steady_clock::now();
    return { slowest.load(), std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count(), !failed };
}

// ------------------------------------------------------------------------- //
// Correctness gate
// ------------------------------------------------------------------------- //

// Compares the operator against the element-wise reference on the case's full
// payload before anything is timed. fp16 is compared with the same tolerance
// the tile-compiler end-to-end test grants the fused op: both paths round
// inside the kernel, and the vector one rounds different intermediates.
bool MatchesBaseline(spert::Stream & stream, const Case & spec, int64_t cores, std::string * message) {
    Fixture      live(spec);
    Fixture      oracle(spec);
    PreparedSite site(live);
    if (!site.Prepared()) {
        *message = "the operator's Prepare rejected the case";
        return false;
    }

    auto status = [&](Fixture & fixture, bool reference) {
        return TimeLaunch(stream, cores, [&](spert::Context * ctx) {
            const int64_t total = spec.batch * spec.features;
            int64_t       begin = 0, end = 0;
            Fixture::SliceOf(total, ctx->program_id(0), ctx->grid_dim(0), &begin, &end);
            auto output = fixture.Output();
            if (reference) {
                baseline::Decode(fixture.OracleInputs(), output, begin, end, DTypeOf(spec));
            } else {
                mlir::speir::speoperator::YoloDecodeForward(ctx, site.Context(), fixture.Inputs(), 6, &output, 1);
            }
        });
    };
    if (!status(live, false).ok || !status(oracle, true).ok) {
        *message = "launch failed during the correctness gate";
        return false;
    }

    const auto   actual      = live.OutputFloats();
    const auto   expected    = oracle.OutputFloats();
    const double tolerance   = spec.fp16 ? 5e-2 : 1e-3;
    int64_t      worst_index = -1;
    int64_t      mismatches  = 0;
    double       worst       = 0.0;
    for (size_t i = 0; i < actual.size(); ++i) {
        const double diff  = std::fabs(static_cast<double>(actual[i]) - expected[i]);
        const double scale = std::max(1.0, std::fabs(static_cast<double>(expected[i])));
        if (diff / scale > tolerance) {
            ++mismatches;
            if (diff / scale > worst) {
                worst       = diff / scale;
                worst_index = static_cast<int64_t>(i);
            }
        }
    }
    if (worst_index >= 0) {
        // A mismatch is much easier to attribute when it names the output row it
        // sits in rather than a flat offset into the [N, G + C, F] tensor.
        const int64_t grid    = 2 * spec.half;
        const int64_t row     = worst_index / spec.features;
        const int64_t column  = worst_index % spec.features;
        const int64_t batch   = row / (grid + spec.classes);
        const int64_t channel = row % (grid + spec.classes);
        const char *  kind    = channel < spec.half ? "center" : channel < grid ? "size" : "class";
        *message = std::to_string(mismatches) + " of " + std::to_string(actual.size()) + " elements differ; worst " +
                   std::to_string(worst) + " relative at batch " + std::to_string(batch) + " channel " +
                   std::to_string(channel) + " (" + kind + ") column " + std::to_string(column) + ": " +
                   std::to_string(actual[worst_index]) + " vs " + std::to_string(expected[worst_index]);
        return false;
    }
    return true;
}

// ------------------------------------------------------------------------- //
// Benchmarks
// ------------------------------------------------------------------------- //

struct GateState {
    bool        checked = false;
    bool        ok      = false;
    std::string message;
};

// `cores` is the launch grid, not the stream size: the stream holds the whole
// core grant for the run (creating one per iteration would measure core
// check-out), and the grid selects how many workers the op is partitioned over.
void RunCase(benchmark::State &                 state,
             spert::Stream &                    stream,
             const Case &                       spec,
             int64_t                            cores,
             bool                               reference,
             const std::shared_ptr<GateState> & gate,
             bool &                             failed) {
    if (!gate->checked) {
        gate->ok      = MatchesBaseline(stream, spec, cores, &gate->message);
        gate->checked = true;
        if (!gate->ok) {
            std::fprintf(stderr, "[%s cores=%lld] correctness gate failed: %s\n", spec.name, (long long) cores,
                         gate->message.c_str());
        }
    }
    if (!gate->ok) {
        failed = true;
        state.SkipWithError(gate->message.c_str());
        return;
    }

    Fixture      fixture(spec);
    PreparedSite site(fixture);
    if (!site.Prepared()) {
        failed = true;
        state.SkipWithError("the operator's Prepare rejected the case");
        return;
    }
    int64_t launches = 0, total_kernel_ns = 0, total_wall_ns = 0;
    for (auto _ : state) {
        (void) _;
        const LaunchTime timing = TimeLaunch(stream, cores, [&](spert::Context * ctx) {
            const int64_t total = spec.batch * spec.features;
            int64_t       begin = 0, end = 0;
            Fixture::SliceOf(total, ctx->program_id(0), ctx->grid_dim(0), &begin, &end);
            auto output = fixture.Output();
            if (reference) {
                baseline::Decode(fixture.OracleInputs(), output, begin, end, DTypeOf(spec));
            } else {
                mlir::speir::speoperator::YoloDecodeForward(ctx, site.Context(), fixture.Inputs(), 6, &output, 1);
            }
        });
        if (!timing.ok || timing.kernel_ns <= 0) {
            failed = true;
            state.SkipWithError("launch failed");
            return;
        }
        // Every worker must finish before the outputs are comparable, so the
        // iteration time is the slowest tile's kernel time.
        state.SetIterationTime(static_cast<double>(timing.kernel_ns) * 1e-9);
        ++launches;
        total_kernel_ns += timing.kernel_ns;
        total_wall_ns += timing.wall_ns;
    }

    if (launches == 0) {
        return;
    }
    const double bytes          = fixture.MandatoryBytes();
    state.counters["kernel_us"] = 1e-3 * static_cast<double>(total_kernel_ns) / launches;
    state.counters["launch_us"] = 1e-3 * static_cast<double>(total_wall_ns) / launches;
    state.counters["GB/s"]      = bytes * launches / static_cast<double>(total_kernel_ns);
    state.counters["cores"]     = static_cast<double>(cores);
}

// Registers both rows of one case. The correctness gate runs lazily on first
// execution so --benchmark_list_tests and --benchmark_filter skip unrelated cases.
void RegisterCase(spert::Stream & stream, const Case & spec, const std::vector<int64_t> & core_counts, bool & failed) {
    for (int64_t cores : core_counts) {
        auto              gate   = std::make_shared<GateState>();
        const std::string suffix = "/cores" + std::to_string(cores);
        benchmark::RegisterBenchmark(("yolo_decode/" + std::string(spec.name) + suffix).c_str(),
                                     [&stream, &spec, cores, gate, &failed](benchmark::State & state) {
                                         RunCase(state, stream, spec, cores, /*reference=*/false, gate, failed);
                                     })
            ->UseManualTime()
            ->Unit(benchmark::kMicrosecond);
        benchmark::RegisterBenchmark(("yolo_decode_baseline/" + std::string(spec.name) + suffix).c_str(),
                                     [&stream, &spec, cores, gate, &failed](benchmark::State & state) {
                                         RunCase(state, stream, spec, cores, /*reference=*/true, gate, failed);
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

    const spert::BackendInfo info = spert::backend_info();
    std::printf("spert backend: cores=%zu tcm=%zu vlen=%zu\n", info.num_cores, info.shared_mem_size, info.vlen);
    if (info.num_cores == 0) {
        std::fprintf(stderr, "no spert backend available\n");
        return 1;
    }

    // One grant for the whole run: the benchmark measures the operator, not
    // core check-out. The single-core row stays meaningful because the grid
    // decides how many workers decode.
    spert::Stream stream{ 0 };
    if (!stream.valid()) {
        std::fprintf(stderr, "failed to create a spert stream\n");
        return 1;
    }

    std::vector<int64_t> core_counts{ 1 };
    if (info.num_cores > 1) {
        core_counts.push_back(std::min<int64_t>(static_cast<int64_t>(info.num_cores), 8));
    }

    bool failed = false;
    for (const Case & spec : kCases) {
        RegisterCase(stream, spec, core_counts, failed);
    }

    benchmark::RunSpecifiedBenchmarks();
    benchmark::Shutdown();
    return failed ? 1 : 0;
}
