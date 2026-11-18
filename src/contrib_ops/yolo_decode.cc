// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// pd_op.yolo_decode: the fused DFL decode. TWO ENTRY POINTS. YoloDecodePrepare
// runs once per region compile on the host thread, before any storage exists, so
// its descriptors carry metadata only (base == nullptr): it validates the
// metadata schema, decides whether the row-dense fused path applies, and resolves
// the sigmoid kernel into the site's context. YoloDecodeForward then runs once per
// worker and reads that context. The context is raw allocator memory that is never
// constructed and never destroyed, so it holds a POINTER to the process-wide
// kernel definition -- a std::function member would need a destructor the ABI
// never runs -- and nothing that depends on a storage address: the worker's
// staging window into its own shared buffer is computed per call.
#include "contrib_ops/yolo_decode.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>

#ifdef __riscv_v_intrinsic
#include "riscv_vector.h"
#endif

#include "spe_kernel_cxx_helper.h"
#include "spert.hpp"
// Provides SPINE_CACHE_LINE and, through it, the SpineCoreInfo lookup that maps
// the Spert backend to the kernel registry's `march` word.
#include "core/cpu_utils.h"

namespace mlir::speir::speoperator {
using ::spacemit::core::SpineDType;
using ::spacemit::core::SpineMemref;

namespace {

[[noreturn]] void Fail(const char * reason) {
    std::fprintf(stderr, "YoloDecodeForward: %s\n", reason);
    std::abort();
}

bool ValidDescriptor(const SpineMemref & value, int64_t rank, bool output) {
    if (value.rank != rank || value.reserved != 0 || value.base == nullptr ||
        (rank > 0 && (value.shape == nullptr || value.strides == nullptr))) {
        return false;
    }
    if (value.dtype != SpineDType::kFloat16 && value.dtype != SpineDType::kFloat32) {
        return false;
    }
    // Bound the absolute byte span without constructing unvalidated pointers.
    uint64_t   span  = value.dtype == SpineDType::kFloat16 ? 2 : 4;
    const auto limit = static_cast<uint64_t>(std::numeric_limits<ptrdiff_t>::max());
    for (int64_t axis = 0; axis < rank; ++axis) {
        if (value.shape[axis] <= 0 || (output && value.shape[axis] > 1 && value.strides[axis] == 0)) {
            return false;
        }
        const auto stride = value.strides[axis] < 0 ? uint64_t{ 0 } - static_cast<uint64_t>(value.strides[axis]) :
                                                      static_cast<uint64_t>(value.strides[axis]);
        const auto count  = static_cast<uint64_t>(value.shape[axis] - 1);
        if (count > 0 && stride > (limit - span) / count) {
            return false;
        }
        span += count * stride;
    }
    return true;
}

template <typename T> float Round(float value) {
    return static_cast<float>(static_cast<T>(value));
}

template <typename T> float Load(const SpineMemref & value, int64_t offset) {
    T result;
    std::memcpy(&result, static_cast<const unsigned char *>(value.base) + offset, sizeof(T));
    return static_cast<float>(result);
}

template <typename T> void Store(const SpineMemref & value, int64_t offset, float result) {
    const T narrowed = static_cast<T>(result);
    std::memcpy(static_cast<unsigned char *>(value.base) + offset, &narrowed, sizeof(T));
}

// The op's attributes arrive as `key=value;...` (see the ABI note in
// spine_compiler_runtime_context.h). Prepare parses them once per region compile,
// so the raw's layout is decided from what the compiler bound rather than
// inferred from descriptor shapes, and anything unrecognized is a hard failure.
struct YoloDecodeAttributes {
    bool position_major{ false };
};

const char * ParseAttributes(const char * text, YoloDecodeAttributes * attributes) {
    if (text == nullptr) {
        return "missing operator attributes";
    }
    const std::string encoded(text);
    size_t            at = 0;
    while (at <= encoded.size()) {
        const size_t      next  = encoded.find(';', at);
        const std::string entry = encoded.substr(at, next == std::string::npos ? std::string::npos : next - at);
        if (!entry.empty()) {
            const size_t split = entry.find('=');
            if (split == std::string::npos) {
                return "malformed operator attribute";
            }
            const std::string key = entry.substr(0, split), value = entry.substr(split + 1);
            if (key == "data_format") {
                if (value == "NCW") {
                    attributes->position_major = false;
                } else if (value == "NWC") {
                    attributes->position_major = true;
                } else {
                    return "data_format must be NCW or NWC";
                }
            } else if (key == "out_format" && value != "NCW") {
                return "only out_format NCW is supported";
            }
        }
        if (next == std::string::npos) {
            break;
        }
        at = next + 1;
    }
    return nullptr;
}

int64_t Offset3(const SpineMemref & value, int64_t n, int64_t c, int64_t f) {
    return n * value.strides[0] + c * value.strides[1] + f * value.strides[2];
}

int64_t BroadcastOffset3(const SpineMemref & value, int64_t n, int64_t c, int64_t f) {
    return Offset3(value, value.shape[0] == 1 ? 0 : n, c, value.shape[2] == 1 ? 0 : f);
}

// The raw is the only operand whose axis order the operator declares: NCW is
// channel major ([N, G*X+C, F]) and NWC is position major ([N, F, G*X+C]). The
// offsets, the divider, the scale and the output stay channel major either way,
// so the raw's two trailing axes are the only ones that swap.
int64_t ChannelAxis(bool position_major) {
    return position_major ? 2 : 1;
}

int64_t PositionAxis(bool position_major) {
    return position_major ? 1 : 2;
}

// Element (n, channel, position) of the raw, in its declared axis order.
int64_t RawOffset(const SpineMemref & raw, int64_t n, int64_t channel, int64_t position, bool position_major) {
    return n * raw.strides[0] + (position_major ? position * raw.strides[1] + channel * raw.strides[2] :
                                                  channel * raw.strides[1] + position * raw.strides[2]);
}

template <typename T>
float Project(const SpineMemref & input,
              const SpineMemref & weight,
              int64_t             n,
              int64_t             side,
              int64_t             f,
              bool                position_major) {
    const int64_t bins       = weight.shape[1];
    const int64_t base       = RawOffset(input, n, side * bins, f, position_major);
    const int64_t bin_stride = input.strides[ChannelAxis(position_major)];
    float         maximum    = -std::numeric_limits<float>::infinity();
    for (int64_t r = 0; r < bins; ++r) {
        const float value = Load<T>(input, base + r * bin_stride);
        if (std::isnan(value)) {
            return std::numeric_limits<float>::quiet_NaN();
        }
        maximum = std::max(maximum, value);
    }
    // A +Inf or all -Inf distribution produces NaN; finite/-Inf mixes are valid.
    // Three reads avoid O(X) worker stack arrays or full-tensor intermediates.
    float denominator = 0.0f;
    for (int64_t r = 0; r < bins; ++r) {
        denominator += std::exp(Load<T>(input, base + r * bin_stride) - maximum);
    }
    float result = 0.0f;
    for (int64_t r = 0; r < bins; ++r) {
        const float probability = Round<T>(std::exp(Load<T>(input, base + r * bin_stride) - maximum) / denominator);
        result += probability * Load<T>(weight, r * weight.strides[1]);
    }
    return Round<T>(result);
}

template <typename T>
void Run(const SpineMemref * inputs, SpineMemref & output, int64_t begin, int64_t end, bool position_major) {
    const auto &  input       = inputs[0];
    const int64_t half        = inputs[2].shape[1];
    const int64_t grid        = 2 * half;
    const int64_t classes     = output.shape[1] - grid;
    const int64_t fm          = input.shape[PositionAxis(position_major)];
    const int64_t class_start = grid * inputs[1].shape[1];
    const float   divisor     = Load<T>(inputs[4], 0);
    for (int64_t point = begin; point < end; ++point) {
        const int64_t n     = point / fm;
        const int64_t f     = point % fm;
        const float   scale = Load<T>(inputs[5], (inputs[5].shape[1] == 1 ? 0 : f) * inputs[5].strides[1]);
        for (int64_t axis = 0; axis < half; ++axis) {
            const float d_first  = Project<T>(input, inputs[1], n, axis, f, position_major);
            const float d_second = Project<T>(input, inputs[1], n, half + axis, f, position_major);
            const float a        = Round<T>(Load<T>(inputs[2], BroadcastOffset3(inputs[2], n, axis, f)) - d_first);
            const float b        = Round<T>(Load<T>(inputs[3], BroadcastOffset3(inputs[3], n, axis, f)) + d_second);
            const float width    = Round<T>(b - a);
            const float sum      = Round<T>(a + b);
            const float center   = Round<T>(sum / divisor);
            Store<T>(output, Offset3(output, n, axis, f), center * scale);
            Store<T>(output, Offset3(output, n, half + axis, f), width * scale);
        }
        for (int64_t c = 0; c < classes; ++c) {
            const float value       = Load<T>(input, RawOffset(input, n, class_start + c, f, position_major));
            // Avoid intermediate exp overflow; NaN propagates naturally.
            const float exponential = std::exp(value >= 0.0f ? -value : value);
            const float sigmoid     = value >= 0.0f ? 1.0f / (1.0f + exponential) : exponential / (1.0f + exponential);
            Store<T>(output, Offset3(output, n, grid + c, f), sigmoid);
        }
    }
}

// The metadata-only schema both entry points must satisfy: arity, rank, dtype
// agreement, and every shape relation the kernel depends on. It says nothing
// about storage, which is what lets Prepare run it before any buffer exists.
constexpr int64_t kYoloDecodeRanks[] = { 3, 4, 3, 3, 1, 2 };

const char * ValidateYoloShapes(const SpineMemref * inputs,
                                int64_t             input_size,
                                const SpineMemref * outputs,
                                int64_t             output_size,
                                bool                position_major) {
    if (inputs == nullptr || outputs == nullptr || input_size != 6 || output_size != 1) {
        return "expected six inputs and one output";
    }
    for (int64_t i = 0; i < input_size; ++i) {
        if (inputs[i].rank != kYoloDecodeRanks[i] || inputs[i].dtype != inputs[0].dtype || inputs[i].reserved != 0 ||
            inputs[i].shape == nullptr || inputs[i].strides == nullptr) {
            return "invalid input descriptor, rank, dtype, or byte strides";
        }
    }
    if (outputs[0].rank != 3 || outputs[0].dtype != inputs[0].dtype || outputs[0].reserved != 0 ||
        outputs[0].shape == nullptr || outputs[0].strides == nullptr) {
        return "invalid output descriptor, rank, dtype, or byte strides";
    }
    const auto &  input    = inputs[0];
    const auto &  weight   = inputs[1];
    const auto &  output   = outputs[0];
    const int64_t channels = input.shape[ChannelAxis(position_major)];
    const int64_t features = input.shape[PositionAxis(position_major)];
    if (weight.shape[0] != 1 || weight.shape[2] != 1 || weight.shape[3] != 1 || inputs[4].shape[0] != 1 ||
        inputs[5].shape[0] != 1 || (inputs[5].shape[1] != 1 && inputs[5].shape[1] != features)) {
        return "invalid projection, divisor, or scale shape";
    }
    const int64_t limit = std::numeric_limits<int64_t>::max();
    const int64_t half  = inputs[2].shape[1];
    if (half > limit / 2) {
        return "grid dimension overflows int64";
    }
    const int64_t grid = half * 2;
    if (output.shape[1] <= grid || grid > limit / weight.shape[1]) {
        return "invalid class count or grid/bin dimensions";
    }
    const int64_t classes       = output.shape[1] - grid;
    const int64_t bins_channels = grid * weight.shape[1];
    if (classes > limit - bins_channels || channels != bins_channels + classes || output.shape[0] != input.shape[0] ||
        output.shape[2] != features || input.shape[0] > limit / features) {
        return "inconsistent input/output shapes";
    }
    for (int64_t i : { 2, 3 }) {
        if (inputs[i].shape[1] != half || (inputs[i].shape[0] != 1 && inputs[i].shape[0] != input.shape[0]) ||
            (inputs[i].shape[2] != 1 && inputs[i].shape[2] != features)) {
            return "offset tensors must broadcast to [N, grid/2, F]";
        }
    }
    return nullptr;
}

// The live call's contract: the metadata schema above plus reachable storage and
// a disjoint output. Runs in Forward only -- Prepare has no storage to check.
const char * ValidateYoloDecode(const SpineMemref * inputs,
                                int64_t             input_size,
                                const SpineMemref * outputs,
                                int64_t             output_size,
                                bool                position_major) {
    if (const char * reason = ValidateYoloShapes(inputs, input_size, outputs, output_size, position_major)) {
        return reason;
    }
    for (int64_t i = 0; i < input_size; ++i) {
        if (!ValidDescriptor(inputs[i], kYoloDecodeRanks[i], false)) {
            return "invalid input descriptor, rank, dtype, or byte strides";
        }
    }
    if (!ValidDescriptor(outputs[0], 3, true)) {
        return "invalid output descriptor, rank, dtype, or byte strides";
    }
    return nullptr;
}

// The Prepare-time counterpart: the same metadata schema, and every base must be
// ABSENT. Prepare runs before the region's outputs and intermediates exist and its
// generated caller has no storage expression in scope, so a non-null base there
// means the caller and the operator disagree about which entry point they are in.
const char * ValidateYoloPrepareDescriptors(const SpineMemref * inputs,
                                            int64_t             input_size,
                                            const SpineMemref * outputs,
                                            int64_t             output_size,
                                            bool                position_major) {
    if (const char * reason = ValidateYoloShapes(inputs, input_size, outputs, output_size, position_major)) {
        return reason;
    }
    for (int64_t i = 0; i < input_size; ++i) {
        if (inputs[i].base != nullptr) {
            return "a Prepare descriptor must not carry storage";
        }
    }
    if (outputs[0].base != nullptr) {
        return "a Prepare descriptor must not carry storage";
    }
    return nullptr;
}

// --------------------------------------------------------------------------- //
// Fused DFL + box kernel
//
// The scalar reference above is the normative implementation: it accepts every
// descriptor the ABI allows and remains the only path for a general-strided
// view. The path below handles the row-dense views the lowering produces, which
// is what a compiled region always hands over.
//
// It owns no scratch of its own: a whole operator is scheduled as its own
// group, so the worker's shared buffer is free for the whole call and the DFL
// projection stages its bins there (see `StagingRegion`). Nothing else lives
// there, and the staging needs no release -- it is not an allocation, only a
// region this call may use while it runs.
//
// That staging is what lets the projection read each detector row once, and it
// is why the projection cannot call the spine-kernel softmax: that ABI writes
// its `exp` workspace under a different contract. The `exp` inlined below is
// the same reduction the spine-kernel exp/softmax kernels use -- identical
// clamp, log2 split and polynomial, see `_spe_unary_f32f32_exp_lp`. Sigmoid
// over the class scores is a plain strided row map with no workspace, so that
// one still calls the registered kernel.
//
// Only the RVV build has the fused path; a host build uses the scalar reference
// for row-dense views too, and so does every build for a general-strided view.
// --------------------------------------------------------------------------- //

namespace sk = mlir::speir::spekernel;

// Geometry the fused path needs from the validated descriptors.
struct FusedGeometry {
    bool    position_major;  // raw axis order: false = NCW, true = NWC
    int64_t batch;
    int64_t features;        // F
    int64_t half;            // G/2 coordinate pairs, from the offset tensors
    int64_t grid;            // G = 2 * half, box channels of the output
    int64_t bins;            // X projection bins
    int64_t classes;         // C
    int64_t element_bytes;
    int64_t class_channel;   // grid * bins: first class channel in the raw tensor
};

// Every vectorizable operand needs its innermost axis dense; a one-wide
// innermost axis needs no stride at all and is applied as a scalar broadcast.
bool RowDense(const SpineMemref & value, int64_t element_bytes) {
    const int64_t axis = value.rank - 1;
    return value.shape[axis] == 1 || value.strides[axis] == element_bytes;
}

// raw, both offset tensors, the scale and the output are read/written along
// rows; the projection weight and the divisor are scalars.
bool BuildFusedGeometry(const SpineMemref * inputs,
                        const SpineMemref & output,
                        bool                position_major,
                        FusedGeometry *     geometry) {
    // Recorded before the density checks: the layout identifies the entry point
    // the context was prepared for, whether or not the fused path applies.
    geometry->position_major    = position_major;
    const int64_t element_bytes = inputs[0].dtype == SpineDType::kFloat16 ? 2 : 4;
    for (int64_t index : { 0, 2, 3, 5 }) {
        if (!RowDense(inputs[index], element_bytes)) {
            return false;
        }
    }
    if (!RowDense(output, element_bytes)) {
        return false;
    }
    geometry->batch         = inputs[0].shape[0];
    geometry->features      = inputs[0].shape[PositionAxis(position_major)];
    geometry->half          = inputs[2].shape[1];
    geometry->grid          = 2 * geometry->half;
    geometry->bins          = inputs[1].shape[1];
    geometry->classes       = output.shape[1] - geometry->grid;
    geometry->element_bytes = element_bytes;
    geometry->class_channel = geometry->grid * geometry->bins;
    return true;
}

const sk::spe_unary_function_def & SigmoidKernel(SpineDType dtype);

// Everything a site can cache that depends only on descriptor METADATA and on
// process-wide constants, derived once per region compile by
// YoloDecodePrepare. The per-call cost this removes is the fused-geometry
// decision and the kernel-registry lookup; the descriptor validation stays in
// Forward, because it is about the live call's storage, not about metadata.
//
// An EMPTY sigmoid kernel is a legal state, not a failure: DecodeRowDense falls
// back to the scalar reference when the registry has no sigmoid for this dtype
// and target (always the case in a host build), which is the same math, slower.
//
// It is raw allocator memory: never constructed, never destroyed, so only
// trivially copyable members are legal -- which is why the sigmoid kernel is
// held as a POINTER to the process-wide std::function rather than by value.
struct YoloDecodeContext {
    int64_t                            version;
    bool                               row_dense;
    FusedGeometry                      geometry;  // meaningful only when row_dense
    const sk::spe_unary_function_def * sigmoid;
};

constexpr int64_t kYoloDecodeContextVersion = 1;

// The cached fused geometry is valid only for the views it was derived from.
// Both generated descriptor chains are emitted from the SAME memref nodes, so a
// disagreement means the two emissions diverged -- and for this operator a
// stale "row_dense" would silently run the vectorised path over a strided view.
// The guard re-checks the innermost-axis density and the shape scalars, which is
// a handful of compares in place of the derivation.
bool CacheMatches(const SpineMemref * inputs, const SpineMemref & output, const YoloDecodeContext & context) {
    if (context.version != kYoloDecodeContextVersion || context.sigmoid == nullptr) {
        return false;
    }
    // Note that the pointed-to kernel may be EMPTY: that only selects the scalar
    // reference inside DecodeRowDense, so it needs no rejection here.
    if (!context.row_dense) {
        // The scalar reference assumes nothing about the cache, so a stale
        // "not dense" can only cost speed, never correctness.
        return true;
    }
    const int64_t element_bytes = context.geometry.element_bytes;
    for (int64_t index : { 0, 2, 3, 5 }) {
        if (!RowDense(inputs[index], element_bytes)) {
            return false;
        }
    }
    if (!RowDense(output, element_bytes)) {
        return false;
    }
    return inputs[0].shape[0] == context.geometry.batch &&
           inputs[0].shape[PositionAxis(context.geometry.position_major)] == context.geometry.features &&
           inputs[2].shape[1] == context.geometry.half && inputs[1].shape[1] == context.geometry.bins &&
           output.shape[1] == context.geometry.classes + context.geometry.grid;
}

#if defined(__riscv_v)

namespace rvv {

// The constants of the spine-kernel exp reduction.
constexpr float kLog2Reciprocal = 1.44269504088896341f;
constexpr float kLog2High       = -6.93145752e-1f;
constexpr float kLog2Low        = -1.42860677e-6f;
constexpr float kPoly3          = 0x1.555450p-3f;
constexpr float kPoly4          = 0x1.fffff6p-2f;
constexpr float kOne            = 1.0f;
// exp(-85) and exp(85) are both representable in f32, and the scaled exponent
// stays inside the normal range, so the reduction needs no subnormal rescaling.
constexpr float kExpLower32     = -85.0f;
constexpr float kExpUpper32     = 85.0f;
// A widened fp16 lane must stay in [6.1e-5, 65504]; the f32 intermediates of the
// same clamp are normal as well.
constexpr float kExpLower16     = -103.9720840454f;
constexpr float kExpUpper16     = 88.7762626647950f;

// exp(x) over the f32 lanes: clamp, split the argument around k*ln2, evaluate
// the polynomial on the reduced range, scale by 2^k.
__attribute__((always_inline)) inline vfloat32m4_t Exp(vfloat32m4_t x, float lower, float upper, size_t vl) {
    x                      = __riscv_vfmax_vf_f32m4(x, lower, vl);
    x                      = __riscv_vfmin_vf_f32m4(x, upper, vl);
    const vint32m4_t   k   = __riscv_vfcvt_x_f_v_i32m4(__riscv_vfmul_vf_f32m4(x, kLog2Reciprocal, vl), vl);
    const vfloat32m4_t kf  = __riscv_vfcvt_f_x_v_f32m4(k, vl);
    vfloat32m4_t       r   = __riscv_vfmacc_vf_f32m4(x, kLog2High, kf, vl);
    r                      = __riscv_vfmacc_vf_f32m4(r, kLog2Low, kf, vl);
    // 1 + r * (1 + r * (poly4 + r * poly3)), the same order the kernels use.
    // Every coefficient but the additive one stays in a scalar register: a
    // vector splat per coefficient would push the register file over and make
    // the compiler reload them from the stack inside the bin loop.
    const vfloat32m4_t one = __riscv_vfmv_v_f_f32m4(kOne, vl);
    vfloat32m4_t       p   = __riscv_vfmul_vf_f32m4(r, kPoly3, vl);
    p                      = __riscv_vfadd_vf_f32m4(p, kPoly4, vl);
    p                      = __riscv_vfmadd_vv_f32m4(p, r, one, vl);
    p                      = __riscv_vfmadd_vv_f32m4(p, r, one, vl);
    // 2^k from its exponent field. The clamp above bounds k to [-126, 127], so
    // the field holds a normal number and no subnormal split is needed.
    const vint32m4_t scale = __riscv_vadd_vx_i32m4(__riscv_vsll_vx_i32m4(k, 23, vl), 0x3F800000, vl);
    return __riscv_vfmul_vv_f32m4(p, __riscv_vreinterpret_v_i32m4_f32m4(scale), vl);
}

// The widest column block this dtype's register group processes; the DFL
// staging is sized from it, so a tail iteration's narrower `vl` simply uses
// less of the same buffer.
template <typename T> size_t MaxLanes();

template <> inline size_t MaxLanes<float>() {
    return __riscv_vsetvl_e32m4(std::numeric_limits<size_t>::max());
}

template <> inline size_t MaxLanes<_Float16>() {
    return __riscv_vsetvl_e16m2(std::numeric_limits<size_t>::max());
}

// Per-dtype vector plumbing. Both dtypes move VLEN/8 columns per iteration:
// fp16 loads e16,m2 and widens into the same f32,m4 arithmetic, so the
// reduction above has exactly one implementation.
template <typename T> struct Vec;

template <> struct Vec<float> {
    using Reg = vfloat32m4_t;

    static size_t Lanes(size_t n) { return __riscv_vsetvl_e32m4(n); }

    static Reg Load(const float * source, size_t vl) { return __riscv_vle32_v_f32m4(source, vl); }

    static void Store(float * destination, vfloat32m4_t value, size_t vl) {
        __riscv_vse32_v_f32m4(destination, value, vl);
    }

    // A lane axis that is not the innermost one is reached with an explicit byte
    // stride: a position-major raw's lanes live one channel row apart.
    static Reg LoadStrided(const void * source, int64_t stride, size_t vl) {
        return __riscv_vlse32_v_f32m4(static_cast<const float *>(source), stride, vl);
    }

    static void StoreStrided(void * destination, int64_t stride, vfloat32m4_t value, size_t vl) {
        __riscv_vsse32_v_f32m4(static_cast<float *>(destination), stride, value, vl);
    }

    static vfloat32m4_t Widen(Reg value, size_t) { return value; }

    static Reg Narrow(vfloat32m4_t value, size_t) { return value; }

    static vfloat32m4_t Exp(vfloat32m4_t value, size_t vl) { return rvv::Exp(value, kExpLower32, kExpUpper32, vl); }

    static vfloat32m4_t Splat(float value, size_t vl) { return __riscv_vfmv_v_f_f32m4(value, vl); }
};

template <> struct Vec<_Float16> {
    using Reg = vfloat16m2_t;

    static size_t Lanes(size_t n) { return __riscv_vsetvl_e16m2(n); }

    static Reg Load(const _Float16 * source, size_t vl) { return __riscv_vle16_v_f16m2(source, vl); }

    static void Store(_Float16 * destination, vfloat16m2_t value, size_t vl) {
        __riscv_vse16_v_f16m2(destination, value, vl);
    }

    // A lane axis that is not the innermost one is reached with an explicit byte
    // stride: a position-major raw's lanes live one channel row apart.
    static Reg LoadStrided(const void * source, int64_t stride, size_t vl) {
        return __riscv_vlse16_v_f16m2(static_cast<const _Float16 *>(source), stride, vl);
    }

    static void StoreStrided(void * destination, int64_t stride, vfloat16m2_t value, size_t vl) {
        __riscv_vsse16_v_f16m2(static_cast<_Float16 *>(destination), stride, value, vl);
    }

    static vfloat32m4_t Widen(Reg value, size_t vl) { return __riscv_vfwcvt_f_f_v_f32m4(value, vl); }

    static Reg Narrow(vfloat32m4_t value, size_t vl) { return __riscv_vfncvt_f_f_w_f16m2(value, vl); }

    static vfloat32m4_t Exp(vfloat32m4_t value, size_t vl) { return rvv::Exp(value, kExpLower16, kExpUpper16, vl); }

    static vfloat32m4_t Splat(float value, size_t vl) { return __riscv_vfmv_v_f_f32m4(value, vl); }
};

// Addressing for one operand row inside the fused loop: the base plus the
// batch offset, the per-channel byte stride, and the per-column byte stride
// (zero for a one-column tensor, which is broadcast). Reading the descriptor
// fields once per tensor instead of once per coordinate matters: the compiler
// cannot prove they do not alias the output writes, so a per-iteration
// PlaneRowOffset would reload shape and strides from memory in the inner loop.
struct RowAccess {
    const unsigned char * base           = nullptr;
    int64_t               batch_offset   = 0;
    int64_t               channel_stride = 0;
    int64_t               column_stride  = 0;
};

RowAccess MakeRowAccess(const SpineMemref & value, int64_t batch, int64_t element_bytes) {
    return RowAccess{ static_cast<const unsigned char *>(value.base),
                      (value.shape[0] == 1 ? 0 : batch) * value.strides[0], value.strides[1],
                      value.shape[value.rank - 1] == 1 ? 0 : element_bytes };
}

// The raw's lane axis is the position axis and its bin axis is the channel one.
// A position-major raw swaps which trailing axis plays which role, so its lanes
// are reached with the channel stride instead of the element size.
inline RowAccess MakeRawRowAccess(const SpineMemref & raw, int64_t batch, int64_t element_bytes, bool position_major) {
    if (!position_major) {
        return MakeRowAccess(raw, batch, element_bytes);
    }
    return RowAccess{ static_cast<const unsigned char *>(raw.base), (raw.shape[0] == 1 ? 0 : batch) * raw.strides[0],
                      raw.strides[2], raw.shape[1] == 1 ? 0 : raw.strides[1] };
}

// The address of `channel`'s row. `column` is only folded in when the tensor has
// a column axis; a one-column tensor contributes the same element to every lane.
const unsigned char * RowAddress(const RowAccess & access, int64_t channel, int64_t column) {
    return access.base + access.batch_offset + channel * access.channel_stride +
           (access.column_stride == 0 ? 0 : column * access.column_stride);
}

template <typename T>
__attribute__((always_inline)) inline vfloat32m4_t LoadRow(const RowAccess & access,
                                                           int64_t           channel,
                                                           int64_t           column,
                                                           size_t            vl) {
    const auto * at = RowAddress(access, channel, column);
    if (access.column_stride == 0) {
        return Vec<T>::Splat(static_cast<float>(*reinterpret_cast<const T *>(at)), vl);
    }
    return Vec<T>::Widen(Vec<T>::Load(reinterpret_cast<const T *>(at), vl), vl);
}

// The output always has a column axis, so a one-column output is also a
// one-lane store.
template <typename T>
__attribute__((always_inline)) inline void StoreRow(const RowAccess & access,
                                                    int64_t           channel,
                                                    int64_t           column,
                                                    vfloat32m4_t      data,
                                                    size_t            vl) {
    Vec<T>::Store(reinterpret_cast<T *>(const_cast<unsigned char *>(RowAddress(access, channel, column))),
                  Vec<T>::Narrow(data, vl), vl);
}

// DFL projection of one geometry row: the sum over the bins of softmax * w,
// where the bins start at `offset` and are `bin_stride` bytes apart.
//
// With `stage` the bins are read from DDR once and both reduction passes run
// over a contiguous, L1-resident copy. That matters because the bins of one
// detector row sit a whole output row apart: at 8400 positions the f16 stride
// is 16.8 KB, so every bin load lands in its own cache line and re-reading DDR
// is what the kernel waits on. `stage` is the worker's shared buffer, which a
// whole-operator group owns for the duration of its call.
//
// Without `stage` the same arithmetic runs straight off the strided rows. Both
// orders are identical -- the maximum over the bins, then exp and the running
// sum, then the weighted sum, each in ascending bin order -- so the two paths
// produce bit-identical results and need no separate tolerance.
// `kUnitLane` says whether the lane axis is the innermost one, which is a
// property of the raw's declared layout and therefore a compile-time choice: a
// channel-major raw loads its lanes unit-stride, a position-major one with the
// channel stride. Everything else about the reduction is shared.
template <typename T, bool kUnitLane>
__attribute__((always_inline)) inline vfloat32m4_t Project(const unsigned char * raw,
                                                           int64_t               offset,
                                                           int64_t               bin_stride,
                                                           int64_t               lane_stride,
                                                           const unsigned char * weight,
                                                           int64_t               weight_stride,
                                                           int64_t               bins,
                                                           float *               stage,
                                                           size_t                vl) {
    using V        = Vec<T>;
    const auto row = [&](int64_t bin) {
        const auto * at = raw + offset + bin * bin_stride;
        if constexpr (kUnitLane) {
            return V::Widen(V::Load(reinterpret_cast<const T *>(at), vl), vl);
        } else {
            return V::Widen(V::LoadStrided(at, lane_stride, vl), vl);
        }
    };
    if (stage != nullptr) {
        // Pass 1: stage the bins and take their maximum.
        vfloat32m4_t maximum = V::Splat(-std::numeric_limits<float>::infinity(), vl);
        for (int64_t bin = 0; bin < bins; ++bin) {
            const vfloat32m4_t value = row(bin);
            __riscv_vse32_v_f32m4(stage + bin * vl, value, vl);
            maximum = __riscv_vfmax_vv_f32m4(maximum, value, vl);
        }
        // Pass 2: exponentiate in place and accumulate the denominator.
        vfloat32m4_t total = V::Splat(0.0f, vl);
        for (int64_t bin = 0; bin < bins; ++bin) {
            const vfloat32m4_t exponential =
                V::Exp(__riscv_vfsub_vv_f32m4(__riscv_vle32_v_f32m4(stage + bin * vl, vl), maximum, vl), vl);
            __riscv_vse32_v_f32m4(stage + bin * vl, exponential, vl);
            total = __riscv_vfadd_vv_f32m4(total, exponential, vl);
        }
        // Pass 3: the weighted sum, entirely from L1.
        vfloat32m4_t weighted = V::Splat(0.0f, vl);
        for (int64_t bin = 0; bin < bins; ++bin) {
            weighted = __riscv_vfmacc_vf_f32m4(
                weighted, static_cast<float>(*reinterpret_cast<const T *>(weight + bin * weight_stride)),
                __riscv_vle32_v_f32m4(stage + bin * vl, vl), vl);
        }
        return __riscv_vfmul_vv_f32m4(weighted, __riscv_vfrdiv_vf_f32m4(total, kOne, vl), vl);
    }
    vfloat32m4_t maximum = V::Splat(-std::numeric_limits<float>::infinity(), vl);
    for (int64_t bin = 0; bin < bins; ++bin) {
        maximum = __riscv_vfmax_vv_f32m4(maximum, row(bin), vl);
    }
    vfloat32m4_t total    = V::Splat(0.0f, vl);
    vfloat32m4_t weighted = V::Splat(0.0f, vl);
    for (int64_t bin = 0; bin < bins; ++bin) {
        const vfloat32m4_t exponential = V::Exp(__riscv_vfsub_vv_f32m4(row(bin), maximum, vl), vl);
        total                          = __riscv_vfadd_vv_f32m4(total, exponential, vl);
        // The projection weight is a scalar operand of the original 1x1 conv.
        weighted                       = __riscv_vfmacc_vf_f32m4(
            weighted, static_cast<float>(*reinterpret_cast<const T *>(weight + bin * weight_stride)), exponential, vl);
    }
    // Reciprocal and multiply, the same reduction the spine-kernel softmax does.
    return __riscv_vfmul_vv_f32m4(weighted, __riscv_vfrdiv_vf_f32m4(total, kOne, vl), vl);
}

// The box channels of `lanes` columns of one batch row: a = left - d[:G/2],
// b = right + d[G/2:], centre = (a + b) / divisor and size = b - a, both scaled.
// The arithmetic runs in f32 and narrows once at the output boundary, so an fp16
// result is at least as close to the reference as the reference's own rounding
// of every intermediate.
// `column` is the lane index inside the raw this reads; `output_column` is the
// position those lanes decode. A channel-major raw is read directly, so the two
// are the same; a staged position-major window covers a slice of one batch row,
// so its lanes are numbered from the window's start while the box coordinates,
// the scale and the output stay indexed by the absolute position.
template <typename T, bool kPositionMajor>
__attribute__((always_inline)) inline void Boxes(const FusedGeometry & g,
                                                 const SpineMemref *   inputs,
                                                 SpineMemref &         output,
                                                 int64_t               batch,
                                                 int64_t               column,
                                                 int64_t               output_column,
                                                 float *               stage,
                                                 size_t                vl) {
    constexpr bool  kUnitLane     = !kPositionMajor;
    const int64_t   column_offset = column * g.element_bytes;
    const RowAccess raw           = MakeRawRowAccess(inputs[0], batch, g.element_bytes, kPositionMajor);
    const RowAccess left          = MakeRowAccess(inputs[2], batch, g.element_bytes);
    const RowAccess right         = MakeRowAccess(inputs[3], batch, g.element_bytes);
    const RowAccess scale         = MakeRowAccess(inputs[5], batch, g.element_bytes);
    const RowAccess out           = MakeRowAccess(output, batch, g.element_bytes);
    const auto *    weight        = static_cast<const unsigned char *>(inputs[1].base);
    const int64_t   weight_stride = inputs[1].strides[1];
    const auto      divisor =
        static_cast<float>(*reinterpret_cast<const T *>(static_cast<const unsigned char *>(inputs[4].base)));
    const vfloat32m4_t scale_row = LoadRow<T>(scale, 0, output_column, vl);

    // Both offset tensors are indexed by the coordinate; the right one only
    // holds the second half of them, so its channel axis is the coordinate too
    // -- not the geometry index.
    const int64_t side_step     = g.bins * raw.channel_stride;
    int64_t       first_offset  = raw.batch_offset + column_offset;
    int64_t       second_offset = first_offset + g.half * side_step;
    for (int64_t index = 0; index < g.half; ++index, first_offset += side_step, second_offset += side_step) {
        const vfloat32m4_t first  = Project<T, kUnitLane>(raw.base, first_offset, raw.channel_stride, raw.column_stride,
                                                          weight, weight_stride, g.bins, stage, vl);
        const vfloat32m4_t second = Project<T, kUnitLane>(raw.base, second_offset, raw.channel_stride,
                                                          raw.column_stride, weight, weight_stride, g.bins, stage, vl);
        const vfloat32m4_t a      = __riscv_vfsub_vv_f32m4(LoadRow<T>(left, index, output_column, vl), first, vl);
        const vfloat32m4_t b      = __riscv_vfadd_vv_f32m4(LoadRow<T>(right, index, output_column, vl), second, vl);
        const vfloat32m4_t center = __riscv_vfmul_vv_f32m4(
            __riscv_vfdiv_vf_f32m4(__riscv_vfadd_vv_f32m4(a, b, vl), divisor, vl), scale_row, vl);
        const vfloat32m4_t size = __riscv_vfmul_vv_f32m4(__riscv_vfsub_vv_f32m4(b, a, vl), scale_row, vl);
        StoreRow<T>(out, index, output_column, center, vl);
        StoreRow<T>(out, g.half + index, output_column, size, vl);
    }
}

// Sigmoid over the class rows of one batch: a strided row map with no
// workspace, so the registered kernel handles it.
template <typename T>
__attribute__((always_inline)) inline void Classes(const FusedGeometry &              g,
                                                   const SpineMemref *                inputs,
                                                   SpineMemref &                      output,
                                                   const sk::spe_unary_function_def & sigmoid,
                                                   int64_t                            batch,
                                                   int64_t                            column_begin,
                                                   int64_t                            output_column_begin,
                                                   int64_t                            columns) {
    const RowAccess raw = MakeRowAccess(inputs[0], batch, g.element_bytes);
    const RowAccess out = MakeRowAccess(output, batch, g.element_bytes);
    for (int64_t index = 0; index < g.classes; ++index) {
        sigmoid(const_cast<unsigned char *>(RowAddress(raw, g.class_channel + index, column_begin)), 0, g.element_bytes,
                const_cast<unsigned char *>(RowAddress(out, g.grid + index, output_column_begin)), 0, g.element_bytes,
                columns, nullptr);
    }
}

// Copies one channel-major window out of a position-major raw. The direction
// matters more than the amount: a position's channels are contiguous, so the pass
// reads DDR a whole row at a time, sequentially, and pays the reordering on the
// scratch write, which is L1.
template <typename T>
__attribute__((always_inline)) inline void StageWindow(const SpineMemref & raw,
                                                       int64_t             batch,
                                                       int64_t             first,
                                                       int64_t             lanes,
                                                       int64_t             channels,
                                                       T *                 rows) {
    const auto * base = static_cast<const unsigned char *>(raw.base) + (raw.shape[0] == 1 ? 0 : batch) * raw.strides[0];
    const int64_t row_bytes = lanes * static_cast<int64_t>(sizeof(T));
    for (int64_t lane = 0; lane < lanes; ++lane) {
        const auto * source      = base + (first + lane) * raw.strides[1];
        auto *       destination = reinterpret_cast<unsigned char *>(rows) + lane * sizeof(T);
        for (int64_t channel = 0; channel < channels;) {
            const size_t block = Vec<T>::Lanes(static_cast<size_t>(channels - channel));
            Vec<T>::StoreStrided(destination + channel * row_bytes, row_bytes,
                                 Vec<T>::Load(reinterpret_cast<const T *>(source + channel * raw.strides[2]), block),
                                 block);
            channel += static_cast<int64_t>(block);
        }
    }
}

// The channel-major window as a descriptor the kernel already knows how to read:
// `channels` rows of `lanes` elements, with a zero batch stride because the window
// holds exactly one batch row's slice.
inline SpineMemref WindowDescriptor(const SpineMemref & raw,
                                    void *              rows,
                                    int64_t             channels,
                                    int64_t             lanes,
                                    int64_t             element_bytes,
                                    int64_t *           shape,
                                    int64_t *           strides) {
    shape[0]   = 1;
    shape[1]   = channels;
    shape[2]   = lanes;
    strides[0] = 0;
    strides[1] = lanes * element_bytes;
    strides[2] = element_bytes;
    return SpineMemref{ rows, shape, strides, 3, raw.dtype, 0 };
}

template <typename T>
__attribute__((always_inline)) inline void DecodePositionMajor(const FusedGeometry &              g,
                                                               const SpineMemref *                inputs,
                                                               SpineMemref &                      output,
                                                               const sk::spe_unary_function_def & sigmoid,
                                                               float *                            scratch,
                                                               int64_t                            window_lanes,
                                                               int64_t                            begin,
                                                               int64_t                            end) {
    const int64_t channels = g.grid * g.bins + g.classes;
    auto *        rows     = reinterpret_cast<T *>(scratch);
    const auto    rows_end = reinterpret_cast<uintptr_t>(rows + channels * window_lanes);
    auto *        bins     = reinterpret_cast<float *>((rows_end + 3) & ~static_cast<uintptr_t>(3));
    for (int64_t batch = 0; batch < g.batch; ++batch) {
        const int64_t row_begin    = batch * g.features;
        const int64_t column_begin = std::max(begin, row_begin) - row_begin;
        const int64_t column_end   = std::min(end, row_begin + g.features) - row_begin;
        if (column_begin >= column_end) {
            continue;
        }
        for (int64_t first = column_begin; first < column_end; first += window_lanes) {
            const int64_t lanes = std::min(window_lanes, column_end - first);
            StageWindow<T>(inputs[0], batch, first, lanes, channels, rows);
            int64_t     shape[3], strides[3];
            SpineMemref window[6];
            for (int64_t i = 0; i < 6; ++i) {
                window[i] = inputs[i];
            }
            window[0] = WindowDescriptor(inputs[0], rows, channels, lanes, g.element_bytes, shape, strides);
            Classes<T>(g, window, output, sigmoid, batch, 0, first, lanes);
            for (int64_t column = 0; column < lanes;) {
                const size_t block = Vec<T>::Lanes(static_cast<size_t>(lanes - column));
                Boxes<T, false>(g, window, output, batch, column, first + column, bins, block);
                column += static_cast<int64_t>(block);
            }
        }
    }
}

}  // namespace rvv

// One worker's slice of the N*F plane, split back into per-batch rows: the DFL
// reduction and the output rows are both per batch. The two raw layouts need
// different things from the same kernel, so each gets its own driver:
//
//   * channel-major: the lane axis is innermost, so every row the kernel reads is
//     already unit-stride and it runs straight off DDR;
//   * position-major: a position's channels are contiguous instead, which is the
//     good layout for *reading* the raw and the wrong one for a kernel that
//     vectorizes across positions -- each lane read would stride by a whole
//     channel plane and touch its own cache line (measured several times slower
//     on K3). So the worker stages a block of positions into a channel-major
//     window first and runs the same kernel over the window.
template <typename T, bool kPositionMajor>
__attribute__((always_inline)) inline void DecodeFused(const FusedGeometry &              g,
                                                       const SpineMemref *                inputs,
                                                       SpineMemref &                      output,
                                                       const sk::spe_unary_function_def & sigmoid,
                                                       float *                            stage,
                                                       int64_t                            window_lanes,
                                                       int64_t                            begin,
                                                       int64_t                            end) {
    if constexpr (kPositionMajor) {
        rvv::DecodePositionMajor<T>(g, inputs, output, sigmoid, stage, window_lanes, begin, end);
        return;
    }
    for (int64_t batch = 0; batch < g.batch; ++batch) {
        const int64_t row_begin    = batch * g.features;
        const int64_t column_begin = std::max(begin, row_begin) - row_begin;
        const int64_t column_end   = std::min(end, row_begin + g.features) - row_begin;
        if (column_begin >= column_end) {
            continue;
        }
        rvv::Classes<T>(g, inputs, output, sigmoid, batch, column_begin, column_begin, column_end - column_begin);
        for (int64_t column = column_begin; column < column_end;) {
            const size_t lanes = rvv::Vec<T>::Lanes(static_cast<size_t>(column_end - column));
            rvv::Boxes<T, false>(g, inputs, output, batch, column, column, stage, lanes);
            column += static_cast<int64_t>(lanes);
        }
    }
}

#endif  // __riscv_v

// What the fused path stages in the worker's shared buffer, for one column block.
//
// The channel-major driver stages only the DFL bins (one f32 row per projection
// bin at the widest column block), so a smaller worker shared buffer degrades it
// to the register-only path, which is correct but re-reads the bins from DDR. The
// position-major driver stages a block of positions whole and is refused outright
// when not even one position fits.
int64_t StagingBytes(const FusedGeometry & g, SpineDType dtype) {
#if defined(__riscv_v)
    const int64_t lanes = dtype == SpineDType::kFloat16 ? static_cast<int64_t>(rvv::MaxLanes<_Float16>()) :
                                                          static_cast<int64_t>(rvv::MaxLanes<float>());
    return g.bins * lanes * static_cast<int64_t>(sizeof(float));
#else
    (void) g;
    (void) dtype;
    return 0;
#endif
}

// The staging region inside the worker's shared buffer. A whole-operator group
// is scheduled as its own group, so every other group's scratch -- including
// the constants that group stages for its own tile loop -- is born and dies
// inside that group's own segment: nothing is live in the shared buffer for the
// duration of this call. See doc/tile_compiler/operator_call.md.
// What the fused path stages in the worker's shared buffer, for one column block.
//
// The channel-major driver stages only the DFL bins (one f32 row per projection
// bin at the widest column block), so a smaller worker shared buffer degrades it
// to the register-only path, which is correct but re-reads the bins from DDR. The
// position-major driver stages a block of positions whole and is refused outright
// when not even one position fits.
struct StagingPlan {
    int64_t lanes{ 0 };
    int64_t bytes{ 0 };
};

StagingPlan PlanStaging(const FusedGeometry & g, SpineDType dtype, int64_t shared_bytes) {
#if defined(__riscv_v)
    const int64_t widest        = dtype == SpineDType::kFloat16 ? static_cast<int64_t>(rvv::MaxLanes<_Float16>()) :
                                                                  static_cast<int64_t>(rvv::MaxLanes<float>());
    const int64_t element_bytes = dtype == SpineDType::kFloat16 ? 2 : 4;
#else
    const int64_t widest        = 1;
    const int64_t element_bytes = 4;
#endif
    if (!g.position_major) {
        // The channel-major driver stages only the DFL bins, so a smaller worker
        // shared buffer degrades it to the register-only path.
        return { widest, g.bins * widest * static_cast<int64_t>(sizeof(float)) };
    }
#if defined(__riscv_v)
    // A position-major block is staged whole, channel-major: its plan is bounded
    // by the buffer rather than by the vector width.
    const int64_t channels = g.grid * g.bins + g.classes;
    const int64_t per_lane = channels * element_bytes + g.bins * static_cast<int64_t>(sizeof(float));
    const int64_t lanes    = (shared_bytes - 4) / per_lane;
    if (lanes < 1) {
        return { 0, 0 };
    }
    return { lanes, per_lane * lanes + 4 };
#else
    (void) element_bytes;
    (void) shared_bytes;
    return { 0, 0 };
#endif
}

float * StagingRegion(const StagingPlan & plan, const spert::SharedBufferView & shared) {
    const int64_t required = plan.bytes;
    if (shared.data == nullptr || required <= 0 || static_cast<int64_t>(shared.size) < required) {
        return nullptr;
    }
    return static_cast<float *>(shared.data);
}

// Dispatch for the row-dense case. Without RVV, or without a sigmoid kernel for
// this dtype, the scalar reference answers -- it is the same math, just slower.
void DecodeRowDense(const FusedGeometry &              g,
                    const SpineMemref *                inputs,
                    SpineMemref &                      output,
                    const sk::spe_unary_function_def & sigmoid,
                    const StagingPlan &                plan,
                    float *                            stage,
                    int64_t                            begin,
                    int64_t                            end) {
#if defined(__riscv_v)
    // The position-major driver reads and writes through the worker's scratch, so
    // it has nothing to run on without it.
    const bool stageable = !g.position_major || (stage != nullptr && plan.lanes > 0);
    if (sigmoid != nullptr && stageable) {
        const bool fp16 = inputs[0].dtype == SpineDType::kFloat16;
        if (g.position_major) {
            if (fp16) {
                DecodeFused<_Float16, true>(g, inputs, output, sigmoid, stage, plan.lanes, begin, end);
            } else {
                DecodeFused<float, true>(g, inputs, output, sigmoid, stage, plan.lanes, begin, end);
            }
        } else if (fp16) {
            DecodeFused<_Float16, false>(g, inputs, output, sigmoid, stage, plan.lanes, begin, end);
        } else {
            DecodeFused<float, false>(g, inputs, output, sigmoid, stage, plan.lanes, begin, end);
        }
        return;
    }
#else
    (void) plan;
    (void) stage;
#endif
    if (inputs[0].dtype == SpineDType::kFloat16) {
        Run<_Float16>(inputs, output, begin, end, g.position_major);
    } else {
        Run<float>(inputs, output, begin, end, g.position_major);
    }
}

// The kernel registry lookup is a process-wide constant (arch and dtype never
// change), so it happens once rather than once per operator call.
const sk::spe_unary_function_def & SigmoidKernel(SpineDType dtype) {
    const auto resolve = [](SpineDType wanted) {
        SpineArchInfoDef arch{};
        SpineCoreInfo::GetSpineCoreArchInfo(arch, static_cast<SpineCoreArchID>(spert::backend_info().core_arch_id));
        const std::type_info & type = wanted == SpineDType::kFloat16 ? typeid(_Float16) : typeid(float);
        return sk::get_spe_unary_function(arch.value, type, type, sk::spe_unary_op::Sigmoid);
    };
    static const sk::spe_unary_function_def fp32 = resolve(SpineDType::kFloat32);
    static const sk::spe_unary_function_def fp16 = resolve(SpineDType::kFloat16);
    return dtype == SpineDType::kFloat16 ? fp16 : fp32;
}

void YoloDecodeWorker(const SpineMemref *             inputs,
                      int64_t                         input_size,
                      SpineMemref *                   outputs,
                      int64_t                         output_size,
                      const YoloDecodeContext &       context,
                      int64_t                         worker_id,
                      int64_t                         worker_count,
                      const spert::SharedBufferView & shared) {
    if (const char * error =
            ValidateYoloDecode(inputs, input_size, outputs, output_size, context.geometry.position_major)) {
        Fail(error);
    }
    if (worker_count <= 0 || worker_id < 0 || worker_id >= worker_count) {
        Fail("invalid worker ordinal or worker count");
    }
    const int64_t total     = inputs[0].shape[0] * inputs[0].shape[PositionAxis(context.geometry.position_major)];
    const int64_t quotient  = total / worker_count;
    const int64_t remainder = total % worker_count;
    const int64_t begin     = worker_id * quotient + std::min(worker_id, remainder);
    const int64_t end       = begin + quotient + (worker_id < remainder ? 1 : 0);

    if (!CacheMatches(inputs, outputs[0], context)) {
        Fail("the live descriptors do not match the prepared geometry");
    }
    if (context.row_dense) {
        // Geometry and kernel come from the site's context; the staging view does
        // not, because it is a window into this worker's own shared buffer.
        const StagingPlan plan = PlanStaging(context.geometry, inputs[0].dtype, static_cast<int64_t>(shared.size));
        DecodeRowDense(context.geometry, inputs, outputs[0], *context.sigmoid, plan, StagingRegion(plan, shared), begin,
                       end);
        return;
    }
    // A general-strided view still owes the caller a result, and only the
    // normative scalar reference accepts every descriptor the ABI allows.
    if (inputs[0].dtype == SpineDType::kFloat16) {
        Run<_Float16>(inputs, outputs[0], begin, end, context.geometry.position_major);
    } else {
        Run<float>(inputs, outputs[0], begin, end, context.geometry.position_major);
    }
}

}  // namespace

// Prepare ABI: (rt_ctx, site, inputs, input_size, outputs, output_size). Runs once
// per region compile on the host thread, before any launch and before the region's
// outputs and intermediates have storage. Allocates this site's context on first
// use and re-fills it on every call, so a re-Prepare after a shape change
// refreshes both the geometry and the kernel. It never releases the context: the
// generated Init does, at the next generation boundary.
// ONE ENTRY POINT PAIR. The raw's declared layout reaches the operator through
// `attributes` (Prepare's trailing argument) rather than through a second symbol:
// the descriptors stay identical either way, and Prepare is the only place that
// has to understand the text.
int32_t YoloDecodePrepare(SpineCompilerRuntimeContext * rt_ctx,
                          int64_t                       site,
                          const SpineMemref *           inputs,
                          int64_t                       input_size,
                          const SpineMemref *           outputs,
                          int64_t                       output_size,
                          const char *                  attributes) {
    if (rt_ctx == nullptr || rt_ctx->contrib_operator_ctx == nullptr || rt_ctx->alloc_fn == nullptr ||
        rt_ctx->free_fn == nullptr || site < 0 || site >= rt_ctx->contrib_operator_ctx_count) {
        return -1;
    }
    YoloDecodeAttributes parsed;
    if (const char * reason = ParseAttributes(attributes, &parsed)) {
        std::fprintf(stderr, "YoloDecodePrepare: %s\n", reason);
        return -1;
    }
    const bool position_major = parsed.position_major;
    if (const char * reason =
            ValidateYoloPrepareDescriptors(inputs, input_size, outputs, output_size, position_major)) {
        std::fprintf(stderr, "YoloDecodePrepare: %s\n", reason);
        return -1;
    }
    auto ** slot = &rt_ctx->contrib_operator_ctx[site];
    if (*slot == nullptr) {
        void * cell = rt_ctx->alloc_fn(rt_ctx->executor_handle, sizeof(YoloDecodeContext), 0);
        if (cell == nullptr) {
            return -2;
        }
        *slot = cell;
    }
    // The kernel is cached even when the registry has none for this dtype and
    // target: an empty std::function is the signal DecodeRowDense uses to take
    // the scalar reference, so it is a state to record, not a failure to report.
    FusedGeometry geometry{};
    auto *        context = static_cast<YoloDecodeContext *>(*slot);
    context->version      = kYoloDecodeContextVersion;
    context->row_dense    = BuildFusedGeometry(inputs, outputs[0], position_major, &geometry);
    context->geometry     = geometry;
    context->sigmoid      = &SigmoidKernel(inputs[0].dtype);
    return 0;
}

// NCW ABI: raw, projection, left offset, right offset, divisor, scale.
// Every launch worker calls once; the operator owns its N*F partition and reads
// the prepared site context. Forward itself allocates nothing -- not the shared
// buffer, not DDR -- and writes nowhere but its output rows, so it cannot
// interfere with the region's own scratch budget. The one allocation this
// operator makes is its own site context, and Prepare (on the host thread) makes
// it.
void YoloDecodeForward(spert::Context * ctx,
                       void *           operator_ctx,
                       SpineMemref *    inputs,
                       int64_t          input_size,
                       SpineMemref *    outputs,
                       int64_t          output_size) {
    if (ctx == nullptr || ctx->grid_dim(1) != 1 || ctx->grid_dim(2) != 1 || operator_ctx == nullptr) {
        Fail("a real Spert Context, a prepared site context and a one-dimensional worker grid are required");
    }
    YoloDecodeWorker(inputs, input_size, outputs, output_size, *static_cast<const YoloDecodeContext *>(operator_ctx),
                     ctx->program_id(0), ctx->grid_dim(0), ctx->shared_buffer());
}

}  // namespace mlir::speir::speoperator
