// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "contrib_ops/attention.h"
#include "contrib_ops/tensor_layout.h"
#include "contrib_ops/whole_operator_workspace.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <locale>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>

#include "core/core.h"
#include "spe_kernel_artifacts.h"
#include "spe_kernel_cxx_helper.h"
#include "spe_kernel_cxx_v2.h"

namespace mlir::speir::speoperator::attention_detail {

namespace {
namespace sk = mlir::speir::spekernel;

[[noreturn]] void Fail(const char * reason) {
    std::fprintf(stderr, "AttentionForward: %s\n", reason);
    std::abort();
}

struct Scratch {
    size_t  k{}, v{}, kv{}, q{}, a{}, scores{}, p{}, softmax{}, pad{}, bytes{};
    int64_t rows{};
    bool    overflow{};
};

const char * Parse(const char * text, Attributes * out) {
    if (!text) {
        return "missing attributes";
    }
    std::istringstream entries(text);
    std::string        entry;
    unsigned           seen     = 0;
    int64_t            kv_heads = 0;
    while (std::getline(entries, entry, ';')) {
        const auto split = entry.find('=');
        if (split == std::string::npos) {
            return "malformed attribute";
        }
        const auto         key = entry.substr(0, split), value = entry.substr(split + 1);
        unsigned           bit = 0;
        std::istringstream number(value);
        number.imbue(std::locale::classic());
        number >> std::noskipws;
        if (key == "q_num_heads" || key == "kv_num_heads") {
            bit          = key == "q_num_heads" ? 1 : 32;
            auto & heads = key == "q_num_heads" ? out->heads : kv_heads;
            if (!(number >> heads) || !number.eof() || heads <= 0) {
                return "invalid head count";
            }
        } else if (key == "q_scale" || key == "k_scale" || key == "v_scale" || key == "qk_scale") {
            bit          = key == "q_scale" ? 2 : key == "k_scale" ? 4 : key == "v_scale" ? 8 : 16;
            // Parse through double so finite subnormal FP32 attributes do not
            // trip the stream's float-underflow failure path.
            double scale = 0;
            if (!(number >> scale) || !number.eof() || !std::isfinite(scale) ||
                std::abs(scale) > std::numeric_limits<float>::max()) {
                return "invalid scale";
            }
            float & target = key == "q_scale" ? out->q_scale :
                             key == "k_scale" ? out->k_scale :
                             key == "v_scale" ? out->v_scale :
                                                out->qk_scale;
            target         = static_cast<float>(scale);
        } else {
            return "unknown attribute";
        }
        if (seen & bit) {
            return "duplicate attribute";
        }
        seen |= bit;
    }
    if (!(seen & 1)) {
        return "missing required attribute";
    }
    if ((seen & 32) && kv_heads != out->heads) {
        return "unequal Q/KV head counts are unsupported";
    }
    return nullptr;
}

template <typename T, int MB, int NB, bool Transposed> Kernels LookupAttentionKernels(uint64_t arch) {
    constexpr int KB = 8;
    using RhsTile    = std::conditional_t<Transposed, Tile2D_T<NB, KB>, Tile2D<NB, KB>>;
    Kernels result;
    result.mb     = MB;
    result.nb     = NB;
    result.kb     = KB;
    result.gemm   = sk::get_spe_mmt4d_function_v2<ConstPackedPtr<T, Tile2D<MB, KB>>, ConstPackedPtr<T, RhsTile>,
                                                  PackedPtr<T, Tile2D<1, 1>>>(arch, EPILOGUE_TYPE_NONE);
    result.pack_a = sk::get_spe_pack_function_v2<ConstPackedPtr<T, Tile2D<1, 1>>, PackedPtr<T, Tile2D<MB, KB>>>(arch);
    result.pack_k = sk::get_spe_pack_function_v2<ConstPackedPtr<T, Tile2D<1, 1>>, PackedPtr<T, RhsTile>>(arch);
    // K is [N,K]. Packing V from [K,N] exchanges both the inner and outer block axes.
    result.pack_v = sk::get_spe_pack_function_v2<
        ConstPackedPtr<T, Tile2D<1, 1>>,
        PackedPtr<T, std::conditional_t<Transposed, Tile2D<KB, NB>, Tile2D_T<KB, NB>>, ColMajor>>(arch);
    if (Transposed && !result.pack_v) {
        result.pack_v        = result.pack_k;
        result.value_nk_view = true;
    }
    result.copy    = sk::get_spe_memcpy2d_function(arch, sizeof(T));
    result.softmax = sk::get_spe_softmax_nc_function(arch, typeid(T));
    result.scale   = sk::get_spe_binary_function(arch, typeid(T), typeid(T), typeid(T), sk::spe_binary_op::MUL, true);
    // The score and mask buffers contain native _Float16 or float elements.
    if constexpr (std::is_same_v<T, float> || std::is_same_v<T, _Float16>) {
        result.add_mask =
            sk::get_spe_binary_function(arch, typeid(T), typeid(T), typeid(T), sk::spe_binary_op::ADD, false);
    }
    return result;
}

template <typename T> Kernels ResolveAttentionKernels(uint64_t arch, int64_t vector_bits) {
    namespace inventory = cinn::backends;
    const int  fp16     = static_cast<int>(inventory::SpeKernelDType::kFloat16);
    const bool ime2     = std::is_same_v<T, _spe_fp16_> &&
                      inventory::SelectSpeMmt4dNs(arch, fp16, fp16, fp16, 16, 32, 8, EPILOGUE_TYPE_NONE).arch ==
                          inventory::SpeKernelArch::kIme2;
    const auto complete = [](const Kernels & k) {
        return k.gemm && k.pack_a && k.pack_k && k.pack_v && k.copy && k.softmax && k.scale;
    };
    auto preferred = ime2                ? LookupAttentionKernels<T, 16, 32, false>(arch) :
                     vector_bits == 1024 ? LookupAttentionKernels<T, 8, 32, true>(arch) :
                                           LookupAttentionKernels<T, 8, 16, true>(arch);
    if (!complete(preferred) && (ime2 || vector_bits == 1024)) {
        // The common transposed block can be available even if the wide candidate is incomplete.
        auto common = LookupAttentionKernels<T, 8, 16, true>(arch);
        if (complete(common)) {
            return common;
        }
    }
    return preferred;
}

static_assert(std::is_trivially_copyable_v<Context>);

const char * Validate(const DLTensor *   inputs,
                      int64_t            input_size,
                      const DLTensor *   outputs,
                      int64_t            output_size,
                      const Attributes & attributes,
                      bool               swin,
                      int64_t (&pitches)[4][4],
                      int64_t (&mask_pitches)[2][4]) {
    if (!inputs || !outputs || (swin ? input_size != 5 : (input_size != 3 && input_size != 4)) || output_size != 1) {
        return "Attention requires 3/4 inputs; SwinAttention requires 5 inputs; each requires one output";
    }
    const auto rank = inputs[0].ndim;
    if ((rank != 3 && rank != 4) || (input_size > 3 && rank != 4)) {
        return "expected rank three or four";
    }
    const auto dtype = inputs[0].dtype;
    if (dtype != ::spacemit::core::dtype::kFloat16 && dtype != ::spacemit::core::dtype::kFloat32) {
        return "unsupported dtype";
    }
    for (int i = 0; i < 4; ++i) {
        const auto & value = i < 3 ? inputs[i] : outputs[0];
        if (value.ndim != rank || value.dtype != dtype || value.data ||
            !tensor_detail::ReadByteStrides(value, pitches[i], i == 3)) {
            return "invalid descriptor or byte span";
        }
        const auto & expected = i < 2 ? inputs[0] : inputs[2];
        for (int32_t axis = 0; axis < rank; ++axis) {
            if (value.shape[axis] != expected.shape[axis] ||
                (axis < rank - 1 && value.shape[axis] != inputs[0].shape[axis])) {
                return "inconsistent shapes";
            }
        }
    }
    for (int64_t i = 3; i < input_size; ++i) {
        const auto & mask = inputs[i];
        if (mask.dtype != dtype || mask.data || !tensor_detail::ReadByteStrides(mask, mask_pitches[i - 3])) {
            return "invalid mask descriptor or byte span";
        }
        const int64_t score_shape[]{ inputs[0].shape[0], attributes.heads, inputs[0].shape[2], inputs[0].shape[2] };
        for (int32_t axis = 0; axis < mask.ndim; ++axis) {
            if (mask.shape[axis] != 1 && mask.shape[axis] != score_shape[4 - mask.ndim + axis]) {
                return "mask cannot broadcast to attention scores";
            }
        }
    }
    if ((rank == 3 && (inputs[0].shape[2] % attributes.heads != 0 || inputs[2].shape[2] % attributes.heads != 0)) ||
        (rank == 4 && inputs[0].shape[1] != attributes.heads)) {
        return "head count disagrees with shape";
    }
    return nullptr;
}

int64_t Offset(const Context & c, int operand, int64_t b, int64_t h, int64_t s, int64_t d) {
    const auto * stride = c.strides_bytes[operand];
    const auto   depth  = operand < 2 ? c.qk_dimension : c.value_dimension;
    return c.rank == 3 ? b * stride[0] + s * stride[1] + (h * depth + d) * stride[2] :
                         b * stride[0] + h * stride[1] + s * stride[2] + d * stride[3];
}

template <typename T> float Load(const DLTensor & value, int64_t offset) {
    T element;
    std::memcpy(&element, static_cast<const char *>(value.data) + offset, sizeof(T));
    return static_cast<float>(element);
}

template <typename T> void Store(const DLTensor & value, int64_t offset, float result) {
    const T element = static_cast<T>(result);
    std::memcpy(static_cast<char *>(value.data) + offset, &element, sizeof(T));
}

// Each Add stores a same-dtype score before the next arithmetic stage.
template <typename T>
T ApplyMasks(const Context & c, const DLTensor * inputs, T score, int64_t b, int64_t h, int64_t q, int64_t k) {
    const int64_t point[]{ b, h, q, k };
    for (int64_t mask = 0; mask < c.mask_count; ++mask) {
        int64_t offset = 0;
        for (int axis = 0; axis < 4; ++axis) {
            offset += point[axis] * c.broadcast_strides_bytes[mask][axis];
        }
        score = static_cast<T>(float(score) + Load<T>(inputs[3 + mask], offset));
    }
    return score;
}

template <typename T>
float Score(const Context & c, const DLTensor * inputs, int64_t b, int64_t h, int64_t q, int64_t k) {
    const float qs = static_cast<T>(c.attributes.q_scale), ks = static_cast<T>(c.attributes.k_scale);
    const float ss  = static_cast<T>(c.attributes.qk_scale);
    float       sum = 0;
    for (int64_t d = 0; d < c.qk_dimension; ++d) {
        const T query = static_cast<T>(Load<T>(inputs[0], Offset(c, 0, b, h, q, d)) * qs);
        const T key   = static_cast<T>(Load<T>(inputs[1], Offset(c, 1, b, h, k, d)) * ks);
        sum += float(query) * float(key);
    }
    return ApplyMasks<T>(c, inputs, static_cast<T>(float(static_cast<T>(sum)) * ss), b, h, q, k);
}

// No allocation is needed even if a worker has no shared memory. A row-sized
// buffer avoids repeated dot products when it is available.
template <typename T>
void Reference(const Context &                 c,
               const DLTensor *                inputs,
               const DLTensor &                output,
               int64_t                         begin,
               int64_t                         end,
               const spert::SharedBufferView & shared) {
    T * row = shared.data && shared.size / sizeof(T) >= static_cast<uint64_t>(c.sequence) &&
                      reinterpret_cast<uintptr_t>(shared.data) % alignof(T) == 0 ?
                  static_cast<T *>(shared.data) :
                  nullptr;
    for (int64_t task = begin; task < end; ++task) {
        const int64_t q = task % c.sequence, head = task / c.sequence;
        const int64_t b = head / c.attributes.heads, h = head % c.attributes.heads;
        float         maximum = -std::numeric_limits<float>::infinity();
        for (int64_t k = 0; k < c.sequence; ++k) {
            const float score = Score<T>(c, inputs, b, h, q, k);
            if (row) {
                row[k] = static_cast<T>(score);
            }
            maximum = std::isnan(score) ? score : std::max(maximum, score);
        }
        float denominator = 0;
        for (int64_t k = 0; k < c.sequence; ++k) {
            denominator += std::exp((row ? float(row[k]) : Score<T>(c, inputs, b, h, q, k)) - maximum);
        }
        if (row) {
            for (int64_t k = 0; k < c.sequence; ++k) {
                row[k] = static_cast<T>(std::exp(float(row[k]) - maximum) / denominator);
            }
        }
        for (int64_t d = 0; d < c.value_dimension; ++d) {
            float sum = 0;
            for (int64_t k = 0; k < c.sequence; ++k) {
                const float probability =
                    row ? float(row[k]) :
                          float(static_cast<T>(std::exp(Score<T>(c, inputs, b, h, q, k) - maximum) / denominator));
                const T value = static_cast<T>(Load<T>(inputs[2], Offset(c, 2, b, h, k, d)) *
                                               float(static_cast<T>(c.attributes.v_scale)));
                sum += probability * float(value);
            }
            Store<T>(output, Offset(c, 3, b, h, q, d), sum);
        }
    }
}

int64_t CeilDiv(int64_t value, int64_t block) {
    return value / block + (value % block != 0);
}

// Each region is aligned and capacity-checked using the same offsets execution
// consumes. No separate optimistic scratch estimate can diverge from allocation.
bool AddRegion(size_t capacity, size_t * cursor, size_t * offset, std::initializer_list<uint64_t> factors) {
    size_t bytes = 1;
    for (uint64_t factor : factors) {
        if (factor > capacity || bytes > capacity / factor) {
            return false;
        }
        bytes *= factor;
    }
    constexpr size_t alignment = workspace_detail::kAlignment;
    const size_t     padding   = (alignment - *cursor % alignment) % alignment;
    if (padding > capacity - *cursor) {
        return false;
    }
    *cursor += padding;
    *offset = *cursor;
    if (bytes > capacity - *cursor) {
        return false;
    }
    *cursor += bytes;
    return true;
}

template <typename T> Scratch Plan(const Context & c, int64_t row_limit, size_t capacity) {
    Scratch      plan;
    const auto & k = *c.kernels;
    if (!k.gemm || !k.pack_a || !k.pack_k || !k.pack_v || !k.copy || !k.softmax || !k.scale || row_limit <= 0) {
        return plan;
    }
    const uint64_t element = c.dtype == ::spacemit::core::dtype::kFloat16 ? 2 : 4;
    // Native pack kernels require contiguous matrix columns and positive rows.
    // General signed/broadcast views remain supported by Reference.
    for (int i = 0; i < 4; ++i) {
        if (c.strides_bytes[i][c.rank - 1] != static_cast<int64_t>(element) ||
            c.strides_bytes[i][c.rank == 3 ? 1 : 2] <= 0) {
            return plan;
        }
    }
    if (c.strides_bytes[3][c.rank == 3 ? 1 : 2] > std::numeric_limits<int64_t>::max() / k.mb) {
        return plan;
    }
    const bool stage_q  = static_cast<T>(c.attributes.q_scale) != T(1);
    const bool stage_kv = static_cast<T>(c.attributes.k_scale) != T(1) || static_cast<T>(c.attributes.v_scale) != T(1);
    const uint64_t dc = CeilDiv(c.qk_dimension, k.kb), sc = CeilDiv(c.sequence, k.kb);
    const uint64_t sn = CeilDiv(c.sequence, k.nb), dn = CeilDiv(c.value_dimension, k.nb);
    for (int64_t rows = std::min(c.sequence, row_limit);; rows = std::max<int64_t>(1, rows / 2)) {
        Scratch        trial;
        size_t         cursor = 0;
        const uint64_t mc     = CeilDiv(rows, k.mb);
        if (AddRegion(capacity, &cursor, &trial.k, { sn, dc, uint64_t(k.nb), uint64_t(k.kb), element }) &&
            AddRegion(capacity, &cursor, &trial.v, { dn, sc, uint64_t(k.nb), uint64_t(k.kb), element }) &&
            (!stage_kv ||
             AddRegion(capacity, &cursor, &trial.kv,
                       { uint64_t(c.sequence), uint64_t(std::max(c.qk_dimension, c.value_dimension)), element })) &&
            (!stage_q ||
             AddRegion(capacity, &cursor, &trial.q, { uint64_t(rows), uint64_t(c.qk_dimension), element })) &&
            AddRegion(capacity, &cursor, &trial.a, { mc, dc, uint64_t(k.mb), uint64_t(k.kb), element }) &&
            AddRegion(capacity, &cursor, &trial.scores, { uint64_t(rows), uint64_t(c.sequence), element }) &&
            AddRegion(capacity, &cursor, &trial.p, { mc, sc, uint64_t(k.mb), uint64_t(k.kb), element }) &&
            AddRegion(capacity, &cursor, &trial.softmax, { uint64_t(c.sequence) + 8, sizeof(float) }) &&
            AddRegion(capacity, &cursor, &trial.pad, { std::max(dc, sc), uint64_t(k.kb), element })) {
            trial.rows  = rows;
            trial.bytes = cursor;
            return trial;
        }
        if (rows == 1) {
            // A real limited buffer can be too small. Failure even with the
            // maximum representable extent is a query overflow, not a reason
            // to silently change an otherwise supported packed operation.
            plan.overflow = capacity == workspace_detail::kLimit;
            return plan;
        }
    }
}

template <typename T>
void AddScoreMasks(const Context &  c,
                   const DLTensor * inputs,
                   T *              scores,
                   int64_t          b,
                   int64_t          h,
                   int64_t          q,
                   int64_t          rows) {
    constexpr int64_t element = sizeof(T);
    // Store each Add in the score dtype before applying the next mask.
    for (int64_t i = 0; i < c.mask_count; ++i) {
        const auto & mask    = inputs[3 + i];
        const auto * strides = c.broadcast_strides_bytes[i];
        const bool   contiguous =
            c.kernels->add_mask && strides[3] == element && reinterpret_cast<uintptr_t>(mask.data) % alignof(T) == 0;
        const auto group_rows  = contiguous && strides[2] == c.sequence * element ? rows : 1;
        const auto count       = group_rows * c.sequence;
        const auto head_offset = b * strides[0] + h * strides[1];
        for (int64_t row = 0; row < rows; row += group_rows) {
            auto *     dst    = scores + row * c.sequence;
            const auto offset = head_offset + (q + row) * strides[2];
            if (contiguous) {
                c.kernels->add_mask(dst, 0, element, static_cast<char *>(mask.data) + offset, 0, element, dst, 0,
                                    element, count, count, count);
            } else {
                for (int64_t col = 0; col < c.sequence; ++col) {
                    dst[col] = static_cast<T>(float(dst[col]) + Load<T>(mask, offset + col * strides[3]));
                }
            }
        }
    }
}

template <typename T>
void Packed(const Context &                 c,
            const DLTensor *                inputs,
            const DLTensor &                output,
            int64_t                         begin,
            int64_t                         end,
            const spert::SharedBufferView & shared,
            const Scratch &                 p) {
    const auto &  k       = *c.kernels;
    auto *        base    = static_cast<char *>(shared.data);
    const int64_t element = sizeof(T), dc = CeilDiv(c.qk_dimension, k.kb), sc = CeilDiv(c.sequence, k.kb);
    const int64_t sn = CeilDiv(c.sequence, k.nb), dn = CeilDiv(c.value_dimension, k.nb);
    const int64_t ab = k.mb * k.kb * element, bb = k.nb * k.kb * element;
    const int     row_axis = c.rank == 3 ? 1 : 2;
    // IME2 pack substitutes an entire pad row for absent source rows, unlike
    // scalar pack which only reads one pad element. Reserve the longest padded
    // reduction row so tail packing never reads past a stack scalar. V's
    // transposed pack consumes a scalar pad; its NK fallback has row width S,
    // so independent value width does not enlarge this padding allocation.
    void *        pad      = base + p.pad;
    std::memset(pad, 0, std::max(dc, sc) * k.kb * element);
    sk::spe_epilogue_params_t<float> epilogue{};
    // The binary ABI requires its scalar operand to have the tensor dtype.
    T          q_scale = static_cast<T>(c.attributes.q_scale), k_scale = static_cast<T>(c.attributes.k_scale);
    T          v_scale = static_cast<T>(c.attributes.v_scale), qk_scale = static_cast<T>(c.attributes.qk_scale);
    const auto multiply = [&](T * data, T & scale, int64_t count) {
        if (scale != T(1)) {
            k.scale(data, 0, element, &scale, 0, element, data, 0, element, count, 1, count);
        }
    };
    int64_t previous_head = -1;
    for (int64_t task = begin; task < end;) {
        const int64_t q = task % c.sequence, head = task / c.sequence;
        const int64_t b = head / c.attributes.heads, h = head % c.attributes.heads;
        const int64_t rows = std::min({ p.rows, c.sequence - q, end - task });
        if (head != previous_head) {
            // Scale logical elements before packing: reduction padding must stay
            // zero even when a finite FP32 scale overflows after conversion to T.
            const auto source = [&](int operand, T & scale, int64_t * pitch) -> void * {
                auto * data = static_cast<char *>(inputs[operand].data) + Offset(c, operand, b, h, 0, 0);
                *pitch      = c.strides_bytes[operand][row_axis];
                if (scale == T(1)) {
                    return data;
                }
                auto *     staged = reinterpret_cast<T *>(base + p.kv);
                const auto depth  = operand == 1 ? c.qk_dimension : c.value_dimension;
                k.copy(data, 0, *pitch, staged, 0, depth * element, c.sequence, depth);
                multiply(staged, scale, c.sequence * depth);
                *pitch = depth * element;
                return staged;
            };
            int64_t key_pitch, value_pitch;
            void *  key = source(1, k_scale, &key_pitch);
            k.pack_k(key, 0, { key_pitch, element }, base + p.k, 0, { dc * bb, bb }, { c.sequence, c.qk_dimension },
                     { sn, dc, k.nb, k.kb }, pad);
            void *                       value        = source(2, v_scale, &value_pitch);
            const std::array<int64_t, 2> value_stride = k.value_nk_view ?
                                                            std::array<int64_t, 2>{ element, value_pitch } :
                                                            std::array<int64_t, 2>{ value_pitch, element };
            const std::array<int64_t, 2> value_shape  = k.value_nk_view ?
                                                            std::array<int64_t, 2>{ c.value_dimension, c.sequence } :
                                                            std::array<int64_t, 2>{ c.sequence, c.value_dimension };
            k.pack_v(value, 0, value_stride, base + p.v, 0, { sc * bb, bb }, value_shape, { dn, sc, k.nb, k.kb }, pad);
            previous_head = head;
        }
        void *  query        = inputs[0].data;
        int64_t query_offset = Offset(c, 0, b, h, q, 0), query_pitch = c.strides_bytes[0][row_axis];
        // A unity scale leaves Q unchanged; pack its strided source directly.
        // Only scaled Q needs writable compact storage for same-dtype MUL.
        if (q_scale != T(1)) {
            auto * staged = reinterpret_cast<T *>(base + p.q);
            k.copy(query, query_offset, query_pitch, staged, 0, c.qk_dimension * element, rows, c.qk_dimension);
            multiply(staged, q_scale, rows * c.qk_dimension);
            query        = staged;
            query_offset = 0;
            query_pitch  = c.qk_dimension * element;
        }
        k.pack_a(query, query_offset, { query_pitch, element }, base + p.a, 0, { dc * ab, ab },
                 { rows, c.qk_dimension }, { CeilDiv(rows, k.mb), dc, k.mb, k.kb }, pad);
        const int64_t score_row = c.sequence * element;
        k.gemm(base + p.a, 0, { dc * ab, ab }, base + p.k, 0, { dc * bb, bb }, base + p.scores, 0,
               { k.mb * score_row, score_row }, rows, c.sequence, dc * k.kb, 0, 0, &epilogue);
        auto * scores = reinterpret_cast<T *>(base + p.scores);
        multiply(scores, qk_scale, rows * c.sequence);
        AddScoreMasks(c, inputs, scores, b, h, q, rows);
        k.softmax(scores, 0, score_row, scores, 0, score_row, rows, c.sequence, base + p.softmax);
        k.pack_a(scores, 0, { score_row, element }, base + p.p, 0, { sc * ab, ab }, { rows, c.sequence },
                 { CeilDiv(rows, k.mb), sc, k.mb, k.kb }, pad);
        const int64_t out_row = c.strides_bytes[3][row_axis];
        k.gemm(base + p.p, 0, { sc * ab, ab }, base + p.v, 0, { sc * bb, bb }, output.data, Offset(c, 3, b, h, q, 0),
               { k.mb * out_row, out_row }, rows, c.value_dimension, sc * k.kb, 0, 0, &epilogue);
        task += rows;
    }
}

const char * ConfigureAttention(const DLTensor *   inputs,
                                int64_t            input_size,
                                const DLTensor *   outputs,
                                int64_t            output_size,
                                const Attributes & parsed,
                                bool               swin,
                                const Kernels &    kernels,
                                Context *          result) {
    Context c{};
    if (parsed.heads <= 0) {
        return "invalid head count";
    }
    if (const char * error =
            Validate(inputs, input_size, outputs, output_size, parsed, swin, c.strides_bytes, c.mask_strides_bytes)) {
        return error;
    }
    c.attributes      = parsed;
    c.rank            = inputs[0].ndim;
    c.dtype           = inputs[0].dtype;
    c.batch           = inputs[0].shape[0];
    c.sequence        = inputs[0].shape[c.rank == 3 ? 1 : 2];
    c.qk_dimension    = c.rank == 3 ? inputs[0].shape[2] / parsed.heads : inputs[0].shape[3];
    c.value_dimension = c.rank == 3 ? inputs[2].shape[2] / parsed.heads : inputs[2].shape[3];
    for (int i = 0; i < 4; ++i) {
        const auto & value = i < 3 ? inputs[i] : outputs[0];
        std::copy_n(value.shape, c.rank, c.shapes[i]);
    }
    c.mask_count = input_size - 3;
    for (int64_t mask = 0; mask < c.mask_count; ++mask) {
        const auto & value = inputs[3 + mask];
        c.mask_ranks[mask] = value.ndim;
        for (int64_t axis = 0; axis < value.ndim; ++axis) {
            c.mask_shapes[mask][axis] = value.shape[axis];
            c.broadcast_strides_bytes[mask][4 - value.ndim + axis] =
                value.shape[axis] == 1 ? 0 : c.mask_strides_bytes[mask][axis];
        }
    }
    c.kernels = &kernels;
    *result   = c;
    return nullptr;
}

Scratch PlanAttention(const Context & c, int64_t row_limit, size_t budget = 0) {
    const size_t capacity = budget ? std::min(budget, workspace_detail::kLimit) : workspace_detail::kLimit;
    return c.dtype == ::spacemit::core::dtype::kFloat16 ? Plan<_Float16>(c, row_limit, capacity) :
                                                          Plan<float>(c, row_limit, capacity);
}

size_t AttentionWorkspaceBytes(const Context & c) {
    const auto plan = PlanAttention(c, std::min(c.sequence, c.kernels->mb));
    if (plan.overflow) {
        return 0;
    }
    size_t       result = 0;
    // A complete row also accelerates Reference for valid non-packable views.
    const size_t bytes =
        plan.rows ? plan.bytes : size_t(c.sequence) * (c.dtype == ::spacemit::core::dtype::kFloat16 ? 2 : 4);
    return workspace_detail::Align(bytes, &result) ? result : 0;
}
}  // namespace

// The function objects are process-lifetime registry results, never members of the allocator-owned POD site context.
static const Kernels & ResolveKernels(DLDataType dtype, uint64_t arch, int64_t vector_bits) {
    // Map nodes are never erased: prepared POD sites borrow stable immutable
    // kernel tuples, including when distinct executor targets coexist.
    using Key = std::tuple<uint64_t, int64_t, uint32_t>;
    static std::mutex                 mutex;
    static std::map<Key, Kernels>     registry;
    const std::lock_guard<std::mutex> lock(mutex);
    const Key                         key{ arch, vector_bits, ::spacemit::core::DTypeKey(dtype) };
    const auto                        found = registry.find(key);
    if (found != registry.end()) {
        return found->second;
    }
    auto kernels = dtype == ::spacemit::core::dtype::kFloat16 ? ResolveAttentionKernels<_spe_fp16_>(arch, vector_bits) :
                                                                ResolveAttentionKernels<float>(arch, vector_bits);
    return registry.emplace(key, std::move(kernels)).first->second;
}

Selection Select(const Attributes & attributes, DLDataType dtype, uint64_t arch, int64_t vector_bits, bool swin) {
    return { attributes, dtype, &ResolveKernels(dtype, arch, vector_bits), swin };
}

const char * PreparePlan(const DLTensor *                      inputs,
                         int64_t                               input_size,
                         const DLTensor *                      outputs,
                         int64_t                               output_size,
                         const char *                          attributes,
                         bool                                  swin,
                         uint64_t                              arch,
                         int64_t                               vector_bits,
                         bool                                  plan_workspace,
                         workspace_detail::Prepared<Context> * result) {
    if (!inputs || input_size <= 0 || vector_bits <= 0) {
        return "invalid attention input or target";
    }
    Attributes parsed{};
    if (const char * error = Parse(attributes, &parsed)) {
        return error;
    }
    return BindPlan(Select(parsed, inputs[0].dtype, arch, vector_bits, swin), inputs, input_size, outputs, output_size,
                    plan_workspace, result);
}

const char * BindPlan(const Selection &                     selection,
                      const DLTensor *                      inputs,
                      int64_t                               input_size,
                      const DLTensor *                      outputs,
                      int64_t                               output_size,
                      bool                                  plan_workspace,
                      workspace_detail::Prepared<Context> * result) {
    if (!result || !inputs || input_size <= 0 || !selection.kernels || inputs[0].dtype != selection.dtype) {
        return "invalid selection or prepared result";
    }
    Context context{};
    if (const char * error = ConfigureAttention(inputs, input_size, outputs, output_size, selection.attributes,
                                                selection.swin, *selection.kernels, &context)) {
        return error;
    }
    const size_t bytes = plan_workspace ? AttentionWorkspaceBytes(context) : 0;
    if (plan_workspace && !bytes) {
        return "attention workspace overflow";
    }
    result->context      = context;
    result->worker_bytes = bytes;
    return nullptr;
}

int32_t Prepare(SpineCompilerRuntimeContext * runtime,
                int64_t                       site,
                const DLTensor *              inputs,
                int64_t                       input_size,
                const DLTensor *              outputs,
                int64_t                       output_size,
                const char *                  attributes,
                bool                          swin) {
    if (!workspace_detail::ValidSiteSlot(runtime, site)) {
        return -1;
    }
    workspace_detail::Prepared<Context> prepared{};
    if (const char * error = PreparePlan(inputs, input_size, outputs, output_size, attributes, swin,
                                         workspace_detail::DefaultBackendArch(), spert::backend_info().vlen * 8,
                                         runtime->num_threads != 0, &prepared)) {
        std::fprintf(stderr, "AttentionPrepare: %s\n", error);
        return -1;
    }
    return workspace_detail::Prepare(runtime, site, prepared.context, prepared.worker_bytes);
}

void Forward(const Context &         c,
             const DLTensor *        inputs,
             int64_t                 input_size,
             const DLTensor *        outputs,
             int64_t                 output_size,
             int64_t                 id,
             int64_t                 workers,
             spert::SharedBufferView shared,
             spert::SharedBufferView external) {
    if (!c.kernels || c.mask_count < 0 || c.mask_count > 2) {
        Fail("invalid prepared context");
    }
    if (!inputs || !outputs || input_size != 3 + c.mask_count || output_size != 1) {
        Fail("Attention requires 3/4 inputs; SwinAttention requires 5 inputs; each requires one output");
    }
    // Prepare already verified shape relationships, mask broadcast and output
    // non-overlap. Forward checks only live bases, pointer bounds and exact
    // metadata equality against the prepared snapshot.
    for (int i = 0; i < 4; ++i) {
        const auto & value = i < 3 ? inputs[i] : outputs[0];
        int64_t      pitches[4]{};
        if (!value.data || value.ndim != c.rank || value.dtype != c.dtype ||
            !tensor_detail::ReadByteStrides(value, pitches) ||
            !std::equal(value.shape, value.shape + c.rank, c.shapes[i]) ||
            !std::equal(pitches, pitches + c.rank, c.strides_bytes[i])) {
            Fail("live metadata differs from Prepare");
        }
    }
    for (int64_t mask = 0; mask < c.mask_count; ++mask) {
        const auto & value = inputs[3 + mask];
        int64_t      pitches[4]{};
        if (!value.data || value.ndim != c.mask_ranks[mask] || value.dtype != c.dtype ||
            !tensor_detail::ReadByteStrides(value, pitches) ||
            !std::equal(value.shape, value.shape + value.ndim, c.mask_shapes[mask]) ||
            !std::equal(pitches, pitches + value.ndim, c.mask_strides_bytes[mask])) {
            Fail("live mask metadata differs from Prepare");
        }
    }
    if (workers <= 0 || id < 0 || id >= workers) {
        Fail("invalid worker grid");
    }
    // Consecutive output rows keep K/V packing local to a head. Workers sharing
    // a head duplicate its pack, but never synchronize or share temporary storage.
    const auto [begin, end] = workspace_detail::PartitionWork(c.batch * c.attributes.heads * c.sequence, id, workers);
    bool          aligned   = true;
    const int64_t element   = c.dtype == ::spacemit::core::dtype::kFloat16 ? 2 : 4;
    for (int i = 0; i < 4; ++i) {
        const auto & value = i < 3 ? inputs[i] : outputs[0];
        aligned &= reinterpret_cast<uintptr_t>(value.data) % element == 0;
    }
    Scratch    plan{};
    const auto packed_view = [&](spert::SharedBufferView view, int64_t rows) {
        return aligned && view.data && workspace_detail::AlignPadding(reinterpret_cast<uintptr_t>(view.data)) == 0 ?
                   PlanAttention(c, rows, view.size) :
                   Scratch{};
    };
    if (shared.size) {
        plan = packed_view(shared, c.sequence);
    }
    if (!plan.rows && external.size) {
        const auto fallback = packed_view(external, std::min(c.sequence, c.kernels->mb));
        if (fallback.rows) {
            plan   = fallback;
            shared = external;
        }
    }
    if (!plan.rows && external.size > shared.size) {
        shared = external;
    }
    if (c.dtype == ::spacemit::core::dtype::kFloat16) {
        if (plan.rows) {
            Packed<_Float16>(c, inputs, outputs[0], begin, end, shared, plan);
        } else {
            Reference<_Float16>(c, inputs, outputs[0], begin, end, shared);
        }
    } else {
        if (plan.rows) {
            Packed<float>(c, inputs, outputs[0], begin, end, shared, plan);
        } else {
            Reference<float>(c, inputs, outputs[0], begin, end, shared);
        }
    }
}

void Forward(spert::Context * worker,
             void *           operator_ctx,
             const DLTensor * inputs,
             int64_t          input_size,
             const DLTensor * outputs,
             int64_t          output_size,
             bool             swin) {
    const workspace_detail::Site<Context> * site = nullptr;
    int64_t                                 id = 0, workers = 0;
    if (const char * error = workspace_detail::ValidateSiteForward(worker, operator_ctx, &site, &id, &workers)) {
        Fail(error);
    }
    if (swin != (site->context.mask_count == 2)) {
        Fail("prepared context has the wrong attention variant");
    }
    Forward(site->context, inputs, input_size, outputs, output_size, id, workers, worker->shared_buffer(),
            workspace_detail::Worker(*site, id));
}
}  // namespace mlir::speir::speoperator::attention_detail
