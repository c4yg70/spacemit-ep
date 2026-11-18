// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "contrib_ops/rotary_embedding_internal.h"
#include "spine_compiler_runtime_context.h"
#include "whole_operator_workspace.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <locale>
#include <sstream>
#include <string>

#include "core/cpu_utils.h"
#include "spe_kernel_cxx_helper.h"
#include "spert.hpp"

namespace mlir::speir::speoperator {
using ::spacemit::core::SpineDType;
using ::spacemit::core::SpineMemref;

namespace {
namespace sk = mlir::speir::spekernel;
using namespace rotary_detail;

[[noreturn]] void Fail(const char * reason) {
    std::fprintf(stderr, "RotaryEmbeddingForward: %s\n", reason);
    std::abort();
}

const char * Parse(const char * text, Attributes * attributes) {
    if (!text) {
        return "missing attributes";
    }
    std::istringstream entries(text);
    std::string        entry;
    unsigned           seen = 0;
    while (std::getline(entries, entry, ';')) {
        const auto split = entry.find('=');
        if (split == std::string::npos) {
            return "malformed attribute";
        }
        const auto key    = entry.substr(0, split);
        int64_t *  target = nullptr;
        unsigned   bit    = 0;
        if (key == "num_heads") {
            target = &attributes->heads;
            bit    = 1;
        } else if (key == "interleaved") {
            target = &attributes->interleaved;
            bit    = 2;
        } else if (key == "rotary_embedding_dim") {
            target = &attributes->rotary;
            bit    = 4;
        } else {
            return "unknown attribute";
        }
        if (seen & bit) {
            return "duplicate attribute";
        }
        seen |= bit;
        std::istringstream number(entry.substr(split + 1));
        number.imbue(std::locale::classic());
        number >> std::noskipws;
        if (!(number >> *target) || !number.eof() || *target < 0) {
            return "invalid integer attribute";
        }
    }
    return attributes->interleaved > 1 ? "interleaved must be zero or one" : nullptr;
}

uint64_t Magnitude(int64_t stride) {
    return stride < 0 ? uint64_t{ 0 } - uint64_t(stride) : uint64_t(stride);
}

const char * Validate(const SpineMemref * inputs,
                      int64_t             input_size,
                      const SpineMemref * outputs,
                      int64_t             output_size,
                      const Attributes &  attributes,
                      Geometry *          geometry) {
    if (!inputs || !outputs || input_size != 3 || output_size != 1) {
        return "expected three inputs and one output";
    }
    const int64_t rank = inputs[0].rank;
    if (rank != 3 && rank != 4) {
        return "expected rank three or four data";
    }
    const auto dtype = inputs[0].dtype;
    if (dtype != SpineDType::kFloat16 && dtype != SpineDType::kFloat32) {
        return "unsupported dtype";
    }
    const uint64_t     bytes = dtype == SpineDType::kFloat16 ? 2 : 4;
    constexpr uint64_t limit = std::numeric_limits<ptrdiff_t>::max();
    for (int operand = 0; operand < 4; ++operand) {
        const auto &  value         = operand < 3 ? inputs[operand] : outputs[0];
        const int64_t expected_rank = operand == 1 || operand == 2 ? 3 : rank;
        if (value.rank != expected_rank || value.dtype != dtype || value.reserved || !value.shape || !value.strides ||
            value.base != nullptr) {
            return "invalid descriptor";
        }
        uint64_t span = bytes, elements = 1;
        for (int64_t axis = 0; axis < value.rank; ++axis) {
            if (value.shape[axis] <= 0) {
                return "dimensions must be positive";
            }
            const uint64_t size = value.shape[axis], stride = Magnitude(value.strides[axis]);
            if (elements > limit / bytes / size) {
                return "element count overflows";
            }
            elements *= size;
            if (size > 1 && stride > (limit - span) / (size - 1)) {
                return "byte span overflows";
            }
            span += (size - 1) * stride;
        }
        // Negative and transposed output views are legal if their occupied cells
        // remain disjoint. Input/output allocation disjointness is the caller contract.
        if (operand == 3) {
            std::array<int, 4> axes{ 0, 1, 2, 3 };
            std::sort(axes.begin(), axes.begin() + rank,
                      [&](int a, int b) { return Magnitude(value.strides[a]) < Magnitude(value.strides[b]); });
            uint64_t occupied = bytes;
            for (int64_t i = 0; i < rank; ++i) {
                const int axis = axes[i];
                if (value.shape[axis] == 1) {
                    continue;
                }
                const uint64_t stride = Magnitude(value.strides[axis]);
                if (stride < occupied) {
                    return "overlapping output elements";
                }
                occupied += (value.shape[axis] - 1) * stride;
            }
        }
    }
    const auto * shape = inputs[0].shape;
    geometry->batch    = shape[0];
    geometry->heads    = rank == 3 ? attributes.heads : shape[1];
    geometry->sequence = shape[rank == 3 ? 1 : 2];
    if (geometry->heads <= 0 || (rank == 3 && shape[2] % geometry->heads) ||
        (rank == 4 && attributes.heads && attributes.heads != geometry->heads)) {
        return "head count disagrees with shape";
    }
    geometry->dimension = rank == 3 ? shape[2] / geometry->heads : shape[3];
    geometry->rotary    = attributes.rotary ? attributes.rotary : geometry->dimension;
    if (geometry->rotary <= 0 || geometry->rotary > geometry->dimension || geometry->rotary % 2) {
        return "invalid rotary dimension";
    }
    for (int i = 1; i < 3; ++i) {
        if (inputs[i].shape[0] != geometry->batch || inputs[i].shape[1] != geometry->sequence ||
            inputs[i].shape[2] != geometry->rotary / 2) {
            return "cache shape must be batch, sequence, half rotary";
        }
    }
    if (!std::equal(shape, shape + rank, outputs[0].shape)) {
        return "output shape disagrees with input";
    }
    return nullptr;
}

// Registry function objects live for the process; allocator-owned site state
// contains only a pointer, so releasing it never requires a C++ destructor.
const Kernels & ResolveKernels(SpineDType dtype) {
    const auto resolve = [](bool half) {
        SpineArchInfoDef arch{};
        SpineCoreInfo::GetSpineCoreArchInfo(arch, static_cast<SpineCoreArchID>(spert::backend_info().core_arch_id));
        return rotary_detail::SelectKernels(half ? SpineDType::kFloat16 : SpineDType::kFloat32, arch.value);
    };
    static const Kernels half = resolve(true), single = resolve(false);
    return dtype == SpineDType::kFloat16 ? half : single;
}

static_assert(std::is_trivially_copyable_v<RotaryContext>);
constexpr uint64_t kVersion = 2;

int64_t DataOffset(const RotaryContext & context, int operand, int64_t b, int64_t h, int64_t s, int64_t d) {
    const auto * stride = context.strides[operand];
    return context.ranks[operand] == 3 ?
               b * stride[0] + s * stride[1] + (h * context.geometry.dimension + d) * stride[2] :
               b * stride[0] + h * stride[1] + s * stride[2] + d * stride[3];
}

int64_t CacheOffset(const RotaryContext & context, int operand, int64_t b, int64_t s, int64_t p) {
    const auto * stride = context.strides[operand];
    return b * stride[0] + s * stride[1] + p * stride[2];
}

template <typename T> T Load(const SpineMemref & tensor, int64_t offset) {
    T result;
    sk::scalar::spe_memcpy(&result, static_cast<const char *>(tensor.base) + offset, sizeof(T));
    return result;
}

template <typename T> void Store(SpineMemref & tensor, int64_t offset, T value) {
    sk::scalar::spe_memcpy(static_cast<char *>(tensor.base) + offset, &value, sizeof(T));
}

// Volatile enforces the same materialized product boundary as separate MUL and
// ADD/SUB kernels, including when the compiler permits FP32 FMA contraction.
template <typename T> T Product(T a, T b) {
    volatile T product = static_cast<T>(float(a) * float(b));
    return product;
}

template <typename T>
void ExecuteScalar(const RotaryContext & context,
                   SpineMemref * const * inputs,
                   SpineMemref &         output,
                   int64_t               begin,
                   int64_t               end) {
    const auto &  g    = context.geometry;
    const int64_t half = g.rotary / 2;
    for (int64_t row = begin; row < end; ++row) {
        const int64_t s = row % g.sequence, h = (row / g.sequence) % g.heads, b = row / g.sequence / g.heads;
        for (int64_t p = 0; p < half; ++p) {
            const int64_t i  = context.attributes.interleaved ? 2 * p : p;
            const int64_t j  = context.attributes.interleaved ? 2 * p + 1 : p + half;
            const T       a  = Load<T>(*inputs[0], DataOffset(context, 0, b, h, s, i));
            const T       z  = Load<T>(*inputs[0], DataOffset(context, 0, b, h, s, j));
            const T       c  = Load<T>(*inputs[1], CacheOffset(context, 1, b, s, p));
            const T       t  = Load<T>(*inputs[2], CacheOffset(context, 2, b, s, p));
            const T       ac = Product(a, c), zs = Product(z, t), zc = Product(z, c), as = Product(a, t);
            Store(output, DataOffset(context, 3, b, h, s, i), T(float(ac) - float(zs)));
            Store(output, DataOffset(context, 3, b, h, s, j), T(float(zc) + float(as)));
        }
        for (int64_t d = g.rotary; d < g.dimension; ++d) {
            Store(output, DataOffset(context, 3, b, h, s, d), Load<T>(*inputs[0], DataOffset(context, 0, b, h, s, d)));
        }
    }
}

template <typename T>
void Execute(const RotaryContext &   context,
             SpineMemref * const *   inputs,
             SpineMemref &           output,
             int64_t                 begin,
             int64_t                 end,
             spert::SharedBufferView shared) {
    if (begin == end) {
        return;
    }
    const auto &      g             = context.geometry;
    const auto &      kernels       = *context.kernels;
    constexpr int64_t element_bytes = sizeof(T);
    constexpr size_t  alignment     = ::spacemit::core::kSpineMemoryAlignment;
    const int64_t     half          = g.rotary / 2;
    const int64_t     half_bytes    = half * element_bytes;
    const bool        dense_cache   = context.strides[1][1] == half_bytes && context.strides[2][1] == half_bytes;
    const size_t      padding =
        shared.data ? (alignment - reinterpret_cast<uintptr_t>(shared.data) % alignment) % alignment : 0;
    bool packed = shared.data && padding <= shared.size && kernels.multiply && kernels.add && kernels.subtract &&
                  kernels.copy && (!context.attributes.interleaved || kernels.permute);
    // Registry fallbacks use typed loads: byte-strided and unaligned descriptors
    // must keep using the byte-safe scalar memcpy kernel. Outer negative/broadcast
    // strides are valid for the packed path as well.
    for (int operand = 0; packed && operand < 4; ++operand) {
        const auto & value = operand < 3 ? *inputs[operand] : output;
        packed &= reinterpret_cast<uintptr_t>(value.base) % element_bytes == 0;
        // The prepared snapshot is also used for addressing. Native callers
        // normalize irrelevant unit-axis pitches when validating the layout.
        packed &= context.strides[operand][context.ranks[operand] - 1] == element_bytes;
        for (int64_t axis = 0; axis < context.ranks[operand]; ++axis) {
            packed &= context.strides[operand][axis] % element_bytes == 0;
        }
    }
    WorkspacePlan plan{};
    if (packed && shared.size > padding) {
        plan = rotary_detail::PlanWorkspace(context, std::min(g.sequence, end - begin), shared.size - padding);
    }
    const int64_t capacity    = plan.rows;
    const int64_t plane_bytes = plan.plane_bytes;
    if (capacity == 0) {
        ExecuteScalar<T>(context, inputs, output, begin, end);
        return;
    }

    auto *        real                   = static_cast<char *>(shared.data) + padding;
    auto *        result_real            = real + plane_bytes;
    auto *        imag                   = result_real + plane_bytes;
    auto *        tmp0                   = imag + plane_bytes;
    auto *        tmp1                   = tmp0 + plane_bytes;
    // Pack spans real -> imag with a two-plane stride; unpack spans result_real
    // -> imag with a one-plane stride. No real-result copy back is necessary.
    const int64_t input_sequence_stride  = context.strides[0][context.ranks[0] - 2];
    const int64_t output_sequence_stride = context.strides[3][context.ranks[3] - 2];
    const int64_t tail_bytes             = (g.dimension - g.rotary) * element_bytes;
    for (int64_t row = begin; row < end;) {
        const int64_t s = row % g.sequence, h = (row / g.sequence) % g.heads, b = row / g.sequence / g.heads;
        const int64_t rows     = std::min({ capacity, end - row, g.sequence - s });
        const int64_t elements = rows * half;
        auto *        src      = static_cast<char *>(inputs[0]->base) + DataOffset(context, 0, b, h, s, 0);
        auto *        dst      = static_cast<char *>(output.base) + DataOffset(context, 3, b, h, s, 0);
        auto *        cos      = static_cast<char *>(inputs[1]->base) + CacheOffset(context, 1, b, s, 0);
        auto *        sin      = static_cast<char *>(inputs[2]->base) + CacheOffset(context, 2, b, s, 0);
        if (context.attributes.interleaved) {
            kernels.permute(src, 0, { input_sequence_stride, 2 * element_bytes, element_bytes }, real, 0,
                            { 2 * plane_bytes, half_bytes, element_bytes }, { rows, half, 2 }, { 2, rows, half },
                            { 2, 0, 1 });
        } else {
            for (int64_t i = 0; i < rows; ++i) {
                kernels.copy(real + i * half_bytes, src + i * input_sequence_stride, half_bytes);
                kernels.copy(imag + i * half_bytes, src + i * input_sequence_stride + half_bytes, half_bytes);
            }
        }
        if (!dense_cache) {
            auto * packed_cos = tmp1 + plane_bytes;
            auto * packed_sin = packed_cos + plane_bytes;
            for (int64_t i = 0; i < rows; ++i) {
                kernels.copy(packed_cos + i * half_bytes, cos + i * context.strides[1][1], half_bytes);
                kernels.copy(packed_sin + i * half_bytes, sin + i * context.strides[2][1], half_bytes);
            }
            cos = packed_cos;
            sin = packed_sin;
        }
        const auto binary = [&](const sk::spe_binary_function_def & kernel, void * a, void * z, void * result) {
            kernel(a, 0, element_bytes, z, 0, element_bytes, result, 0, element_bytes, elements, elements, elements);
        };
        binary(kernels.multiply, real, cos, tmp0);
        binary(kernels.multiply, imag, sin, tmp1);
        binary(kernels.subtract, tmp0, tmp1, result_real);
        binary(kernels.multiply, imag, cos, tmp0);
        binary(kernels.multiply, real, sin, tmp1);
        binary(kernels.add, tmp0, tmp1, imag);
        if (context.attributes.interleaved) {
            kernels.permute(result_real, 0, { plane_bytes, half_bytes, element_bytes }, dst, 0,
                            { output_sequence_stride, 2 * element_bytes, element_bytes }, { 2, rows, half },
                            { rows, half, 2 }, { 1, 2, 0 });
        } else {
            for (int64_t i = 0; i < rows; ++i) {
                kernels.copy(dst + i * output_sequence_stride, result_real + i * half_bytes, half_bytes);
                kernels.copy(dst + i * output_sequence_stride + half_bytes, imag + i * half_bytes, half_bytes);
            }
        }
        if (tail_bytes > 0) {
            for (int64_t i = 0; i < rows; ++i) {
                kernels.copy(dst + i * output_sequence_stride + g.rotary * element_bytes,
                             src + i * input_sequence_stride + g.rotary * element_bytes, tail_bytes);
            }
        }
        row += rows;
    }
}
}  // namespace

namespace rotary_detail {
Kernels SelectKernels(SpineDType dtype, uint64_t arch) {
    const bool   half = dtype == SpineDType::kFloat16;
    // The SPE registry uses its software FP16 type on hosts and native half on devices.
    const auto & type = half ? typeid(_spe_fp16_) : typeid(float);
    return Kernels{ sk::get_spe_binary_function(arch, type, type, type, sk::spe_binary_op::MUL, false),
                    sk::get_spe_binary_function(arch, type, type, type, sk::spe_binary_op::ADD, false),
                    sk::get_spe_binary_function(arch, type, type, type, sk::spe_binary_op::SUB, false),
                    sk::get_spe_permute_3d_function(arch, half ? sizeof(_Float16) : sizeof(float)),
                    sk::get_spe_memcpy_function(arch) };
}

const char * Configure(const SpineMemref * inputs,
                       int64_t             input_size,
                       const SpineMemref * outputs,
                       int64_t             output_size,
                       const Attributes &  attributes,
                       RotaryContext *     context) {
    if (const auto * error = Validate(inputs, input_size, outputs, output_size, attributes, &context->geometry)) {
        return error;
    }
    context->version    = kVersion;
    context->dtype      = inputs[0].dtype;
    context->attributes = attributes;
    for (int operand = 0; operand < 4; ++operand) {
        const auto & value      = operand < 3 ? inputs[operand] : outputs[0];
        context->ranks[operand] = value.rank;
        std::copy_n(value.shape, value.rank, context->shapes[operand]);
        std::copy_n(value.strides, value.rank, context->strides[operand]);
    }
    return nullptr;
}

WorkspacePlan PlanWorkspace(const RotaryContext & context, int64_t row_limit, size_t byte_budget) {
    WorkspacePlan  plan{};
    const uint64_t element = context.dtype == SpineDType::kFloat16 ? 2 : 4;
    if (row_limit <= 0 || context.geometry.sequence <= 0 || context.geometry.rotary <= 0 ||
        uint64_t(context.geometry.rotary / 2) > workspace_detail::kLimit / element) {
        return plan;
    }
    const uint64_t half_bytes = uint64_t(context.geometry.rotary / 2) * element;
    const size_t   alignment  = workspace_detail::kAlignment;
    const size_t   planes =
        context.strides[1][1] == int64_t(half_bytes) && context.strides[2][1] == int64_t(half_bytes) ? 5 : 7;
    if (!half_bytes) {
        return plan;
    }
    const size_t budget = byte_budget ? std::min(byte_budget, workspace_detail::kLimit) : workspace_detail::kLimit;
    const size_t plane_budget = budget / planes / alignment * alignment;
    plan.rows = std::min<uint64_t>(std::min(context.geometry.sequence, row_limit), plane_budget / half_bytes);
    if (!plan.rows || !workspace_detail::Align(size_t(plan.rows) * half_bytes, &plan.plane_bytes)) {
        return {};
    }
    plan.bytes = planes * plan.plane_bytes;
    return plan;
}

size_t WorkspaceBytes(const RotaryContext & context, int64_t row_limit, size_t preferred_budget) {
    auto plan = PlanWorkspace(context, row_limit, preferred_budget);
    if (!plan.rows) {
        plan = PlanWorkspace(context, 1);
    }
    return plan.bytes;
}

void ExecuteRows(const RotaryContext &   context,
                 SpineMemref * const *   inputs,
                 SpineMemref &           output,
                 int64_t                 begin,
                 int64_t                 end,
                 spert::SharedBufferView scratch) {
    if (context.dtype == SpineDType::kFloat16) {
        Execute<_Float16>(context, inputs, output, begin, end, scratch);
    } else {
        Execute<float>(context, inputs, output, begin, end, scratch);
    }
}
}  // namespace rotary_detail

int32_t RotaryEmbeddingPrepare(SpineCompilerRuntimeContext * runtime,
                               int64_t                       site,
                               const SpineMemref *           inputs,
                               int64_t                       input_size,
                               const SpineMemref *           outputs,
                               int64_t                       output_size,
                               const char *                  attributes) {
    if (!runtime || !runtime->contrib_operator_ctx || !runtime->alloc_fn || !runtime->free_fn || site < 0 ||
        site >= runtime->contrib_operator_ctx_count) {
        return -1;
    }
    RotaryContext context{};
    const char *  error = Parse(attributes, &context.attributes);
    if (!error) {
        error = rotary_detail::Configure(inputs, input_size, outputs, output_size, context.attributes, &context);
    }
    if (error) {
        std::fprintf(stderr, "RotaryEmbeddingPrepare: %s\n", error);
        return -1;
    }
    context.kernels       = &ResolveKernels(context.dtype);
    const int64_t total   = context.geometry.batch * context.geometry.heads * context.geometry.sequence;
    const auto    workers = runtime->num_threads;
    const int64_t row_limit =
        workers ? std::min(context.geometry.sequence, total / workers + (total % workers != 0)) : 0;
    const size_t bytes = workers ? rotary_detail::WorkspaceBytes(context, row_limit) : 0;
    if (workers && !bytes) {
        return -1;
    }
    return workspace_detail::Prepare(runtime, site, context, bytes);
}

void RotaryEmbeddingForward(spert::Context * worker,
                            void *           operator_ctx,
                            SpineMemref *    inputs,
                            int64_t          input_size,
                            SpineMemref *    outputs,
                            int64_t          output_size) {
    if (!worker || !operator_ctx || worker->grid_dim(1) != 1 || worker->grid_dim(2) != 1) {
        Fail("a prepared context and one-dimensional worker grid are required");
    }
    const auto & site    = *static_cast<const workspace_detail::Site<RotaryContext> *>(operator_ctx);
    const auto & context = site.context;
    if (context.version != kVersion || !context.kernels) {
        Fail("invalid prepared context");
    }
    if (!inputs || !outputs || input_size != 3 || output_size != 1) {
        Fail("expected three inputs and one output");
    }
    // Prepare already checked geometry, overflow and output non-overlap. Only
    // live bases may change; require the complete prepared metadata here.
    for (int operand = 0; operand < 4; ++operand) {
        const auto & value = operand < 3 ? inputs[operand] : outputs[0];
        if (!value.base || value.reserved || !value.shape || !value.strides || value.rank != context.ranks[operand] ||
            value.dtype != context.dtype ||
            !std::equal(value.shape, value.shape + value.rank, context.shapes[operand]) ||
            !std::equal(value.strides, value.strides + value.rank, context.strides[operand])) {
            Fail("live metadata differs from Prepare");
        }
    }
    const int64_t workers = worker->grid_dim(0), id = worker->program_id(0);
    if (workers <= 0 || id < 0 || id >= workers || (site.workers && uint64_t(workers) > site.workers)) {
        Fail("worker grid exceeds prepared capacity");
    }
    const auto &  geometry = context.geometry;
    const int64_t total    = geometry.batch * geometry.heads * geometry.sequence;
    const int64_t quotient = total / workers, remainder = total % workers;
    const int64_t begin = id * quotient + std::min(id, remainder), end = begin + quotient + (id < remainder);
    SpineMemref * views[]{ &inputs[0], &inputs[1], &inputs[2] };
    auto          shared   = worker->shared_buffer();
    const auto    external = workspace_detail::Worker(site, id);
    // Both choices use the same exact plane planner. Prefer actual TCM whenever
    // it holds a complete row; otherwise borrow this worker's external slice.
    const size_t  padding =
        shared.data ?
             (workspace_detail::kAlignment - reinterpret_cast<uintptr_t>(shared.data) % workspace_detail::kAlignment) %
                workspace_detail::kAlignment :
             0;
    if ((!shared.data || padding >= shared.size ||
         !rotary_detail::PlanWorkspace(context, 1, shared.size - padding).rows) &&
        external.data) {
        shared = external;
    }
    rotary_detail::ExecuteRows(context, views, outputs[0], begin, end, shared);
}
}  // namespace mlir::speir::speoperator
