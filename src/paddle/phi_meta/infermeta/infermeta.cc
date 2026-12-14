// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "paddle/phi_meta/infermeta/infermeta.h"
#include "paddle/common/conv_transpose_geometry.h"
#include "paddle/common/pad_geometry.h"
#include "paddle/common/pool_geometry.h"
#include "paddle/common/slice_geometry.h"
#include "paddle/common/tile_geometry.h"
#include <stdexcept>
#include <limits>

#include <algorithm>
#include <cstdint>

#include "paddle/phi_meta/core/dim_utils.h"

namespace phi {

namespace {

std::vector<int64_t> ToVec(const common::DDim & d) {
    return common::vectorize(d);
}

void SetOut(MetaTensor * out, const std::vector<int64_t> & dims) {
    out->set_dims(common::make_ddim(dims));
}

void SetOut(MetaTensor * out, const std::vector<int64_t> & dims, DataType dtype) {
    out->set_dims(common::make_ddim(dims));
    out->set_dtype(dtype);
}

}  // namespace

// ---------------------------------------------------------------------------
// unary / binary
// ---------------------------------------------------------------------------

void UnaryInferMeta(const MetaTensor & x, MetaTensor * out) {
    out->set_dims(x.dims());
    out->set_dtype(x.dtype());
}

void BinaryInferMeta(const MetaTensor & x, const MetaTensor & y, MetaTensor * out) {
    auto dims = BroadcastDims(ToVec(x.dims()), ToVec(y.dims()));
    // dtype promotion is kept simple: carry the input dtype.
    SetOut(out, dims, x.dtype());
}

void PreluInferMeta(const MetaTensor & x, const MetaTensor & alpha, MetaTensor * out) {
    (void)alpha;
    UnaryInferMeta(x, out);
}

void WhereInferMeta(const MetaTensor & cond, const MetaTensor & x, const MetaTensor & y, MetaTensor * out) {
    auto dims = BroadcastDims(BroadcastDims(ToVec(cond.dims()), ToVec(x.dims())), ToVec(y.dims()));
    // Normalize the imported dynamic-dimension sentinel for PIR shape checks.
    std::replace_if(dims.begin(), dims.end(), IsDynamicDim, int64_t{-1});
    SetOut(out, dims, x.dtype());
}

// ---------------------------------------------------------------------------
// reduce
// ---------------------------------------------------------------------------

void ReduceInferMeta(const MetaTensor & x,
                     const std::vector<int64_t> & axis,
                     bool keep_dim,
                     bool reduce_all,
                     MetaTensor * out) {
    auto in = ToVec(x.dims());
    const size_t rank = in.size();

    std::vector<bool> reduce(rank, false);
    if (reduce_all) {
        std::fill(reduce.begin(), reduce.end(), true);
    } else {
        for (int64_t a : axis) {
            a = NormalizeAxis(a, static_cast<int64_t>(rank));
            if (a >= 0 && a < static_cast<int64_t>(rank)) {
                reduce[a] = true;
            }
        }
    }

    std::vector<int64_t> out_dims;
    for (size_t i = 0; i < rank; ++i) {
        if (reduce[i]) {
            if (keep_dim) {
                out_dims.push_back(1);
            }
        } else {
            out_dims.push_back(in[i]);
        }
    }
    SetOut(out, out_dims, x.dtype());
}

void ArgReduceInferMeta(const MetaTensor & x, int64_t axis, bool keep_dim, MetaTensor * out) {
    auto in = ToVec(x.dims());
    const size_t rank = in.size();
    axis = NormalizeAxis(axis, static_cast<int64_t>(rank));
    std::vector<int64_t> out_dims;
    for (size_t i = 0; i < rank; ++i) {
        if (static_cast<int64_t>(i) == axis) {
            if (keep_dim) {
                out_dims.push_back(1);
            }
        } else {
            out_dims.push_back(in[i]);
        }
    }
    SetOut(out, out_dims, DataType::INT64);
}

// ---------------------------------------------------------------------------
// pool
// ---------------------------------------------------------------------------

void PoolNdInferMeta(const MetaTensor & x,
                     const std::vector<int64_t> & kernel,
                     const std::vector<int64_t> & strides,
                     const std::vector<int64_t> & paddings,
                     bool global_pooling,
                     const std::string & data_format,
                     MetaTensor * out, const std::vector<int64_t> & dilations, bool ceil_mode,
                     const std::string & padding_algorithm) {
    auto in = ToVec(x.dims());
    if (global_pooling) {
        if (in.size() < 3 || in.size() > 5)
            SPINE_THROW_INVALID_ARGUMENT("Global Pool requires rank-three, four or five input");
        const bool last = data_format == "NWC" || data_format == "NHWC" || data_format == "NDHWC";
        const bool first = data_format == "NCW" || data_format == "NCHW" || data_format == "NCDHW";
        if (!last && !first)
            SPINE_THROW_INVALID_ARGUMENT("Global Pool requires a channel-first or channel-last data format");
        auto out_dims = in;
        for (size_t axis = last ? 1 : 2; axis < in.size() - (last ? 1 : 0); ++axis) out_dims[axis] = 1;
        SetOut(out, out_dims, x.dtype());
        return;
    }
    const size_t spatial = in.size() - 2;
    if (in.size() < 3 || in.size() > 5)
        SPINE_THROW_INVALID_ARGUMENT("Local Pool requires rank-three, four or five input");
    const bool last = data_format == "NWC" || data_format == "NHWC" || data_format == "NDHWC";
    const bool first = data_format == "NCW" || data_format == "NCHW" || data_format == "NCDHW";
    if (!last && !first) SPINE_THROW_INVALID_ARGUMENT("Local Pool requires a supported data format");
    const size_t begin = last ? 1 : 2;
    auto output = in;
    const auto geometry = ::cinn::common::ResolvePoolNdGeometry(
        std::vector<int64_t>(in.begin() + begin, in.begin() + begin + spatial), kernel, strides, paddings,
        dilations, ceil_mode, padding_algorithm);
    for (size_t axis = 0; axis < spatial; ++axis) output[begin + axis] = geometry.output[axis];
    SetOut(out, output, x.dtype());
}

void Pool2dInferMeta(const MetaTensor & x, const std::vector<int64_t> & kernel,
                     const std::vector<int64_t> & strides, const std::vector<int64_t> & paddings,
                     bool global_pooling, const std::string & data_format, MetaTensor * out,
                     const std::vector<int64_t> & dilations, bool ceil_mode, const std::string & padding_algorithm) {
    if (!global_pooling && x.dims().size() != 4)
        SPINE_THROW_INVALID_ARGUMENT("Pool2dInferMeta requires rank-four local input");
    PoolNdInferMeta(x, kernel, strides, paddings, global_pooling, data_format, out, dilations, ceil_mode, padding_algorithm);
}

// ---------------------------------------------------------------------------
// conv / matmul / gemm
// ---------------------------------------------------------------------------

void ConvInferMeta(const MetaTensor & x, const MetaTensor & w,
                   const std::vector<int64_t> & strides, const std::vector<int64_t> & paddings,
                   const std::vector<int64_t> & dilations, int groups,
                   const std::string & data_format, MetaTensor * out,
                   const std::string & padding_algorithm, std::vector<int64_t> * resolved_pads) {
    auto in = ToVec(x.dims());
    auto wt = ToVec(w.dims());
    if (in.size() < 3 || in.size() > 5 || wt.size() != in.size() || groups <= 0)
        throw std::invalid_argument("ConvInferMeta requires matching rank 3, 4, or 5 and positive groups");
    const size_t spatial = in.size() - 2;
    const bool last = data_format == "NWC" || data_format == "NHWC" || data_format == "NDHWC";
    if ((!strides.empty() && strides.size() != spatial) ||
        (!dilations.empty() && dilations.size() != spatial) ||
        (!paddings.empty() && paddings.size() != spatial && paddings.size() != 2 * spatial))
        throw std::invalid_argument("ConvInferMeta geometry attribute rank mismatch");
    const bool same = ::cinn::common::SamePadding(padding_algorithm);
    std::vector<int64_t> pads(2 * spatial, 0);
    bool concrete = true;
    auto dims = in;
    dims[last ? in.size() - 1 : 1] = wt[0];
    for (size_t i = 0; i < spatial; ++i) {
        const size_t axis = last ? i + 1 : i + 2;
        const int64_t stride = strides.empty() ? 1 : strides[i];
        const int64_t dilation = dilations.empty() ? 1 : dilations[i];
        if (stride <= 0 || dilation <= 0 || wt[i + 2] == 0)
            throw std::invalid_argument("ConvInferMeta requires positive window dimensions");
        if (in[axis] < 0 || wt[i + 2] < 0) {
            dims[axis] = -1;
            concrete = false;
        } else if (same) {
            ::cinn::common::ResolveSamePadding(in[axis], wt[i + 2], stride, dilation, padding_algorithm == "SAME_LOWER",
                                              dims[axis], pads[i], pads[i + spatial]);
        } else {
            int64_t pad = 0;
            if (padding_algorithm != "VALID" && !paddings.empty() &&
                __builtin_add_overflow(paddings[i], paddings[paddings.size() == spatial ? i : i + spatial], &pad))
                throw std::overflow_error("Conv padding overflow");
            const auto limit = std::numeric_limits<int64_t>::max();
            if (pad < 0 || in[axis] > limit - pad || wt[i + 2] - 1 > (limit - 1) / dilation)
                throw std::overflow_error("Conv window geometry overflow");
            dims[axis] = OutputSize(in[axis], wt[i + 2], stride, pad, dilation);
        }
    }
    if (resolved_pads && (padding_algorithm == "VALID" || (same && concrete))) *resolved_pads = std::move(pads);
    SetOut(out, dims, x.dtype());
}

void Conv2dInferMeta(const MetaTensor & x, const MetaTensor & w,
                     const std::vector<int64_t> & strides, const std::vector<int64_t> & paddings,
                     const std::vector<int64_t> & dilations, int groups,
                     const std::string & data_format, MetaTensor * out) {
    ConvInferMeta(x, w, strides, paddings, dilations, groups, data_format, out);
}

void ConvTransposeInferMeta(const MetaTensor & x,
                            const MetaTensor & w,
                            const std::vector<int64_t> & strides,
                            const std::vector<int64_t> & paddings,
                            const std::vector<int64_t> & output_padding,
                            int64_t groups,
                            const std::vector<int64_t> & dilations,
                            const std::vector<int64_t> & output_size,
                            const std::string & data_format,
                            const std::string & padding_algorithm,
                            MetaTensor * out) {
    auto in = ToVec(x.dims());
    auto wt = ToVec(w.dims());
    const bool last = data_format == "NWC" || data_format == "NHWC" || data_format == "NDHWC";
    const bool first = data_format == "NCW" || data_format == "NCHW" || data_format == "NCDHW";
    if (first && in.size() >= 3) {
        const auto channels = in[1];
        in.erase(in.begin() + 1);
        in.push_back(channels);
    }
    const bool allow_dynamic = std::any_of(in.begin(), in.end(), [](int64_t dim) { return dim < 0; });
    common::ConvTransposeGeometry geometry;
    if ((!last && !first) ||
        !common::ResolveConvTransposeGeometry(in, wt, strides, dilations, paddings, output_padding,
                                             output_size, groups, padding_algorithm, &geometry, allow_dynamic)) {
        throw std::invalid_argument("ConvTransposeInferMeta requires valid 1D/2D/3D geometry");
    }
    auto out_dims = geometry.output_shape;
    if (first) {
        const auto channels = out_dims.back();
        out_dims.pop_back();
        out_dims.insert(out_dims.begin() + 1, channels);
    }
    SetOut(out, out_dims, x.dtype());
}

void MatMulInferMeta(const MetaTensor & x, const MetaTensor & y, bool transA, bool transB, MetaTensor * out) {
    SetOut(out, MatMulOutputDims(ToVec(x.dims()), ToVec(y.dims()), transA, transB), x.dtype());
}

void GemmInferMeta(const MetaTensor & x, const MetaTensor & y, bool transA, bool transB, MetaTensor * out) {
    auto xd = ToVec(x.dims());
    auto yd = ToVec(y.dims());
    if (xd.size() != 2 || yd.size() != 2) {
        SetOut(out, xd, x.dtype());
        return;
    }
    const int64_t m = transA ? xd[1] : xd[0];
    const int64_t n = transB ? yd[0] : yd[1];
    SetOut(out, { m, n }, x.dtype());
}

// ---------------------------------------------------------------------------
// norm / softmax
// ---------------------------------------------------------------------------

void SoftmaxInferMeta(const MetaTensor & x, MetaTensor * out) {
    UnaryInferMeta(x, out);
}

void BatchNormInferMeta(const MetaTensor & x, MetaTensor * out) {
    UnaryInferMeta(x, out);
}

void LayerNormInferMeta(const MetaTensor & x, MetaTensor * out) {
    UnaryInferMeta(x, out);
}

// ---------------------------------------------------------------------------
// tensor manipulation
// ---------------------------------------------------------------------------

void CastInferMeta(const MetaTensor & x, DataType out_dtype, MetaTensor * out) {
    SetOut(out, ToVec(x.dims()), out_dtype);
}

void ConcatInferMeta(const std::vector<const MetaTensor *> & xs, int64_t axis, MetaTensor * out) {
    if (xs.empty()) throw std::invalid_argument("Concat requires inputs");
    auto out_dims = ToVec(xs[0]->dims());
    axis = NormalizeAxis(axis, static_cast<int64_t>(out_dims.size()));
    if (axis < 0 || axis >= static_cast<int64_t>(out_dims.size())) throw std::invalid_argument("Concat axis out of range");
    int64_t total = 0;
    bool unknown = false;
    for (const auto * x : xs) {
        const auto dims = ToVec(x->dims());
        if (dims.size() != out_dims.size() || x->dtype() != xs[0]->dtype()) throw std::invalid_argument("Concat input rank/dtype mismatch");
        for (size_t d = 0; d < dims.size(); ++d) {
            if (d != static_cast<size_t>(axis) && dims[d] >= 0 && out_dims[d] >= 0 && dims[d] != out_dims[d])
                throw std::invalid_argument("Concat nonaxis dimensions differ");
        }
        if (dims[axis] < 0) unknown = true;
        else {
            if (dims[axis] > std::numeric_limits<int64_t>::max() - total) throw std::overflow_error("Concat axis overflow");
            total += dims[axis];
        }
    }
    out_dims[axis] = unknown ? -1 : total;
    SetOut(out, out_dims, xs[0]->dtype());
}

void SplitInferMeta(const MetaTensor & x, const std::vector<int64_t> & sections, int64_t axis,
                   std::vector<TensorMeta> * outs, bool smaller_last) {
    auto in = ToVec(x.dims());
    axis = NormalizeAxis(axis, static_cast<int64_t>(in.size()));
    if (axis < 0 || axis >= static_cast<int64_t>(in.size()) || outs->empty()) throw std::invalid_argument("Split axis/result count invalid");
    const auto n = static_cast<int64_t>(outs->size());
    auto lengths = sections;
    if (!lengths.empty()) {
        if (lengths.size() != outs->size()) throw std::invalid_argument("Split section/result counts differ");
        int64_t total = 0;
        for (auto size : lengths) {
            if (size < 0 || size > std::numeric_limits<int64_t>::max() - total) throw std::invalid_argument("Split section invalid");
            total += size;
        }
        if (in[axis] >= 0 && total != in[axis]) throw std::invalid_argument("Split sections do not cover input");
    } else if (in[axis] < 0) lengths.assign(n, -1);
    else {
        if (!smaller_last && in[axis] % n) throw std::invalid_argument("Split equal parts require divisibility");
        const auto size = in[axis] / n + (smaller_last && in[axis] % n != 0);
        if (size && n - 1 > in[axis] / size) throw std::invalid_argument("Split num_outputs produces a negative final section");
        lengths.assign(n, size);
        lengths.back() = in[axis] - size * (n - 1);
    }
    for (size_t i = 0; i < outs->size(); ++i) {
        auto dims = in;
        dims[axis] = lengths[i];
        (*outs)[i] = TensorMeta(common::make_ddim(dims), x.dtype());
    }
}

void TransposeInferMeta(const MetaTensor & x, const std::vector<int64_t> & perm, MetaTensor * out) {
    auto in = ToVec(x.dims());
    std::vector<int64_t> p = perm;
    if (p.empty()) {
        for (size_t i = in.size(); i > 0; --i) {
            p.push_back(static_cast<int64_t>(i - 1));
        }
    }
    std::vector<int64_t> out_dims(in.size());
    for (size_t i = 0; i < p.size(); ++i) {
        out_dims[i] = in[p[i]];
    }
    SetOut(out, out_dims, x.dtype());
}

void ReshapeInferMeta(const MetaTensor & x, const std::vector<int64_t> & shape, MetaTensor * out, bool allow_zero) {
    const auto in = ToVec(x.dims());
    auto result = shape;
    int64_t inferred = -1;
    for (size_t i = 0; i < shape.size(); ++i) {
        if (shape[i] < -1) throw std::invalid_argument("Reshape target has a negative extent other than -1");
        if (shape[i] == -1) {
            if (inferred >= 0) throw std::invalid_argument("Reshape has multiple inferred axes");
            inferred = static_cast<int64_t>(i);
            result[i] = 1;
        } else if (shape[i] == 0 && !allow_zero) {
            if (i >= in.size()) throw std::invalid_argument("Reshape zero axis exceeds input rank");
            result[i] = in[i];
        }
    }
    const auto product = [](const std::vector<int64_t> & dims) {
        if (std::find(dims.begin(), dims.end(), 0) != dims.end()) return int64_t{0};
        if (std::any_of(dims.begin(), dims.end(), [](int64_t d) { return d < 0; })) return int64_t{-1};
        int64_t count = 1;
        for (const auto dim : dims) {
            if (dim > std::numeric_limits<int64_t>::max() / count)
                throw std::overflow_error("Reshape element count overflows");
            count *= dim;
        }
        return count;
    };
    auto numerator = in, denominator = result;
    if (inferred >= 0 && !allow_zero) {
        // Copied axes occur on both sides of the reshape equation. Cancel
        // them before division, including zero extents and unknown symbols.
        for (size_t i = 0; i < shape.size(); ++i) {
            if (shape[i] == 0) numerator[i] = denominator[i] = 1;
        }
    }
    const auto known = product(denominator), count = product(numerator);
    if (inferred >= 0) {
        if (known == 0) throw std::invalid_argument("Reshape cannot infer an extent from a zero product");
        if (known > 0 && count >= 0 && count % known)
            throw std::invalid_argument("Reshape inferred extent is not integral");
        result[inferred] = known < 0 || count < 0 ? -1 : count / known;
    } else if (known >= 0 && count >= 0 && known != count) {
        throw std::invalid_argument("Reshape changes element count");
    }
    SetOut(out, result, x.dtype());
}

void FlattenInferMeta(const MetaTensor & x, int64_t start_axis, int64_t stop_axis, MetaTensor * out) {
    const auto in = ToVec(x.dims());
    const auto rank = static_cast<int64_t>(in.size());
    if (rank == 0) {
        if ((start_axis != 0 && start_axis != -1) || (stop_axis != 0 && stop_axis != -1))
            throw std::invalid_argument("Scalar Flatten has an invalid axis range");
        SetOut(out, {1}, x.dtype());
        return;
    }
    start_axis = NormalizeAxis(start_axis, rank);
    stop_axis = NormalizeAxis(stop_axis, rank);
    if (start_axis < 0 || stop_axis < start_axis || stop_axis >= rank)
        throw std::invalid_argument("Flatten has an invalid inclusive axis range");
    int64_t product = 1;
    bool unknown = false, zero = false;
    for (auto i = start_axis; i <= stop_axis; ++i) {
        unknown |= in[i] < 0;
        zero |= in[i] == 0;
    }
    if (zero) product = 0;
    else if (unknown) product = -1;
    else for (auto i = start_axis; i <= stop_axis; ++i) {
        if (in[i] > std::numeric_limits<int64_t>::max() / product)
            throw std::overflow_error("Flatten extent overflows");
        product *= in[i];
    }
    std::vector<int64_t> dims(in.begin(), in.begin() + start_axis);
    dims.push_back(product);
    dims.insert(dims.end(), in.begin() + stop_axis + 1, in.end());
    SetOut(out, dims, x.dtype());
}

void SqueezeInferMeta(const MetaTensor & x, const std::vector<int64_t> & axes, MetaTensor * out) {
    const auto in = ToVec(x.dims());
    const auto rank = static_cast<int64_t>(in.size());
    std::vector<bool> selected(in.size(), false);
    if (axes.empty()) {
        for (size_t i = 0; i < in.size(); ++i) selected[i] = in[i] == 1;
    } else {
        for (auto axis : axes) {
            axis = NormalizeAxis(axis, rank);
            if (axis < 0 || axis >= rank || selected[axis])
                throw std::invalid_argument("Squeeze requires unique axes inside the input rank");
            if (in[axis] >= 0 && in[axis] != 1)
                throw std::invalid_argument("Squeeze axis must have extent one");
            selected[axis] = true;
        }
    }
    std::vector<int64_t> dims;
    for (size_t i = 0; i < in.size(); ++i) if (!selected[i]) dims.push_back(in[i]);
    SetOut(out, dims, x.dtype());
}

void UnsqueezeInferMeta(const MetaTensor & x, const std::vector<int64_t> & axes, MetaTensor * out) {
    const auto in = ToVec(x.dims());
    const auto rank = static_cast<int64_t>(in.size() + axes.size());
    std::vector<bool> selected(rank, false);
    for (auto axis : axes) {
        axis = NormalizeAxis(axis, rank);
        if (axis < 0 || axis >= rank || selected[axis])
            throw std::invalid_argument("Unsqueeze requires unique axes inside the output rank");
        selected[axis] = true;
    }
    std::vector<int64_t> dims(rank, 1);
    size_t source = 0;
    for (size_t i = 0; i < dims.size(); ++i) if (!selected[i]) dims[i] = in[source++];
    SetOut(out, dims, x.dtype());
}

void SliceInferMeta(const MetaTensor & x,
                    const std::vector<int64_t> & starts,
                    const std::vector<int64_t> & ends,
                    const std::vector<int64_t> & axes,
                    const std::vector<int64_t> & strides,
                    MetaTensor * out) {
    auto in = ToVec(x.dims());
    if (starts.size() != axes.size() || ends.size() != axes.size() || (!strides.empty() && strides.size() != axes.size()))
        throw std::invalid_argument("Slice parameter lengths differ");
    auto out_dims = in;
    std::vector<bool> seen(in.size());
    for (size_t i = 0; i < axes.size(); ++i) {
        const auto axis = NormalizeAxis(axes[i], static_cast<int64_t>(in.size()));
        const auto step = strides.empty() ? 1 : strides[i];
        if (axis < 0 || axis >= static_cast<int64_t>(in.size()) || seen[axis] || !step)
            throw std::invalid_argument("Slice requires unique axes and nonzero steps");
        seen[axis] = true;
        out_dims[axis] = in[axis] < 0 ? -1 : common::NormalizeSliceRange(in[axis], starts[i], ends[i], step).size;
    }
    SetOut(out, out_dims, x.dtype());
}

void PadInferMeta(const MetaTensor & x, const std::vector<int64_t> & paddings,
                  std::string_view mode, MetaTensor * out) {
    std::vector<int64_t> out_dims;
    if (!common::PadOutputShape(ToVec(x.dims()), paddings, common::ParsePadMode(mode), out_dims)) {
        throw std::invalid_argument("Pad geometry is invalid");
    }
    SetOut(out, out_dims, x.dtype());
}

void TileInferMeta(const MetaTensor & x, const std::vector<int64_t> & repeat, MetaTensor * out) {
    std::vector<int64_t> out_dims;
    if (!common::TileOutputShape(ToVec(x.dims()), repeat, out_dims)) {
        throw std::invalid_argument("Tile geometry is invalid");
    }
    SetOut(out, out_dims, x.dtype());
}

void GatherInferMeta(const MetaTensor & x, const MetaTensor & index, int64_t axis, MetaTensor * out) {
    auto xd = ToVec(x.dims());
    auto id = ToVec(index.dims());
    axis = NormalizeAxis(axis, static_cast<int64_t>(xd.size()));
    std::vector<int64_t> out_dims;
    for (size_t i = 0; i < xd.size(); ++i) {
        if (static_cast<int64_t>(i) == axis) {
            for (int64_t d : id) {
                out_dims.push_back(d);
            }
        } else {
            out_dims.push_back(xd[i]);
        }
    }
    SetOut(out, out_dims, x.dtype());
}

void ResizeInferMeta(const MetaTensor & x, const std::vector<int64_t> & out_shape, MetaTensor * out) {
    SetOut(out, out_shape, x.dtype());
}

void ShapeInferMeta(const MetaTensor & x, MetaTensor * out) {
    SetOut(out, { static_cast<int64_t>(ToVec(x.dims()).size()) }, DataType::INT64);
}

// ---------------------------------------------------------------------------
// quantization
// ---------------------------------------------------------------------------

void QuantizeLinearInferMeta(const MetaTensor & x, DataType out_dtype, MetaTensor * out) {
    SetOut(out, ToVec(x.dims()), out_dtype);
}

void DequantizeLinearInferMeta(const MetaTensor & x, DataType out_dtype, MetaTensor * out) {
    SetOut(out, ToVec(x.dims()), out_dtype);
}

}  // namespace phi
