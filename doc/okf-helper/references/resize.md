# Spatial Resize extensions

## Scope and instances

`mlir::speir::spekernel_ext::{scalar,rvv}` exports
`spe_resize{1,2,3}d_linear_nc` and `spe_resize{1,2,3}d_nearest_nc`.
Each dimension has the same explicit inventory:

| Family | Scalar | RVV |
|---|---|---|
| linear | FP32, FP16, INT8; NB32; asymmetric / half_pixel | FP32, FP16; NB32; asymmetric / half_pixel |
| nearest | FP32, FP16, INT8; NB32; both coordinate modes and floor / round_prefer_floor | Same instances as scalar |

These are registered extension instances. INT8 linear selects scalar. No IME
instances are registered. One-dimensional calls reuse the existing two-dimensional
kernel with a singleton H axis. Three-dimensional linear interpolation streams
eight taps, accumulates in FP32 and narrows once to FP16 at the final store.
INT8 linear uses `std::round`; nearest copies storage without requantization.
No performance claim is made for the added dimensions.

## ABI

For spatial rank `R` (1, 2 or 3), the eleven arguments are:

```cpp
template <typename T, size_t nb,
          mlir::speir::spekernel::spe_resize_op_coordinate_mode coordinate_mode>
void spe_resize3d_linear_nc(
    void *in, void *out, int64_t cin,
    std::array<int64_t, 3> i_full, std::array<int64_t, 3> o_full,
    std::array<int64_t, 3> i_view, std::array<int64_t, 3> i_origin,
    std::array<int64_t, 3> o_start, std::array<int64_t, 3> o_size,
    std::array<int64_t, 3> i_stride, std::array<int64_t, 3> o_stride);
```

The 1D and 2D signatures replace the function name and array rank. Nearest adds
`spe_resize2d_nearest_mode nearest_mode` as a final template parameter; this
historical enum name is shared by all three dimensions to preserve the 2D ABI.

- Spatial axes are W, H/W or D/H/W. Channels are contiguous; `0 <= cin <= nb`.
- Strides count **elements**, independently for input and output.
- Input points to the channel slice at `i_origin` of one batch's input view.
  Output points to the channel slice at `o_start` of the output block.
- Full extents define global coordinates. View extents define the local clamp
  domain; the caller must include all required source taps, including the high
  tap of linear interpolation. A cropped view must preserve global edge
  semantics and contain the sampling footprint.
- Output sizes describe the local block; starts remain global coordinates.
  Input/output storage must not overlap. Separate workers must own disjoint
  output elements. There is no workspace, allocation or internal threading.
- Extents, pitches, coordinate products, nearest tie expressions and final
  incremental steps must fit signed INT64. Validate this before calling;
  the low-level kernels do not validate geometry. The Default dispatch uses
  checked geometry and a conservative `4*(O+1)*(I+1)` bound on each axis.

Coordinates use exact integer rational arithmetic:
`src = dst*I/O` for asymmetric, and `src = (dst+.5)*I/O-.5` for half_pixel.
Linear interpolation blends the surrounding samples with clamped edges.
Nearest floor takes `floor(src)`; round_prefer_floor resolves ties downward.
Existing 2D kernel signatures, instances and rounding remain unchanged.

## Backend boundary

The shared frontend imports rank-3/4/5 ONNX Resize to
`pd_op.resize1d` / `pd_op.resize2d` / `pd_op.resize3d` with NWC / NHWC / NDHWC
storage. Each op has one tensor operand; static `out_shape` and interpolation
attributes carry geometry. Constant full-rank FP32 scales must describe positive
integral spatial upsampling with unchanged N/C and agree with output shape.
The existing three-slot ONNX form is retained; ROI is ignored for the supported
non-crop coordinate modes. Dynamic scales, sizes input, fractional/downsampling,
antialias and axes subsets are not added by this change.

Default dispatches all three semantic operations. Kernel selection occurs at
initialization; redispatch only refreshes geometry and worker scheduling. Runtime
uses the owning OperatorItem's stable memref vectors. Two-dimensional nearest
asymmetric/floor upsampling with equal integer scales in [2, 16] assigns each
worker complete source rectangles. It copies a rectangle into worker TCM once
and reuses it across NB32 channel calls and the corresponding output pixels.
It finishes each source row's channel slices before advancing to the next row,
keeping the output reuse distance independent of the staged rectangle's height.
Redispatch limits the rectangle by TCM capacity and splits width/channels when
needed for capacity or worker occupancy. Input copy pitches count bytes; compact
TCM pitches passed to Resize count elements. Cropped views retain their global
source origin. Zero/insufficient TCM falls back to the same rectangle in original
storage, without allocating a DDR staging buffer. Other modes retain direct
source reads. Kernel selection and the registered NB32 inventory are unchanged.
Nearest permits QDQ payload transport; linear keeps QDQ outside interpolation.

TileCompiler registers only `resize2d`, its SPMD interface and `LowerResize2d`.
Its ONNX admission remains rank-4 FP32/FP16, with nearest QDQ payload movement
possible after import. No 1D/3D TileCompiler lowering or `ir::Call` ABI is added.
See [the 2D lowering contract](../../tile_compiler/spe_kernel.md#spe_resize2d_linear_nc--spe_resize2d_nearest_nc-kernel-ext).

## Evidence and targeted verification

Declarations, explicit instances, artifact selectors and Default dispatch share
this inventory. `spe_resize_nd_test.cc` verifies 1D/3D mathematical interpolation,
pitched/cropped views, channel tails and untouched padding against an independent
reference. `test/backend/default/operator/tensor/resize_test.cc` checks numerical execution through a
SpineGraph and Default executor; `test/backend/tile_compiler/optimizer/resize_test.cc` checks semantic
rank selection and nearest-only QDQ transport. Existing 2D kernel tests retain
the original ABI coverage. Hardware execution results are reported separately.
