通用kernel ref实现

QDQ support uses signed i8 boundaries and f32 quantization parameters:

- Per-tensor Q/DQ, binary/unary quantization and floating unary use the 2D
  extensions; per-axis Q/DQ retains the public spekernel APIs.
- Window AveragePool preserves the signed mean with `NONE`. The legacy
  `MINMAXCLIP` template applies only `mean < 0 ? 0 : mean`, preserving NaN
  and negative zero. A bounded Clip remains explicit. The i8 NB32/NB128
  variant uses real-zero padding and include/exclude-pad divisors, then
  rounds and adds the output zero point.
- `spe_reduce.cc` implements Sum, Avg, Min and Max with matching input and
  output types across all eleven numeric dtypes. Both layouts accept `c,n`
  and reduce N. A single contiguous NC column uses the CN row traversal.
  Integer sums wrap at the output width. Integer averages
  use a signed 128-bit accumulator and truncate toward zero.
- `spe_reduce_quantize.cc` accumulates signed I8 in I64 before one conversion.
  Avg alone divides by n and also supports real F16/F32 output. See the
  [shared byte-stride contract](../okf-helper/references/nn.md#extension-reductions).
- `spe_col_scale.cc`: f32 input × weight / output scale, with scalar weight
  scale broadcast to the full logical output-channel vector.
- `spe_colsum.cc`: canonical five-dimensional packed weight correction with
  element NC strides and i64 intermediate arithmetic.
- `spe_colsum_colscale_hp.cc`: grouped packed i8 weights and f32 quantization
  parameters to dense logical fp16 HP bias/scale. Folds the checked i32 input
  zero-point correction and output zero point into bias; group channel padding
  is excluded from both output vectors. Scalar preparation works on every target.
- Existing DW/MV kernels support the f32 REQUANT epilogue; existing pack,
  im2col and tile-copy templates have signed i8 instantiations. Public direct
  and MMT4D i8 computation uses m16n32k16 through the quantized artifact selectors.

The unit target `spacemit_spekernel_ext_quantization_unit_test` covers these
contracts, including odd output zero points, nonzero input padding, physical
strides and packed tails. See `doc/okf-helper/references/nn.md` and `unary.md`
for the callable ABI and supported combinations.

- `spe_conv2d_dw_nc`: NB16/32/64/128 references for fp32/fp16 ADD_BIAS_MINMAXCLIP
  and i8 ADD_BIAS_MINMAXCLIP_REQUANT; 3x3 s1/s2, 5x5 s1/s2, 7x7 s1 and 3x3 s1 d2.
  `spe_conv2d_dw_nc_common` exports the matching NB16/32/64/128 references for
  arbitrary positive runtime `(kh, kw, sh, sw, dh, dw)`. Both use the same
  row-table, packed-weight and channel-tail contracts.

## Pointwise 2D families

The eight pointwise 2D families own their migrated scalar arithmetic, with byte offsets and independent byte row pitches. Binary supports both axes of broadcasting. See [the complete OKF contract](../okf-helper/references/pointwise_2d.md) for exact instances, encoding order, alias and compatibility constraints.
Scalar unary quantization builds its LUT once per rectangle; ordinary binary reads the old output only for MUL_ADD. No public row-dispatch wrappers are used.

`spe_cast_2d<int32_t/int64_t, bool>` writes one byte per output, with `0` for
zero and `1` for nonzero. Input and output keep independent byte pitches.

## Stable Softmax and LogSoftmax

`spe_log_softmax.cc` provides the FP32 and FP16 scalar instances of Softmax
and LogSoftmax. Both use byte offsets and two byte strides per operand.
The inner dimension is contiguous and the row pitches are independent.
Both take `(c,n)`, with `c` independent distributions of length `n`. NC
reduces each column of `[n,c]` and CN reduces each row of `[c,n]`.
An optional workspace holds `SoftmaxWorkspaceElements(nc,c,n)` floats.
NC reserves `c*(n+1)` floats and CN reserves `n+8` floats. The first `c` NC
slots and final eight CN slots remain unused by scalar. Workspace is
float-aligned and disjoint from input and output. When `c == 1` and both
row pitches equal `sizeof(T)`, NC computes one CN row while keeping its
first workspace slot reserved.

Softmax stages shifted exponentials and LogSoftmax stages centered logits.
Maximum, sum and logarithm use double arithmetic. Scratch stores values in
FP32 before the final output conversion. LogSoftmax computes directly from the
centered logits, so finite log probabilities survive FP16 probability
underflow. Empty calls leave all buffers untouched.
[Softmax contract](../okf-helper/references/nn.md#spe_softmax_nc--spe_softmax_cn) ·
[LogSoftmax contract](../okf-helper/references/nn.md#spe_log_softmax_nc--spe_log_softmax_cn)

## LayerNorm workspace

`spe_layernorm_nc<float/_spe_fp16_>` has a trailing reserved `void *workspace`
parameter, currently unused and nullable. `spe_layernorm_quantize_nc<int8_t>`
uses caller-provided 3*C-half workspace for S8 -> FP16 -> S8: data[C] is
reused across rows, gamma[C]/beta[C] hold FP16 affine converted once per call.
The existing FP16 LayerNorm retains FP32 statistics, without heap allocation. Input/output use independent byte
row/channel strides and per-tensor encodings; gamma/beta remain dense FP32.
See the OKF LayerNorm entries for allocation, alias and rounding contracts.
The quantized addition has not been execution-tested.

`spe_dequantize_2d<int8_t,_spe_fp16_>` directly writes FP16 using FP32 scale
and independent byte row pitches, without an FP32 intermediate tensor/Cast.

## ConvTranspose and packing

- `spe_conv2d_expand_mmt4d_pack_weight<int8_t,NB,KB,false>` exports NB16/KB8
  and NB32/KB16. Both zero-extend OIHW channels/width into the requested C4
  reduction before packing; they share the existing padding and tail contract.
- `spe_conv2d_mmt4d_pack_weight` also exports K1's NB16/KB8 tuples: FP32
  and FP16 with transposed inner tiles, INT8 with normal inner tiles. These
  reuse the same grouped OIHW-to-KH/KW/IC reference and pad each group's N/K
  tails independently. Artifact selection validates the exact exported tuple;
  native preparation never selects an AI-core kernel for these weights.
- FP32 `(NB,KB,perm_inner)=(1,1,false)` preserves input-channel order for
  Default's single-output pointwise reduction. Its prepared weights remain
  externally owned persistent buffers; this tuple does not advertise a public
  NB1 matrix-compute kernel or change TileCompiler's matrix selection.

- `spe_col2im_2d_nc<in_type,out_type,...>`: K2S2, K3S3, K4S4, K8S8, K1X4S1X1 and K1X8S1X8;
  `spe_col2im_2d_nc_common<in_type,out_type>` covers runtime geometry and dilation.
  Both support exactly F16/F16, F16/F32, F32/F32 and I32/I32 with independent
  source/accumulator element pitches. F16/F16 rounds each ordered contribution;
  F16/F32 preserves FP32 accumulation; I32/I32 never converts through float and
  requires every partial sum to fit signed I32.
- `spe_conv2d_transpose_mmt4d_pack_weight<T,32,8,perm_inner>` reads grouped IOHW
  directly and pads each tap/channel block independently, in both inner orders.
- `spe_conv2d_transpose_finalize<T>` performs optional FP32 bias, clipping and one
  output cast, including bias-only pixels and pitched output.

- `spe_conv2d_transpose_mmt4d_pack_weight<int8_t,32,16,false>` packs grouped
  IOHW with independent symmetric zero tails. RVV uses strided byte loads.
- Non-template `spe_conv2d_transpose_finalize_quantize` has nine parameters:
  I32 acc, optional F32 normalized bias, F32 scale, I8 output, output size,
  acc/output element pitches, active channels and I8 output zero point.
  It uses separate F32 multiply/add, RNE before integer zero point, then safe
  I8 saturation. Output holes are finalized once. RVV uses I32 vector adds,
  F32 vector multiply/add and explicit RNE conversion with dynamic VL.

Feature packing uses public `spekernel::spe_pack`; the 2/4-byte 8x8 RVV
instances support dynamic VL and strided K views in spine-kernel.
Matrix compute uses public FP16 `spe_mmt4d` (16x32x8) or FP32
`spe_mmt4d_transb` (8x32x8), with matching col dtype and public scalar fallback.
Native INT8 uses public `spe_mmt4d_quantize` I8/I8/I32 m16n32k16/NONE with
per-tap column correction, followed by I32 col2im and one finalize. Public
16x16 byte feature pack receives a full Kp row filled with input zero point.
See [the OKF contract](../okf-helper/references/convtranspose.md).

The existing two-type `spe_quantize_2d<I,O>` uses per-tensor rounding: multiply by the f32
reciprocal, round to nearest even, add integer zero point, then saturate.
This differs from the legacy public Q order for odd-zero-point halfway values.
The existing six instances and byte pitches are unchanged; i32 output widens
the zero-point shift before saturation. See the pointwise_2d OKF reference.
The separate `spe_quantize_2d<I,O,Division>` overload adds all eight combinations
of F32/F16 input, I8/U8 output and F32/F16 division. Both operands and quotient
use Division rounding before integer RNE/add-zp/saturation. Explicit F32 also
uses actual division. The 10-argument byte-pitch ABI is identical, and old
two-template symbols remain available for generated TileCompiler calls.

## Gather stripes

`spe_gather.cc` supplies all eight combinations of opaque 1/2/4/8-byte data and
INT32/INT64 indices. It copies one output stripe using signed element strides,
normalizes negative indices after range checks, and permits unaligned storage.
The caller supplies valid, representable spans and disjoint output writes;
zero count touches no pointers. No internal worker partition or scratch is used.
The scalar implementation is selected without target RVV capability. The RVV
implementation follows the same semantics using RVV byte copies. Both coalesce
unit-stride, invariant-index stripes into one checked copy; other geometry
retains the element loop. The public count remains an element count.
`spacemit_spekernel_ext_gather_unit_test` covers kernel semantics and exact
artifact selection. See [the Gather ABI](../okf-helper/references/gather.md).

## Where blocks

`spe_where_1d` selects opaque 1/2/4/8-byte elements with a byte condition.
Each input stays constant across the block or advances one element at a time.
A constant condition selects one contiguous copy or one repeated element.
Varying conditions select the source per element. The scalar and RVV instances
share the output alignment and aliasing contract. [Where ABI](../okf-helper/references/where.md)

- `spe_conv2d_direct_pack_weight` exports INT8 NB16/KB8 for K1 as well as
  INT8 NB32/KB16 and FP16 NB32/KB8. Every tuple keeps KH/KW inside each
  channel block and pads group-local N/K tails independently.
- `spe_conv2d_direct_pack` uses typed scalar pack and slide for INT8 M8K8,
  INT8 M16K16 and FP16 M16K8. Every spatial or channel tail takes the
  caller's scalar pad, including complete blocks beyond the image.
  [Direct feature pack contract](../okf-helper/references/nn.md#spe_conv2d_direct_pack)

The 2D scalar instance set includes FP32/FP16 Celu and UINT8-to-FP16
Dequantize for Default compatibility. Celu reuses its existing scalar formula;
U8 DQ computes with FP32 scale/math and narrows the result once. Both use scalar
fallback on RVV targets. See the pointwise_2d OKF reference for exact selection.

- `spe_poolnd_nc.cc`: rank-independent compact valid-tap max (F32/F16/I8),
  average (F32/F16) and quantized average (I8). Geometry and explicit declared-pad
  divisor belong to the caller. INT8 uses I64 corrected accumulation and a new
  private mode-independent final RNE helper; existing quantization helpers are
  unchanged. No allocation, scratch or retained tap storage. Empty average emits
  real zero, floating maximum seeds -infinity. See OKF nn.md for the exact ABI.

## Spatial Resize

`spe_resize1d.cc` reuses the 2D ABI through a singleton H axis.
`spe_resize3d.cc` adds nearest and trilinear sampling with element pitches,
global coordinates and explicit input views. FP32, FP16 and INT8 have explicit NB32 instances for both coordinate modes and both nearest modes.
The existing 2D ABI is unchanged. See [the full contract](../okf-helper/references/resize.md).

`spe_norm_nc.cc` retains the `spe_layernorm_nc`, `spe_rms_norm_nc`,
`spe_simplified_layer_norm_nc`, `spe_skip_simplified_layer_norm_nc`,
`spe_instance_norm_nc` and `spe_group_norm_nc` public floating entries through
one typed row engine and policy specializations in `spe_kernel_ext_common_inner.h`.
RMS narrows normalized values before affine. Simplified/Skip retain FP32 intermediates,
and Instance uses centered two-pass variance. Group preserves opset 18/20 or 21 raw-moment rounding
while accumulating both moments in one input pass. LayerNorm preserves FMA
square accumulation, double variance arithmetic and the C=1 FP32 special case.
Only Simplified/Skip expose optional statistics, and only Skip accepts residual
operands/outputs. No workspace or Q/DQ is part of these entries; Default dispatch
owns conversion and staging. See the [normalization contract](../okf-helper/references/normalization.md).


## Compact-affine spatial normalization

`spe_norm_spatial.cc` adds `spe_instance_norm_spatial<T>` and
`spe_group_norm_spatial<T,input_precision,group_affine>` for F32/F16 positive byte
`[S,C]` views with independent X/Y pitches. Affine is compact C/G, and the checked
`SpatialNormWorkspaceElements(C)` contract reserves two C-element FP32 arrays per
call; there is no allocation or Q/DQ in a kernel. Instance retains centered
variance; Group retains raw moments, division and all version-specific narrowing.
Existing NC ABIs remain unchanged and share the private affine/output policy.
The scalar traversal is the semantic reference for region ownership, compact
affine indexing, checked byte views and exact intermediate narrowing. Independent
naive-reference tests exercise both matrix orientations and padding guards.
See the [spatial API contract](../okf-helper/references/normalization.md#compact-affine-spatial-entries).
