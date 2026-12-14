# RVV extension kernels

On GNU ELF Linux RISC-V builds, SPE archive text has a separate aligned section
after extension text. The shared 16 KiB virtual-PC period comes from the largest
supported K1/K3 instruction-cache size/ways; see the runtime packaging contract
in [INDEX.md](../okf-helper/references/INDEX.md). This does not
guarantee physical cache coloring or fix extension function addresses.

- `spe_colsum<int8_t,int32_t>` reduces contiguous channel strips across packed
  K blocks and uses the scalar checked path when the correction may exceed i32.
  With zero activation zero point, it fills active output columns with zeros.
- `spe_col_scale<float,float>` applies f32 multiplication and division to
  contiguous channel vectors. Broadcast inputs compute the combined scale once
  before filling the output with vector stores.
- `spe_conv2d_direct_pack<int8_t,MB,KB>` uses typed RVV pack and slide on
  VLENB32 for M8K8 and M16K16. Image H/W pitches are in elements and channels
  are contiguous. The RVV fill writes fully padded rows and leading full M
  blocks with the same scalar pad as the pack kernels.
  [Direct feature pack contract](../okf-helper/references/nn.md#spe_conv2d_direct_pack)

- `spe_colsum_colscale_hp<int8_t,_spe_fp16_>` uses packed column reductions
  and separate F32 operations before narrowing bias and scale to FP16.
  The output vectors omit each group's channel padding. Geometries that may
  exceed the I32 correction limit use the scalar checked path.

- `spe_gather<element_bytes, Index>`: eight opaque 1/2/4/8-byte and INT32/INT64
  instances. The count loop copies one contiguous stripe when the index is
  invariant and data/output steps are both one; otherwise it copies one element
  per iteration. Each chunk checks its index before calling RVV `spe_memcpy`.
  Byte alignment, signed strides and varying indices retain their original ABI.
  Negative indices normalize in int64 only after range checking; count zero
  touches no pointers. No scratch or internal threading. Output/input spans
  must be disjoint, and independent workers must own disjoint output elements.
  No measured performance claim is made.

- `spe_where_1d<ElementBytes>` selects opaque 1/2/4/8-byte elements with a
  byte condition. The mask and data vector groups share VLMAX. Mask-undisturbed
  loads preserve selected lanes before one output store per vector. A constant
  condition selects one RVV byte copy or vector fill. The loop uses the
  current VL for the final partial block. [Where ABI](../okf-helper/references/where.md)

- `spe_softmax_nc<T>` and `spe_softmax_cn<T>` use the migrated RVV
  Softmax kernels for FP32 and FP16. Both subtract the reduction maximum
  before exponentiation, accept independent byte row pitches and write
  only active lanes. FP16 NC reduces maxima in batches of eight rows and
  handles the remaining rows independently. `SoftmaxWorkspaceElements`
  reserves `c+8` floats for NC and `n*(c+1)` for CN. Null workspace or
  unaligned tensor bases or pitches select the scalar path.

- `spe_log_softmax_nc<T>` / `spe_log_softmax_cn<T>`: f32/f16 stable
  log-softmax, byte offsets and independent signed row pitches. NC vectorizes
  C with FP32 reductions, double accumulation of vector sums and scalar log.
  CN vectorizes independent N columns and uses FP32 compensated sums plus
  an exponent/mantissa logarithm. Both use a degree-seven exponential
  polynomial; FP16 widens before arithmetic and narrows only at the final
  store. NaN/Inf classifications follow scalar. Nonpositive geometry returns
  without touching pointers; unaligned effective bases or row pitches fall
  back to scalar. Exact in-place is supported. Non-null workspace stages
  centered FP32 logits during sum-exp and supplies the output pass without
  rereading input. The shared `SoftmaxWorkspaceElements(nc,n,c)` allocation
  contract reserves `c+8` floats for NC and `n*(c+1)` for CN, float-aligned
  and disjoint from input/output. NC reserves eight unused slots after the
  logits; CN starts with `n` unused slots then `[c,n]` centered logits.
  These reserved slots preserve the shared Softmax allocation contract.
  Null workspace retains the streaming path for existing EPC callers; no
  dynamic allocation is used. Reduction order and FP32 math preclude bitwise agreement with
  the double reference; no unmeasured performance improvement is claimed.
  The direct `spacemit_spekernel_ext_log_softmax_unit_test` covers this API;
  the workspace changes and tests have not been built or executed.

- `spe_layernorm_nc<T>`: f32/f16 strided NC views, all offsets/strides in
  bytes. Paired rows share gamma/beta; independent input/output contiguity
  selects unit-stride or strided vector memory operations. FP32 sum and
  square-sum follow spine-kernel NC moment variance, with double subtraction
  and reciprocal sqrt for C>1. FP16 widens before arithmetic; C=1 follows
  the scalar upstream behavior. No scratch; exact in-place views supported.
  Large-mean cancellation is an explicit numerical limitation. The direct
  `spacemit_spekernel_ext_layernorm_nc_unit_test` covers this contract.

- `spe_reduce.cc` implements Sum, Avg, Max and Min on all eleven numeric
  dtypes. Both layouts take `c,n` and reduce N. In FP16 and FP32 NC Sum
  and Avg, two seed rows start the even and odd FP32 chains. Four more
  rows enable the assembly loop. It preloads the next pair only when a
  complete block remains, using the smallest LMUL that holds the current
  strip. FP16 loads widen explicitly before the independent adds.
  Remaining rows preserve the original merge order. CN interleaves two
  independent output rows, handles an odd row separately, keeps partials
  across a short final strip and restores the first VL before the horizontal
  sum. NC Avg multiplies by the reciprocal and CN Avg divides by N.
  Integer Avg uses wider lanes or the exact 128-bit reference when necessary.
- `spe_reduce_quantize.cc` handles I8 Avg and Sum. NC alternates pairs of
  load registers. Each signed I16 lane receives at most 256 input bytes and
  the two chains widen before merging. CN processes two output rows at a
  time with the same 256-term bound per lane and a widening horizontal sum.
  The I32 total includes the input zero-point correction once. The existing
  I64 scalar fallback handles non-contiguous inner dimensions and reductions
  exceeding `255*n <= INT32_MAX`. The I8 result rounds to nearest even before
  adding the output zero point. CN uses an explicit RNE conversion after
  clamping. See
  [extension reductions](../okf-helper/references/nn.md#extension-reductions).
- `spe_pool2d_avg_quantize_nc` supports i8 NB32/NB128, NONE or legacy
  MINMAXCLIP (real-domain ReLU). Real zero maps to the output zero point.
  Valid-tap pointers are shared by channels; scale and compensation are
  prepared by valid count. Missing taps are real zero, including padding.
- `spe_pool2d_max_nc`: f32/f16/i8 share row-wise interior/edge splitting.
  Valid contiguous columns retain paired vector loads even when a full-width
  call includes padding at its fringes; missing-row windows use the edge path.
  Floating reduction starts at -infinity, ignores NaN against a numeric seed
  and prefers +0 to -0, including empty/all-NaN windows.
- `spe_im2col_2d_nc`: int8 adds 1x1 s1/s2, 3x3 s1/s2, 5x5 s1/s2, 7x7 s2,
  and 1x3/3x1/1x7/7x1 s1. Byte copies coalesce contiguous window-row spans
  and padding runs; single-column windows reuse adjacent vertical windows.
  Grouped channels retain per-pixel vector copies.
- `spe_im2col_2d_nc_common`: the runtime-geometry fallback (dilation and
  geometries outside the fixed inventory), f32/f16/i8. It picks its body from
  the runtime geometry, and the two bodies point in opposite directions:
  - **patch extraction** (`kh == sh`, `kw == sw`, unit dilation, no padding,
    single group, tile inside the plane): the windows tile the input, so the
    kernel walks the SOURCE sequentially -- one tap row after another, the
    source pointer advancing one `kw*group_channels` run per step -- instead of
    revisiting `kh` strided rows per output pixel. Measured 1.49-1.95x faster
    than the scalar reference on K3 for K = 4/8/16/32, and the margin grows with
    K (`doc/benchmark.md`, `spe_im2col_patch_*`).
  - **everything else**: the tap row of each output pixel is written in one pass
    when `dw == 1` and the channel block is pixel-contiguous (interior pixels
    through `spe_memcpy`, boundary pixels with their padding runs, `kw == 1`
    included), otherwise one vector channel copy per tap; an out-of-range input
    row is a single pad run. This stays ~10% behind the reference's per-run
    `memcpy` (`spe_im2col_common_*`) -- there is nothing to restructure once the
    windows overlap or carry padding, so the body degenerates into per-run
    copies. The selector is dtype-keyed and cannot split by geometry, so riding
    rvv is a net call: models dominated by `K == S` stems win, models with only
    dilated convolutions trail by ~10%.
  Neither body does vertical row reuse: the geometry is runtime, so a region
  cache would need scratch the ABI does not carry.

See [OKF neural-network kernels](../okf-helper/references/nn.md)
for complete APIs, export sets and layout contracts. The RVV copy, quantized
average, maximum-reduction and artifact unit tests exercise these exports.

- `spe_conv2d_dw_nc<int8_t,NB,...,ADD_BIAS_MINMAXCLIP_REQUANT>` exports
  NB32/NB64 for 3x3 s1/s2, 5x5 s1/s2, 7x7 s1, and 3x3 s1 d2. It reuses prepared channel scale,
  colsum and f32 bias across the spatial tile. Unit-horizontal-dilation 3x3/5x5
  interiors share union input columns and weights across four adjacent outputs;
  checked edges keep paired/single outputs. Signed inputs and weights widen to
  i16 before widening multiply-add into exact i32 accumulators; optional
  pad vectors, integer clip bounds, odd output widths and channel tails retain
  the scalar contract. An extreme caller-provided correction falls back to
  scalar i64 accumulation. The quantized implementation is separate from
  floating DW dispatch and uses the same row-table ABI.

- Floating `spe_conv2d_dw_nc` exports NB16/NB32/NB64/NB128 (within LMUL=2 capacity) for the same six geometries.
  Live-channel capacity selects f32 m1/m2/m4 accumulation with 8/4/2 spatial
  outputs; fp16 inputs widen to the same accumulators. Quantized DW uses
  an m2 accumulator when live channels exceed m1 capacity; otherwise it uses
  m1, independently of NB. Packed tap strides always use NB.

- `spe_conv2d_dw_nc_common<T,NB,epilogue>` exports NB16/NB32/NB64/NB128 (within
  LMUL=2 capacity) for fp32/fp16 `ADD_BIAS_MINMAXCLIP` and int8
  `ADD_BIAS_MINMAXCLIP_REQUANT` with runtime `(kh, kw, sh, sw, dh, dw)`. It
  decomposes each output row into piecewise-constant valid-tap column runs,
  hoisting null-row and out-of-bounds pad contributions once per run and running
  unchecked multi-output RVV blocks (8/4/2/1 for float/fp16, 4/2/1 for int8).

## Pointwise 2D families

The eight pointwise 2D families own their migrated rvv arithmetic, with byte offsets and independent byte row pitches. Binary supports both axes of broadcasting. See [the complete OKF contract](../okf-helper/references/pointwise_2d.md) for exact instances, encoding order, alias and compatibility constraints.

`spe_cast_2d<int32_t/int64_t, bool>` uses a full-width RVV nonzero comparison
and stores byte values `0` or `1`. Each row uses its own byte pitch and the final
vector store writes only the active lanes.

Signed INT8 Swish shares its register table across the entire 2D rectangle.
Precision mode 1 and `vlenb == 128` remain required. Alongside the existing
512-column path, shorter rows use the table after at least eight ordinary
e8/m1 arithmetic vector iterations across all rows. The row threshold is
computed by division to avoid extent-product overflow. K3 crossover measurements
keep smaller rectangles on the existing arithmetic path; encodings, arithmetic,
independent byte pitches and exact in-place behavior are unchanged.

Signed INT8 Add batches equal-shape, nonbroadcast rows with `vlenb == 128`
when at least two rows fit the e8/m2 capacity (`columns <= vlenb`) and the
existing fixed-point Shift is in `[0,31]`. This vector-width gate follows the
measured multicore crossover; smaller-VLEN workers keep the original path.
Logical row loads and register slides pack both input batches before storing
any output, preserving exact aliases and independent pitch gaps without TCM
or indexed memory access. Final singleton rows and all ineligible calls retain
the original arithmetic loop, including the executing worker's VXRM mode.
Private helpers under `asm/` retain legacy math, including precision-mode/VLEN LUT gates and signed requantize four-row fp16 versus tail-row f32 computation. The LUT stays live across rows. u8 requantize and binary floating fallbacks cover all VL iterations; PReLU slope offsets are honored. Mixed-dtype MUL vv and quantized PReLU sv have documented ext scalar fallbacks.

The s8-to-f32 2D dequantizer batches compact input rows only for strictly pitched
output when runtime vector capacity permits reuse across at least two rows.
It retains the complete converted batch in one register group and extracts rows
into another, preserving byte pitches and the original numerical sequence.
The existing row loop handles ineligible geometry and singleton tails; no new
artifact or temporary memory is required. See the OKF pointwise 2D contract.

## LayerNorm workspace

`spe_layernorm_nc<float/_spe_fp16_>` has a trailing reserved `void *workspace`
parameter, currently unused and nullable. `spe_layernorm_quantize_nc<int8_t>`
uses caller-provided 3*C-half workspace for S8 -> FP16 -> S8: data[C] is
reused across rows, gamma[C]/beta[C] hold FP16 affine converted once per call.
RVV fuses DQ with FP32 moment accumulation, and affine with Q, into two
channel passes without a per-row standalone LN call. Both FP16 rounding
boundaries and ordered reduction are preserved. Data-row workspace traffic
is 4*C bytes instead of 10*C bytes, excluding affine and external S8 accesses;
this is not a measured speedup. Input/output use independent byte row/channel
strides, with separate unit-stride specializations, and per-tensor encodings;
gamma/beta remain dense FP32. No heap allocation is required.
See the OKF LayerNorm entries for allocation, alias and rounding contracts.
The quantized addition has not been execution-tested.

`spe_dequantize_2d<int8_t,_spe_fp16_>` directly writes FP16 using FP32 scale
and independent byte row pitches, without an FP32 intermediate tensor/Cast.

## ConvTranspose and packing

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

The floating extension entries use actual dynamic-VL vector data operations at VLEN 256 and 1024;
there is no scalar data fallback behind an RVV symbol. Horizontal multi-tap
col2im keeps destination-typed vectors in registers; other geometries clip source intervals
before vector channel accumulation. Weight pack uses strided vector loads and
zero stores.
Prior F16/F32 and F32/F32 QEMU runs validated both vector lengths; this
evidence does not cover the new F16/F16 pair. Hardware timing is a separate gate.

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

### Packed MV

`spe_mv<T,nb,8,epilogue,true>` consumes `[nc,kc,kb,nb]` weights: NB=16 for FP32, NB=32 for FP16.
It vectorizes N, broadcasts each true-K input, and accumulates FP16 products
in FP32. Input, bias and output do not need padding. Weights are prepared by
the shared init pack; the kernel never rearranges or owns them. Row-major uses
`spe_mv<T,1,1,epilogue,false>`. Every architecture uses this five-argument template;
inner-K weights remain IME2/scalar with `perm_inner=false`.
See `doc/okf-helper/references/nn.md` for the complete contract.

- `spe_poolnd_nc.cc`: ND valid-tap pooling, matching the scalar ABI and dtype
  inventory. Channel-vector reductions use dynamic VL; F16 average widens to
  F32 and INT8 average widens to I64, then converts with explicit final RNE.
  The caller supplies valid pointers and a declared-padding-aware divisor;
  kernels allocate no storage and never modify worker fenv. No geometry tuple,
  NB template, IME requirement or existing2D fast-path replacement is involved.
  Cross-compilation and hardware verification are separate evidence.

- `spe_pool2d_avg_nc<_spe_fp16_,32,3,3,1,1,1,1,EPI>` uses eight-output
  interior union loads with f16mf2-to-f32m1 widening. Eighteen live m1 groups
  hold eight ordered sums and ten input columns; channel strip-mining supports
  narrower VLEN without spills from an eight-output m2 accumulator set.
  FP32 tap order/division and the single final half conversion are preserved.
  Both FP16 and FP32 legacy ReLU instances use ordered comparison and merge,
  preserving NaN and negative zero. They accept no arbitrary Clip bounds.
  Checked padding and include/exclude divisors retain their existing paths.

Signed INT8 Sigmoid, including its table path, uses the F32 Sigmoid range
reduction and two reciprocal corrections before integer rounding. This
preserves explicit DQ/Sigmoid/Q code boundaries when Default fuses pointwise
QDQ. The pointwise kernel test enumerates every INT8 input, signed encoding
offsets, pitched rows and vector/table tails against that explicit pipeline.

## Spatial Resize

`spe_resize1d.cc` reuses the 2D ABI through a singleton H axis.
`spe_resize3d.cc` adds nearest and trilinear sampling with element pitches,
global coordinates and explicit input views. FP32/FP16 linear and all three nearest dtypes use RVV; INT8 linear stays scalar.
The existing 2D ABI is unchanged. See [the full contract](../okf-helper/references/resize.md).

RSqrt in `spe_unary_2d` uses FP32 vector square root and reciprocal, including
widened FP16 inputs and a single final FP16 narrowing. The unrefined seven-bit
public legacy estimate is not accurate enough for the Default QDQ bridge.

`spe_norm_nc.cc` retains `spe_layernorm_nc`, `spe_rms_norm_nc`,
`spe_simplified_layer_norm_nc`, `spe_skip_simplified_layer_norm_nc`,
`spe_instance_norm_nc` and `spe_group_norm_nc` public entries through typed row
engines with byte row/channel pitches and runtime VL. `spe_normalization_rvv_utils.h`
handles channel loads and stores, reduction and explicit narrowing.
Policy specializations in `spe_kernel_ext_common_inner.h` retain each family's
statistics and affine boundaries. LayerNorm keeps paired rows, FMA moments and shared affine loads.
Group accumulates both non-FMA moments in one input pass, and Instance retains its
centered second pass. RMS input casts, Skip FP32 sums,
Instance centered variance and Group version-specific rounding match the scalar
contracts. Default dispatch owns Q/DQ; these floating kernels require no scratch
and have no IME dependency. See the [normalization contract](../okf-helper/references/normalization.md).


## Compact-affine spatial normalization

`spe_norm_spatial.cc` adds `spe_instance_norm_spatial<T>` and
`spe_group_norm_spatial<T,input_precision,group_affine>` for F32/F16 positive byte
`[S,C]` views with independent X/Y pitches. Affine is compact C/G, and the checked
`SpatialNormWorkspaceElements(C)` contract reserves two C-element FP32 arrays per
call; there is no allocation or Q/DQ in a kernel. Instance retains centered
variance; Group retains raw moments, division and all version-specific narrowing.
Existing NC ABIs remain unchanged and share the private affine/output policy.
NHWC Instance vectors independent channels across three spatial sweeps; NCHW
vectors spatial samples. Group combines all channel blocks in one group's
statistics. Layout-dependent reduction order may differ from scalar/NC; explicit
rounding boundaries remain unchanged. No IME dependency is introduced.
See the [spatial API contract](../okf-helper/references/normalization.md#compact-affine-spatial-entries).
