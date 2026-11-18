# ConvTranspose kernels and public matrix integration

## Status, scope and architecture

The extension entries below are `stable` explicit `spekernel_ext` contracts: declarations,
scalar/RVV implementations and artifact selection agree. The existing F16/F32
and F32/F32 semantics were checked on x86 scalar and RVV QEMU at VLEN 256
and 1024; that prior evidence does not cover the new F16/F16 pair. Simulator timing is
not hardware performance evidence; K3 execution and measurements are reported
separately by the integration workflow. Native INT8 additions have targeted
x86 scalar and K3 scalar/RVV checks, including native IME2-to-I32 matrix
integration and floating-path regressions. See the
[ConvTranspose lowering contract](../../tile_compiler/op_strategy.md#convtranspose).

Both namespaces are `mlir::speir::spekernel_ext::{scalar,rvv}`. RVV uses dynamic
VL intrinsics with real vector loads/stores and FP16, FP32 or I32 arithmetic; it does not
require a particular VLEN or call scalar data kernels. Scalar is the reference
and the fallback when the selected library has no RVV capability. Unknown dtype,
geometry or block tuples fail selection instead of naming absent symbols.

All APIs below require correctly aligned non-aliasing input, output and scratch
views, with representable coordinates, products and pointer offsets. Their
strides are **elements**, source strides count input elements and accumulator strides count output elements,
except `spe_pack` and the public matrix interfaces, whose offsets and strides
are **bytes**.

## spe_col2im_2d_nc / spe_col2im_2d_nc_common

- Category: partial image accumulation; continuity: strided outer axes, contiguous C.
- Explicit `(in_type,out_type)` pairs: `(_spe_fp16_,_spe_fp16_)`,
  `(_spe_fp16_,float)`, `(float,float)` and `(int32_t,int32_t)` only.
- Addition uses `out_type`: F16/F16 rounds after every ordered contribution;
  F16/F32 widens each input and retains FP32 accumulation; I32/I32 stays exact
  without floating conversion, with every signed partial sum proved safe by the caller.
- Fixed tuples `(kh,kw,sh,sw)`: `(2,2,2,2)`, `(3,3,3,3)`, `(4,4,4,4)`,
  `(8,8,8,8)`, `(1,4,1,1)`, `(1,8,1,8)`. Fixed entries imply dilation one.
- Common entries accept runtime positive kernel, stride and dilation values.

```cpp
template <typename in_type, typename out_type, size_t kh, size_t kw, size_t sh, size_t sw>
void spe_col2im_2d_nc(const in_type* data_col, out_type* data_acc,
    std::array<int64_t, 2> input_size, std::array<int64_t, 2> col_start,
    std::array<int64_t, 2> col_size, std::array<int64_t, 3> col_stride,
    int64_t tap_start, int64_t tap_count, std::array<int64_t, 2> output_start,
    std::array<int64_t, 2> output_size, std::array<int64_t, 2> acc_stride,
    int64_t channels, int64_t pad_t, int64_t pad_l);

template <typename in_type, typename out_type>
void spe_col2im_2d_nc_common(const in_type* data_col, out_type* data_acc,
    std::array<int64_t, 2> input_size, std::array<int64_t, 2> col_start,
    std::array<int64_t, 2> col_size, std::array<int64_t, 3> col_stride,
    int64_t tap_start, int64_t tap_count, std::array<int64_t, 2> output_start,
    std::array<int64_t, 2> output_size, std::array<int64_t, 2> acc_stride,
    int64_t channels, int64_t kh, int64_t kw, int64_t sh, int64_t sw,
    int64_t dh, int64_t dw, int64_t pad_t, int64_t pad_l);
```

One invocation handles one batch/group and a continuous output-channel slice.
The caller applies those pointer offsets exactly once. `data_col` addresses
`[col_start.h,col_start.w,tap_start,channel_begin]`, and `data_acc` addresses the
local backing of `[output_start.h,output_start.w,channel_begin]`. Source H/W/tap
pitches are independent; accumulator H/W pitches are independent. `channels`
is the active count, never the padded microblock width. The source tap interval
must lie inside `[0,kh*kw)`; taps are flattened dense kernel coordinates even
when dilation is greater than one. No pointer arithmetic occurs for empty calls.

Reference semantics, with taps added in increasing order for every output:

```text
oh = ih*sh - pad_t + (tap/kw)*dh
ow = iw*sw - pad_l + (tap%kw)*dw
if input coordinate belongs to both original input and supplied col window
   and output coordinate belongs to the owned output window:
    acc[oh-output_start.h, ow-output_start.w, c] += out_type(col[ih, iw, tap, c])
```

The kernel neither clears nor finalizes the accumulator. Repeating a call adds
again, including for non-overlapping K=S geometries. A legal input outside the
current col window is a deferred contribution, not zero padding. The caller
must schedule all contributing windows/taps exactly once on the output's owner,
clear once before them, and finalize once after them. Output shape and output
padding are already resolved by the caller; neither is inferred in this ABI.

Scalar and RVV share clipped input-interval geometry. Single-tap streaming and
K=S walk only actual placements. RVV vectorizes contiguous channels with arithmetic in the destination type:
F16 vector add for F16/F16, FP16 widening and FP32 add for F16/F32, FP32 add
for F32/F32, and I32 vector add for I32/I32. Unit-stride horizontal overlap
keeps each destination channel vector live across ordered multi-tap contributions. No atomics, hidden
workspace or synchronization are used. No speedup is claimed without benchmark
results.

Example for a single K2S2 tap and one output-channel tile:

```cpp
scalar::spe_col2im_2d_nc<float, float, 2, 2, 2, 2>(
    col, acc, {hi, wi}, {input_h, input_w}, {1, input_count},
    {input_count * nb, nb, nb}, tap, 1, {output_h, output_w},
    {1, output_count}, {output_count * nb, nb}, active_channels, pad_t, pad_l);
```

Here `col` and `acc` already point to the local source and output windows; the
example does not allocate or initialize `acc`.

The dual-type templates replace both the former single-type floating signatures
and the separate `_i32` family. These C++ symbols are incompatible with old
ConvTranspose bundles: rebuild the bundle and core library together. The
runtime-context ABI is unchanged. Fixed/common runtime argument counts remain
14/20; dtype selectors validate the exact input/output pair before emission.

## spe_conv2d_transpose_mmt4d_pack_weight

- Category: layout transform; continuity: dense ONNX IOHW input and dense blocked output.
- Explicit scalar/RVV tuples: both floating dtypes, `nb=32`, `kb=8`, both inner orders;
  signed INT8 uses `nb=32`, `kb=16`, `perm_inner=false`. INT8 weights require
  symmetric zero point zero, so packed zero tails preserve their real value.

```cpp
template <typename T, size_t nb, size_t kb, bool perm_inner>
void spe_conv2d_transpose_mmt4d_pack_weight(const T* weight, T* packed,
    int64_t ic, int64_t oc, int64_t kh, int64_t kw, int64_t group);
```

`ic` and `oc` are global channel counts divisible by positive `group`. Source
shape is `[ic,oc/group,kh,kw]`. The full output is
`[group,kh*kw,ceil(oc/group/nb),ceil(ic/group/kb),nb,kb]`; `perm_inner=true`
transposes the last two axes to `[kb,nb]`. Each group and tap pads IC/OC tails
with zero independently. The source read for `(g,t,oc_local,ic_local)` is
`weight[((g*icg+ic_local)*ocg+oc_local)*kh*kw+t]`. No reorder workspace is used.
This is an initialization-only full-tensor transform.

Default reuses this same IOtap storage for 1D/3D: `kh=1,kw=KW` for IOW,
`kh=KD*KH,kw=KW` for IODHW. This is only a dense weight-pack projection;
activation ranks and spatial stride/dilation/pad coordinates remain unchanged.
Default's 3D execution selects each valid depth tap externally and streams its
H/W tap through the existing 2D col2im contract. The accumulator belongs to the
complete output stripe and survives all depth taps before one finalization.
No new symbol, pack layout or kernel ABI is introduced.

RVV copies bit patterns using strided loads across IC (`perm_inner=false`) or
OC (`true`), and contiguous output stores; tails use vector zero stores. It
therefore handles the IOHW inner stride without relying on the public pack's
contiguous-inner restriction.

## spe_conv2d_transpose_finalize

- Category: epilogue; continuity: pitched H/W, contiguous C; both floating dtypes.

```cpp
template <typename T>
void spe_conv2d_transpose_finalize(const float* acc, const float* bias, T* output,
    std::array<int64_t, 2> output_size, std::array<int64_t, 2> acc_stride,
    std::array<int64_t, 2> output_stride, int64_t channels,
    float clip_min, float clip_max);
```

All pointers already address the current output/channel slice. `bias` is an
optional FP32 C-vector; null means no bias. Compute `float(acc + bias)`, clamp
in FP32 and convert once to T. NaNs propagate through clipping. Default bounds
are negative/positive infinity, so negative outputs remain negative. Finalize
all owned pixels, including those with no col contribution. Input accumulator
and output strides are independent; padded channels remain untouched.

## spe_conv2d_transpose_finalize_quantize

- Category: output epilogue; continuity: pitched H/W and contiguous C.
- Scalar and dynamic-VL RVV; non-template, nine runtime parameters.

```cpp
void spe_conv2d_transpose_finalize_quantize(const int32_t* acc,
    const float* bias, const float* scale, int8_t* output,
    std::array<int64_t, 2> output_size, std::array<int64_t, 2> acc_stride,
    std::array<int64_t, 2> output_stride, int64_t channels,
    int8_t output_zero_point);
```

Pointers already address the current channel tile. `scale` is a required F32
vector prepared as `x_scale * weight_scale / y_scale`. For grouped IOHW weights,
per-axis scales belong to axis 1 (`OC/group`) and repeat across groups; callers
address `scale` with the local output channel. Optional `bias` is the real F32
bias divided by `y_scale`, addressed by the global output channel. A null bias
adds zero. Bias is never converted to an I32 accumulator-domain value.

Every owned pixel, including holes, computes a separate F32 multiplication
`float(acc) * scale` and F32 bias addition, with no FMA contraction. Round the
normalized value to nearest even **before adding integer output zero point**,
then saturate to `[-128,127]`. The implementation clips the normalized value to
`[-128-output_zero_point,127-output_zero_point]` before conversion, which is
saturation-equivalent and prevents overflow for infinite intermediates. NaN
maps to the encoded zero. Pitched guards and inactive channels are untouched.
This is the only output quantization boundary: no per-tap rounding, clipping
or bias, and no activation fusion through the API.

## spe_pack

Feature packing uses the public `spekernel::spe_pack` nine-argument byte-memref
API. Public scalar handles all admitted layouts; the public RVV 2/4-byte 8x8
false/false instances support dynamic VL, both input strides and independent
output block pitches. There is no extension pack ABI or namespace selection
attribute. See the complete [public pack contract](transform.md#spe_pack).

## Public matrix integration

ConvTranspose uses the existing public `spekernel` matrix interfaces on every
target. All have scalar exports; artifacts select the accelerated instance
when available. Dtype fixes the physical layout before constant preparation:

| Dtype / col | Public family, `blockwise=false`, `NONE` | Block | RHS inner order | K3 A100 |
|---|---|---|---|---|
| FP16 | `spe_mmt4d<_spe_fp16_,_spe_fp16_,_spe_fp16_,...>` | 16x32x8 | `[nb,kb]` | IME2 |
| FP32 | `spe_mmt4d_transb<float,float,float,...>` | 8x32x8 | `[kb,nb]` | RVV |
| INT8 / I32 | `spe_mmt4d_quantize<int8_t,int8_t,int32_t,...>` | 16x32x16 | `[nb,kb]` | IME2 |

Floating operands have complete zero-padded blocks. Calls pass the public 15
runtime arguments with byte offsets/pitches, full logical K, `m_start=0` and
`n_start=0`. The output col is row-pitched with contiguous N; only active M/N
are written. Public `NONE` still receives a valid neutral FP32 epilogue object.
See [spe_mmt4d](nn.md#spe_mmt4d) and [spe_mmt4d_transb](nn.md#spe_mmt4d_transb).

FP16 always uses public 16x8 pack and a full aligned Kp-element zero row,
including scalar execution; IME2 can read the entire logical row for missing M
rows. FP32 uses public 8x8 pack (scalar/dynamic-VL RVV) with a typed scalar zero. See [public pack](transform.md#spe_pack).

Each floating matrix performs the complete K reduction in FP32, then writes once to
its col dtype. FP16 col therefore rounds after each full-K dot, while FP32 col
stays FP32. Col2im overlaps accumulate in FP32, followed by one FP32 bias/clip
and final output cast. There is no private matrix ABI or split-K state.
The shared schedule accounts for the fixed layout and pad row; insufficient
TCM raises ResourceExhausted instead of selecting a smaller private matrix.

Native INT8 uses public `spe_pack<1,1,16,16,false,false>` and a complete
Kp-element pad row filled with `x_zero_point`; the IOHW weight transform pads
with integer zero. Public `spe_mmt4d_quantize` with I32 output and `NONE`
performs the complete integer reduction plus per-tap column correction
`-x_zero_point * sum(weight)`, without matrix bias, scale or requantization.
Its `spe_epilogue_params_t<float>` carries only `MMT4D.cols_sum` and its byte
N-block stride; row sums are null for symmetric weights. The correction pointer
selects the current group, tap and output-channel block. Native col strides
count four-byte I32 elements independently of the one-byte packed inputs.
Only spatially valid taps enter I32 col2im, so boundary/stride holes never
receive an invalid tap correction. The accumulator is cleared once before all
contributions and finalized once after them. Artifact selection admits exactly
I8/I8/I32, m16n32k16, `blockwise=false`, `NONE`, with public scalar fallback.
