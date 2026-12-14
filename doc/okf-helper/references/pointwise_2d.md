# Pointwise 2D extension kernels

- Status: `stable` for the explicitly registered instances below (declaration,
  implementation and artifact tables agree). Hardware verification is a separate
  release gate; this status does not imply a K3 performance or numerical pass.
- Scope: `spekernel_ext`.
- Arch: `scalar` and `rvv`, in `mlir::speir::spekernel_ext::<arch>`.
- Semantic classes: unary, binary, conversion and per-tensor quantization.
- Evidence: primary declarations, explicit definitions and exact selectors are
  cross-checked. The kernel test links the actual `libspacemit_core.so` exports.

## API

Default constructs read-only and writable byte views at the invocation boundary
in `src/backend/default/impl/spine_pointwise_view.h`. The binary broadcast schedule
reports element offsets and pitches. Convert each once with its own width.
Physical row schedules already carry bytes. A staged chunk starts at offset zero
in scratch, while the original tensor keeps its byte offset. Input and output
widths can differ for Cast.

`U` and `B` below stand for `spekernel::spe_unary_op` and
`spekernel::spe_binary_op`. They are compile-time operation enums. No new
`vector_scalar` template argument or operation config is added to binary.

```cpp
template <typename I, typename O, spekernel::spe_unary_op op>
void spe_unary_2d(void* in, int64_t in_offset, int64_t in_stride,
                  void* out, int64_t out_offset, int64_t out_stride,
                  int64_t rows, int64_t cols, void* config);

template <typename I, typename O, spekernel::spe_unary_op op>
void spe_unary_2d_quantize(void* in, int64_t in_offset, int64_t in_stride,
                           void* out, int64_t out_offset, int64_t out_stride,
                           int64_t rows, int64_t cols, void* config,
                           float in_scale, int32_t in_zp,
                           float out_scale, int32_t out_zp);

template <typename L, typename R, typename O, spekernel::spe_binary_op op>
void spe_binary_2d(void* lhs, int64_t lhs_offset, int64_t lhs_stride,
                   void* rhs, int64_t rhs_offset, int64_t rhs_stride,
                   void* out, int64_t out_offset, int64_t out_stride,
                   int64_t lhs_rows, int64_t lhs_cols,
                   int64_t rhs_rows, int64_t rhs_cols);

template <typename L, typename R, typename O, spekernel::spe_binary_op op>
void spe_binary_2d_quantize(void* lhs, int64_t lhs_offset, int64_t lhs_stride,
                            void* rhs, int64_t rhs_offset, int64_t rhs_stride,
                            void* out, int64_t out_offset, int64_t out_stride,
                            int64_t lhs_rows, int64_t lhs_cols,
                            int64_t rhs_rows, int64_t rhs_cols,
                            float lhs_scale, int32_t lhs_zp,
                            float rhs_scale, int32_t rhs_zp,
                            float out_scale, int32_t out_zp);

template <typename I, typename O>
void spe_cast_2d(void* in, int64_t in_offset, int64_t in_stride,
                 void* out, int64_t out_offset, int64_t out_stride,
                 int64_t rows, int64_t cols);

template <typename I, typename O>
void spe_quantize_2d(void* in, int64_t in_offset, int64_t in_stride,
                     void* out, int64_t out_offset, int64_t out_stride,
                     int64_t rows, int64_t cols, float out_scale, int32_t out_zp);

// Separate overload: explicit division precision, same 10 runtime arguments.
template <typename I, typename O, typename Division>
void spe_quantize_2d(void* in, int64_t in_offset, int64_t in_stride,
                     void* out, int64_t out_offset, int64_t out_stride,
                     int64_t rows, int64_t cols, float out_scale, int32_t out_zp);

template <typename I, typename O>
void spe_dequantize_2d(void* in, int64_t in_offset, int64_t in_stride,
                       void* out, int64_t out_offset, int64_t out_stride,
                       int64_t rows, int64_t cols, float in_scale, int32_t in_zp);

template <typename I, typename O>
void spe_requantize_2d(void* in, int64_t in_offset, int64_t in_stride,
                       void* out, int64_t out_offset, int64_t out_stride,
                       int64_t rows, int64_t cols,
                       float in_scale, int32_t in_zp,
                       float out_scale, int32_t out_zp);

template <typename T>
void spe_clip_2d(void* in, int64_t in_offset, int64_t in_stride,
                 void* out, int64_t out_offset, int64_t out_stride,
                 int64_t rows, int64_t cols, T min_val, T max_val);

template <spe_logical_op op>
void spe_logical_unary_2d(void* in, int64_t in_offset, int64_t in_stride,
                          void* out, int64_t out_offset, int64_t out_stride,
                          int64_t rows, int64_t cols);

template <spe_logical_op op>
void spe_logical_binary_2d(void* lhs, int64_t lhs_offset, int64_t lhs_stride,
                           void* rhs, int64_t rhs_offset, int64_t rhs_stride,
                           void* out, int64_t out_offset, int64_t out_stride,
                           int64_t lhs_rows, int64_t lhs_cols,
                           int64_t rhs_rows, int64_t rhs_cols);

template <typename T, spe_bitwise_op op>
void spe_bitwise_unary_2d(void* in, int64_t in_offset, int64_t in_stride,
                          void* out, int64_t out_offset, int64_t out_stride,
                          int64_t rows, int64_t cols);

template <typename T, spe_bitwise_op op>
void spe_bitwise_binary_2d(void* lhs, int64_t lhs_offset, int64_t lhs_stride,
                           void* rhs, int64_t rhs_offset, int64_t rhs_stride,
                           void* out, int64_t out_offset, int64_t out_stride,
                           int64_t lhs_rows, int64_t lhs_cols,
                           int64_t rhs_rows, int64_t rhs_cols);
```

The argument counts are respectively 9, 13, 13, 19, 8, 10, 10, 12, 10, 8, 13, 8 and 13.
Requantize is a distinct conversion, not a renamed memcpy function pointer:
legacy `spe_memcpy2d_quantize<T>` places its shape after the encodings and uses
an element-based offset/pitch. Its 12-argument ABI is incompatible with this one.

The artifact semantic resolver maps `pd_op.log`, `pd_op.sin` and `pd_op.cos` to the existing
`U::Log`, `U::Sin` and `U::Cos`
FP16/FP32 instances, with the same scalar/RVV selection as other unary calls.
`pd_op.prelu` resolves to `B::PReLU` for the existing scalar/RVV same-type
FP32/FP16 binary and signed-int8 binary-quantize instances. Data is always lhs,
slope is rhs; the quantized form carries independent data/slope/output encodings.
This kernel registration does not imply frontend fusion of PRelu Q/DQ.

## Layout, bounds and alias

Contiguity is `strided`: each logical row is contiguous; rows may have gaps.
All offsets and row pitches are **bytes**. An element has address
`base + offset + row * pitch + col * sizeof(T)`. Input and output pitches are
independent, including when their element sizes differ. Nonempty pitches must
be at least their logical row widths. Offsets and pitches are nonnegative and
every accessed row start has the element type's natural alignment. Capacity
and last-byte integer-overflow proofs belong to the caller; this ABI does not
carry storage capacities or establish allocation bounds itself. The RVV s8 DQ
row-batching path additionally rejects an unrepresentable byte span before
constructing its new addresses; this does not replace the caller's proofs.

Unary/cast/Q/DQ/requantize shapes with a zero axis do nothing before pointer
arithmetic. Binary broadcasts each axis by `a == b ? a : a == 1 ? b : b == 1 ? a
: invalid`; notably broadcasting 0 with 1 gives 0. Negative extents and
incompatible binary broadcasts throw. Repeated input rows/columns are selected
by extent 1, never by public stride 0. Valid nonempty shapes support both row
and column broadcast, including `[M,1] x [1,N]` and its inverse.

Same-type unary and requantize may update the exact same rectangle in place.
Binary may alias a complete, nonbroadcast same-type input exactly. An output
must never overwrite a repeated broadcast input, directly or through the other
input. Partial/shifted overlap is invalid. Cast between different types and
Q/DQ prohibit all input/output overlap. Inputs may share read-only storage. Disjoint channel slices of one
owner may have intersecting enclosing address spans. Default's compiled storage
plan can prove these logical regions disjoint before dispatch; standalone callers
must retain their own overlap validation. All row kernels must store exactly the
logical columns, including vector tails, so sibling slices remain unchanged.
No caller scratch, pad or epilogue is needed. Config is read-only for the entire
call; operations requiring parameters need a valid `spe_unary_config`.

## Template instances and selection

These sets describe library instances, not frontend operator capabilities.
`f16` denotes `_spe_fp16_`; all ordinary binary instances have `L == R`.
A selector rejects an unsupported tuple, otherwise returns RVV only when built
and requested, falling back to the matching ext scalar instance. It never
selects a public 1D function with an incompatible ABI.

| Family | Scalar instances | RVV instances |
|---|---|---|
| unary | Exact operation/type pairs listed below, plus same-type `Abs` across all 11 numeric types (`f16/f32/f64`, `i8/u8/i16/u16/i32/u32/i64/u64`) | f32/f16 same-type 21 operations; f16 to f32 Exp; same-type `Abs` across all 11 numeric types |
| clip | All 11 numeric types (`spe_clip_2d<T>`) with typed `(min_val, max_val)` arguments (ordered `min(max(x, min_val), max_val)`) | Same 11 numeric types |
| logical | `spe_logical_unary_2d<Not>` and `spe_logical_binary_2d<And|Or|Xor>` (canonicalizes nonzero input bytes to `0`/`1`, full 2D broadcast) | Same (`Not`, `And`, `Or`, `Xor`) |
| bitwise | `spe_bitwise_unary_2d<T, Not>` and `spe_bitwise_binary_2d<T, And|Or|Xor>` across all 8 integer types (`i8..u64`), full 2D broadcast | Same across all 8 integer types |
| binary | f32 to f32/f16, f16 to f16/f32, i32 to i32, i64 to i64: ADD/SUB/MUL/DIV/MUL_ADD/POW; same f32/f16 PReLU | Same f32/f16: seven operations; f32 to f16 MUL |
| unary quantize | i8/u8 same-type Relu, LeakyRelu, Tanh, Sigmoid, Clip, HardSigmoid, Swish, HardSwish, Elu, GeluTanh, GeluErf, Abs, Erf; i8 to f32 Exp | Same set except Abs/Erf |
| binary quantize | i8 ADD/MUL/PReLU; u8 ADD/MUL, same-type | Same sets, all legal broadcast directions |
| cast | Full 12×12 scalar dtype matrix (`bool`, `i8/u8/i16/u16/i32/u32/i64/u64`, `f16/f32/f64`); all `X -> bool` test nonzero before narrowing (float `±0.0` false, nonzero/NaN true) | Full 12×12 scalar dtype matrix (RVV vectorized where supported, scalar loop fallback for remaining pairs) |
| quantize | f32 to i8/u8/i16/i32; f16 to i8/u8, always f32 scale | Same |
| dequantize | i8/u8/i16/i32 to f32; i8/u8 to f16 with f32 scale | Same except u8 to f16 falls back to ext scalar |
| requantize | i8 to i8; u8 to u8 | Same |

Selectors are `SelectSpeUnary2DNs`, `SelectSpeBinary2DNs`, `SelectSpeCast2DNs`,
`SelectSpeClip2DNs`, `SelectSpeLogicalUnary2DNs`, `SelectSpeLogicalBinary2DNs`,
`SelectSpeBitwiseUnary2DNs`, `SelectSpeBitwiseBinary2DNs`,
`SelectSpeUnary2DQuantizeNs`, `SelectSpeBinary2DQuantizeNs`, `SelectSpeQuantize2DNs`,
`SelectSpeDequantize2DNs` and `SelectSpeRequantize2DNs`. They receive the architecture
value, all independent data dtypes, then the operation enum if present.
See [extension reductions](nn.md#extension-reductions) for the separate two-type
reduction signatures and NC/CN geometry.

Scalar unary operation sets:

- `float -> float`: Relu, LeakyRelu, Sigmoid, HardSigmoid, Swish, HardSwish, Elu, Celu, Selu, GeluTanh, GeluErf, Exp, Sqrt, Reciprocal, RSqrt, Abs, Neg, Log, Erf, Softplus, Softsign, Sin, Cos, Tan, Sinh, Cosh, Tanh, Floor, Ceil.
- `_spe_fp16_ -> float`: Exp.
- `_spe_fp16_ -> _spe_fp16_`: Relu, LeakyRelu, Tanh, Sigmoid, HardSigmoid, Swish, HardSwish, Elu, Celu, Selu, GeluTanh, GeluErf, Exp, Sqrt, Reciprocal, RSqrt, Abs, Neg, Log, Erf, Softplus, Softsign, Sin, Cos, Tan, Sinh, Cosh, Floor, Ceil.

The RVV same-type unary set is Relu, LeakyRelu, Tanh, Sigmoid, HardSigmoid,
Swish, HardSwish, Elu, Selu, GeluTanh, GeluErf, Exp, Sqrt, Reciprocal, RSqrt, Abs,
Neg, Log, Sin, Cos and Erf. Non-quantized Clip across all 11 numeric types (including
FP16 and FP32) uses `spe_clip_2d<T>` directly rather than `spe_unary_2d`. RVV namespaces do not guarantee every inner operation
is vectorized: f16 POW and most cast pairs retain scalar loops. Mixed f32/f32 to
f16 MUL has an ext scalar double-intermediate vv fallback, while vs/sv use the
existing vector path. Quantized PReLU data-scalar/slope-vector uses ext scalar
math because the legacy RVV implementation has no such direction.

The u8-to-f16 and i32-to-f16 Cast instances use typed input loads and the same
per-element binary16 conversion on scalar and RVV builds. Binary16 represents
every u8 value exactly. With the default round-to-nearest-even mode, the i32
conversion rounds to the nearest representable value and produces signed
infinity when the rounded magnitude overflows binary16.

`spe_cast_2d<int32_t, bool>`, `spe_cast_2d<int64_t, bool>`, `spe_cast_2d<float, bool>`
and `spe_cast_2d<_spe_fp16_, bool>` write one byte per element. Zero (including
floating `-0.0`) writes `0`, and every nonzero value (including NaN) writes `1`.
The RVV paths compare the full-width integer or floating value against zero (`vmfne`
for float/f16 so NaN also evaluates to `1`) before materializing the byte result and
handle each row's tail with the current vector length. The independent byte pitches
and Cast overlap rules also apply to these instances.

## Reference semantics and numerical compatibility

Ordinary operations preserve the corresponding architecture's existing math.
For binary, select each input's row/column using the broadcast rule before
applying its ordered operation. `MUL_ADD` alone is read/write:
`out = lhs * rhs + old_out`; all other binary operations are assignment only.
Scalar ordinary arithmetic retains its double intermediate, including the
pre-existing i64 precision limitation. Floating RVV Sigmoid/Swish retain their
approximate exponentials, reciprocal corrections and f16 promotion/tails.
Signed RVV INT8 Sigmoid uses the same exponential range reduction and two
reciprocal refinement steps as F32 Sigmoid before rounding and adding the
output zero point. Both its ordinary and table paths preserve explicit
DQ -> F32 Sigmoid -> Q output codes. This correction does not extend that
equivalence guarantee to unsigned Sigmoid or other quantized unary families.

Quantized binary dequantizes both values, applies the operation and requantizes.
Scalar uses a double intermediate and `nearbyintf(real / out_scale + out_zp)`
before clamping. RVV retains fixed-point multiplier/shift selection and floating
fallback. No new cross-architecture bitwise equality is promised. Signed RVV
PReLU now applies the slope byte offset; unsigned requantize and floating binary
fallbacks process every VL, including nonmultiple widths beyond VLMAX.

Signed RVV INT8 Add batches narrow equal-shape rectangles on workers with
`vlenb == 128`, the measured profitable vector-width domain. It requires at
least two rows, no row/column broadcast, the existing fixed-point
`0 <= Shift < 32` domain, and `columns <= vlenb`. The arithmetic register groups
hold `2 * vlenb` logical elements, so at least two complete rows fit. Exact-width
row loads and register slides pack both input batches before any output store;
the immutable result is then written by exact-width row stores. Independent
byte pitches, all gap bytes and exact complete-input aliases are preserved.
Batch address arithmetic is checked before use. Other vector widths, wider or
single rows, broadcasts, floating fallback, and a residual singleton retain
the ordinary row loop. No indexed memory access or scratch allocation is used.

Signed quantized Unary uses saturating I32 zero-point addition after integer
conversion. This preserves the final I8 saturation for finite normalized values
that exceed I32, including tiny output scales and nonzero output zero points.
Floating-point zero-point additions retain their existing rounding order.

Quantized unary prepares its LUT at most once per 2D call. Signed RVV Swish
requires precision mode 1 and `vlenb == 128`. It retains the existing table path
for row widths of at least 512; shorter rows may also use the table when the
rectangle contains at least eight ordinary arithmetic vector iterations,
`rows * ceil(columns / vlenb) >= 8`. The implementation compares the equivalent
row threshold by division, without multiplying the extents. This conservative
K3 crossover keeps tiny rectangles on the arithmetic path while amortizing one
table across narrow rows. Other quantized unary table gates retain their
512-column row-width threshold. Lookup registers survive the row loop. Other migrated encoding
preparation also precedes row traversal; parameters dependent on a row scalar
are recalculated when that scalar changes. The config union contract remains
unchanged, including ordinary Swish versus quantized scalar Swish alpha access.

Signed I8-to-I8 quantized Clip specifically uses F32 decode, clamp and reciprocal output scaling,
then nearest-even integer rounding before adding output zero point and saturating:
`sat(RNE(clamp((code-in_zp)*in_scale,min,max)*(1/out_scale))+out_zp)`.
Its scalar 2D implementation follows the existing signed RVV order, including half ties
with odd zero points. Other unary and binary arithmetic is unchanged except for the signed Sigmoid
correction above. Clip uses
the existing Clip ABI and artifacts; U8 keeps its architecture-specific legacy
order, and no additional kernel family is needed.

Per-tensor extension Q uses a f32 reciprocal, rounds the normalized value to
nearest even, then adds the integer zero point and saturates. f16 Q keeps a
f32 scale. This corrects the legacy public Q order, which adds zero point before
rounding and differs at halfway values with odd zero points. Scalar widens the
post-rounding shift/clamp to double; RVV converts to integers before the shift
and uses widened i64 intermediates for i32 output. RVV processes dynamic VL
with independent input/output byte pitches. The six existing Q instances and
ABI are unchanged. Public per-axis Q retains its legacy arithmetic.
DQ uses the existing subtraction/multiply or merged-zero-point vector path.
Each encoding is constant throughout the rectangle, finite and positive, with a
zero point representable by its integer type. Public per-axis Q/DQ remain compatibility APIs. Default calls the extension
for each contiguous encoding-homogeneous segment; F16 scale storage is promoted
to F32 before the call, with no F32/I16 data conversion tensor.

All `spe_quantize_2d` arithmetic variants map a NaN normalized value to the
output zero point before rounding and saturation. Positive and negative infinity
saturate to the output dtype endpoints. This preserves the legacy quantized
LayerNorm contract when Default composes floating normalization with a separate
Q kernel; scalar and RVV apply the same rule before min/max or integer conversion.

Requantize scalar computes `ratio = in_scale / out_scale`,
`merged_zp = out_zp - in_zp * ratio`, clamps `float(in)*ratio + merged_zp`, then
applies `nearbyintf`. Signed RVV preserves the complete legacy four-row fp16 FMA
body and remaining-row f32 body. The same input shape and n/c partition are
required for the compatibility oracle: flattening or comparing against repeated
single-row calls changes the algorithm. fp16 ratio/merged zero point can overflow
even for finite positive f32 encodings; this migration preserves that limitation
and does not promise equality with scalar or separate DQ+Q for every scale.
No new guarantee is made for nonfinite values or undefined float-to-integer casts.

## Example and performance notes

```cpp
// Three WC section rows, each 24 contiguous fp16 channels from a parent C=64.
// Output is compact i8. Offsets/pitches are bytes, scale is f32.
spekernel_ext::scalar::spe_quantize_2d<_spe_fp16_, int8_t>(
    in, 16 * sizeof(_spe_fp16_), 64 * sizeof(_spe_fp16_),
    out, 0, 24, 3, 24, 0.03125f, 0);
```

A rule-compatible WC section needs one public kernel call for multiple rows,
without pack/unpack or tensor scratch. RVV retains contiguous logical-row
loads/stores; eligible signed Add rectangles additionally batch rows through
register slides. No indexed memory access or arbitrary inner stride is introduced. No measured speedup
is claimed here. Public legacy symbols and getters remain available for callers
that have not migrated; their similarly named PReLU-only 2D APIs are distinct.

## Provenance and verification

Arithmetic and private vector helpers were migrated from the MIT-licensed
`thirdparty/spine-kernel` scalar/RVV pointwise families, retaining their copyright
notices. The new sources own the computation; they do not call public 1D kernels
for each row. Legacy functions remain compatibility oracles for unchanged
families. Extension Q uses an independent ONNX oracle for all six instances,
including odd-zero-point halfway values, pitched rows crossing VL boundaries,
and widened i32 shift/saturation.

`spacemit_spekernel_ext_pointwise_2d_unit_test` checks every registered symbol's
actual link address and selector, gapped rows with nonzero offsets, ordered
broadcasting, LUT threshold paths, Q/DQ encoding order, and requantize block
partitions. Source/header/selector agreement and x86 tests are distinct from the
required newly built K3 integration and model checks.
Floating PReLU cases include negative, zero and positive data and use an
independent ordered PReLU reference, so an identity implementation cannot pass
by ignoring the slope. Signed-int8 cases cross the data zero point and use
nonzero data, slope and output zero points.

### RVV s8-to-f32 dequantization row batching

The s8-to-f32 instance can reuse arithmetic across rows when input is compact,
output is strictly pitched, at least two rows remain, and the executing worker's
vector capacity fits at least two whole rows. Capacity is read from `vlenb`:
`VLMAX(e8,m1) = VLEN/8`. This internal execution choice adds no public dtype,
artifact, configuration, scratch allocation or caller layout permission.

A batch contains at most `floor(VLMAX / cols)` rows. It retains the original
signed i8 widening subtraction into i16, f32 conversion and single f32 scale
multiplication. The complete batch remains in an immutable f32 register group;
a separate group extracts each row with `vslidedown` and stores exactly its
logical columns. Shrinking VL to the row width does not discard generated
source lanes above that VL. Every extracted lane is below the generated batch
count, and pitch gaps are untouched.

Dense output, noncompact input, single-row calls and insufficient row capacity
use the existing row implementation. A final singleton row also resumes that
implementation with its normal VL setup. Offsets and both pitches remain bytes;
encoding requirements, caller bounds/alignment and the Q/DQ overlap prohibition
are unchanged. The optimization makes no VLEN- or geometry-specific performance
guarantee; hardware and complete-model performance remain separate release gates.

### Direct INT8 to FP16 dequantization

`spe_dequantize_2d<int8_t,_spe_fp16_>` is registered for scalar/RVV; the
`uint8_t,_spe_fp16_` pair uses scalar on every target. Both retain
the ten-argument byte-pitch API and FP32 scale / int32 zero point. Compute
`(float(x)-float(zp))*scale` in FP32 and narrow once into FP16 output. RVV
performs this narrowing in registers before the 16-bit store, without an FP32
intermediate tensor. Independent input/output row pitches and offsets are
preserved. This enables FP16 DQ without a separate Cast; Default also uses these
instances for per-axis encoding segments. Public compatibility kernels retain
their legacy arithmetic. Hardware validation remains separate.

### Stable scalar Softplus

FP32/FP16 scalar Softplus evaluates `max(x,0) + log1p(exp(-abs(x)))` in double
precision before converting to the output dtype. This avoids exponential
overflow for large finite positive inputs and cancellation in negative tails.
The public and 2D extension paths share this formula and retain existing ABIs;
Softplus has no additional kernel configuration parameters.

### Default bindings

Default resolves Unary/Binary (including INT8), Cast, Q/DQ and Requantize
to these extension functions during dispatch construction. Redispatch retains
the function and updates geometry only. Binary represents row/column broadcast
using input extents, including ordered scalar-left operations. Celu F32/F16
uses the existing scalar formula through explicit 2D instances; RVV targets
fall back to those instances. Binary scheduling coalesces adjacent dimensions
only when both operand mappings and the independent output mapping remain
contiguous or broadcast across the full boundary. Complete tensors and true global scalars use flat worker
spans; partial broadcasts retain their boundaries, and INT8 FP32 bridges limit
spans to their scratch capacity. Unary and per-tensor Q/DQ already use flat
spans for compact storage. Internally pitched Unary/QDQ values use rectangles
with independent pitches, while keeping the largest common contiguous column
width, outer pitch gaps and per-axis encoding-channel boundaries intact. Unary
FP32 bridges decode/scatter rectangles around a flat FP32 call. Requantize keeps
the numerical function at rows=1: multiple pitched rows can be gathered into a
bounded worker-local byte buffer and scattered after the same flat conversion.
The public kernel's four-row FP16 mode is not activated and its ABI is unchanged. Default
whole-graph inputs/outputs remain compact. Internal values require contiguous
final C elements with independent positive, element-aligned, nonoverlapping
outer byte pitches, including padded W when C=1. Redispatch caches those real
layouts and Run uses current data pointers from shared DLTensor descriptors. The descriptor objects
and metadata belong to the region; OperatorItem does not stage or rebind them.
Explicit PIR layout operations handle semantic data movement.

Default stages narrow pitched native binary rectangles with equal input
shapes, up to 32 bytes per logical row on K1 and 128 bytes on K3. Pitched operands
are gathered and pitched results are scattered with memcpy2d. Compact operands
and results participate directly in the flat native call. Staging uses the
worker's shared buffer, which the runtime backs with TCM when available.
Broadcast, INT32, and the INT8 floating bridge retain their existing dispatch.

## Default dynamic quantization consumer

Default DynamicQuantizeLinear uses the F32 division overload of `spe_quantize_2d`
for F32/F16 inputs and I8/U8 outputs. Its separate min/max phase produces the
scalar encodings for each invocation. Input and output row pitches remain independent bytes, and each worker
owns disjoint physical spans. The three outputs and synchronization belong to
the operator; this kernel ABI and its instance inventory are unchanged.
Finite input and a finite positive F32 scale with finite reciprocal are the
consumer's precondition; arbitrary NaN/Inf behavior is outside that contract.

### RSqrt accuracy

The RVV F32/F16 `spe_unary_2d` RSqrt instances evaluate square root and reciprocal
in F32 and narrow only the final F16 output. They do not return the public legacy
seven-bit reciprocal-square-root estimate. Independent input/output byte row
pitches and offsets retain their existing contract; no workspace is required.
The scalar implementation remains the numerical reference.

### Explicit division overload

`scalar` and `rvv` expose eight `spe_quantize_2d<I,O,Division>` instances:
I in {float, _spe_fp16_}, O in {int8_t, uint8_t}, Division in {float, _spe_fp16_}.
The separate four-argument `SelectSpeQuantize2DNs(target,I,O,Division)` checks
this exact set; the old selector and two-type symbols are unchanged. No extra
scratch, alignment, alias permission, row-pitch unit or runtime argument is added.

Operands are cast to Division, quotient is rounded in Division, then integer
RNE precedes zero-point addition and saturation. Half division is not F32
reciprocal multiplication followed directly by integer conversion: half(0.25)
/ half(0.1) becomes half(2.5), hence code 2 at zero point 0. An explicit F32
quotient likewise uses division rather than a rounded reciprocal product. Scale
must be finite and positive after the Division cast; overflowing quotients
saturate to the output endpoints. Old two-type overloads retain their existing
reciprocal-FP32 arithmetic and I16/I32 output instances. Direct Q/DQ overlap
remains prohibited; all offsets and pitches are bytes, and empty rectangles do
not dereference pointers. These overloads are selected by Default, not the
TileCompiler generated ABI. Kernel tests cover all eight instances with unequal
pitches, offsets, tails, non-power-of-two scales, signed ties and saturation;
hardware validation remains separate from registration status.
