# QDQ representation through Stage-2

This interface covers import, frontend fusion, specialization, and constant
preparation before GroupCluster. Executable lowering builds on this contract;
see [QDQ lowering](qdq_lowering.md) for scheduling, kernels, and runtime bindings.

## Ordinary operations and explicit operands

ONNX QuantizeLinear-23's integer `precision` is consumed at import, separately
from PIR's string computation-mode attribute. The independent string
`quantize_dtype="float16"|"float32"` records resolved division precision:
omitted/zero ONNX precision uses scale dtype; an explicit supported override
wins. The source real `compute_dtype` and quantization division dtype need not
match. ONNX19/21 F16 data/scale also resolve to `float16`; their schema
requires the data and scale types to match. Manual IR without an operator
version and older F32-scale graphs retain reciprocal-FP32 arithmetic. BF16/FP64 division is unsupported. ONNX `output_dtype` must agree
with the declared result; DQ23 omitted/zero output dtype also requires agreement
with scale dtype. Result dtype is preserved as PIR DQ `dtype` independently of
scale storage. Integer Q consumes `saturate` without changing integer clipping.

Only Default pointwise bridges and extended normalization currently preserve
explicit division metadata in fused operations. Shared/dense/legacy LayerNorm,
requantization, concat retargeting and Clip epilogue rewrites keep these Q
boundaries explicit. Composite skipping and identity-transport deletion do not
remove them. TileCompiler capability and lowering reject explicit division
rather than emitting its historical reciprocal kernel.

Quantized operations retain their ordinary names. The string attribute
`precision` is `float` by default or `int8`. It describes computation mode;
actual tensor element types remain authoritative (including f16 float operations
and s32 constant preparation). Scale and zero-point dependencies are SSA operands.

| Operation | Fixed operand order |
| --- | --- |
| Conv / MatMul | F, W, Bias, F_scale, F_zp, W_scale, W_zp, Out_scale, Out_zp |
| Add / Subtract / Multiply / Divide | lhs, rhs, lhs_scale, lhs_zp, rhs_scale, rhs_zp, Out_scale, Out_zp |
| Pool (window/global, average/max) | x, x_scale, x_zp, Out_scale, Out_zp |
| LayerNorm (S8 → FP16 → S8) | x, gamma, beta, x_scale, x_zp, Out_scale, Out_zp |
| Swish / HardSwish / GELU / Clip | x, x_scale, x_zp, Out_scale, Out_zp |
| SE (INT8 boundaries, promoted FP16 interior) | F, W0, B0, W1, B1, F_scale, F_zp, Sigmoid_scale, Sigmoid_zp, Out_scale, Out_zp |

Float operations have null quantization operands. Bare MatMul retains a null Bias
slot. Complete QDQ fusion connects inputs to the integer operand of DQ and
replaces the output Q result with the ordinary operation's i8 result. An upstream
Q remains an encoding boundary; a downstream DQ remains a decoding boundary.
Output graph bindings are redirected with uses. An independently observed float
result prevents this rewrite. Output Q/DQ parameter mismatches are not absorbed.

The shared integer MatMul binder requires the RHS integer value to be an
initializer in `TensorDataContext`. It rejects runtime RHS candidates before
weight validation, retaining DQ -> floating MatMul -> Q for TileCompiler.
Default enables `QdqBinding::RuntimeMatmul` in the common frontend's tail, after
the second shape inference and before target specialization. It accepts signed
INT8 payloads on both operands, F32 real-domain Q/DQ, and immutable scalar or
`[1]` per-tensor F32 scales / INT8 zero points, including a nonzero RHS zero
point. Output remains INT8. FP16 real-domain Q/DQ retains its explicit
intermediate rounding; per-channel asymmetric RHS, runtime encodings and
real-output integer MatMul are outside this contract. Ordinary FP32 epilogue
metadata is staged in external forward workspace, never a persistent runtime
weight cache. Initializer-weight MatMul retains its existing INT8 path.

Activations and weights use signed i8 storage. Feature and output parameters are
per tensor; weights may be per tensor or per output channel. Q/DQ boundaries
carry `quantize_type="pertensor"|"perchannel"|"perblock"`. Missing `axis`
denotes per-tensor encoding and never inserts an implicit axis 1. Per-tensor
parameters must be scalar or `[1]`; import removes their irrelevant axis.
Per-channel encoding requires an explicit integer axis and matching parameter
vectors, with negative axes normalized at import. Scalar parameters with an
otherwise unused axis are canonicalized as per-tensor unless an explicit
`quantize_type` selects per-channel encoding. Per-block encoding is recognized
but remains unsupported by the compiler. Fused operations record
`quantize_type_<data-slot>` and `quantize_type_out`; `quant_axis_<data-slot>`
is present only for per-channel operands. Weight zero-points
must all be zero. Scales must be positive, finite f32 values. Weight axes refer
to the logical unpacked weight: Conv/DW axis 0, MatMul [K,N] axis 1, or transposed
[N,K] axis 0.

Swish structure fusion may cross internal QDQ under its documented policy.
Attention core fusion deliberately omits the private score and probability QDQ
pairs under its floating-approximation policy. A single static input Multiply
and its matched private post-scale QDQ may also move into q/k/v_scale; the
pre-scale decoding and final output quantization remain. It does not add an integer Attention mode. See
[Attention fusion](operator_call.md#attention-contract) for the scalar encoding
and shape admission rules. SE may promote its recognized interior to FP16 while preserving its INT8 boundaries.
The transposed-output Attention form also omits validated private pairs on
each side of its single score Multiply and on either side of the proved
probability transpose; score scaling remains after QK. Shared input Split
values and their positional branches remain explicit.
External QDQ bindings remain explicit; shared intermediates and graph outputs
prevent removal of the matched internal boundaries.
A proved channel-major Attention closure may relocate external scalar Q/DQ
through its input/head/restoration layouts without dropping any encoding stage.
Its shared integer V may feed separate decodings for Attention and a positional
branch; each retains its original parameters and dtype. All uses of a moved
value must belong to the proved closure, and raw intermediate graph outputs
block the packed rewrite. Boundary replay keeps original operation positions
where needed for scalar SSA dominance. The resulting packed DQ/Attention/Q
region remains subject to the existing final Attention precision policy.
`IsPerTensorBoundary` and its rewrite callers first require I8 data/zero
point and F32 scale. Other valid Q/DQ types, including FP32-to-UINT8 Q,
are declined by this predicate rather than failing INT8 encoding validation
during pattern matching. Numeric and shape validation still applies to
eligible I8 encodings.

A separate single-path MatMul bias approximation removes private pre-bias QDQ
while preserving the final Add encoding and ordinary INT8 binding. A separate
post-Attention precision pass may fuse MatMul/DQ or MatMul/Split/Add/DQ into a
real-output INT8 matrix, removing private output quantization boundaries; see
[frontend canonicalization](frontend_canonicalization.md#matmul-dequantization-epilogue-fusion).
These permissions do not make arbitrary Q followed by DQ an identity.

GELU uses the existing five-slot unary ABI with signed i8 data, scalar f32
scales and signed i8 zero points. The binder accepts an ordinary FP32 GELU with
`approximate` absent (erf default), `"none"` or `"tanh"`; bool/unknown variants,
extra non-null parameters or unsupported arithmetic attributes remain unfused.
Input/output maps and the approximation attribute are preserved. Floating GELU
normalization pads its four optional quantization operands with null values.
Unary infermeta propagates data shape/dtype from operand zero, including INT8
for a bound operation. No new kernel or execution ABI is introduced.

## Clip quantization

Constant-bound F32 `DQ -> Clip -> Q` uses the five-slot unary encoding above.
Optional bound tensors are resolved before binding; real scalar `min`/`max`
attributes hold the result. Omitted bounds use infinities and reversed bounds
normalize to a constant maximum. Dynamic bounds, NaNs, unsupported encodings
and unsafe conversion ranges retain explicit Q/DQ. Shared input DQs remain
observable. Signed INT8 zero points may be nonzero; admission depends on the
operation's scale and conversion-safety contract. The common guard checks the reachable I8 endpoints
after F32 decode/clamp/reciprocal scaling and safe I32 conversion plus zero-point
addition. Scalar and RVV Clip round to nearest even before adding zero point.

Stage2 activation fusion can fold same-encoding Conv/Clip into Conv's encoded
min/max. It recovers encoding from the unexecuted preparation DAG, including HP,
and composes existing clamps in order. Changed encodings keep a standalone
quantized Clip. This activation support is shared by Default and TileCompiler.

## LayerNorm quantization

The binder admits private FP32 DQ -> LayerNorm -> Q with complete-suffix normalization,
positive rank and static dimensions and one same-shape result. Both gamma and
beta are required FP32 tensors matching the complete suffix, optionally preceded
by singleton dimensions; they remain original SSA values, including runtime
inputs. They are not quantized features or dense bias to fold. The seven-slot
binding uses only x's input encoding and the independent output encoding,
retaining scalar f32 scales/i8 zero points and producing an i8 result.

Axis and finite nonnegative epsilon attributes are preserved exactly. Optional
stash_type must be integer 0/1 for the FP32 interior; other requests, unsupported
attributes or additional statistics results remain
unfused. A shared/exported real LayerNorm result prevents binding; shared input
DQ and exported integer Q results remain valid. Concat producer retargeting is
not enabled for LayerNorm. Floating normalization pads four null encoding slots.

Tile lowers this form to `spekernel_ext::spe_layernorm_quantize_nc<int8_t>` with
`C=product(shape[axis:])`; workers own every normalized suffix axis.
The scalar/RVV kernel dequantizes one row into caller-owned FP16 workspace,
normalizes it with FP32 statistics/affine, then quantizes the rounded FP16
result. Scalar invokes the existing FP16 kernel in place; RVV fuses
DQ/statistics and affine/Q into two passes, retaining ordered reduction and
both FP16 rounding boundaries. External FP32 gamma/beta are converted to FP16
once per call. Workspace is `LayernormQuantizeWorkspaceElements(C)` FP16 elements:
three C-element segments for data, gamma and beta (6*C bytes per worker).
Rows reuse the data segment; allocation and TCM budget share that contract.
This is floating normalization with INT8 boundaries, not integer-only arithmetic.
Execution correctness and performance have not been validated for this addition.

## Explicit DQ real precision

DQ may specify the existing `dtype` DataTypeAttribute as FLOAT16 or FLOAT32,
independently of its f32 scale operand. Absent/UNDEFINED retains the historical
scale-derived result dtype; other explicit dtypes are rejected. Generic Build
and InferMeta share this rule. Q always derives its storage dtype from the zero
point, not an output floating dtype override. Symbolic inference preserves shape.
The final AttentionPrecisionPass uses this contract for closed DQ/Attention/Q
regions after ordinary QDQ fusion, preserving all external integer encodings.
Per-tensor INT8 DQ with FP16 result lowers directly to the extension 2D
FP16-output kernel; specialization retains FP32 DQ plus Cast for other forms.
It changes only real precision; see the [Attention policy](operator_call.md#attention-contract).

## Initializer data and bias folding

Both execution paths use `SpineGraphImporter::Import` to copy immutable
payloads directly from the graph. Overridable defaults remain runtime inputs.
`ImportForAnalysis` accepts partial test data for structural analysis only.
`SpineGraphImportResult::tensor_data` owns names, payloads and SSA binding
order. `RegisterConstant` checks the type and size before creating a block
argument. Generated constants have an empty source name. A present zero-byte
payload differs from absent data. Quantization parameters stay explicit SSA
operands. Runtime shape values live only in a scoped binding during inference.

Constant bias dequantization evaluates `(wide(B) - wide(B_zp)) * B_scale` into
real-domain f32 bytes. A new block argument and initializer binding refer to these
owned bytes. Merely casting integer bias is incorrect. Callers using these
folded initializers must retain the context and bind the appended initializer
values in order. The executable session imports real initializer payloads for
QDQ regions and binds appended constants with session-owned tensor descriptors
pointing into this context. The backend guards signed storage and constant,
typed scale/zero-point operands before claiming Q/DQ nodes.

## Default inplace ConvAdd

Only Default enables this Stage2 rewrite, after specialization/activation and
before init/forward separation. TileCompiler leaves Conv and Add separate.
The executable `pd_op.conv2d_im2col_mmt4d_with_binary` is restricted to static
INT8 NHWC Conv2D, group 1, kernel/stride/dilation 1 and zero padding, followed
by same-shape quantized Add. Either Add input may be Conv. Constant bias or the
canonical zero bias is accepted. No broadcasting, floating Conv, Direct/DW,
expanded Conv, Conv1D/3D or Mul is implied.

Slots 0..8 retain the dense layout above, but bias/column scale are prepared in
real units with normalization `(1,0)`. Slots 9..13 are residual I8 data,
residual F32 scale/I8 zero point, final F32 scale/I8 zero point. `binary_type`
must be `add`. The operation has a side effect: result storage must be the
residual storage. Only a writable internal residual whose old view version has
no later reader or exported observer qualifies. CSE excludes those materialized
roots from both lookup and insertion; DCE preserves effects and current import
port bindings. The final native planner rechecks the overwrite obligation.

The pass recovers raw scales, zero points and bias from typed `col_scale`,
`col_sum` or the two results of one `colsum_colscale_hp`, plus the original
weight-pack producer. It rebuilds affected preparation before prerun executes;
it never divides rounded HP buffers to recover original parameters. Original
Conv output encoding must equal its Add input encoding. Encoded Conv clip bounds
become real pre-Add bounds `(code - conv_zp) * conv_scale`. A post-Add activation
stays after Add. The arithmetic intentionally follows legacy fused ConvAdd:
clip the real Conv result, add decoded residual, then apply the existing final
inplace quantization. Intermediate Conv integer rounding is omitted.

K1/VLEN256 and K3/VLEN1024 select HP480 when HP is enabled, the Conv has
1 to 256 input channels, and every output channel's
`input_scale * weight_scale / final_add_scale` passes the
[HP scale check](#dense-hp-epilogue-contract) for the pointwise Conv's logical K.
The HP blocks are `8x16x8` on K1 and `32x32x16` on K3. When HP is ineligible,
both targets keep Conv and Add fused with the FP32 epilogue (396), using
`8x16x8` on K1 and `16x32x16` on K3.
Weight packing retains NB/KB. The pass checks HP eligibility once, in the final
Add encoding, before preparing the real-domain bias and column scale. The Default
runtime owns the fused buffers and aliases.
Residual/output storage need not be padded to NB: the K3 HP kernel loads only
the logical M/N extent, including N tails, and continues IME2 execution at the
same output address. Packed feature/weight padding is a separate contract.

## Native ConvTranspose

ConvTranspose uses its own prepared nine-slot contract because bias and output
encoding apply after overlap: `x, packed_w, normalized_bias, min, max, scale,
correction, x_zp, y_zp`. INT8 min/max are absent. Scale length is OCg, bias length
is global OC, and correction retains group/tap/N-block axes. It uses public
INT8-to-INT32 NONE matrix, integer col2im and one final quantization. See the
[complete eligibility and arithmetic contract](qdq_lowering.md#native-int8-convtranspose).

## Specialized dense operations

Conv im2col/mmt4d, direct, depthwise, and constant MatMul share nine operands:

```text
f, packed_w, bias, min, max, pad, scale, col_sum, out_zp
```

The last three operands are null for float precision. For ordinary INT8 REQUANT:

```text
col_sum[nc,nb] = -int32(F_zp) * sum_reduction_axes(int32(packed_W))
scale[n]     = F_scale * W_scale[n] / Out_scale
bias[n]      = Bias_real_f32[n] / Out_scale
pad[c]       = F_zp
min, max     = null
```

The explicit fill tensor contains at least `ceil(K/KB)*KB` elements for MMT4D
algorithms, because native missing-row feature packing can read the complete
rounded reduction row. Window gathering consumes its channel prefix. Depthwise
fill contains `ceil(C/NB)*NB` elements, including the last channel block. These
are shared prerun results, not private dispatch padding allocations.


For INT8 Conv1D/2D/3D or constant MatMul with `out_dtype=FLOAT16/FLOAT32`,
frontend slots 7/8 are null and output encoding attributes are absent.

Default's dynamic real-output MatMul keeps the same semantic slots, with
runtime scalar LHS scale and zero point in slots 3/4. Specialization uses
them in forward `pd_op.col_scale` and `pd_op.col_sum`. Their results fill
slots 6/7 of the nine-operand `pd_op.matmul_mmt4d_constant`. Only the RHS
packing and other immutable preparation are hoisted. The existing kernel
epilogue consumes the combined scales and column correction.

The shared frontend orders QDQ processing as `QdqLegalizePass` →
`QdqPropagatePass` → `QdqFusionPass`. Propagation reaches a fixed point before
binding compute precision: it transports DQ through encoding-preserving views,
nearest Resize, MaxPool, Concat and Split, and moves output Q before constant
Clip. Fusion then binds direct boundaries, including actual no-output-Q Conv,
without looking through activation operations. Propagation therefore exposes
Conv's output encoding before binding and preserves integer-output depthwise
specialization. Neither propagation nor binding requires a fully static shape.

`RunPassesFrontendCommon` takes a value-only `FrontendPassOptions`.
The `qdq.fuse` switch enables all explicit fusion passes. With fusion disabled,
independent legalization and propagation still run, and new DQ/Q boundaries
remain explicit. Encoded SE also honors this switch because it binds an
output quantizer during the structural pass. Floating SE remains eligible.
An empty extension set leaves ordinary binding enabled.
The optional tail follows structural optimization and any second inference.

| Policy | Additional behavior |
| --- | --- |
| `qdq.transport_max` | Move a proven per-tensor DQ through Max. Different output encodings require shared requantization cleanup. |
| `qdq.dynamic_matmul` | Legalize scaled MatMulInteger and, when fusion is enabled, bind an existing dynamic activation to an eligible packed MatMul. |
| `QdqBinding::RealConv` | Extend real-output Conv and ConvTranspose binding, preserving real bias and the dynamic activation path. |
| `QdqBinding::RealMatmul` | Admit real-output MatMul, including eligible unpacked weights. Creating a dynamic activation quantizer additionally requires `qdq.dynamic_matmul`. |
| `QdqBinding::RuntimeMatmul` | Bind an unpacked RHS with a proven integer output encoding. |
| `QdqBinding::Reduction` | Bind per-tensor Mean and Sum. |
| `QdqBinding::Normalization` | Bind extended normalization when all auxiliary outputs are private and unused. |
| `QdqBinding::ExtendedPointwise` | Admit the extended pointwise bridge after encoding and precision checks. |

`CreateQdqFusionPass()` owns the ordinary binder and requantization cleanup.
`CreateExtendedQdqFusionPass` only attempts the selected extensions. The two
passes share the same visibility and numeric checks for their common patterns.
The tail runs requested Max transport, then extended binding and shared cleanup
when fusion is enabled, then DCE.

The shared QDQ pass binds `DQ(feature), DQ(weight) -> Conv` only when there is no direct
output-Q consumer. Precision stays `int8`; the real result is FP32 by default
or the explicitly declared FP16 type. Exported/shared DQs remain observable.
The specialized MMT4D result keeps that floating dtype and uses `ADD_BIAS_MINMAXCLIP_DEQUANT` (138):

```text
col_sum[nc,nb] = -int32(F_zp) * sum_reduction_axes(int32(packed_W))
scale[n]      = F_scale * W_scale[n]
bias[n]       = Bias_real_f32[n]
out_zp        = null
```

Preparation reuses ColScale with a unit denominator, keeps bias in real units,
and retains the original signed-byte packing/padding. Only the DEQUANT
algorithm admits a missing output zero point; integer REQUANT remains unchanged.
Real-output INT8 Conv uses MMT4D, or the migrated legacy Direct cases: K1
3x3 Direct2D S1/S2 and K3 Direct1D KW3/7/11 S1 D1/3/5 produce FP32.
Direct FP16 output remains unsupported; DW/Expand still use integer-output
artifacts. All Direct cases keep FP32 bias/scale and ordinary epilogues. Output type participates in blocking before packing: K3 uses
m16n32k16 for both real outputs. K1 retains m8n16k8 with IME1 FP16/FP32
DEQUANT and matching scalar references. FP16 narrows once after FP32 scale,
bias and clipping. No wide scalar fallback is substituted.
Floating DQ values need not be materialized before integer accumulation; FP16
intermediate rounding is therefore not claimed bitwise equivalent for arbitrary
scales. Bias and scale preparation remain FP32 even for FP16 output.

For ordinary REQUANT, `out_zp` remains separate: the eventual epilogue rounds the normalized real
result before adding the output zero-point. Moving it into bias changes ties to
even (for example, round_even(0.5)+3 differs from round_even(3.5)).
The output quantization range may already encode a Relu/Clip, but exported
constant bounds remain explicit until activation fusion proves the same-encoding
fold. INT8 Conv then uses the shared min/max slots in output-code space; floating
Conv uses real-domain bounds. Unencoded activation attributes remain unsupported.

For ordinary REQUANT, `out_zp` is a scalar loaded directly into the epilogue field. It is excluded
from TCM prepare candidates and capacity accounting, as are scalar float
epilogue bounds. Bias, scale, and ColSum retain their channel-vector preparation.

`pd_op.col_sum(packed_W, F_zp) {weight_format}` directly computes the signed
input zero-point correction. It consumes i8 packed weight and a scalar/per-tensor
i8 feature zero-point; its result is s32[nc,nb]. The same packed weight value
feeds both ColSum and the specialized compute operation. When `F_zp` is a
runtime dynamic scalar (e.g., from `pd_op.dynamic_quantize_linear`), specialization
emits a constant `pd_op.col_sum(packed_W, +1)` that `PrepackHoistPass` hoists
into `pd_op.module_init` to compute `-sum(packed_W)` once, followed by runtime
`pd_op.cast(F_zp -> i32)` (deduplicated by CSE across shared producers) and
`pd_op.multiply(-sum(packed_W), i32(F_zp))`.

| weight_format | Packed input | Reduced axes | Output |
| --- | --- | --- | --- |
| nc_kc_nb_kb | [nc,kc,nb,kb] | kc,kb | [nc,nb] |
| nc_kc_kb_nb | [nc,kc,kb,nb] | kc,kb | [nc,nb] |
| nc_kc_kh_kw_nb_kb | [nc,kc,kh,kw,nb,kb] | kc,kh,kw,kb | [nc,nb] |
| nc_kh_kw_nb | [nc,kh,kw,nb] | kh,kw | [nc,nb] |

Conv im2col and MatMul share the first layout, or the second when perm_inner is
true. Direct and depthwise use the third and fourth. MatMul transpose flags
apply when packing logical weight; ColSum reads only the resulting physical
layout. Invalid formats/ranks/dtypes are rejected rather than inferred by rank.

ColSum widens before negation and multiplication. Specialization validates s32
representability using the original initializer with wider sums before emitting
its packed preparation DAG. Zero-filled reduction tails contribute nothing;
zero-filled output-channel tails yield zero compensation. Different feature
zero-points may share the weight pack but have distinct ColSum operations.
There is no separate cast/subtract/multiply correction chain.

Scale and bias retain logical [N] (or scalar where supported), while correction
is blocked [nc,nb]. Lowering indexes those parameters by logical channel
and pads the packed tail; reshaping [N] to [nc,nb] is invalid when N is not a
multiple of nb. Ordinary binary builders use broadcast shape inference so
per-channel scale preparation retains [N] before init hoist.

Existing weight pack operations are reused. Conv algorithm selection queries
`target_capabilities`: Direct selects the complete legacy rank/target/input and
output dtype/geometry/group contract described in [op_strategy.md](op_strategy.md#pd_opconv2d_direct).
K1 INT8 uses m8n16k8; K3 floating Direct2D uses m16n32k8 and integer Direct uses
m16n32k16. Missing output/epilogue artifacts retain MMT4D. Specialization
retains the disable override and minimum TCM residency check using the actual
element byte width. Unsupported Direct candidates use im2col/mmt4d; depthwise
retains its separate geometry rule. The selected block governs weight packing and executable kernel dispatch. Prepacked MatMul requires a constant RHS,
unit Gemm alpha/beta and either no bias or a logical N-vector bias. TileCompiler
requires transA=false for this path. Default also allows a transposed LHS,
preserving `transA` through activation fusion. Other Gemm C shapes retain the
generic operation.

### Dense HP epilogue contract

`DecideInnerTileMMT4D` returns blocking and `InnerTile.hp_epilogue` as one
decision. Convolution MMT4D variants and constant MatMul consume it for packing and parameter preparation;
`OpSpecializationPass` materializes the complete epilogue mask without
overriding the tile or reselecting HP. The decision selects `HP_ADD_BIAS | MinMaxClip` for IME2 (VLEN=1024),
INT8/FP16 input, and original input channels in [1, 256]. INT8 additionally
requires a constant-scale numerical proof: every F32 `Ws*Is/Os` must lie in
`[2^-8, max_binary16/(127*127*K)]`, inclusive. `K` is the original filter's
per-group `IC*KH*KW`, before packing/alignment/expansion. The shared internal
`spacemit::utils::IsInt8HpRequantScaleSafe` policy is also used by Default dense initialization;
the lower bound is its precision policy, not the binary16 minimum-normal limit.
Specialization reads the existing quantization context and supplies the proof
to the atomic decision; one unsafe channel or unavailable proof selects ordinary
precision and MB16. Unknown/runtime encodings still fail the existing constant
parameter validation rather than gaining new runtime support. Other convolutions
use `ADD_BIAS | MinMaxClip`. Expanded convolution uses the channel count and
logical reduction geometry before expansion. Quantized HP adds `HP_REQUANT` (224), while ordinary quantized Conv
adds `REQUANT` (140). Direct and depthwise retain ordinary bias. All four Conv
lowerings copy the attribute to `spe.epilogue_type` without reselecting it.

Constant-RHS INT8 requant MatMul uses the same scale proof and HP parameter
preparation. Its logical K and N come from the original rank-two RHS, respecting
`transB`; the Conv-only IC limit does not apply. The proof requires an initializer
RHS and INT8 output before reading output encodings. Missing bias is materialized
as an FP32 zero vector of logical N before HP preparation. One unsafe scale or an
unavailable proof retains ordinary requantization. Floating MatMul, runtime RHS,
and FP16/FP32 DEQUANT output do not select HP.

For requantization, the INT8 MMT4D artifact selector admits precisely
`m16n32k16`/140 and `m32n32k16`/224. DEQUANT retains `m16n32k16`/138. `DecideInnerTileMMT4D` selects the matching M block;
INT8 HP uses m32, while FP16 HP retains `m16n32k8`/192. The IME2 artifacts retain
both quantized instances and expanded fused packs with m16/m32 and k16 for
3x4, 6x8 and 7x8 kernels, stride 2 and dilation 1. The HP block and mask follow
existing kernel instances; `m32n32k8` and HP with ordinary `REQUANT` (196) are
not introduced. Codegen forwards the recorded block and epilogue unchanged.
`kernel_abi.cc::EpilogueToken` maps 192 to
`EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP` and 224 to
`EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT`; the generated source includes
the kernel header defining both tokens. Artifact selection and template-token
emission must both support an epilogue for model compilation to succeed.

INT8 HP uses `pd_op.colsum_colscale_hp`, lowered to the extension kernel
`spe_colsum_colscale_hp<int8_t, _spe_fp16_>`. It computes logical
per-output-channel vectors from packed weights:

```text
correction = float32(-input_zp * sum(packed_weight_channel))
scale_f32  = (input_scale * weight_scale) / output_scale
bias_f32   = bias_real / output_scale  // zero if bias is absent
bias_hp    = half((correction * scale_f32 + bias_f32) + float32(output_zp))
scale_hp   = half(scale_f32)
```

The separate correction and output-zero-point operands are null for HP. The
schema requires half bias/scale, and lowering never applies compensation a
second time. The kernel produces both vectors in one call; group-local N tails
are omitted from its logical outputs. Constant preparation is hoisted to module
initialization, whose output allocation and exports cover every result. With a
runtime bias, the same operation executes once per invocation as a whole-vector
preparation. No additional host initializer is registered, and the existing
`impl_tile_compiler` initializer binding lifecycle remains unchanged.

FP16 HP uses half bias and `spe_epilogue_params_t<_spe_fp16_>`. INT8 HP uses
half bias/scale payloads in the existing `spe_epilogue_params_t<float>` container;
codegen converts only the pointer fields after typed address arithmetic. Bias
and scale strides, tail staging and schedule budgets use their actual two-byte
storage width. Grouped convolution slices logical bias/scale per group and
pads each group's tail separately.

HP follows the existing kernel's half arithmetic and folds output zero point
before rounding; it is not bitwise equivalent to ordinary F32 REQUANT. This
arithmetic also applies to eligible constant MatMul. Direct and depthwise keep
their existing parameter preparation and arithmetic.

## Quantized SE eligibility and fp16 interior

Shared frontend SE fusion deliberately promotes the matched interior to FP16.
Matching activation Q/DQ pairs inside GAP/FC/activation/FC/activation are bypassed;
this is a composite precision policy, not an identity claim for arbitrary QDQ.
Default and TileCompiler consume the same eleven-operand contract. Partial,
unknown or mismatched boundary encodings retain the original chain. Externally
observed internal results and extra consumers retain their original producers.
The final real Multiply must have a sole output Quantize and no real observer.

An omitted first activation may be recovered as ReLU only when the direct,
matching per-tensor signed INT8 QDQ between the FCs has zero point -128 and
a known finite positive scale: its decoded lower bound is exactly zero.
Other encodings do not imply ReLU. The interior promotion drops its rounding
and upper saturation, while retaining this zero lower bound; no node names
or model identities participate in the decision.


SE has eleven operands. F and the result are i8; W0 and W1 are owned fp16
initializer values before specialization. Each source i8 weight DQ is evaluated
with its original scale/zero-point and logical channel axis, then rounded to
finite fp16 values. Both weight folds and real-domain f32 bias folds are validated before any
new initializer is registered. The weight scales and zero-points disappear from
the fused interface after folding. Bias initially retains its real-domain f32 contract; specialization inserts fp16 casts, hoisted to init for constant biases.

F_scale/F_zp describe both the global-pool input and the feature branch of the
final Multiply. Sigmoid_scale/Sigmoid_zp come from the sigmoid output Q/DQ and
describe its encoded gate branch. Out_scale/Out_zp describe the final result.
The three encodings may differ and remain explicit SSA operands. Missing or
inconsistent gate Q/DQ does not qualify for the int8 SE rewrite.

The internal flow is:

```text
F:i8 -> global average pool/dequant -> fp16
     -> MV(W0:fp16) -> fp16 -> Activation0 -> fp16
     -> MV(W1:fp16) -> fp16 -> Activation1 -> fp16
     -> quant(Sigmoid_scale, Sigmoid_zp) -> gate:i8
Multiply(F:i8, gate:i8; both encodings, Out_scale, Out_zp) -> i8
```

The final operation is Multiply (channel gating). Int8 SE
specialization packs the two folded fp16 weights using the existing mmt4d pack
operations, which are hoisted into init. Stage-2 stops after preparation; the
executable SE lower implements the above flow with explicit fp16 scratch and an
i8 gate buffer. Existing float SE behavior is preserved.

## Pooling and shape transport

Import selects `pd_op.pool2d_avg` or `pd_op.pool2d_max` directly. Window pools
retain six operand slots through import, QDQ binding and Stage2 preparation:

```text
x, pad, x_scale, x_zp, Out_scale, Out_zp
```

Global average/max import directly as `pd_op.poolnd_global_avg` or
`pd_op.poolnd_global_max`, with five fixed operands (no pad). Imported pad and
encoding slots are null; QDQ binds the four encoding slots and Stage2 adds
block attributes and local pad preparation. No generic Pool operation or
`pool_type`/`global_pooling` flag is used to recover the ONNX kind. AveragePool
input/output encodings may differ; its lower performs the output encoding.
MaxPool preserves the input encoding: fusion moves DQ after an i8 window/global
max and binds identical input/output parameters on the pool. A matching output
Q is removed after the identity check; a different output encoding is a real
requantization and becomes one `pd_op.requantize_linear` (a single
`spe_requantize_2d` lowering) unless the moved DQ's f32 result is exported.
Specialization rejects an int8 max with different input/output encodings. MaxPool lower emits only the comparison kernel.
Average padding represents real zero using the input zero-point; max padding
uses the minimum i8 value. Window geometry and `count_include_pad` remain
explicit attributes. The existing ceil-mode and average-dilation restrictions
remain in force. Float pool keeps null quantization operands. Pool `kernel_size`
is a static integer-array attribute, not an additional tensor operand.

Reshape, Flatten, Squeeze, Unsqueeze, Transpose, Slice, and Gather preserve the integer payload. They keep
their original operands, including shape/axes tensors, and have no `precision`
attribute. Input/output value types express i8 storage; quantization parameters
remain on the adjacent Q/DQ boundaries. The rewrite
moves input DQ after the integer view, retaining real-domain users and outputs.
When a runtime Reshape has no static shape attribute, inference preserves the
imported result type instead of treating the missing attribute as a scalar shape.
Symbolic inference reads static shape/axes attributes or materialized integer
arrays; unavailable runtime values retain declared dimensions with fresh symbols
for unknown extents. Squeeze/Unsqueeze preserve surviving input dimension symbols.
It supports per-tensor activation encoding; it does not infer a new per-channel
axis across shape changes or permutations. Per-tensor Transpose moves the same
scale/zero-point through the permutation without adding a precision attribute;
per-channel/per-block Transpose retains its explicit Q/DQ boundaries.
Slice and Gather select existing values without arithmetic. Only their data
operand zero changes to i8; all integer shape/index operands, attributes and
result dimensions remain unchanged, including Gather index operand one. Float
controls do not match. Repeated local transport handles arbitrary compositions
of these admitted operations, retaining each encoding boundary that cannot be
proved redundant. A rank-changing transport canonicalizes the moved scalar DQ
to explicit per-tensor encoding without axis/quant_axis and clears stale shape
caches; it keeps exactly the original scale and zero point. Existing Gather
execution still has its scalar-index/rank/stride restrictions. This frontend
rule adds no GatherND, Tile, padding/fill or arithmetic capability.

A nearest Resize joins that set: every output element is one input element
copied unchanged, so the i8 payload needs no quantization parameters of its own
and no `precision` attribute. The sampling geometry (`out_shape`, `mode`,
`coordinate_transformation_mode`, `nearest_mode`, `data_format`) stays on the
operator; only the element type of the operand and the result changes. A matching
output Q is removed after the same identity check, so the exported image may stay
native i8. Linear interpolation does not qualify: it blends neighbouring codes,
and its integer result is a separate rounding of the f32 result rather than a
relocation of one element, so both boundaries and the f32 result must survive.

An output Q is removed only when its scale/zero-point match the transported
encoding and an f32 roundtrip check over all i8 values proves identity. Different
encodings keep a real requantization, which the same pass then fuses into one
`pd_op.requantize_linear` over the integer bytes. The moved DQ lets downstream ordinary operators
bind the view's integer result even when no intermediate Q was present. Shared
input DQ users and independently observed floating view results remain valid.

## Lowering stages and IR dumps

`TileCompilerLowerWithMetadata` uses the following stage boundaries. A non-empty
`TileCompilerOption::dump_ir_prefix` enables all three snapshots with that prefix;
an empty prefix disables these dumps.

| Stage | Boundary | Dump suffix |
| --- | --- | --- |
| 2 | Target-dependent row normalization, specialization, epilogue fusion, CSE, initializer copy/hoist, and verification | `_2_pir.txt` |
| 3 | Axis-role analysis and `RunGroupCluster`, with `pd_op.parallel_dispatch` regions | `_3_pir.txt` |
| 4 | Group lowering, region composition, and `ir::Module::Builder::Build()` | `_4_ir.txt` |

Stage 4 contains CINN IR for the complete built module, including its forward
function and the init function when present. It is no longer PIR. These stage
numbers replace the former 5/6/7 numbering; this document retains its historical
filename so existing links remain valid.

## Target-dependent constant-matmul rows

The frontend restores the natural logical rank of floating constant MatMul.
At the start of Stage2, before specialization, the CINN row pass may flatten
FP16/FP32 generic MatMul with a shared constant RHS and a non-singleton batch.
It uses the same target M microblock selector as specialization and requires a
strict reduction in padded blocks: `B*ceil(M/mb) > ceil(B*M/mb)`. Aligned rows,
an effective batch of one and tails with no net block reduction keep their
natural rank. External shapes, parameter bindings and private Relu/scalar-Clip
chains are preserved. Quantized MatMul remains unchanged. A restoring reshape
retains the original matrix result's logical batch/spatial/channel signature;
this is not a storage or alias declaration. See
[the row normalization contract](loop_schedule.md#shared-constant-matmul-rows).

## Constant preparation and the stopping point

`RunPassesTargetSpecialization(imported, target, options)` is the shared
pre-grouping entry. `TargetSpecializationOptions` carries dump prefix, HP
epilogue policy, inplace ConvAdd enablement, and the Default consumer flag.
The TileCompilerOption overload only adapts those arguments. The shared order
is target-dependent row normalization, specialization, epilogue fusion,
optional inplace ConvAdd, DCE, CSE, initializer copy, and preparation hoist,
then SSA dominance, init yield types/arity, and external-output checks.
The dump follows these checks. Default enables inplace ConvAdd and its consumer
capabilities; TileCompiler leaves both disabled. The full lowering driver
calls the adapter before grouping.

Hoist recognizes a bounded pure set (pack, copy, cast, `pd_op.assign_value`, col_sum,
and ordinary add/subtract/multiply/divide). Every non-null operand must be in
the constant closure seeded by initializer bindings. Runtime block arguments do
not qualify merely because they have no defining operation. Weight copy uses
the same closure to avoid inserting copies into each preparation edge.

Operations move into module_init in dependency order. Internal uses continue to
refer to producers in that region; only results observed by the main graph or
external outputs are yielded. Result i corresponds to yield operand i, not body
operation i. This avoids init self-dependencies and unused intermediate exports.
Hoisting means init-time evaluation, distinct from compile-time bias folding.
The new preparation DAG is verified at PIR level; its int8 init lowering remains
outside this stage's scope.

See [executable QDQ lowering](qdq_lowering.md) for the execution contract.

## Constant Clip QDQ propagation

`QdqPropagatePass` rewrites `x -> Clip -> Q_y` as
`x -> Q_y -> DQ_y -> Clip -> Q_y`, independently of the producer type. It requires
constant scalar bounds, signed INT8 per-tensor output storage, readable FP32
scale/INT8 zero point, FP32 real arithmetic, and a complete INT8-domain proof
that `Q_y(DQ_y(code)) == code`. Clip's reachable conversion must also be safe.
Monotonic quantization then preserves the clipped output codes, including
nonzero zero points and rounding at bounds.

An existing input DQ is an encoding barrier and remains unchanged. Dynamic
bounds, unsupported schemas or unprovable round trips retain explicit real
computation. Only the consuming Q edge receives a cloned Clip; float fanout
and graph outputs retain the original Clip. New operations are inserted before
that Q, after its encoding definitions, so late-defined constants remain valid
SSA. The new input DQ prevents repeated insertion.

For a private `DQ(feature), DQ(weight) -> Conv -> Clip -> Q`, this exposes an
ordinary direct Conv output Q. The binder independently fuses Conv and Clip;
the target specialization activation pass can then merge the encoded bounds
into the Conv epilogue. No Conv-specific activation peeking or new kernel ABI
is needed. Bounds use the output scale/zero point, never zero point alone.

Frontend row-view (including private Split/Add branches) and floating
Split-column-bias normalization precede specialization;
see [frontend_canonicalization.md](frontend_canonicalization.md) for guards, pass
order and the FP16 bias-fusion rounding contract. Direct row-view normalization
also admits constant INT8 MatMul with unchanged per-tensor input/output maps.
For private Split/column-Add/restoring-view chains, the shared F32 pointwise
binder's `compute_dtype="float32"` is validated and retained by row normalization;
omitted metadata denotes the same historical F32 computation. Each Add keeps
its operand order and all six independent encoding operands. Unsupported or
unknown semantic metadata blocks this rewrite. This is separate from the
unchanged floating-only target row pass and the Default F16 pointwise bridge.
The separately authorized single-path QDQ bias fold runs before integer binding;
the later MatMul dequantization pass additionally folds complete private
Split/Add/DQ branches into a real-output matrix. It does not merge integer
output maps.

Constant-fed Concat is part of the preparation closure. In particular, frontend
Split-bias fusion emits Concat -> optional f32 Cast rather than a new folded
initializer. Prepack moves that DAG into `module_init`; init lowering materializes
all concat sections into owned storage, with element-based offsets and no
forward concat work for that closure. Real-output INT8 MatMul fusion likewise
emits bias DQ -> Concat -> optional FP32 Add into this closure, without creating
a combined initializer in the fusion pass. Runtime-fed Concat is not hoisted.

Nearest payload transport applies to the dimension-specific `pd_op.resize1d`,
`pd_op.resize2d` and `pd_op.resize3d` operations. Default executes all three;
TileCompiler admission and lowering remain 2D only. Linear interpolation keeps
its explicit real-domain boundaries in every dimension.

### Default pointwise source precision

Default-scoped unary/binary QDQ binding records `compute_dtype="float16"` or
`"float32"` on the fused operation; omitted metadata denotes float32 for existing
IR. All decoded inputs and the real result must share that source dtype. Signed
INT8 boundaries require immutable per-tensor scale/zero-point values. F16 scales
are promoted exactly into owned F32 initializers only after all boundary,
attribute and observability checks pass. Existing observed DQ operations retain
their original parameters. Fused encoding operands retain the F32/I8 ABI.

The Default F16 bridge executes INT8 DQ to F16, the existing F16 operation, then
F16 Q to INT8, preserving both floating storage-rounding boundaries. It does not
select a native integer kernel that bypasses those roundings. Its two/three
worker scratch rectangles use two-byte elements; F32 bridge rectangles retain
four-byte elements. Input/output byte pitches and broadcasting remain independent
of compact scratch pitches. Kernel selection occurs once at construction;
redispatch only schedules geometry/workspace. TileCompiler pointwise admission
remains its existing F32 subset and is not broadened by this Default policy.

Explicit quantization division always disables native integer pointwise shortcuts,
even for an F32 source operation. The bridge selects the three-type
`spe_quantize_2d<Input,Output,Division>` at construction; F16 division rounds both
operands and the quotient to half before integer RNE. F32 division uses division,
not reciprocal multiplication. Source computation storage and division precision
are independent and both survive the binder's F16-scale-to-F32 ABI promotion.
