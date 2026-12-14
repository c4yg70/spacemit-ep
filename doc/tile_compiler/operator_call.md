# Whole operator 调用

TileCompiler 在同一执行区域内支持普通 tile kernel 和独立 whole operator。
后者由 `framework/operator_call.{h,cc}` 的 `OperatorCallSpec` 注册，当前有
`pd_op.attention`、`pd_op.swin_attention`、`pd_op.rotary_embedding`、`pd_op.grid_sample`、`pd_op.yolo_decode` 与 `pd_op.permute_expand_single_axis`。它不经过 `LowerOpMulti`
或 SPE kernel selector；新增复杂算子时分别注册其 PIR 校验和 operator 实现，
不能仅凭名字绕过存储及调用契约。

算子的**参数走属性字符串，不走另一条入口**：lowering 把该 op 的属性按 key 排序序列化成
`key=value;...`（finite float32 / int64 / bool / string / int64 array；`spine.*` execution-plan attributes are compiler-owned and excluded），以
`spine.operator_attributes` 形式挂在调用上，EmitC 原样渲染成字符串字面量，Prepare 的
最后一个参数收它并在**每个 region 编译一次**时解析。描述符结构与 Forward 签名因此对
所有取值保持同一份，分叉只发生在 Prepare 内部；`data_format` 的 NCW/NWC 就是这么传的。
`ValidateOperatorCall` 校验这条字符串存在且形态正确，`ValidateWholeOperator` 仍按 PIR
属性做编译期校验，两边都不允许手写 PIR 绕过。

## 逐点调用边界

逐点语义由 `src/core/pointwise_ops.h` 记录。轴角色、Tile 的逐元素 lowering、
Default 的注册和量化融合各自读取对应的候选范围。`Binary2DCall` 按
`KernelAbi` 中的调用族校验逻辑、位运算和普通二元调用的 13 个读参数，
以及量化二元调用的 19 个读参数。写入张量和字节偏移必须与目标地址匹配。
编译器中的地址保留为 IR 表达式，Default 的宿主视图独立转换为相同的字节单位。

## GridSample

`pd_op.grid_sample` shares its sampling implementation in
`src/contrib_ops/grid_sample.cc` between Default and EPC. EPC passes two
inputs and one output through `GridSamplePrepare` and `GridSampleForward`.
Default keeps the prepared sampling metadata in its dispatch and calls the same
worker routine with the currently bound buffers. X and Y follow `data_format`
(NCHW or NHWC), while the
grid has shape `[N,Hout,Wout,2]` with x before y. X and grid can each be FP16
or FP32. Y preserves X's dtype and channel count.

Each worker owns a disjoint range of output pixels across batches. It reads
the grid once per pixel and applies the same coordinates to all channels.
Bilinear interpolation accumulates in FP32 with zero padding. Nearest rounds
halfway positions to the even integer. Each tensor uses its own element
strides, including pitched outputs with disjoint elements. The four taps fit on
the worker stack, so Default requests zero bytes from the executor's shared workspace.

## Attention contract

`pd_op.attention(Q, K, V, q_num_heads, q_scale=1.0, k_scale=1.0, v_scale=1.0, qk_scale=1.0, kv_num_heads)` is a three-input,
one-output whole operator implemented by `src/contrib_ops/attention.cc`.
All tensors have static positive dimensions, the same rank and dtype (`float32`
or `float16`), and equal batch/sequence/head counts. Q and K have equal shapes
and head width `Dq`; V has independent head width `Dv`. Rank three uses
`[B,S,H*Dq]` for Q/K and `[B,S,H*Dv]` for V/output; rank four uses
`[B,H,S,Dq]` and `[B,H,S,Dv]`. `H=q_num_heads` is a required positive integer.
The optional `kv_num_heads` defaults to `q_num_heads` when omitted; an explicit
value must be a positive integer equal to `q_num_heads`. Unequal Q/KV head
counts (GQA/MQA) are not supported. The original five positional attribute
slots retain their order, with `kv_num_heads` appended;
both packed feature widths must be divisible by H. Output shape equals V and
keeps the input layout. Unequal sequence lengths, grouped query heads, causal attention,
dropout and execution of internal QDQ are outside this contract. The unmasked ABI retains exactly three descriptors; the masked form carries a fourth descriptor.

The frontend and runtime additionally accept `pd_op.attention(Q,K,V,attention_mask,...)`
with exactly four non-null operands. Omitting the optional mask means exactly
three operands; an explicit null fourth slot is invalid. A mask requires
rank-four Q/K/V and has the same floating dtype, static positive dimensions
(or scalar rank zero), and rank at most four. Right-aligned broadcasting must
produce exactly the score shape `[B,H,S,S]`; it cannot expand it. Boolean masks
and implicit casts are unsupported. Output remains V shape and Q dtype.

`pd_op.swin_attention(Q,K,V,attention_mask,shift_mask,...)` is an independently registered
rank-four whole operation with five required non-null operands. It shares Attention's
head/scale attributes and validates both masks independently against the same
score shape. After QK scaling, ordinary Attention performs
`scores = T(scores + attention_mask)`. SwinAttention performs
`scores = T(scores + attention_mask)` followed by
`scores = T(scores + shift_mask)`, then Softmax/PV. Each addition rounds in T;
the masks are never combined. These are general ordered-addition rules,
independent of model name or window dimensions.

AttentionPrepare/AttentionForward accept three or four actual input descriptors;
SwinAttentionPrepare/SwinAttentionForward require five. The public wrappers share
`attention_impl.cc` validation and computation, with a POD prepared context owned
by the existing runtime allocation/teardown contract. There is no new Destroy
entry point. `OperatorCallSpec` records minimum/maximum arity; admission, captured
reads, descriptor arrays and call counts must agree on the actual 3/4/5 inputs.
Stage 2 validates whole-operator contracts before mutating the program.

Masks use signed byte strides and logical-zero bases, including negative strides,
zero-stride broadcast and scalar descriptors with null shape/stride metadata.
Prepare checks broadcast and representable byte spans and copies mask metadata;
Forward rejects any changed metadata. Packed and reference paths apply each
same-dtype mask addition separately after scaled QK, including the allocation-free
reference path. Packed execution uses the registered elementwise ADD kernel for
aligned mask rows with contiguous key elements when the kernel matches the score
storage type. Adjacent query rows share one call when their mask data is also
contiguous. Other key strides and unaligned masks use byte-safe element loads.
Workers partition complete query rows; masks remain shared reads.
Packed/reference Softmax retains its existing tolerance-based numerical contract,
not a claim of bitwise equality.

Each scale is an optional finite FP32 attribute with default `1.0`; no implicit
`1/sqrt(D)` is applied. Legacy `scale` and `scale_stage` keys are rejected.
Execution converts each scalar independently to the tensor dtype T, including
FP16 underflow/overflow, before multiplying:

```text
Q' = T(Q * T(q_scale))
K' = T(K * T(k_scale))
V' = T(V * T(v_scale))
scores = T(float_accumulate(Q' @ K'^T))
scores = T(scores * T(qk_scale))
P = T(softmax(scores))
Y = T(float_accumulate(P @ V'))
```

Softmax reduces over the complete key sequence in FP32. Scaling stages are not
combined or moved across rounding boundaries; accumulation order can differ
across kernels. Both the packed and scalar fallback paths obey these boundaries.
Float attributes use the classic locale and `max_digits10` serialization so that
the runtime receives the exact FP32 value, including subnormals.

The transposed-core matcher also recognizes a complete channel-major layout
closure rooted at `[B,spatial...,H*(2*Dq+Dv)]`. It proves the channel-first
transpose, `[B,H,2*Dq+Dv,S]` reshape, per-head Q/K/V Split, and every V/PV
restoration back to channel-last. Retained scalar pointwise/QDQ stages may
separate the input transpose, head reshape and Split; surround Q's head
transpose; and occur before or after each output/head-merge reshape. The
rewrite reconstructs a last-axis Split of `[B,S,H,2*Dq+Dv]` and packed Attention
inputs/output, removing the attention and shared-V branch's external transposes.

Every Q/DQ encoding is validated independently and replayed in order with its
original parameter SSA values, attributes and result dtype. Different Q/DQ
scales or zero points are not identities. V's entire use closure is proved:
a shared integer Q may feed distinct DQs for Attention and a positional branch,
and each branch retains its own decoding. Other than the exact PV operand,
every branch must end in a complete proved channel-last restoration. Such
terminals may be shared/exported; observed intermediate layouts, unknown users,
unsupported boundaries and conflicting explicit roles retain the headed fallback.
The ordinary private-chain matchers and their priority are unchanged.

Raw packed views are created before the old Split to dominate early V consumers.
V/PV pointwise stages are replayed before their original operations, preserving
non-data operand dominance even when scalar producers follow Split. Reshapes
use their actual input dtype; Attention still receives only its validated
floating tensors. The existing final precision pass may recognize the newly
exposed closed DQ/Attention/Q region and apply its documented FP16 policy.
Noncontiguous Split sections may still require compact storage copies; this
rewrite does not promise zero-copy execution or change internal QDQ policy.

`AttentionFusionPass` runs after LayerNorm fusion and before QDQ legalization.
Softmax must normalize the last score dimension. The matchers accept an omitted
axis or an Int32/Int64 axis of `-1` or `rank - 1`.
The pass recognizes a private `QK MatMul -> Q -> DQ -> Softmax -> Q -> DQ -> PV MatMul`
core under an explicit floating-approximation policy: the two internal QDQ
rounding/saturation boundaries are omitted. This is not an identity rewrite or
a claim of numerical equivalence to the quantized graph. Both pairs must have
matching static per-tensor FP32 scales and signed INT8 zero points, positive
finite scales, preserved shapes/dtypes, and no shared or graph-output intermediate.
Unsupported encodings remain unfused. External encoding boundaries stay explicit
except for the authorized input-scale approximation below; no implicit FP16
conversion is introduced. When the head split/merge
layout is proved, the pass prefers packed `[B,S,H*D]` and absorbs the actual
reshape/transposes. Ordered scalar pointwise boundary chains commute through
these bijective layouts and are replayed on packed tensors in their original
order; PV output Q/DQ follows packed Attention.
Boundaries between a split reshape and its head transpose, or between a merge
transpose and its reshape, are preserved in the same ordered replay as well.
Their original parameter values, scalar producers, dtypes and division operand
order are retained unless a single static Multiply is absorbed into the
corresponding q_scale/k_scale/v_scale attribute. Its scalar initializer or
constant scalar DQ is evaluated in the original dtype (including f16 rounding)
and must yield a finite value. Only complete matching private post-Multiply
Q/DQ pairs are omitted under this explicit approximation; pre-Multiply decoding
retains its original encoding. Multiple arithmetic stages, division, unknown
scalars and unmatched Q/DQ are replayed rather than collapsed. This does not
claim equivalence to the discarded quantized rounding/saturation.
Relocation validates external Q and DQ independently, allowing distinct
encodings without treating them as identities. Parameters must be scalar
per-tensor encodings; arithmetic scalar broadcasting and retained axis attributes
must remain valid at packed rank three. Shared or graph-output layout/boundary
intermediates prevent this larger fusion. Projection and bias remain outside.

Without a proved packed closure, rank-three batched cores `[H,S,D]` fall back to headed
`[1,H,S,D]`, with K transposed from `[H,D,S]`, and the result is reshaped back.
These adapters do not reinterpret rank three as the packed Attention layout.
The fused operator uses the existing floating schema and optional arithmetic scales;
it carries no internal quantization attributes or new execution ABI.

An additional last-priority matcher recognizes transposed PV output:
`QK -> score scale -> Softmax -> transpose(P) -> MatMul(Vt, Pt) -> merge`.
It proves `(Vt @ Pt)^T = P @ V` from actual permutations, accepting an explicit
probability transpose `[0,1,3,2]` or its folded `transB=true` MatMul form.
The preferred packed form proves `[B,S,H,Dq]` Q/K and `[B,S,H,Dv]` V sources,
with query permutation `[0,2,1,3]` and key/value permutation `[0,2,3,1]`;
the output merge is `[0,3,1,2]`. It emits packed Attention and restores
`[B,S,H,Dv]`, leaving the
outer reshape and all shared source consumers intact. In particular, a Split
value used by a positional branch is retained and need not be private.
Private scalar pointwise boundaries after the input permutations and before
the output merge are replayed in order with their original encodings.

This matcher applies the same floating-approximation policy to a matching
private per-tensor QDQ pair immediately before and after one score Multiply,
and to pairs on either or both sides of the proved probability transpose.
The score Multiply remains `qk_scale` after QK; its scalar can be an initializer
or a validated constant scalar DQ, evaluated in its original real dtype.
Omitting these internal quantization stages is an explicit approximation,
not equality to the quantized graph. Every pair is validated independently;
unknown/mismatched encodings, observable internal results, unsupported MatMul
attributes or unproved axes prevent fusion without changing the graph.
The existing four matchers retain their order and acceptance conditions.
A subsequent headed fallback shares the same mathematical core proof and
matches PV directly: Q is `[B,H,S,Dq]`, Kt is `[B,H,Dq,S]`, and Vt is
`[B,H,Dv,S]`. It transposes K/V to headed Attention inputs and transposes its
`[B,H,S,Dv]` output back to `[B,H,Dv,S]`. Upstream views/scales and all downstream
reshapes, layout restoration and output QDQ remain explicit. Its PV result may
have multiple consumers or be a graph output; only omitted score/probability
intermediates must be private. Packed fusion retains its own private PV closure
requirement. Neither path adds a different quantization approximation.
For direct static output reshapes from `[B,H,Dv,S]` to
`[B,H*Dv,spatial...]`, the headed matcher proves the preserved B boundary,
exact merged feature width and spatial product S, then declares result roles
`[batch,channel,spatial...]`. Existing conflicting declarations reject this
fusion. This restores the feature signature when H ceases to be an internal
matrix batch axis; arbitrary folds, QDQ/view traversal and global role rules
are unchanged. Bufferization still proves strides or inserts required copies.



A separate `AttentionPrecisionPass` runs after structural/QDQ/identity cleanup.
It applies an explicit FP16 precision policy only to a closed scalar-per-tensor
`DQ -> Attention -> Q` region: all three FP32 input edges are DQ results used
only by that Attention, and its FP32 result feeds one Q without a floating
export. Repeated Q/K/V edges may share the same DQ inside the closure. Shared
integer sources and shared/exported integer Q results remain legal; any outside
floating observer blocks conversion. All boundaries require readable finite
positive f32 scales and i8 zero points. Different input/output encodings remain
independent and unchanged.

The pass changes each unique DQ result and the Attention result to FP16, recording
`dtype=FLOAT16` on DQ so subsequent shape inference preserves that precision.
Its output Q consumes FP16 and retains its original i8 result and parameters.
Attention head count and every q/k/v/qk scale attribute remain unchanged; no
new Attention attribute or cast is inserted. Shapes/layout metadata are retained.
This is a precision adjustment, not numerical equivalence to the FP32 closure,
and does not change global floating defaults or the earlier fusion pass's dtype
policy. Already-FP16 and partially shared/mixed closures remain unchanged by
default. When `SPACEMIT_EP_DENSE_ACCURACY_LEVEL=1` enables explicit FP32-to-FP16
Attention lowering (`CreateAttentionPrecisionPass(/*cast_fp32_to_fp16=*/true)`),
any remaining FP32 `pd_op.attention` (3 or 4 operands) or `pd_op.swin_attention`
(5 operands) that passes half-precision validation is wrapped with FP32->FP16
`pd_op.cast` on its operands (reusing one cast per shared source value within
the block, such as a shared attention mask) and FP16->FP32 `pd_op.cast` on its
result, updating graph outputs and symbolic shape analysis accordingly.

For ordinary floating patterns, the pass absorbs split-head reshape/transposes,
independent Q/K/V and score scaling, QK MatMul,
last-axis Softmax, PV MatMul and the merge-head transpose/reshape when present.
It also accepts canonical rank-four cores. Removed intermediate arithmetic and
head-layout values must be private; observable probabilities and unproved
permutations prevent fusion. Masked core inputs can instead retain an observed
or unproved scaling boundary without blocking the core. After structural
fusion, the same pass can absorb one private same-dtype scalar Multiply or
exact Divide into a masked native operator's omitted/unit q_scale, k_scale or
v_scale. Only pure floating arithmetic attributes and complete initializer
payloads are accepted. It uses the payload's actual value (including FP16
rounding), never a theoretical attention normalization constant. The factor
must be nonunit: unit factors remain in SSA to keep repeated optimization
idempotent. Existing nonunit scale attributes and earlier input arithmetic
stages remain distinct; no coefficients are multiplied together. Unmasked
matcher control flow is unchanged, while its shared MatchScale validation now
also rejects malformed operands/results and unsupported arithmetic attributes.
The contrib runtime retains these independent scaling stages. Scalar parameters
may be read through validated same-dtype, single-element static Reshape, Squeeze
and Unsqueeze chains ending at an initializer with an exact payload. These
constant views are read-only dependencies and may remain shared or observable.
The Compile entry retains single-element initializer payloads feeding these
views; it does not copy arbitrary weight tensors into the scalar context.
The matcher still validates the actual view and payload;
runtime shape/axes operands and non-scalar data do not establish a constant. Division is
absorbed only when its scalar has an exact power-of-two reciprocal representable
in the tensor dtype. One scale may occur before or after the split-head transpose;
scales on both sides are not combined because each has its own dtype rounding.
Multiple successive scales on one input are not collapsed. Projection
and bias stay outside. The singleton-batch exporter layout `[S,1,H*D]` is
normalized with a no-copy reshape to `[1,S,H*D]`; this is never applied to B>1.
A packed exporter may flatten its inputs or merged output to `[B*S,H*D]`
before a Gemm projection. The static split/merge targets and exact head
permutations must prove the original batch and sequence ordering; equal element
counts alone are insufficient. Ordinary reshape views adapt these boundaries
while Attention remains `[B,S,H*D]`, including when `B>1`. The fusion declares
`[batch, spatial, channel]` roles on rank-two-to-packed input adapters and
`[spatial, channel]` on packed-to-flat output adapters using the proven head
layout. Bufferization retains its stride proof and copy fallback. These
declarations describe logical roles, not physical contiguity;
generic reshape analysis continues to reject unproved mixed-role folding.
Reshape shape operands must resolve to compile-time integer constants.

Default consumes the same `pd_op.attention` schema and contrib core through
`spine_compute_attention_impl.cc`. Its private metadata-and-workspace
`attention_detail::PreparePlan` helper in `contrib_ops/attention.h` accepts the
executor-selected architecture and VLEN, resolving an immutable kernel tuple
keyed by architecture/VLEN/dtype and returning both `attention_detail::Context`
and aligned per-worker workspace bytes in one call. FP16 registry lookup uses SPE's
`_spe_fp16_` type identity: software FP16 on hosts and native half on devices.
The target/VLEN tuple remains preferred, but it must have a complete registered
GEMM, Q/K/V pack, copy, Softmax and scale tuple. If any entry is absent, selection
tries the common transposed `m8n16k8` ABI with the same complete-inventory check;
otherwise the original unsupported tuple remains eligible only for Reference.
VLEN alone never proves that a dtype/block tuple exists. Scratch overflow is
checked after selection and is a preparation error, not an unsupported-kernel
fallback. The public Attention/Swin Prepare wrappers take DLTensor arrays,
resolve their process-default target and reuse that helper.
Default redispatch updates only concrete shape/byte-stride metadata and scheduling;
Run uses current DLTensor data pointers, stack-local descriptors, optional actual worker
TCM and externally planned per-worker scratch, without tensor copies, additional
launches or per-run allocations. It also supports context-free common-core prerun. It
supports resolved dynamic self-attention shapes, FP32/FP16, independent Dv and
one broadcast additive mask. INT8 models retain explicit boundaries and the
existing closed-region FP16 policy; there is no raw INT8 Attention kernel or
new TileCompiler dynamic-shape claim. Default diagnostic `source_name`,
`source_domain`, `source_opset` fields are accepted as metadata by inference, while
unknown semantic attributes still fail. Only the head/scale whitelist is sent
to contrib Prepare.

Lowering creates a singleton whole-operator group and uses the region's existing
launch. `AttentionPrepare` validates metadata-only descriptors and stores a POD
site context without tensor bases. `AttentionForward` validates live descriptors
against that context, partitions complete `(batch, head, query tile)` work among
workers, and allocates nothing. Each worker uses its existing shared buffer to
scale and pack K/V, scale and pack Q, compute QK, run full-sequence Softmax, pack P and
compute PV directly into the final head placement. Default, Attention and SwinAttention share
the v2 MMT4D and pack factory selection. K is packed from an `[N,K]` view. V is packed
from `[K,N]` with both block axes exchanged, or from a strided `[N,K]` view when the
transposed RHS pack is the available instance. Registered kernel availability,
including the existing same-dtype vector-scalar `spe_binary<MUL,true>`,
strides and scratch capacity determine whether the packed path is legal; otherwise
a scalar path uses one score row. Output strides must satisfy the runtime's
non-overlap proof: after sorting axes by absolute stride, each non-singleton axis
starts beyond the complete byte span of smaller-stride axes. This accepts dense
permutations, row gaps and reversed axes but conservatively rejects some interleaved
views. Invalid descriptors fail rather than falling
back. No attention-specific compiler tile schedule or additional launch is used.
Nonunity-scaled query rows use `spe_memcpy2d<sizeof(T)>` to copy their source
byte pitches into compact scratch before one in-place binary MUL; score scaling uses the same kernel in place after QK.
The scalar operand has the tensor dtype and all three binary strides are its
element size. Calls whose typed scalar equals one are omitted. A typed unity Q
scale also omits Q staging from the scratch plan and packs the original source
with its actual offset and row pitch. If either typed
K/V scalar differs from one, the scratch plan reserves one reusable logical
`S*max(Dq,Dv)*sizeof(T)` buffer. K is copied by source row pitch with the same 2D copy kernel, scaled, and packed;
then V reuses that buffer before its pack. Packing always creates zero padding
after scaling, including when the FP16 scalar overflows. Source pitches switch
to the compact staging pitch only for the operand actually staged; transposed V
packing swaps both strides. A complete legal actual TCM plan is preferred. If
TCM is absent or too small, execution uses the prepared external worker slice;
that fallback holds complete packed K/V and at most one selected GEMM `mb` query
block, never an unbounded S-by-S score matrix. The exact checked region planner
owns both byte sizes and execution offsets. Unsupported packing strides, natural
alignment or missing kernels retain Reference. Scaling is never folded into
GEMM or Softmax.
The packed path skips the score mask loops entirely when the prepared mask count
is zero. Otherwise, it applies the masks in operand order between QK scaling and
Softmax, retaining the tensor-dtype rounding of each addition.
Q/K packing and QK reduction use Dq; V packing, PV output columns and V/output
head offsets use Dv. Q staging uses `rows*Dq` elements. Padding covers the
longest padded reduction row (Dq or S): the selected transposed V pack reads a
scalar pad, while its NK-view fallback has source row width S. Dv therefore
does not enlarge the padding region. Prepare and Forward receive DLTensor arrays and
use attributes for the operator's semantic configuration.


Native Attention input normalization preserves the MatMul key contract: when
QK consumes a key in `[B,H,D,S]`, the frontend may insert a last-two-axis
transpose to obtain `[B,H,S,D]`. An existing inverse transpose is still
eliminated when proved. Other key producers and their shared uses remain
intact; adaptation is created only after shape, dtype, mask and scale validation.
This does not relax generic reshape role inference or change kernel ABI.

## RotaryEmbedding contract

`pd_op.rotary_embedding(X, cos_cache, sin_cache, num_heads=0, interleaved=0,
rotary_embedding_dim=0)` is a three-input, one-output whole operator implemented
by `src/contrib_ops/rotary_embedding.cc`. All tensors use FP16 or FP32. X is
static positive `[B,S,H*D]` (requiring positive `num_heads`) or `[B,H,S,D]`
(`num_heads=0` infers H). Output shape and dtype equal X. Caches are exactly
`[B,S,R/2]`, where R is the positive even `rotary_embedding_dim`, or D when
that attribute is zero; R cannot exceed D. Position IDs and other input/cache
schemas are declined. `interleaved=1` pairs adjacent elements; zero pairs the
first and second halves of the rotary prefix. The suffix after R is copied.

The implementation follows the staged arithmetic in the DefaultImpl rotary
operator: each product rounds to the tensor dtype before the final add or
subtract. Prepare checks metadata and stores a POD context without tensor bases.
Forward checks live descriptors against Prepare's metadata snapshot, including
shapes and byte strides, while allowing tensor bases to change. Geometry and
output non-overlap are validated once in Prepare. Workers partition complete
`(B,H,S)` rows and process sequence chunks bounded by their row range, the head
boundary, and the aligned worker scratch capacity; Forward allocates nothing.

With naturally aligned tensors and unit inner strides, each chunk packs real
and imaginary planes and invokes six registered MUL/ADD/SUB kernels over the
whole chunk. Interleaved data uses registered `spe_permute_3d` calls for
`[sequence,half,2] <-> [2,sequence,half]`; split-half data uses row copies
through the registered spinekernel `spe_memcpy` (RVV where supported).
Architecture-specific permutation selection stays in the kernel registry.
Five aligned scratch planes hold the real and imaginary inputs, two product
buffers and the real result. Their layout allows unpacking the real result and
updated imaginary plane directly, without a result-to-input-plane copy.
Dense cache sequence spans are read directly. Row-gapped caches use two
additional planes and row copies; negative outer strides and batch broadcasting
remain valid. The nonrotary suffix copies directly from input to output and uses
no scratch. Capacity planning includes alignment padding and all required planes.
If the scratch cannot hold one row, kernels are unavailable, or the alignment or
inner-stride requirements do not hold, the same arithmetic runs through byte-safe
scalar accesses using spinekernel scalar `spe_memcpy` for unaligned element
loads/stores. Cache packing and suffix copies also use the registered
`spe_memcpy`. Calls use the existing whole-operator ABI and launch.

Default reuses the same private staged-arithmetic implementation through
`contrib_ops/rotary_embedding.h` and its unified
`rotary_embedding_detail::PreparePlan` / `Forward` helpers, with no change to
the public Prepare/Forward or kernel ABI. Kernel tuples are cached by `(dtype, arch)`
including the common-core preparation architecture. FP16 selection uses SPE's
software-host/native-device `_spe_fp16_` registry identity. Redispatch snapshots checked
positive physical pitches and prices aligned external per-worker scratch using
the same exact five/seven-plane planner as execution. Its explicit row limit is
`min(sequence, ceil(total_rows/workers))`; a positive preferred byte budget fits
that bounded chunk, retaining one complete row as a minimum. A zero budget uses
the explicit row limit. Default uses the backend shared-memory byte budget and
borrows the resulting external pool from the item memory plan. Run consumes the item's stable input/output memrefs directly
and does not require a Context, making single-worker prerun valid without a
synthetic worker or TCM. Public contrib keeps the same descriptor checks and
real worker grid, preferring a complete actual TCM row and otherwise borrowing
its prepared external worker slice. Scalar arithmetic remains the fallback for
unsupported kernels or tensor views.
Microsoft Rotary's required four-input positional schema and nonempty ONNX
position_ids remain outside this position-free import contract.

The [contrib performance fixture](../testing/contrib_benchmarks.md#rotaryembedding-lightglue)
uses LightGlue's FP16 `[2,512,256]` / `[2,512,32]` signature, four heads and
interleaved full-head rotation. It checks staged arithmetic before timing and
reports worker execution separately from launch/sync overhead for 1/2/4/8 workers.

## YOLO decode 前端契约

`RunPassesFrontendCommon` 在 QDQ 与卷积特化之前识别完整的 DFL decode
结构，将 split、sigmoid、reshape、softmax、transpose、1x1 conv、slice 和框坐标
运算融合为六输入、单输出的 `pd_op.yolo_decode`。匹配按整数值检查轴、排列和卷积几何，
包括导入器以 `Int32Attribute` 表示的 DFL Softmax 轴。DFL 仍要求沿四维输入的轴 2
归一化，等价的负轴是 -2。匹配还检查结构常量、
卷积参数和中间值用途；无法证明等价或中间结果外逸时保留原图。

The source divisor may be a logical scalar `[]` or the canonical unit vector
`[1]`. After every matching and escape check succeeds, fusion inserts a local
`reshape` to `[1]` for a scalar divisor, preserving its dtype and tensor metadata.
The source value, graph port and other consumers keep their original rank; the
six-input whole-operator ABI still receives `[1]`. Existing view handling aliases
a runtime divisor without copying, while common constant preparation handles initializer
views. Its current value is read on each invocation, not captured during fusion.
Other divisor shapes are not normalized by this rule.

属性为必填正整数 `classnum=C`、默认 `gridnum=4`、默认 `data_format="NCW"` 和默认
`out_format="NCW"`。`data_format` 描述 **raw 输入（slot 0）** 的轴序：`NCW` 为
`[N,G*X+C,F]`（通道在前），`NWC` 为 `[N,F,G*X+C]`（位置在前）；其余槽位的语义与轴序
两种布局完全一致。`out_format` 描述**输出**轴序，当前只接受 `NCW`：算子的结果恒为
`[N,G+C,F]`，而模型自己的输出张量就是 NCW，所以把 raw 改成 NWC 的前端改写必须显式
写下 `out_format`，不能让输出跟着 `data_format` 漂移。
当前要求正的静态尺寸，`G=gridnum` 为正偶数，所有输入和输出具有相同 f16/f32 dtype。

| 输入顺序 | 语义 | 形状 |
| --- | --- | --- |
| 0 | 原始预测 | `[N,G*X+C,F]`（NCW）或 `[N,F,G*X+C]`（NWC） |
| 1 | 原 1x1 conv 投影权重 | `[1,X,1,1]` |
| 2 | 前半边坐标偏移 | `[1或N,G/2,1或F]` |
| 3 | 后半边坐标偏移 | `[1或N,G/2,1或F]` |
| 4 | 中心坐标除数 | `[1]` |
| 5 | 框坐标缩放 | `[1,1或F]` |

输出为 `[N,G+C,F]`（恒为 NCW），依次为中心坐标、尺寸和 sigmoid 类别分数。
`X` 由投影权重的输入通道决定，不额外存储属性。权重不必是 `arange(X)`，两个
偏移可不同，除数不必是 2；这些值均保留为 tensor operand。旧五输入
`num_class/reg_max` schema 被明确拒绝，本改动不将旧直接导入的 Yolo 算子开放给 Tile 后端。

设对每个位置沿 X 做 softmax 后的投影为 `d`，则
`a=left-d[:G/2]`，`b=right+d[G/2:]`，
`boxes=concat((a+b)/divisor,b-a)*scale`。
参考实现用 FP32 做 softmax 归约和投影累加，在原算子结果边界按 dtype 舍入；
f16 与原 kernel 的内部运算次序可能不同，不承诺逐位一致。
The existing RVV fused path keeps projection and box arithmetic in FP32 and
narrows at the output stores. Its FP16 result can therefore differ from the
unfused graph's repeated intermediate rounding, especially when subtracting
nearby box coordinates. Scalar-divisor normalization does not change this
arithmetic policy.

### Default execution adapter

Default also consumes the shared frontend's six-input `pd_op.yolo_decode`.
`spine_yolo_decode.cc` registers an ordinary OperatorItem; its dedicated dispatch
reuses the existing functions declared in `contrib_ops/yolo_decode.h`. The
adapter derives physical byte strides from the element strides in `SpineTensorInfo`
through Default's layout adapter, preserving
the raw's declared NCW/NWC order and the fixed NCW output. Whole-graph ports
remain compact; only internal values may carry positive outer pitches. Resolved positive
extents and class/grid consistency are checked before metadata preparation.

ReDispatch invokes `YoloDecodePrepare` with null data bases and reuses its site
context; it does not own, copy or prepare tensor payloads. The dispatch releases
the site at destruction. Run borrows current bases from the item's stable
memref-pointer vectors into a stack-local contiguous descriptor array required
by the contrib ABI. It invokes Forward once per real Spert worker, without
adding an outer partition, allocation, tensor copy or workspace. The existing
whole operator owns the N*F partition and temporary shared-buffer windows.

This adds a consumer for fusion results. It does not enable the optional layout
rewrite, change TileCompiler lowering, add quantized decode, or open the legacy
five-input custom ONNX entry. `test/backend/default/operator/attention/yolo_decode_test.cc` verifies the
normal SpineGraph-to-Default flow against an independent DFL reference, including
FP32/FP16, broadcast operands and live input/output bindings across invocations.

### 输入轴序的前端改写（**已实现，默认关闭**）

EP 以 NHWC 运行，检测支路在展平 reshape 之前会先插一个 `transpose[0,3,1,2]` 把 NCHW
恢复回来——那是一次完整的张量搬运，只为了让 decode 的 raw 保持通道在前。
`YoloDecodeTransposeEliminationPass` 把它删掉：`transpose[0,3,1,2]` + 只合并末两轴的
reshape 读的是同一段字节，因此

```
reshape → [dequantize_linear] → concat(axis=rank-1) → yolo_decode(data_format="NCW")
```
直接改写成
```
reshape → [dequantize_linear] → concat(axis=1) → yolo_decode(data_format="NWC", out_format="NCW")
```

分支链上 reshape 的两侧各有一次 per-tensor 量化往返（PPQ 导出的 Q+DQ），它们都是
逐元素且与位置无关的，因此**原地保留**，只把链首那个操作数改指向支路的 NHWC 张量：
`transpose → [Q,DQ]ᵢₙₙₑᵣ → reshape → [Q,DQ]ₒᵤₜₑᵣ → concat`。per-axis / per-block 编码
的量化轴会随布局一起移动，因此**不跳过**——遇到就整条链放弃。

匹配要求整条链**逐项可证**：perm 恰为 `[0,3,1,2]`、reshape 恰好把 `[N,H,W,C]`
折成 `[N,C,H*W]`、全部维度静态为正、各分支 N 与 C 一致、链上每个中间值只有本链一个
消费者且都不是图输出，最后还要用 `ValidateYoloDecode` 按新形状和新属性复验一次、
并要求结果形状不变。分支数任意（concat 几个输入都行），raw 直接来自单个 reshape
（没有 concat）也同样支持。任何一条不成立就整图保持原样——不优化，而不是猜。
改写只改属性与视图（新 reshape 用 `shape` 属性携带具体形状，不再依赖运行时 shape
operand），不动数据；内层往返压在 `[N,C,1,W]` 秩四张量上、外层压在 `[N,C,W]` 秩三
张量上，改写按各自的新形状更新它们的 result type。

**这个 pass 不在出厂 pass pipeline 里**（`passes_frontend_common.cc` 中被注释）。
改写本身已逐项验证（`TileCompilerFrontendYoloDecodeLayoutTest` 直接驱动它，e2e 与
真实模型也对过），但**实测在该硬件上不划算**：它把 decoder 的 raw 变成位置在前，而
这个算子是「按位置向量化 + 输出通道在前」，于是在算子内部产生一次 f32 重排——单算子
与整网实测都比通道在前更慢（数据见该次评估的 run 记录）。它换掉的是 3 个 **i8**
transpose（约 1.2MB×2 流量），换来的却是 **f32** 的算子内重排（4.8MB×2）。要重新打开，
需要先有一个不需要在算子内部重排的位置在前 decoder。

### Kernel 侧：位置在前的输入

`pd_op.yolo_decode` 的 ABI 接受两种 raw 轴序，由属性字符串里的 `data_format` 决定
（`NWC` 时 raw 的轴 1 是位置轴、轴 2 是通道轴）；位置在前的那条路径把每个位置块的
raw 先搬进 worker shared buffer 的**通道在前窗口**（DDR 侧按位置逐行连续读，重排写在
L1 上），再对窗口跑通道在前的同一套 kernel。这样 raw 只被顺序读一次、输出只被顺序写
一次，重排只发生在 TCM 内、每元素一次——但这次重排正是上面 §「输入轴序的前端改写」
里实测不划算的那笔开销，所以该路径目前没有调用方，保留是为了配合 pass 的再次启用。

## DLTensor 与 C++ ABI

宿主、`spacemit_core` 和 EmitC 生成源通过 `spacemit_ep_core.h`
引用同一份 DLPack 定义。RotaryEmbedding、Attention、SwinAttention、
GridSample、YoloDecode 和 PermuteExpandSingleAxis 共用以下签名。

```cpp
int32_t OpPrepare(SpineCompilerRuntimeContext * runtime, int64_t site,
                  const DLTensor * inputs, int64_t input_count,
                  const DLTensor * outputs, int64_t output_count,
                  const char * attributes);

void OpForward(spert::Context * worker, void * site_context,
               const DLTensor * inputs, int64_t input_count,
               const DLTensor * outputs, int64_t output_count);
```

Prepare 读取元数据和属性字符串，Forward 每个 worker 调用一次。
描述符只读，输出的 `data` 指向可写存储。整算子 registry ABI 为 **4**，
生成代码 ABI 为 **1**。使用匹配版本的工具链重建 JIT 单元和 EPC bundle。

## 调用点上下文

每个 whole-operator **调用点**有自己的一份上下文，由 `SpineCompilerRuntimeContext` 的
`contrib_operator_ctx[site]` 承载，`contrib_operator_ctx_count` 是调用点个数（不是容量、
不是 worker 倍数——同一次 launch 的所有 worker 共享同一个槽位）。

生命周期只有四个动作，所有权是**单一**的：

1. **Init**（生成代码）：先用此刻仍发布着的表，对每个非空槽位调用 `free_fn` 释放上一代
   最终上下文块（executor 析构时的 tracked-allocation 回收只是兜底），
   再按本次调用点数用独立的 allocation id 申请表、**显式清零**（`AllocateData` 不清零，
   同 id 复用会把上一代的内存还回来）并发布。
2. **Prepare 与公共工作区绑定**（生成代码 → 每个 site 的 `XXXPrepare` → `BindContribOperatorWorkspace`）：
   宿主线程、单线程、早于任何 launch。生成代码校验表后，按序号调用每个 site 的 Prepare，任一返回非 0
   即让整个 Prepare 失败，宿主 `SPINE_EXPECT` 报错且不会进入 launch。
   所有 whole operator 站点统一以标准布局 `SiteHeader` 为首成员（与 `Site<Context>` 指针可互转）：
   - 各站点 `Prepare` 只通过 `rt_ctx->alloc_fn` 申请自己的元数据块 `Site<Context>`（并在重准备时原地复用已有块，
     校验失败时保留旧 slot 与旧元数据），在 `SiteHeader::worker_bytes` 中记录对齐后的单 worker 外部工作区需求，
     不单独分配站点私有 scratch。
   - 全部站点准备完成后，生成代码调用与具体算子无关的通用基建入口
     `mlir::speir::speoperator::BindContribOperatorWorkspace(runtime, kContribOperatorWorkspace)`，
     汇总所有站点的 `max(worker_bytes)`；若 `num_threads > 0 && max > 0`，通过 `alloc_with_id_fn`
     按 `num_threads * max + 63` 分配一块 64 字节对齐的公共外部工作区，并将统一基址和统一 stride（`max`）
     写入各需要工作区站点的 `SiteHeader`。因此不同 worker 即使同时执行不同算子组，其工作区切片
     `[base + id * max, base + id * max + site.worker_bytes)` 仍严格互斥；而同一 worker 跨多个
     Attention / SwinAttention / RotaryEmbedding 及未来新增 contrib op 复用同一块切片，容量从求和降为取最大。
     需求全为 0 的站点集合不触发公共工作区分配。
3. **Forward**（算子）：**metadata 只读，独占 worker scratch 可写**。生成代码在 launch 前逐站点判空并把槽位读进局部量
   （`operator_ctx_<site>`），由 launch lambda 按值捕获后传给算子；算子校验 `SiteHeader` 魔数与公共工作区绑定状态
   （未绑定时 loud fail），不得写槽位、不得申请或释放内存。
4. **下一代 Init**：回到第 1 步。公共工作区由 `alloc_with_id_fn` 管理（ID 6000），在重准备时按 ID 复用或替换，
   在 executor / `SpineRunContext` 析构时统一释放。

因此 `XXXCtx` 必须是**单块、可整体释放的标准布局 POD**：不能有虚表或非平凡析构（内存来自裸
分配器，析构永远不会被调用），不能指向另一块需要单独释放的内存，也**不能保存任何
张量基址**——见下一条。公共工作区指针是借用视图（由 id 键控分配器持有），站点块本身不拥有嵌套分配。

Attention/SwinAttention、Rotary 及后续使用该基建的 contrib op 中，正 `runtime.num_threads` 是已准备的 worker 容量，
Forward 的 grid 不能超过它。零保留旧的未指定容量语义：不拥有外部 worker pool，继续
使用 TCM、reference 或 scalar 路径。Default 通过各算子统一的 `<op>_detail::PreparePlan` / `Forward`
（如 `attention_detail::PreparePlan`、`rotary_embedding_detail::PreparePlan`、`grid_sample_detail::PreparePlan`）
在单次调用中得到 metadata 与 `worker_bytes`，并借用 `SpineDefaultGraphExecutor` 按全图最大需求分配的
item workspace；Forward 不分配或释放。

### Prepare 的描述符只有元数据

`XXXPrepare` 拿到的每个 `DLTensor` 的 `data` 都是 `nullptr`，shape/strides/rank/dtype
仍然精确。这不是风格选择，而是唯一可表达的形态：

- Prepare 早于 `AddOutputs` 与 `MemoryReCompile`（`spine_onnx_graph_executor.cc`），
  输出与中间张量此时还没有存储；
- 生成的 Prepare 入口签名是 `(void* context)`，`inputs`/`outputs` 根本不在作用域里，
  描述符的 data 表达式（`constant_buffer[i]`、`inputs[j]`…）无从构造。

于是"算子不得缓存地址"由结构强制：Prepare 看不到任何地址。算子侧仍然要校验它收到的
描述符（data 必须为空），Forward 侧则保留完整校验（存储可达、输出互不重叠），并对
缓存的几何做一次廉价的 live-vs-cache 比对——两条描述符链由**同一批 memref 节点**发射，
不一致只可能来自 codegen 分叉，那是必须 loud fail 的情况。

### 序号与计数

`contrib_operator_index` 是该 region 生成单元内 whole-operator 调用点的 0 基、连续序号，
由 `spine_group_lowering.cc` 的 driver 在**并行扇出之前**按 program order 串行分配，
写进 IR（`spine.operator_ctx_slot` 的操作数），因此不依赖哪个 worker 降低哪个 group。
EmitC 从站点序号推出表的长度（缺号即编译错误）、Forward 的局部名和调用点实参。
`contrib.operator_index` 不再出现在 Forward：Forward 只拿自己的槽位。

`data` 指向已应用 view offset 的逻辑原点。`device` 为 `{kDLCPU, 0}`，
`byte_offset` 为零。`ndim` 为 int32，`dtype` 包含 code、bits 和 lanes。
`strides` 为有符号元素步长，空数组指针表示紧凑行主序。Prepare 校验跨度并将步长
换算为算子私有的字节 pitch。输入可广播，也可使用算子支持的非连续或负步长布局。
shape、strides 和存储由调用者持有，借用到同步调用返回。

输出元素的字节范围必须互不重叠，且不得覆盖任何输入或其他输出。compiler 依据
buffer identity、offset、span 和 stride 证明该条件；直接调用者承担相同义务。
runtime 验证 rank、shape、dtype、步长跨度和 worker 范围，非法调用诊断后终止，
算子根据已校验的布局寻址。

所有 contrib operator 位于 `mlir::speir::speoperator`，不派生 arch namespace，
不使用 `extern "C"`。每个 operator 一个 `.cc`；架构优化可在实现内部选择，
不改变调用者符号。当前 ABI 使用 C++ 链接，部署必须保持编译器、类型头和库一致。

## IR 与 EmitC

`spine.make_memref` 和 `spine.memref_update` 表达 descriptor 构造/更新链，
`spine.memref_array` 按原始 operand 顺序建立浅拷贝数组，重复输入仍保留重复槽位。
`spine.operator_context` 提供当前 worker context，`spine.operator_ctx_slot` 是该
调用点的上下文槽位（携带 lowering 分配的站点序号，由 EmitC 解析成本地量）。最终
`spine.operator_call` 的有序 reads 恰好是
`ctx, ctx_slot, inputs, input_size, outputs, output_size, attributes`；writes 显式
记录真正被写入的 tensor。`contrib.*` 属性保存注册名、C++ 符号和 ABI 版本，
不能携带隐式运行时参数或套用 `spe.*` 模板选择。

EmitC 验证声明支配、descriptor 更新顺序、数组所引用的版本和 write identity。
更新后使用旧浅拷贝数组会被拒绝；不假装旧数组自动跟随更新。scalar sharing
只处理既有 SPE kernel 表达式，保留这些 descriptor 与 effectful operator 语句。
当前更新必须是与根 descriptor 同作用域的线性链；构造或更新 base 必须提供显式
tensor 身份，不接受任意指针表达式。

`spine.make_memref` 的五个操作数是逻辑地址 Tensor、shape 数组、元素 stride 数组、
rank 和 uint32 dtype 键。键按 code、bits、lanes 依次占用低 8、次低 8 和高 16 位。
lowering 从 `SpineBufferView::strides_elements` 取步长。dtype 变化时重新构造根描述符。
EmitC 共用 Prepare 与 Forward 的 `DLTensor` 发射逻辑。仅为实际调用的 operator 内联它的**两个**入口声明（Prepare 与
Forward）并去重，再发射全限定符号调用；生成源不包含 operator 聚合声明头，无
operator 时不发射任何 operator 声明。operator 不允许放入 module init。

生成的 Prepare 段按站点序号发射每个调用点的一份**元数据版**描述符链（与 Forward
段同源、Prepare 的 `data` 固定为 `nullptr`）与一次 `XXXPrepare` 调用，失败返回非 0。
生成的 Forward 段在 launch 之前逐站点校验槽位非空并读进局部量，lambda 按值捕获。
站点必须**恰好发射一次**：少发射会让某个槽位永远没有 Prepare 填充，重复发射会让
同一个调用点拿到两个槽位——两者都是编译错误，不是运行时诊断。

## spacemit_core 打包与 JIT

`spacemit_core` 统一包含原 SPE kernel/extension 实现、contrib operator 和 Spert
运行时对象。保留 kernel archive 的 whole-archive 导出策略，Spert 对象以 PIC 编译，
保证 JIT 直接使用的 `launch_impl` 和 context 符号也由 core 提供，host 与 JIT 使用
同一个运行时实例。不会再由 core 间接依赖一份独立 `libspert.so`。

EmitC compiler 只接收一个 `core_lib` 并链接 `libspacemit_core.so`，不再分别引用
`spacemit_spekernel` 或 `spert`。install JIT kit 的 `ccpkg/lib/<machine>` 携带对应架构的 core、其 SONAME
链接与构建生成的 `target.txt`，`ccpkg/include` 携带 SPE 类型、Spert 所需头及
`spacemit_ep_core.h`、`spacemit_epc_core.h`、
`dlpack/dlpack.h` 及 `dlpack/LICENSE`。`cc_env.sh` 仅按安装位置设置 kit 根。
x86 构建通过内部 `cmake/spine_ccpkg_runtime` 子工程同时准备 x86_64 与 riscv64 core；
设备子构建不查找 ORT、ONNX 或 CINN，riscv64 产品只准备自身架构的 kit。
构建树与安装树使用相同布局；显式编译器目标也依赖 kit 完成。
宿主与 JIT 使用同一个 `mlir::speir::SpineCompilerRuntimeContext` 公共定义（EmitC ABI 1），
生成代码通过其中的 allocation hook 访问 region executor；独立的 constant/intermediate
指针表与 whole-operator 槽位表也归 executor 所有。当前 ABI 1 的 `alloc_fn`/`free_fn` 是裸
分配对（`AllocateData`/`ReleaseData`），与 id 键控的 `alloc_with_id_fn`/`free_with_id_fn`
是两套契约，混用是内存错误；后者在当前 ABI 仍由宿主绑成空实现、生成代码不调用。
失败恢复与异步生命周期见
[bufferization.md](bufferization.md#emitc-runtime-context-与内存所有权)。
现有 SPE kernel 与新 operator 都使用这一个库；当前 SONAME major 为 2。升级 ABI
时同步生成声明、公共类型、实现和部署产物，不混用旧 JIT kit。

## 必要验证

前端用例检查 f16/f32、默认属性、非 4 的偶数 G、多 batch 和拒绝错误结构。
`YoloDecodeWholeOperatorMatchesDecomposedReference` 用共享小图构造器执行普通
Mul → 解码 → 普通 Add，与独立逐阶段标量参考对比；覆盖 f16/f32 和 1/3 worker、
不同 offset、非标准投影与除数，并检查融合、分组、两个入口的生成声明、站点槽位的
判空与捕获。`pd_op.permute_expand_single_axis` 另由 framework 的
`DefaultSharedTransport.PermuteExpandUsesSharedWholeOperatorAndOwnsEveryOutputRow`
执行真实 Prepare/Forward，覆盖 1..4 通道、非零填充值、非对齐 INT8 输出及多 worker 行划分。
RVV 的 C4 路径在寄存器内组装像素，以字节向量存储写回；它不要求调用方地址按 4 字节对齐，
避免 K1 的非对齐 e32 存储异常。DefaultExpandExecution 另验证完整共享前端到 native
调用的衔接。这些验证不能替代 TileCompiler 的真实 JIT 集成。当前 DefaultImpl 对此图的
中间视图复用存在偏差，因此 golden 从输入和原始算术语义独立计算，不调用 contrib
实现，也不通过放宽容差绕过偏差。构建及硬件执行结果以本次
验证日志为准；该测试不代表 detector 全模型或性能测试。

## Group execution effects

`spine.operator_call` is executable even when its descriptor constructors are
metadata only. Group effect analysis resolves each input descriptor's final
base through its update chain, using the same descriptor validation as EmitC;
historical replaced bases do not become runtime reads. Output descriptors
construct addresses, while validated `write_args` declare output writes.
Nested executable expressions in metadata still contribute effects. Unresolved
storage or unrecognized calls remain opaque and require conservative ordering.
This analysis does not change the operator ABI or Prepare/Forward site count.

PermuteExpand fills only the logical CA lanes at each actual output W pitch.
Pixel holes remain untouched; the pixel-contiguous word fast path keeps its
existing requirements. This changes no contrib signature or TileCompiler lower.
