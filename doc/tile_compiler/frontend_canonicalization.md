# Frontend tensor, pooling and linear canonicalization

These passes run on generic PIR in `RunPassesFrontendCommon`, before
algorithm specialization, grouping and bufferization. They use shape and
arithmetic contracts, never model names, kernel block sizes or target geometry.

The shared PIR importer expands `com.microsoft::DynamicQuantizeMatMul` v1 into
INT8 `pd_op.dynamic_quantize_linear` and `pd_op.dequantize_linear` for the
activation, and `pd_op.dequantize_linear` with the source integer dtype for the
weight. Column encodings use the weight's last axis. The DQ importer
materializes an omitted weight zero point, and the two decoded values and
optional column bias feed floating-point `pd_op.matmul`. Default executes
this form, and its QDQ pass can bind both input decodes to an INT8 MatMul for
symmetric constant INT8 weights. Default supports `out_dtype=FLOAT32` and
`out_dtype=FLOAT16`. The ONNX v1 composite produces FP32, and when its FP32
result feeds only a Cast to FP16, Default can fold that Cast into the final
store. Other consumers and graph outputs keep their FP32 value. TileCompiler
does not lower the runtime dynamic quantization op.

## Integer attributes at the frontend

ONNX import and typed PIR builders can store the same integer with different
widths. Frontend matchers use the shared readers in `pass_utils.h` to compare
the integer value without narrowing. The array reader accepts 32-bit and 64-bit
elements, including mixed arrays, and can also read `IntArrayAttribute` where
the operator uses it for parameters such as shapes. Matchers that supply
defaults distinguish an absent attribute from a malformed one.

## Reduction normalization and adjacent fusion

ReduceMean/ReduceMax/ReduceSum normalize ONNX attribute axes and immutable
INT64 input axes into one integer-array `axis` and Boolean `keepdim`. Capability
reads actual graph initializer payloads. Import uses the owned graph bytes
through TensorDataContext and proves initializer membership, exact
byte count and rank. A constant flag alone is insufficient. Negative axes are
normalized, duplicates/out-of-range axes rejected, and empty axes mean all axes
unless noop is requested. This path does not call SpineGraphTransformer.
Known-rank symbolic extents are retained; concrete and symbolic inference agree
on logical scalar outputs. Generic PIR builders may materialize the axis as a
rank-one INT64 `pd_op.assign_value` operand, which both inference paths decode.

ArgMax/ArgMin use one fixed `int64_t axis` attribute, Boolean `keepdims` and
`select_last_index`. Import materializes ONNX defaults axis=0, keepdims=true,
select_last_index=false and I64 output. Generic PIR output dtype remains a
separate schema attribute; it does not expand Default ONNX admission.
The older CINN conversion still accepts its constant-axis operand form, and
cannot lower last-index selection through its first-tie-only operation.

AdjacentReductionFusion runs after initial shape inference and before composite
SE matching. Only direct same-kind Mean/Max pairs with identical floating
dtype and keepdim mode can merge. The first result must have one use and must
not be a graph output. No traversal crosses Q/DQ, Cast or views. With dropped
axes, second-stage axes map through the surviving original-axis list before
forming the union. The merged axes must remain consecutive so a pair of legal
TileCompiler operations cannot become unsupported. The final shape is proved
unchanged, and the second SSA result retains every external handle. Mixed
keepdim modes remain separate. Mean may change floating association and
intermediate half rounding; validation uses ordinary dtype tolerances, not
bitwise equivalence. Original axes 3 then 2 with keepdims=false become {2,3};
after an NCHW-to-NHWC transform the same chain may instead become {1,2}.
The rewrite uses actual imported axes, never model-specific coordinates. Sum
chains remain separate because removing an intermediate floating sum can remove
an observable overflow; native ReduceSum execution is unaffected.

SE's spatial Mean/Conv/activation/Conv/activation/Mul matcher remains shared
by both backends. Adjacent reduction does not cross QDQ; the separate SE
composite policy authorizes half-interior promotion for complete INT8 boundaries.

## Split and Slice parameters

SpineGraph Split imports as one data operand and flat dense results. Readable
constant section inputs and legacy `split` attributes use the existing `split`
array. Implicit equal splitting records `num`; ONNX `num_outputs` retains its
ceil-sized parts and smaller final part. Concrete and symbolic inference use
the same distinction, preserving nonsplit dimensions and recomputing implicit
parts for concrete runtime shapes. A symbolic-only import without initializer
payload keeps the section operand and declared result lengths; executable
Default import requires immutable readable section data.

Slice folds immutable INT32/INT64 parameter inputs or legacy attributes into
`axes`, `starts`, `ends`, and `strides`. Omitted axes/steps receive their ONNX
defaults. `common::NormalizeSliceRange` owns sign-dependent clamping, negative
indices, zero extents and overflow-safe length calculation, including INT64
sentinels. Static positive-step ranges are still normalized at import for the
existing TileCompiler view and frontend fusion contracts. Negative steps and
bounds on symbolic dimensions retain their raw values until the dimension is
known; concrete/symbolic inference and the native dispatch use the shared rule.
Default supports these forms and empty results. TileCompiler admission remains
restricted to its existing static, positive-step, nonempty cases. Runtime bound
tensors remain unsupported; changing data shape does not mutate bound metadata.

Concat keeps flat variadic data operands. Concrete inference preserves an
unknown concat extent and checks rank, dtype and known nonaxis dimensions.
Native Split/Concat/Slice preserve all storage bits for 1/2/4-byte elements;
they do not perform quantization conversion. Existing QDQ passes may retain
explicit Q/DQ or move encoding boundaries according to their own proofs.

## Pad, Tile and Expand parameters

The global ONNX whitelist registers Pad, Tile and Expand for partitioning.
Each backend checks its execution constraints when compiling the partition.
Default admission and PIR import share initializer checks and shape rules.
ONNX Pad groups all begin pads before all end pads. Import distributes
these values as adjacent pairs in logical axis order, using the optional axes
vector if present. Each axis is cropped before the requested padding. The
typed constant is encoded in the attributes. INT64 fills retain the original
integer value. Floating-point fills retain their bit patterns, including the
sign of zero.

Tile folds an immutable INT64 repeats vector into `repeat_times`. An immutable
Expand shape can use the same operation when its rank fits the input and
broadcasting determines all repeat counts at import time. Concrete shape
inference and Default dispatch check the resulting dimensions. Default copies
tensor data using the resolved source and destination layouts. These PIR
operations have Default dispatches.

## GridSample import

The importer resolves X and Y as NCHW in ONNX graphs and NHWC in the ORT
internal NHWC domain. The grid retains its `[N,Hout,Wout,2]` coordinates in
both layouts. It maps ONNX `linear` (opset 20+) and `bilinear` (opset 16)
to PIR `bilinear`, and materializes the ONNX `align_corners` flag as a boolean
with default false. Microsoft GridSample v1 uses the opset 16 mode names and
requires matching X and grid dtypes. Both backends consume the resulting
`pd_op.grid_sample`.

## Native Gather logical rank

ONNX Gather imports as a native operation with the original two operands and
constant index payload, including negative indices. Constant membership, exact
payload size and every bound are validated before emission.

After AttentionFusion and its scale absorption, ScalarGatherToSlice rewrites only
an explicit `index_is_scalar:true` with proven initializer bytes. It reads i32/i64
exactly, checks bounds before normalizing a negative index, and creates a same-rank
Slice with `starts=[i]`, `ends=[i+1]`, `axes=[axis]`, `strides=[1]`, followed by a
static Reshape removing that unit axis. The first TensorViewCanonicalize and
existing output-aware DCE clean up redundant views. True `[1]` vectors and ND
indices remain native Gather. Missing/runtime payload, unsupported attributes or
inconsistent shape/dtype/layout/LoD/offset metadata prevent rewriting. Shared
input/index observers remain intact; all result users and exported output handles
follow the replacement. The rewrite is idempotent and does not expand admission.

The importer sets `index_is_scalar` for a rank-zero index and keeps its PIR
shape empty. Existing PIR can also mark a `[1]` carrier explicitly. A false
or absent marker preserves the operand's index shape. This operation-local
metadata does not alter initializer tensor types used by other consumers.
Static and symbolic inference use the same scalar-marker/axis checks; the generic
builder delegates shape inference to static InferMeta and uses a static integer
axis attribute rather than a third tensor operand. Schema changes are made in
`ops.yaml` and `gen_generic_op.py`, then `pd_op.h` is regenerated.

The backend preserves this logical-rank contract through explicit output-axis
SPMD maps and a strided Gather kernel. See [native Gather](op_strategy.md#native-constant-gather-import)
for the precise schema and limits.

## Empty Slice contributions to Concat

When an implementation backend owns optimization, `SpineGraphTransformer` runs
`EliminateEmptyConcatInputs(graph)` after constant shape metadata
folding and before backend partitioning. This placement is necessary because an
empty Slice otherwise splits the graph before PIR import. It does not enable
DefaultImpl fusion or change PIR pass order.

The rewrite accepts a standard-domain Concat with positive static output, matching
types/ranks/non-axis dimensions and an exact checked sum on its normalized axis.
A zero-length operand is removable only if its producer is a standard-domain
Slice whose constant INT32/INT64 starts, ends, axes and steps can be read from the
graph's imported immutable initializer payloads. Overridable input defaults are
not constant-folding sources. It derives the full result shape using the
[ONNX Slice contract](https://onnx.ai/onnx/operators/onnx__Slice.html), including
negative axes and indices, sign-dependent clamping and omitted axes/steps. The
derived shape must exactly equal declared metadata and be empty on the Concat
axis. Unknown producers, stale zero shapes, conflicting folded steps, malformed
payloads, duplicate axes, zero steps and dynamic geometry are left unchanged.
Integer length arithmetic avoids overflow, including an `INT64_MIN` step.

Reverse Slice with an `INT32_MAX` or `INT64_MAX` end remains unchanged: ORT's
runtime helper interprets these positive sentinels differently from the ONNX
reverse-clamping rule. The rewrite does not resolve that separate runtime
inconsistency. All-empty concatenations are also left unchanged.

The original Concat output identity is retained, including at graph outputs;
a single surviving operand is handled by existing PIR identity cleanup. Operand
consumer indexes are rebuilt, including repeated inputs. Only newly unobserved
Slice producers are removed; exported or side-consumed results keep their
producer and remain subject to the ordinary capability checks. This is a local
Slice/Concat identity, not general empty-tensor inference or runtime support.

## ConvTranspose import

`ResolveConvTransposeGeometry` in `paddle/common/conv_transpose_geometry.h`
owns checked static 1D/2D/3D geometry shared by backend admission, SpineGraph
import, infermeta and symbolic shape inference. Default admits positive
channel-last activations, constant IO[spatial] weights, matching FP16/FP32
input/result types, complete input-channel groups and optional matching `[Cout]`
bias. Bias may be a runtime operand. Default permits dynamic batch and
spatial extents. TileCompiler requires static rank-four geometry.
Runtime weights, malformed metadata and inconsistent declared outputs are
rejected before specialization. ORT's `com.ms.internal.nhwc` domain
establishes channel-last layout after its layout transform; a standard-domain
SpineGraph must explicitly declare NWC/NHWC/NDHWC. Channels-first ONNX tensors
are never reinterpreted from rank alone.

Constant weights may be direct floating initializers or a supported
`DequantizeLinear` over integer data, scale and optional zero-point initializers.
The shared `SupportsQdq` predicate takes a source `QdqFormat` and checks
storage, scale type, division precision and scalar/vector axes. Weight
preparation allows an F16 scale only for a signed I8 weight when requested.
The DQ input and output must have identical IO[spatial] shape. Import checks actual graph initializer membership, because partition
boundary `IsConstant` flags can also describe runtime inputs. Original DQ axes
are preserved and negative axes normalized against the actual weight rank, not ordinary Conv's
OIHW. The constant preparation closure hoists weight DQ and per-tap packing for
unfused floating computation. Eligible F32 QDQ fuses into the nine-operand
INT8 ConvTranspose: scalar x/y encodings, symmetric constant i8 weights, and
scalar or IO[spatial] axis 1 weight scales. Unsupported encodings retain floating
QDQ. See [native ConvTranspose](qdq_lowering.md#native-int8-convtranspose).

For each axis, the natural output extent is
`(I-1)*stride + (K-1)*dilation + 1 + output_padding`. Explicit ONNX `output_shape`
takes precedence over pads. Effective total padding is `max(0, natural-output)`;
`SAME_UPPER` places an odd extra pad at the end, while `NOTSET`, `VALID` and
`SAME_LOWER` place it at the beginning. An explicit output larger than the
natural extent leaves effective padding at zero and extends the output domain;
it does not shift contributions by inventing negative leading padding.
Without `output_shape`, explicit pads are retained; SAME selects `I*stride`
and VALID uses zero padding. `output_padding` must be nonnegative and smaller
than the corresponding stride or dilation. Integer products are checked before
computing geometry or allocating tensor bytes.

SAME without an explicit output shape follows the
[ONNX contract](https://onnx.ai/onnx/operators/onnx__ConvTranspose.html): output is
`I*stride`, including when the effective kernel is smaller than stride. The
current ORT CPU/DefaultImpl shape helper instead returns the smaller natural
extent in that case; this implementation uses the specified output domain and
the independent scatter test, not that helper as a shape oracle. The six
required fixed geometries do not encounter this difference.

Import preserves rank-specific `pd_op.conv1d_transpose`, `pd_op.conv2d_transpose`
or `pd_op.conv3d_transpose`, the bias operand, matching IOW/IOHW/IODHW weight
format and NWC/NHWC/NDHWC activation format. Canonical Int64 attributes are
`groups`, `kernel_shape`, `strides`, `dilations`, `paddings` and `output_padding`.
Imported pads contain all leading axes followed by all trailing axes. Direct
semantic PIR may also use an empty array (all zeros) or one symmetric pad per
spatial axis; specialization expands these forms before the algorithm builder.
Only explicit
source `output_shape` creates `output_size`; synthesizing it would redistribute
asymmetric pads on repeated inference. `padding_algorithm` preserves auto-pad
phase. Semantic operations have nine normalized slots: three data operands and
six optional quantization parameters. `output_size` remains an Int64 attribute.
Absent `kernel_shape` is inferred from positive IO[spatial] weight dimensions,
including constant-fed DQ weights.

Specialization retains rank-specific MMT4D and pack identities.
`OpSpecializationPolicy::ConvTransposePlan::kStatic2dTcm` requires concrete
geometry for TileCompiler's 2D schedule and per-core scratch check.
`kRuntimeNd` permits runtime spatial geometry with fixed reduction dimensions.
Both plans retain per-tap packed weights and the existing kernel ABI.
Default has no zero-inserted feature allocation. See
[Default execution](op_strategy.md#default-convtranspose-execution).

Native correctness coverage is `*OperatorConvTranspose*` in the active
`spacemit_ep_test_backend_default`, with an independent ND input/tap scatter oracle.
The active TileCompiler contract selection is
`TileCompilerConvTransposeTest.*:ConvTransposeKernelAbiTest.*` in
`spacemit_ep_test_backend_tile_compiler`. `OptimizerQdqFusion.ConvTransposeNdKeepsWeightAxisAndNativePreparationBoundary`
in `spacemit_ep_test_backend_tile_compiler` proves native INT8 selection, per-axis weight
interpretation, initialization ownership and explicit fallback. Historical
frontend/e2e targets are not substitutes for executing these active tests.

## Full-domain pooling

`pool_global_canonicalize_pass` runs first in `OptimizeStructure`, using the
imported tensor types, before composite matching (including SE) and QDQ
binding. The production path calls `OptimizeStructure` directly after import;
the `Optimize` convenience entry additionally runs shape inference first. The
importer distinguishes local `pd_op.pool1d_avg/max`, `pd_op.pool2d_avg/max`,
and `pd_op.pool3d_avg/max` by the ONNX reduction and known input rank, plus
`pd_op.poolnd_global_avg/max` by the global ONNX type. The full-domain
canonicalization below remains restricted to local2D in this iteration. The pass replaces a provably full-domain local window with the matching
global operation. It redirects SSA users and graph-output handles, preserving
result type, precision, layout and source provenance. Pool kind is encoded in
the operation type throughout the pipeline.

Admission requires one data operand and one result, rank-four NHWC or NCHW
shapes with positive concrete spatial extents, unchanged batch/channel
dimensions, and spatial output 1x1. Batch/channel extents may remain symbolic.
Kernel and stride have two positive extents, ONNX pads have four nonnegative
entries, dilation is unit, and ceil mode is zero. `padding_algorithm` must be absent,
`NOTSET`, or `VALID` with zero pads. Missing optional attributes use ONNX defaults;
malformed attribute types/lengths are rejected. MaxPool with an indices result
is not rewritten. Local pools have six fixed operand slots; the optional pad
and all four encoding slots must be null, so prepared or already-bound pools
are not admitted. The replacement global pool has five slots and no pad.

For each spatial axis with input extent `I`, begin/end pads `Pb`/`Pe`, kernel
`K`, and stride `S`, checked integer arithmetic independently proves
`0 <= I + Pb + Pe - K < S` and `K - Pb >= I`. A declared 1x1 output is not
sufficient: existing signed shape arithmetic can truncate a negative numerator
toward zero. The first inequality establishes exactly one legal floor-mode
window; the second establishes complete input coverage.

AveragePool uses ONNX `count_include_pad=0` when omitted. Excluded padding can
extend beyond the input because the divisor is still the real spatial area.
With `count_include_pad=1`, each axis additionally requires `Pb=0` and `K=I` so
no padded taps enter the divisor. Trailing padding outside the sole window is
harmless. Import materializes the ONNX default `count_include_pad=0` as a
canonical attribute before either this proof or window preparation.

The pass precedes QDQ binding while pool has one floating data operand and
null preparation/encoding slots. Binding retains the concrete operation type
and fixed slot positions; repeated frontend optimization preserves the result.
This coverage proof does not admit ceil/SAME windows. Those windows still
undergo ordinary average/max preparation; this pass does not change their
kernel ABI, scheduling, fusion specifications, TCM budgeting, or code emission.

Focused structural coverage is `TileCompilerFrontendPoolCanonicalizationTest.*`
in `spacemit_ep_test_backend_tile_compiler`; numerical coverage is
`TileCompilerE2EPoolCanonicalizationTest.*` in
`spacemit_ep_tile_compiler_e2e_test`.

## LayerNorm rewrite legality

Canonical `pd_op.layer_norm(axis=-1)` normalizes the complete logical suffix
`[axis, rank)`, matching ONNX LayerNormalization. `axis=1` on `[2,32,67]`
normalizes two rows of 2144 values; `axis=-1` normalizes 64 rows of 67 values.
Import preserves input/output rank and the original axis without synthetic
Flatten/Reshape adapters. Axis/rank and known affine incompatibilities are
checked during inference while unresolved dimensions remain symbolic; concrete
positive extents and checked suffix products are required at execution.

The inference schema has seven normalized operands
`x, gamma, beta?, x_scale?, x_zp?, out_scale?, out_zp?` and primary Y only.
Floating gamma and optional beta cover the full right-aligned suffix, with
optional singleton prefix dimensions and the input dtype. An unrelated vector
with the same element count is insufficient. Auxiliary normalization statistics
and additional affine broadcasts are not introduced.

`layernorm_fusion_pass` recognizes the centered-square decomposition with equal
keepdims reduction axes. A contiguous suffix fuses directly. A supported single
non-trailing axis is preserved by moving that axis last with an ordinary
Transpose, normalizing at axis -1, then inverse-transposing. Singleton affine
broadcast views become ordinary vector Reshapes for that transformed input.
Existing transpose canonicalization handles these operators; the pass does not
reinterpret a single-axis reduction as a multi-axis suffix. Internal pivot
transposes must preserve every normalized coordinate and keep their original
terminal ordering after the replacement.

The square is ordered `Pow(centered, 2)` with readable scalar initializer two;
epsilon is also a readable scalar initializer. Every erased internal result
must remain private, including any centered transpose. An exported internal
value blocks fusion. Replacement operators are inserted before the terminal
bias Add, after all retained runtime parameter definitions. Terminal graph
outputs and consumers are repointed before erasure.

The later QDQ binder admits the same closed FP32 per-tensor contract for a
complete suffix, retaining FP32 gamma/beta, the original output Q map and
existing S8 -> FP16 -> S8 arithmetic. This geometry change preserves closures
previously exposed through transparent suffix views; it adds no quantization
policy. See [LayerNorm QDQ](qdq_representation.md#layernorm-quantization).

Active optimizer coverage lives in `test/backend/tile_compiler/optimizer/layernorm_test.cc`
(`spacemit_ep_test_backend_tile_compiler --gtest_filter='FrontendLayerNorm*'`). Default
operator correctness and active Tile op ownership/storage tests exercise the
separate runtime and compiler contracts.

## Tensor views

`tensor_view_canonicalize_pass` establishes the following normal forms:

| Input | Replacement | Required proof |
| --- | --- | --- |
| Transpose | Reshape | Removing unit axes leaves the original axis order |
| Reshape -> Reshape | One Reshape | Both actual shape specifications resolve to static positive shapes with equal element counts |
| Transpose -> Reshape -> Transpose | Reshape | The middle reshape merges consecutive non-unit axes; the final permutation restores their original order |
| Same-shape Reshape | Input | No explicit result-role declaration |

For example, `[B,H,W,C] -> [B,C,H,W] -> [B,C,H*W] -> [B,H*W,C]`
reduces to one reshape for arbitrary positive extents. The proof follows
ordered groups of original axes. It does not split non-unit axes, guess from
matching element counts, or assume that equal-sized axes are interchangeable.
A genuine `[B,S,C] -> [S,B,C]` permutation with both B and S greater than one
remains a transpose.

Shape operands must be rank-one integer `pd_op.assign_value` results or readable
integer initializers. The literal reader expands a single value to the declared
length and reads INT64 values directly.
`allowzero` and `-1` are resolved against the immediate input before composition;
the replacement records final positive dimensions. Runtime shape inputs,
empty/dynamic extents, invalid permutations and overflowing products do not
match. Shape attributes and operands, when both present, must agree.

The endpoint's type and explicit `result_axis_roles` survive a rewrite.
Intermediate explicit role declarations block composition. Exported or shared
intermediates stay alive; output-aware DCE removes only unobserved dead values.
These are logical order proofs, not physical alias assertions: bufferization
still materializes a reshape when a source view has incompatible strides.

`result_axis_roles` is an optional normal `pd_op.reshape` attribute, declared in
the operator schema as an Int32 array. Entries use `AxisRole` values in result
axis order: batch=0, spatial=1, channel=2, reduce=3, singleton=4. Omission means
no declaration; an explicit empty array is valid only for a scalar result.
The shared reader validates the operation kind, dense result rank, entry types
and enum range. Builder, inference and stage-entry checks use this contract.
CSE compares these semantic attributes: distinct declarations or an absent
declaration cannot be merged solely because input and dimensions match.
CSE hashes attributes as unordered name/value pairs, so insertion or rehash
order cannot prevent reuse. Operand and result-type order remains significant.
Identity/constant folding retains declared reshapes as semantic boundaries.
A reshape's existing `shape` attribute/operand remains the requested transform,
including inferred or runtime dimensions; it is not a disposable result cache.

## MatMul RHS transpose

`matmul_transpose_fold_pass` runs after constant folding and redundant-transpose
simplification, before tensor-view canonicalization. Attention fusion runs
earlier so its composite pattern still sees the original transpose.

For a floating-point `pd_op.matmul`, a validated RHS transpose that preserves
all batch axes and swaps only the last two axes is folded into the canonical
boolean `transB` attribute. The new flag is the old flag XOR true; the RHS
becomes the transpose's source. Rank, batch prefix, result type and all other
operands are unchanged. Existing quantized legalization remains separate.

Internal matrix operators use only `transA` / `transB`: SpineGraph
stores integer flags, and the PIR importer converts them to booleans without
renaming them. ONNX Gemm uses the same standard attribute names; no aliases are
retained internally. PE, matrix strategies and specialized constant-MatMul /
weight-pack operations use the same canonical names; a weight pack's RHS flag is
`transB`. The `spe_mmt4d_transb` kernel symbol describes the packed inner
layout and is independent of the original matrix transpose flag.

A shared transpose stays for its other users, and an exported transpose remains
a valid graph output even after its last MatMul use folds.
Permutations moving a batch axis do not match, even when extents happen to agree.

Runtime `pd_op.matmul_mmt4d` preserves `pd_op.matmul`'s nine operand slots and
supports right-aligned batch broadcasting in its shared Build, symbolic and
concrete shape inference. A known zero extent broadcast against one remains
zero. Symbolic extents remain unresolved until runtime binding. Default consumes
this representation directly for FP32/FP16 or F32-domain static INT8 QDQ with
fixed per-tensor encodings. Its scoped QDQ pass runs in the optional consumer
tail of `RunPassesFrontendCommon`, after the second shape inference and before
`RunPassesTargetSpecialization`. TileCompiler leaves that tail disabled. TileCompiler's runtime access mapping
and lowering explicitly require floating precision, equal operand/result rank
and equal batch extents; the shared representation does not expand that
consumer's broadcast/INT8 coverage.

Run `spacemit_ep_test_backend_tile_compiler` with
`--gtest_filter='TileCompilerFrontendMatmulTransposeTest.*'` for rank 2/3/4,
existing-flag composition, idempotence, shared/exported values,
and refusal of batch permutations. `TileCompilerRuntimeMatmulBiasTest.SpecializationUsesLogicalColumnsAndFloatEpilogue` checks that both flags survive
SpineGraph import and runtime specialization;
`TileCompilerMatmulAccessTest.ConstantWeightTransposeUsesCanonicalFlag` checks
constant-MatMul and packed-weight schemas with both RHS orientations. The E2E test
`TileCompilerE2ERuntimeMatmulTest.ColumnTilesPreserveRuntimeBiasAndTranspose`
retains numerical coverage of the resulting matrix flags and pack directions.

## Linear views

`matmul_view_fold_pass` folds
`Reshape(X) -> MatMul(W, bias) -> Reshape` into `MatMul(X, W, bias)` when the
final shape is exactly `X.prefix + [N]`. X has rank at least two, with any
static positive batch prefix. W is a rank-two initializer, A is not transposed,
and K, N and dtype agree. Bias is absent or a logical `[N]` vector. Transpose-B,
Gemm scales and operands remain unchanged. The direct row-view form also accepts
the constant INT8 ABI with f32 bias and per-tensor feature/output encodings;
its quantization operands are preserved unchanged. The Split form below also
admits that integer matrix contract.

The MatMul result cannot itself be exported, and all its users must be
equivalent restoring views. Inner and outer role declarations may be absent
or match the natural batch/spatial/channel signature of their respective
result ranks: zero or more batch axes, then spatial and channel. For example,
an input flatten to `[M,K]` with roles `[spatial,channel]` does not block the
rewrite. Conflicting declarations still block folding. A shared inner view
retains its shape and role declaration for its other observers; only the
MatMul edge bypasses it, and ordinary DCE removes the view if it becomes dead.

The same pass folds the complete private chain
`Reshape(X) -> MatMul -> [optional Reshape] -> Split -> per-result Reshape` into
`MatMul(X) -> Split`. A constant INT8 matrix may also have one private
column-bias INT8 Add between each Split result and its terminal reshape.
Every Add retains its operand order, bias, and six independent quantization
parameters; its three maps must be readable scalar per-tensor encodings and
any retained axis annotation must remain valid at the restored rank. The bias
is an i8 initializer vector matching that section. Adds are cloned at their
original position to preserve parameter dominance. This is row reframing, not
bias fusion: differing branch output encodings remain distinct.
The shared QDQ binder records these Adds' existing FP32 arithmetic as
`compute_dtype="float32"`; the row fold validates and preserves that attribute.
Omitted metadata retains the historical FP32 contract. Other computation
precisions, malformed metadata, explicit quantization-division metadata, and
unknown semantic attributes keep the original chain. This admission does not
broaden TileCompiler's pointwise arithmetic or change any quantization boundary.
This Split-chain rule requires singleton batch axes
before M/K. Every terminal shape must equal `X.prefix + [section]`;
a middle reshape, when present, must preserve the final N extent, and Split must partition
that last axis with static positive sections covering N. For example,
`[1,M,K] -> [M,K] -> [M,N] -> [M,1,N] -> [M,1,section] -> [1,M,section]`
loses all private reshapes. Direct `[M,1,K] -> MatMul -> Split` also matches
before row normalization introduces a middle reshape. Unequal section sizes and extra singleton batch
axes follow the same rule.

All Split branches must match before any mutation. MatMul, the middle reshape
and raw Split results must have no other consumer or exported handle. The
input reshape may stay alive for other observers. Its explicit role overrides
block folding; middle and terminal roles must be absent or natural. Natural
roles on the intermediate frame may be rebuilt only with this complete private
row-order proof. Final output types, order and role semantics remain unchanged;
the new Split uses the final axis of the restored rank and retains its section
operands. Cached logical result shapes are discarded for reinference. Graph
output handles are rewired before removing the old chain.

Linear view folding restores the natural `[B...,M,K] -> MatMul -> [B...,M,N]`
frame for both singleton and non-singleton batches. The complete static proof
must establish unchanged row order, K and N, exactly restored prefix,
initializer weights, matching floating dtypes or the validated constant INT8
ABI, legal transpose flags, absent or column-only bias, and compatible natural
role declarations. Matching
element counts alone are insufficient when the restored prefix differs.

A matrix may feed multiple restoring views only when every use is operand zero
of an equivalent validated reshape to that exact frame. Restored results may
have multiple consumers or be graph outputs. Exporting the original flat
matrix, a different restored shape, a runtime shape, incompatible roles or any
other direct consumer prevents the entire rewrite. All uses are checked before
mutation; the replacement matrix is inserted before the old matrix to dominate
every branch. Every restored output handle is rewired, stale logical-shape
metadata is removed, and ordinary DCE decides whether the input reshape remains
observable. The resulting MatMul owns the natural `B...SC` semantic signature
at residual consumers. Repeating frontend optimization preserves that frame.
The separate Split-chain rule above retains its singleton-batch restriction.

Target-specific row normalization runs later, immediately before algorithm
specialization. It may introduce flatten/restore views only when the selected
M microblock proves a strict reduction in padded blocks. Aligned matrices and
other cases with no padding savings remain naturally ranked; see
[loop_schedule.md](loop_schedule.md#shared-constant-matmul-rows).

## Split-column bias

`matmul_split_bias_pass` recognizes floating constant-weight MatMul, optionally
a static reshape preserving the final channel extent, then a last-axis Split
whose every output feeds one Add with a constant `[section_width]` bias. Either
Add operand order is accepted. Sections must be positive and cover all output
channels. Existing MatMul bias, non-unit Gemm scales, quantization, missing
branches, runtime bias or any observation of the pre-bias values prevents
fusion.

After all branches validate, emit `pd_op.concat(axis=0)` immediately before
MatMul with bias operands in **Split result order**, bind its `[N]` result to
MatMul operand 2, and replace each Add with its corresponding Split result.
Frontend does not read bias payloads or register a combined initializer. Add
graph outputs are updated; the later external-port pass materializes caller
outputs. Specialization retains responsibility for the kernel's f32 bias cast.

The shared constant-preparation analysis recognizes Concat only when every
operand belongs to the constant closure. Prepack hoists the Concat and subsequent
Cast into `module_init`; runtime-fed concat remains in forward. Init values have
independent materialized allocations. Bufferization records concat sections as
copy actions, checking normalized axes, rank, shape, dtype, coverage and overflow.
Each init action retains the complete output identity and explicit logical
subregion coordinates; generic `LowerInit` consumes that plan. General static
concat ranks and axes run once during preparation rather than each inference.

This arithmetic fusion is not bitwise equivalent for FP16: the original graph
rounds the MatMul output before Add, whereas the fused epilogue adds bias to the
f32 accumulator and rounds once. Validate against the original graph's
independent reference and full-model golden with the existing tolerances; do
not replace the golden or claim byte identity.

## Ordering and verification

After composite/QDQ passes and constant folding:

1. Existing transpose composition, constant scalar Gather to Slice + Reshape, tensor-view canonicalization, Concat–Slice whole-operand elimination, output-aware DCE.
2. Split bias fusion and MatMul view folding.
3. Tensor-view canonicalization, external-port copies and identity cleanup.
4. Closed DQ/Attention/Q FP16 precision adjustment.
5. MatMul dequantization fusion, external-port copy normalization, then final DCE.

The precision pass is independent of pattern fusion and follows FP32 QDQ
binding. Explicit DQ dtype overrides survive the final shape inference; ordinary
FP32 graphs and externally observed floating values keep their prior precision.

Split bias fusion runs before view folding so it exposes terminal branch views
in the same frontend invocation. DCE before MatMul folding removes dead view uses without weakening the private
value guard. Identity folding preserves declared reshape roles; transpose
composition preserves exported intermediate values. Running the full frontend
twice must leave the same structure and initializer bindings. Target-specific
row normalization belongs to Stage2 immediately before specialization and runs
only when the selected microblock geometry proves fewer padded M blocks.

Run `spacemit_ep_test_backend_tile_compiler` with
`--gtest_filter='TileCompilerFrontendCanonicalTest.*:TileCompilerMatmulRowsTest.*:TileCompilerMatmulAccessTest.*'`.
The canonicalization cases cover unrelated extents, relative shape targets,
real permutations, runtime shapes, ports, role declarations, broadcast bias,
branch order and rejection, constant versus runtime preparation, unchanged
initializer bindings, and full-frontend idempotence. The focused
`TileCompilerFrontendCanonicalTest.FlattenedMultiBatch*` cases check restored
residual roles for rank-three/four inputs, transpose-B and column bias,
rejection of changed prefixes/broadcast bias/conflicting declarations, and
stable repeated optimization.

Run `spacemit_ep_tile_compiler_e2e_test` with
`--gtest_filter='TileCompilerE2EMatmulTest.*'` for independent numerical
references, FP16/FP32, pitch/tails, and the canonical linear block at 1/2/4/8
workers. A separate rank-two row-strided concat case checks initialization
copies and reuse after input/output rebinding. New binaries and the matching compiler kit must be deployed for K3.
Full-model performance claims require the separately declared benchmark
protocol; structural simplification alone is not a timing result.

Multi-section init copies retain one explicit atomic preparation boundary. The
EmitC validator checks declared buffers and completion before dependent Casts;
see [bufferization.md](bufferization.md#constant-concat-preparation). Run
`spacemit_ep_test_backend_tile_compiler --gtest_filter='TileCompilerFrontendPreparationTest.*'`
for init closure, allocation/lifetime, self-read and producer-boundary regressions.

## External input role constraints

Rank-based graph-input roles are fallbacks. Before axis-role propagation, an
exact equal-shape binary join may constrain an external input from the other
operand's static semantic signature (including declared restored MatMul roles).
Identity adapters carry the constraint through shape-preserving unary, Cast
and Copy chains; it applies to every use of the same input. Ordinary Reshape, permutation and Slice
remain barriers; broadcasting does not establish this constraint. Conflicting
explicit constraints on non-singleton axes fail; differing singleton labels merge
to `kSingleton`. Unconstrained inputs retain the existing defaults.
`TileCompilerAxisRoleTest.*` checks branch consistency, fallback preservation,
view barriers and conflicting declarations.

A runtime MatMul can carry the same residual constraint back along its exact
free-axis relation: output M constrains lhs M, and output N constrains rhs N,
with `transA`/`transB` selecting the physical axes. Only external operands
reachable through the identity relations above receive these partial
constraints. The output does not determine K or input batch-axis roles; those
axes keep their fallback until independently constrained. Per-axis constraints
combine across all uses of the same external value, with non-singleton
conflicts rejected. This allows a runtime feature projection to join a constant
projection without relabeling an established pairwise-position producer.
Ordinary reshape/transpose and explicit producer signatures stay barriers.
`TileCompilerAxisRoleTest.*` in `spacemit_ep_test_backend_tile_compiler` covers the
partial mapping, independent-axis merging and explicit-position conflicts.

## Quantized single-path MatMul bias

Before ordinary QDQ binding, a private FP32 constant-weight
`MatMul -> Q -> DQ -> Add(constant bias) -> Q` may fold the bias into MatMul.
The intermediate encoding must be valid and matched; input/weight DQs and the
final Add output Q remain authoritative. This deliberately removes the
pre-bias rounding/saturation stage under the dense-bias approximation policy.
The normal binder then emits INT8 MatMul with real f32 bias and the Add's final
output encoding. No floating projection fallback is introduced. Bias DQ uses
its own parameters; the replacement is inserted at Add to preserve dominance.
Non-unit Gemm scales, unsupported attributes, existing bias, runtime weights,
shared/exported intermediates or incompatible final consumers block the rewrite.

The existing row-view fold also admits the constant INT8 MatMul operand ABI,
including f32 bias. Feature/output maps are per-tensor without redundant axis
annotations; weight axes are unchanged. Input K/output N and every quantization operand stay unchanged;
static shapes and all restoring consumers must prove the same row framing.
This row-view rule does not merge branch encodings. The earlier
`matmul_split_bias_pass` remains floating-only. The later real-output
`matmul_dequant_fusion_pass` below removes private branch output encodings
under a separate approximation policy.

The new single-path bias admission accepts a direct f32 initializer or DQ of
an i8 initializer with f32 output. It does not extend to i32 bias DQ: wide
integer subtraction can differ from the actual f32 DQ arithmetic. Existing
shared bias folding is unchanged. INT8 row reframing requires per-tensor
feature/output encodings; weight axes are unchanged.

## MatMul dequantization epilogue fusion

`matmul_dequant_fusion_pass` runs immediately after `attention_precision_pass`.
It recognizes constant-weight INT8 MatMul followed by a matching per-tensor
DQ to FP16 or FP32. It also recognizes a private last-axis Split whose every
section feeds a quantized Add of a constant INT8 column bias, then a matching
DQ. Add operand order and branch operation order are unrestricted; all final
DQ dtypes must agree. The rule is independent of model, shape and branch count.

Both forms produce `pd_op.matmul` with `precision="int8"` and an explicit
`out_dtype` of FP16/FP32. Input encodings remain in their original slots;
output scale/zero-point slots 7/8 are null, with no output quantization metadata.
The Split form retains the original section geometry after the real-output
matrix. Generic InferMeta preserves the explicit result storage type.

The pass validates all branches before mutation: static matrix geometry,
constant signed symmetric weights, per-tensor feature maps, per-tensor or
output-channel weight maps, matching producer/consumer encodings at each
removed boundary, unit Gemm scales and no transposed lhs. Matrix, Split and
Add integer intermediates must be private and not graph outputs. Unsupported
attributes, runtime weights/bias, missing branches, different real output
precisions or mismatched maps preserve the original graph. Final DQ values may
be shared or exported; their uses and output handles are redirected, with
ordinary copies preserving exported Split ports. The production pipeline also
re-runs external-port copy normalization after fusion.

Bias preparation remains explicit: emit a FP32 DQ using each bias's own scale
and zero point, then `concat(axis=0)` in **Split result order**. A pre-existing
constant FP32 matrix bias is combined with a normal FP32 Add. The frontend
neither decodes/concatenates payloads nor registers a combined initializer.
The existing constant preparation closure moves DQ/Concat/Add into
`module_init`; preparation materializes the real bias once, without forward
bias-concat work. The direct MatMul/DQ form retains its existing optional bias.

This is an intentional approximation: direct DEQUANT computes from the INT32
accumulator and adds real bias, removing the private MatMul output rounding and
saturation, and the Split form also removes each Add output's rounding and
saturation. Different branch output encodings can disappear because there is
no replacement integer output map; matching each original boundary is still
required. This is not a QDQ identity and does not authorize removal of an
independently observed integer boundary. Numerical accuracy and K3 performance
have not been validated for this change; verification is build/EPC compilation
and static generated-code inspection only.

## SE spatial mean and activations

`SEModuleFusionPass` recognizes `GAP -> Conv1x1 -> Activation0 -> Conv1x1 ->
Activation1 -> Mul(feature)`. Each activation independently supports `relu`,
`swish`, or `sigmoid`; the fused op records `activation0` and `activation1`.
Legacy operations without these attributes retain Swish/Sigmoid. Parameterized
Swish is not absorbed; the admitted Swish is the canonical alpha=1 operation.

The local GAP matcher also accepts a rank-four NHWC `pd_op.mean` over exactly
spatial axes 1 and 2 (equivalent negative or reversed axes are allowed), with
keepdims and result shape `[N,1,1,C]`. Both axis/axes and keepdim/keepdims spellings
must be typed and consistent when present. Batch/channel reduction, duplicate
axes, rank dropping, malformed attributes, and bound extra operands are rejected.
This recognizes the imported SEResNet mean without adding a pass or changing
unrelated reductions or layout conversions.

Both FCs must be real, unencoded, group-one pointwise convolutions with constant
OIHW weights, zero padding, unit stride/dilation and NHWC shape chain C -> c0 -> C.
Conv and Pool activation epilogues are not composed into SE: only absent,
empty, or `None` activation with absent/empty parameter arrays is eligible.
Final Multiply, FCs, activations and GAP must not carry bound encoding slots.
Complete INT8 SE candidates deliberately promote their interior to FP16,
bypassing matching activation QDQ. Both FC weights may come from constant DQ;
the binder evaluates their actual encoding and retains feature/gate/output
encodings in the eleven operand slots. Partial or mismatched encodings retain
the original chain.

An omitted first activation may be recovered as ReLU only when the direct,
matching per-tensor signed INT8 QDQ between the FCs has zero point -128 and
a known finite positive scale: its decoded lower bound is exactly zero.
Other encodings do not imply ReLU. The interior promotion drops its rounding
and upper saturation, while retaining this zero lower bound; no node names
or model identities participate in the decision.
 This promotion does not claim bitwise integer-chain equivalence.
Observable intermediate results and their source chains remain live. Numerical
lowering and preparation lifetime are described in [op_strategy.md](op_strategy.md#pd_opse_module-prepared-attention-and-tiled-multiply).

## Rank-four additive-mask attention

The existing Attention fusion pass recognizes private floating rank-four
`QK -> [scale] -> Add -> Softmax -> PV` cores as `pd_op.attention` with a
fourth `attention_mask` input. A second ordered Add instead produces
`pd_op.swin_attention` with required `attention_mask` and `shift_mask` inputs.
Q/K geometry is `[B,H,S,Dq]`, V/output `[B,H,S,Dv]`; independent V width is
preserved. QK may use `transB=true` or a proved `[0,1,3,2]` K transpose.
Softmax must normalize the last score dimension. Other reduction axes keep the
source graph unfused.
After structural fusion, the same pass independently absorbs one eligible
private Q/K/V scalar Multiply or exact power-of-two Divide into its existing
scale attribute. The attribute must be omitted or equal to one; the factor
must be nonunit, finite, same-dtype and exactly representable, with a complete
initializer payload and supported floating arithmetic attributes. Failed
proofs, runtime/per-channel factors and shared/exported scale results retain
the original input SSA while the masked core stays fused. Unit factors remain
in SSA so repeated optimization cannot peel another rounding stage. Earlier
scales and existing nonunit attributes are never combined. This step also
accepts already-native masked operators; it does not newly admit opaque
post-transpose K arithmetic or move an operation across a transpose. Score
scaling remains before both additions. The two masks are not summed or moved
across rounding stages.

An exact score view `[B,H,S,S] -> [1,B,H,S,S]`, the later Add, and the inverse
view may be absorbed after validating the actual static reshape specifications.
Only a leading singleton is removed from a rank-five shift-mask tensor; lower
rank broadcast masks remain unchanged. Arbitrary batch/window flattening is
not transparent. Both masks must broadcast into the unchanged score shape
and have the same floating dtype. The matcher handles either Add operand order
and optional null epilogue slots, while rejecting extra live operands,
unsupported arithmetic attributes and ambiguous score paths.

Every removed score, Add, view and probability value must be private and not
a graph output. Shared Q/K/V and mask producers remain intact. Outer head-merge
views stay outside the masked core; packed/QDQ matcher priority is unchanged.
These operations survive frontend optimization and use independently validated
contrib lowering. Their shape and arithmetic
contract is documented in [operator_call.md](operator_call.md#attention-contract).

## Shared-weight dual-branch batch merge

`SharedWeightBatchMergePass` runs at the end of `RunPassesFrontendCommon`,
after every QDQ propagation and fusion round (both structural and
Default-consumer-specific) so inserted axis-0 `Concat`/`Split` views never
interfere with Q/DQ binding or demote INT8 ops to floating point. When at least
one region is merged, a scoped cleanup runs `ConcatSliceEliminationPass`,
`GraphDeadCodeEliminationPass`, `ExternalPortCopyPass`, `IdentityOpCleanPass`,
and (when `infer_shapes` is enabled) `RunPassesInferShape`; single-branch models
with unique weights return in linear time with no IR changes and no extra passes.

It detects connected isomorphic dual branches that share constant weights
(seeded by `pd_op.conv1d/2d/3d`, `pd_op.conv1d/2d/3d_transpose`, and constant-RHS
`pd_op.matmul`) and merges each region along batch axis `0`
(`2 x [B, ...] -> 1 x [2B, ...]`) so shared weights are loaded once per merged
invocation instead of twice.

Only an explicit fail-closed whitelist of batch-independent operations may join
a region (conv/conv_transpose/constant-RHS matmul, normalizations with
normalized reduction/channel axis `!= 0`, elementwise unary/binary with
batch-broadcastable shared parameters, spatial pooling, per-tensor or non-batch
per-channel `quantize_linear`/`dequantize_linear`/`requantize_linear` with
matching encodings, `pad` with zero batch paddings, non-batch
`split`/`concat`/`slice`/`softmax`, `transpose` with `perm[0] == 0`, and
`depth_to_space`). Every merged pair must agree on semantic attributes,
metadata, non-batch dimensions, and shared parameters/QDQ encodings.
Before rewriting, the pass verifies:
1. **Distinct inputs**: at least one external paired activation input has
   `va != vb` (identical-input duplicates remain CSE candidates).
2. **Quotient-graph acyclicity**: contracting every merged pair in the block DAG
   must remain acyclic (verified via Kahn's algorithm) so SSA dominance holds
   after emitting merged operations.
3. **Profitability and peak memory**: unique shared weight bytes must meet both
   `min_shared_weight_bytes` (default 32 KiB) and
   `min_weight_to_boundary_ratio` (default `1.0`) against entry/exit boundary
   bytes, and no single merged activation tensor may exceed
   `max_merged_tensor_bytes` (default 64 MiB).

Entry boundaries emit deduplicated `pd_op.concat(axis=0)` nodes, internal edges
connect directly without intermediate views, and escaping outputs emit
`pd_op.split(axis=0)` when both halves escape or single-sided
`pd_op.slice(axis=0)` when only one branch has an extra external consumer (for
example, a left-image attention head). Pure entry/exit fringe conversions that
would widen boundary element bytes (such as an entry `quantize_linear` `f32->i8`
or exit `dequantize_linear` `i8->f32`) are trimmed from the region so boundary
`Concat`/`Split` views operate on the narrower dtype while interior `DQ/Q/Cast`
chains stay merged. All graph-output handles are updated via
`ReplaceValueAndOutputs`; adjacent inverse views are then folded by
`ConcatSliceEliminationPass` and caller-port copies are inserted by
`ExternalPortCopyPass`.

## Concat–Slice and Split–Concat view elimination

`ConcatSliceEliminationPass` runs in `RunPassesFrontendStructure` immediately
before the existing output-aware DCE (and again in the post-batch-merge cleanup
when `SharedWeightBatchMergePass` rewrites a region).
It iterates to a fixed point over three exact element-selection identities:
1. **Concat–Slice whole-operand elimination**: replaces a static unit-stride
   Slice when its ND region selects one complete operand through one or more
   nested Concats. The operand can be first, middle or last, and successive
   Concats may use different axes. A complete intermediate Concat result is also
   a valid replacement.
2. **Split–Concat inverse elimination**: replaces `Concat(Split(X, axis=a),
   axis=a)` with `X` when all split outputs appear in exact order along the same
   normalized axis and reconstruct the entire tensor with matching metadata.
3. **Concat–Split inverse elimination**: replaces `Split(Concat(...), axis=a)`
   with the matching source operands when every split result selects a complete
   operand through one or more nested Concats with matching `DenseTensorType`.

The admitted PIR is a one-input Slice with explicit typed
`starts`/`ends`/`axes`/`strides` arrays, a one-input static Split with validated
`split`/`sections`/`num`/`num_outputs` sections, and flat-input Concat with a typed `axis`
attribute. Bounds must already be normalized and within the input dimensions;
all strides are one. Negative axes are normalized after range checking, but
negative/sentinel bounds, runtime parameters and alternate generic-builder
forms are left unchanged. Tensor dimensions must be static and positive.
Every traversed Concat and Split is checked for equal rank, dtype, layout,
LoD/offset, non-axis dimensions and overflow-safe axis sums matching its
declared results. Slice's derived result shape must match its declaration, and
every final selected operand type must exactly equal the replaced result type.

At each Concat the full selected interval must lie in one operand interval;
subtract its prefix offset and continue. A crossing interval or partial region
at a non-Concat endpoint is not rewritten. These are element-selection
identities: no data payload assumptions, new partial views, reshapes or
numerical changes. Only the matched consumer (`Slice`, `Concat`, or `Split`) is
replaced and erased, using graph-output-aware SSA replacement. Shared/exported
producers remain intact; existing DCE removes only those no longer needed. The
pass neither requires exclusive producer users nor changes backend view
ownership or port-copy policy.

### Native Attention semantic view boundaries

After native rank-four Attention/SwinAttention, an exactly proved transpose
`[B,H,S,Dv] -> [B,S,H,Dv]` followed by a static head merge to `[B*S,H*Dv]` or
`[B,S,H*Dv]` declares existing reshape result roles `[Spatial,Channel]` or
`[Batch,Spatial,Channel]`. This names independent matrix rows without weakening
generic mixed-role reshape checks. Independent V width, static attributes, dtype
and checked products are validated. SSA and observers are untouched; conflicting
existing role declarations are not overwritten.

A high-rank external/init parameter reshape with no activation layout defers role
resolution only after checked shape/type validation. A validated Attention mask
consumer supplies right-aligned score roles `[Batch,Batch,Spatial,Spatial]`, with
Singleton for unit dimensions. Unanchored views remain unresolved errors; this is
not a generic high-rank input layout default.

## Shared frontend and Stage2 for Default

The import result owns live ports and constant data. Each synchronous pass
pipeline attaches a borrowed `PirGraphContext` once per pass. Replacements
update the output list, and DCE and CSE read that list at execution time.
The input list is read-only and generated constants append directly to
`TensorDataContext`. The non-semantic source property follows the primary
computation through rewrites and does not participate in attribute matching.

`SpineGraphImporter` retains aligned input/output names and Values, ordered
initializer bindings and source-node provenance on result Values. The source
graph must outlive its borrowed node pointers. Conv import distinguishes
`pd_op.conv1d`, `pd_op.conv2d` and `pd_op.conv3d`. For Conv and Pool, the
ORT NHWC domain takes precedence over explicit `data_format`. Both consumers
default to the rank-appropriate channel-last format when neither is supplied.
Both preserve logical rank zero, unknown rank and distinct BOOL/UINT8 types.
An explicit Cast target must agree with the logical output type.

`DefaultFrontendOptions(level)` and `TileFrontendOptions(level)` construct
value-only policies at the execution entry. Both enable the attention precision
pass for `level == 1`. Default requests inference around structural rewrites,
Max transport, dynamic MatMul and all six [QDQ bindings](qdq_representation.md).
TileCompiler defers inference until input binding and uses the shared binder.
The common driver runs the extension pass after the requested shape inference.
The pass reads immutable encoding data from the current graph and checks each
candidate before rewriting it.

`FrontendPassOptions::qdq.fuse` controls the structural, extended and cleanup
binders. Composite matching, legalization, propagation and the separate
MatmulDequantFusion pass have their own ordering. Max transport runs before
the extended bindings and shared requantization cleanup. Shared-weight batch
merge follows all QDQ rounds. A successful merge triggers view cleanup, DCE,
port repair and the requested inference.

Stage2 passes the resolved target and `TargetSpecializationOptions::algorithms`
to the specialization pass. The MatMul policy controls vector promotion,
prepacked transposed A, a fixed positive RHS matrix requirement and the
quantized initializer prepack check separately. Conv policy controls the
FP32 single-output reduction, the ConvTranspose plan and real-output INT8
ConvTranspose. Dynamic activation zero points have their own switch.
`DefaultSpecializationOptions` also enables in-place ConvAdd.
`TileSpecializationOptions` forwards the dump prefix. Both preserve the
caller's `disable_float16_epilogue` setting.

Default and TileCompiler select their frontend target through
`cinn::common::MakeSpacemiTTarget(executor.GetBackendHandle())`. The selector
uses the backend's core architecture and retains the exact supplied handle,
including a generic host-simulation instance:

| Runtime backend | Core architecture | Named target | ISA / vector length |
| --- | --- | --- | --- |
| `spacemit-k1` | A60 | `SpacemiTK1Target` | IME1 / 256 bits |
| `spacemit-k3` | A100 | `SpacemiTK3Target` | IME2 / 1024 bits |
| `spacemit-k3-x100` | X100 | `SpacemiTK3X100Target` | IME1 / 256 bits |

Named constructors without a handle bind their named runtime backend. Use the
selector without arguments to follow the process default; it rejects invalid
or unsupported backend handles rather than assuming K3. An explicitly passed
handle is never replaced with a named backend, since doing so would also change
worker and TCM ownership. `MakeTargetCapabilities` continues to obtain resources
and ISA from SPERT and `SpineCoreInfo`; target construction adds no duplicate
ISA/VLEN/TCM table and does not pin the SPMD thread count. Kernel-artifact
availability remains a separate capability constraint.

Stage2 includes matrix-row normalization, algorithm specialization, epilogue
fusion, Default-only ConvAdd fusion, DCE, CSE, weight copies and prepack hoisting. Conv1D/2D/3D with fixed
weight/channel/reduction dimensions, and constant-RHS MatMul with fixed K/N,
become algorithm ops with explicit packed inputs and block attributes even when
N/spatial/M extents are symbolic. Default consumes those contracts directly.
The new `conv1d_im2col_mmt4d` and `conv3d_im2col_mmt4d` schemas do not imply
TileCompiler ND grouping/lowering/codegen support; that consumer still rejects
unimplemented algorithm families explicitly. ConvAdd is enabled only by the
Default entry, after specialization and activation fusion and before init/forward
separation. TileCompiler never requests this destructive native algorithm.
Static Conv2D retains its existing
expanded/depthwise/direct/MMT4D selection policy.

Default additionally enables FP32 single-output pointwise convolution through
the existing `conv1d/2d/3d_im2col_mmt4d` identity with
`mb=1,nb=1,kb=1,perm_inner=false`. Eligibility requires immutable weights,
group one, one output channel, positive fixed IC, unit spatial kernel,
stride/dilation one and zero effective padding. Spatial/batch extents may stay
symbolic. The existing module-init weight-pack closure produces `[1,1,C,1,1]`
and keeps its ownership across shape changes. The native dispatch performs
the complete FP32 channel reduction before bias and clip, using bounded
per-worker CN/output tiles and an external scratch fallback. FP16 and INT8
retain their existing matrix contracts. TileCompiler keeps
`fp32_conv_reduction` disabled. This choice requires no NB1 matrix artifact,
SPE call or lowering.

### Symbolic shape policy

Shared optimization accepts symbolic dimensions. A pass needing concrete
geometry checks each candidate and leaves it unchanged when required dimensions
are unresolved. Conv/constant MatMul packing requires only fixed RHS geometry
and matching known input channels/K. When activation C/K is symbolic, the
immutable weight and Conv group count prove its only legal value; specialization
keeps the input type symbolic and validates the actual value at shape binding.
Batch/spatial/row dimensions are not an eligibility condition. Static neighbors
still specialize. Known malformed ranks,
attributes, dtype relationships, dimensions and SSA dominance remain errors.
Whole-operator static ABI checks and global concrete-shape admission remain
TileCompiler lowering responsibilities; shared Stage2 validates known concrete
contracts locally.

`RunPassesFrontendCommon` first folds shape-derived Reshape parameters.
A successful fold refreshes block metadata. Structural processing repeats
the fold only if this refresh or an intervening shape inference could have
exposed another opportunity. `Inference::kAroundStructure` runs inference
before and after structure. `Inference::kDeferred` leaves inference to the
TileCompiler shape phase after binding concrete inputs. The structure-only
helper always attempts the initial fold, honors the scaled MatMulInteger,
shared fusion and attention settings, and omits inference and the tail.
Preparation defers operations with unranked input tensors until binding supplies
a rank. Shape-preserving algorithms, including SE, follow the current input
axes even when a previous invocation left a concrete result type.
Both consumers call
`RunPassesInferShape(imported, phase, runtime)` in
`src/paddle/frontend/passes_infer_shape.cc`. The program-only overload is a
preparation entry for pass pipelines and hand-built PIR.

| Phase | Legal inputs | Required results |
| --- | --- | --- |
| `ShapePhase::kPrepare` | Current types, original input symbols and immutable constants | Known dimensions and symbolic relationships. Passing a runtime scope is an error. |
| `ShapePhase::kBound` | Concrete input types and optionally a call-local `TensorDataContext::RuntimeDataScope` | Concrete dense geometry and a validated target for every operand-driven Reshape before layout or dispatch. TileCompiler supplies no runtime payload. |

Each walk uses a fresh per-program inference context. Original ONNX
`dim_param` identities survive rebinding. An earlier result type cannot prove
a target in a later call. Temporary payloads and derived integer values are
discarded before publication, including those behind a `module_init` yield.
`ShapeConstraintIRAnalysis::TryGetShapeOrDataForValue` observes an entry
without backtracking or seeding a missing one from the result type.

`InferMetaInterface` computes concrete geometry. The symbolic interface
propagates relations and small integer values over the same SSA edges. The
walk processes nested blocks before their parent and maps every `cf.yield`
operand to its corresponding `module_init` result. At each result it checks
the two current deductions, reports incompatible shapes with the operation
and result index, and applies proven dimensions before visiting users.
The SSA value, dtype, layout, LoD and offset remain stable. This includes a
scalar result and a tensor with a zero-length axis.

Conv, ConvTranspose, Pool, MatMul, Copy, SE and expanded permutation use their
own inference interfaces. Packed weights keep immutable logical geometry,
including the unpadded MatMul N. Conv recomputes SAME/VALID padding from the
current input, kernel, stride and dilation. The caller commits concrete
`pads` and `paddings` on semantic Conv and `paddings` on algorithm Conv.
Expanded permutation applies logical padding before covering the last
expanded tap. Pool and ConvTranspose keep declared padding for redispatch
and use their shared geometry helpers for each frame. Fixed block sizes and
packed constants remain unchanged.

### Integer shape expressions

The source-graph resolver runs before PIR import and supplies constant Slice
bounds. PIR folding visits the dependencies of each Reshape target using the
symbolic interfaces before running full inference. It replaces only proved
targets, updates external output handles and leaves unrelated types untouched
for deferred inference. Both paths use `paddle/common/shape_expression.h`.

* The analysis tracks I32/I64 scalars and vectors of up to 64 elements.
  The final target separately obeys `DDim::kMaxRank`. A zero-element vector
  is a known scalar target. Broadcasting it with a unit vector preserves
  length zero in either operand order.
* Gather normalizes negative indices and Slice uses `NormalizeSliceRange`.
  Narrowing must preserve the integer. Overflow, division by zero and an
  out-of-range index prevent a proof. An unresolved target remains an SSA
  operand during preparation and fails binding when it is required.
* Under `allowzero=0`, a target zero copies the corresponding current input
  extent. Replacing a symbolic target by that marker requires proof of equal
  axes, including the zero branch of a nested Reshape. Independent unknown
  dimensions do not establish equality. With `allowzero=1` a literal zero
  cannot accompany an inferred extent.
* Dynamic Reshape validates the raw target using the same infermeta rule
  as an immutable target. Dispatch consumes the resulting type. No runtime
  payload is saved as an IR attribute. Static view rewrites additionally
  require immutable parameters, matching declared geometry and preservation
  of observable graph outputs.

Default includes the values of runtime integer inputs that determine Reshape
targets in the [executor cache](../architecture.md#动态形状缓存) signature. A miss
binds the same snapshot during `kBound` inference. A historical hit restores
concrete SSA types, padding attributes, layouts and forward dispatches.
Both paths retain the existing OperatorItems and structural specialization.

Source provenance uses nonsemantic Value properties propagated by shared
replacement helpers, so strict schema matchers do not see diagnostic source
attributes. `SourceOf` reads the surviving computation directly, including
nested preparation operations. A fused real MatMul retains the source matrix
operation and an encoded SE retains its scaling Mul. Graph output handles are updated
before any defining operation is erased.

### Preparation and runtime consumers

Floating Conv bias keeps its declared type through semantic optimization.
Stage2 specialization alone inserts the required FP16-to-FP32 bias conversion
using `CastBiasToF32`, then selects the ordinary or HP epilogue representation.
There is no separate frontend bias-preparation pass. Constant casts hoist into
init; casts of runtime bias remain in forward.

Resolvable `reshape`, `squeeze`, and `unsqueeze` literal operands are folded into
`shape` or `axis` attributes before execution planning. A literal used only for
these operands can be erased once no SSA use or graph output refers to it.
Prepack hoisting partitions a pure, constant-fed closure into `pd_op.module_init`
and exports persistent results through `cf.yield`. This includes constant bias
DQ, F16-to-F32 bias conversion, literals, weight packs and epilogue parameter
preparation. Constant Q/DQ preserves the declared result dtype; a FLOAT16 result
must retain its rounding before any widening cast. Dynamic data remains in the
runtime graph. Constness follows the shared purity and dependency rules, never
merely zero operand count.

Default creates OperatorItems on the first call to `BindForwardPlan`. It plans
persistent prerun outputs and executes preparation once in dependency order
using scalar/RVV. Each Item selects kernels at dispatch creation and binds
its geometry once before use. Subsequent forward bindings update geometry
on the selected dispatch without repeating constant preparation. Persistent
outputs remain separate from runtime storage. Each
prerun operation is an ordinary OperatorItem/ComputeDispatch writing externally
planned output memory. Runtime dispatches have no Prepare/key phase or private
packed payload allocation. Runtime OperatorItems consume the prepared Values,
including multiple-output HP parameters, without copying them into a second
owned buffer or reconstructing a semantic weight layout.
Current preparation consumers include copy, `pd_op.assign_value`,
Conv/MatMul weight packing, col_sum, col_scale, colsum_colscale_hp and Concat;
arbitrary new preparation ops require a registered consumer. ConvTranspose
packing is not yet migrated to Default.

Default owns stable DLTensor records shared by consumer items. Each record
publishes element strides and retains its checked byte layout for storage
planning. Redispatch derives kernel byte pitches from the descriptor geometry.
BindRuntimeBuffers updates data addresses before launch. Workers read the
current data pointers through the item's original descriptor lists. Forwarded or duplicate graph ports are materialized by explicit
CopyOp results where shared Stage2 has not already produced distinct outputs;
Predict has no implicit final copy.

Runtime memory planning runs on both redispatch and historical plan restoration.
It groups compact views and explicit inplace versions, then reuses
expired storage ranges in aligned 8 MiB arenas. An ordinary output cannot reuse
an input still read by that same operation. Oversized tensors use dedicated
whole allocations. Each SSA value retains its own shape/stride descriptor;
exact views share a base while inplace versions preserve distinct read lifetimes.
Copy remains a materialization boundary. Internal groups may anchor to one caller
output; read-only input/persistent roots and duplicate outputs need explicit copies.
BindRuntimeBuffers propagates the chosen bases before workers execute, without
changing OperatorItem pointer vectors. The prerun list and persistent values remain
unchanged across shape changes. Program inputs and outputs are excluded from
both plans and bound to caller buffers only at invocation.

The shared external-output-copy rule protects persistent storage from caller
rebinding. Runtime outputs retain direct caller binding; prepared graph outputs
are copied by explicit runtime operations on each invocation. Constant values,
shapes and dtype cannot change after preparation.

### Remaining native coverage

Default handles the existing semantic Conv/Unary/Binary/Pool/MatMul/tensor
families and the migrated Stage2 algorithms. Requantize and expanded single-axis
permute have dedicated native dispatches. Swish/Gelu use existing unary
implementations. LayerNorm, Attention, SwinAttention, SE and YoloDecode have
native Default consumers. Default Attention and SwinAttention share the
strided Attention dispatch. SwinAttention passes five input descriptors in
PIR operand order and uses a separate output descriptor and per-worker workspace.
YoloDecode consumes the shared six-input FP32/FP16 fusion result through the
existing contrib metadata-Prepare/worker-Forward ABI. The optional raw-layout
rewrite and legacy custom ONNX schema remain unchanged.
The shared fusion accepts a source scalar divisor as well as `[1]`, and inserts
an operation-local unit-vector reshape only after proving the complete pattern.
This keeps Default's logical scalar import policy and other scalar consumers
unchanged while satisfying the existing six-input ABI. Runtime views share
storage; initializer views use the common constant preparation path.
The registry, rather than a private optimizer predicate, defines this execution boundary.

The standalone activation, semantic ConvExpand and transpose-rewrite pass APIs
remain available for direct use and tests. Default no longer runs a separate
sequence of those passes: its transformations follow the complete shared
pipeline, including specialization's transpose normalization and epilogue
fusion. Existing tests that require semantic-only IR or consumer-scoped unary
QDQ must instead verify the shared output contract and executable behavior.

### ND matrix packing and fill operands

`pd_op.conv1d_im2col_mmt4d` and `pd_op.conv3d_im2col_mmt4d` use the existing
nine-slot matrix ABI: feature, packed weight, bias, min, max, fill, scale,
correction, output zero point. Strides/dilations/kernel_size have spatial rank
entries; paddings lists all leading sides followed by all trailing sides. NWC
and NDHWC are the channel-last formats. `logical_weight_shape` preserves
`[OC, IC/group, spatial...]`; `padding_algorithm` preserves SAME/VALID policy
across runtime shape changes. Ordinary bias is FP32; an explicit final cast or
HP parameter preparation produces FP16 bias for the HP epilogue.

The matching `conv1d_mmt4d_pack_weight` and `conv3d_mmt4d_pack_weight` operations
carry nb, kb, perm_inner and group. They consume logical O/I/spatial weights and
produce `[group, ceil(OC/group/NB), ceil(K/KB), NB, KB]`, swapping the final axes
when perm_inner is true. K traverses spatial taps then input channels. Flattening
the spatial prefix into the height parameter of the existing scalar 2D pack
preserves this order: 1D uses height 1 and its kernel width; 3D uses height KD*KH
and width KW. The shared pass hoists constant DQ/cast/pack closures, so an
unfused asymmetric-weight QDQ convolution keeps its explicit DQ and uses a
floating packed consumer; no asymmetric fused INT8 correction ABI is implied.

The explicit fill tensor covers the whole rounded reduction row
`ceil(K/KB)*KB` as well as the feature-channel range. This is required by IME2
missing-row feature packing, which can read beyond the logical channel vector.
Depthwise fill covers `ceil(C/NB)*NB`, including the last channel block. These
shape-independent tensors are prerun results in persistent memory; consumers
must not rebuild or privately extend them during dispatch initialization.

The existing `disable_float16_epilogue` compile option is passed into shared
Stage2 by both Default and TileCompiler. It participates in specialization
before MB/NB/KB selection; runtime dispatch cannot switch the published
epilogue/packing ABI. INT8 HP admission proves every channel scale and the full
folded bias `bias / output_scale - input_zero * weight_sum * combined_scale +
output_zero` is representable as finite FP16. The proof reads immutable
initializer or bias DQ/Cast/copy closures without replacing their explicit
prerun operations. Unknown or unsafe closures retain the ordinary epilogue.

Shared no-output-Q Conv fusion admits Conv1D/2D/3D as INT8 computation with
FP32/default or FP16 output. It uses the existing MMT4D DEQUANT path and preserves
observable DQs and real outputs. With an output Q, Conv1D/Conv3D reuse the same
validated Conv binder and constant-bias folding. Unsupported encoding,
accumulation range or activation bounds retain explicit Q/DQ. Conv2D retains
its existing integer-output and HP admission. Direct1D may specialize K1
INT8 output or K3 FP32 output using the corresponding existing kernel; its
rank-three schema and six-dimensional prepared weights remain explicit.
The downstream TileCompiler rank-one lowering boundary is unchanged.

### Canonical native registry and Pool consumers

Default dispatches the final operation name directly. It has no ONNX alias
registry or reverse attribute mapping; the shared importer translates
LeakyRelu alpha to negative_slope, Swish alpha to beta, and Selu gamma to scale,
as it already does HardSigmoid alpha/beta to slope/offset. Source provenance
remains diagnostic. The native PRelu consumer retains directional broadcasting
checks after runtime shape binding.

Shared global Pool algorithms are named `pd_op.poolnd_global_avg` and
`pd_op.poolnd_global_max`; their schema, specialization, SPMD registrations and
lowering use those exact names. Global shape inference and Default reduction
accept rank 3/4/5, preserving N/C and reducing all spatial axes to one. The same
NC kernel ABI consumes the checked spatial product; no new kernel is needed.
TileCompiler global lowering retains its existing rank-four boundary.
Native local Pool1D/Pool2D/Pool3D use explicit rank-specific operators and a shared
valid-tap scalar/RVV fallback. Pool2D retains its existing row-table fast path. The shared frontend imports, infers and specializes
all three local ranks, with six operand slots; global keeps five. Local1D/3D
execute through Default, and TileCompilerBackend rejects those local ranks
before its name-based claim set because no new tile lowering is provided. Import selects the concrete Pool type independently of symbolic
extents and ceil mode; there is no generic `pd_op.pool2d` intermediate.
Stage2 adds target block attributes and prepares the optional local pad without
changing the operation type or operand positions. Before Stage2, `mb`/`nb` are
absent; prepared operations retain their existing scheduling metadata.
Only window-to-global equivalence needs a spatial coverage proof. The concrete
window schema retains `padding_algorithm`, ceil, dilation and divisor attrs;
shared geometry resolves SAME/VALID/EXPLICIT at shape refresh and native
redispatch without changing the immutable policy. A symbolic channel dimension
uses an empty optional pad operand, never a negative-size constant. Native
ND fallback and row-table kernels do not consume this pad operand. ND tap tables
use external per-worker workspace; complete interior windows slide the table
along the final axis, while boundaries rebuild validity and declared-pad
divisors. There is no fallback Run allocation or public runtime-tap call.
Floating and static INT8 average support ceil/non-square geometry in all three
local ranks. INT8 average supports independent per-tensor encodings;
maximum preserves its input encoding and retains explicit output conversion.
The new valid-tap kernels do not consume a pad vector. TileCompiler lowering explicitly retains
its floor-mode boundary.

The shared identity cleanup removes a local one-point, unit-stride, zero-pad
pool only after validating its complete shape/type and semantic attributes.
A bound INT8 pool becomes an explicit five-operand requantization, retaining
both input and output encodings; equal output shape alone never proves identity.


### Canonical view schemas

The shared importer emits `pd_op.squeeze`/`pd_op.unsqueeze` with `axis`, folds
immutable integer axis/shape operands into a single attribute, and preserves
symbolic activation extents. Negative axes normalize against input rank for
Squeeze and output rank for Unsqueeze; duplicates and invalid axes fail.
Default preserves logical rank-zero tensors; TileCompiler's existing scalar
storage adaptation remains controlled by its import option.

`pd_op.flatten` collapses inclusive `start_axis`/`stop_axis`. ONNX Flatten's
prefix and suffix products therefore lower to at most two range Flatten ops;
empty prefix/suffix uses Unsqueeze. Inference preserves both symbolic products.
Default backend validation and import share the logical rank/axis check: input rank must
be known and axis must be an integer in `[-rank, rank]` (default1). Negative axes
normalize once; both endpoints remain legal. Unknown rank is rejected during
backend validation after import, including axis0, instead of being treated as a scalar. A declared
rank-zero scalar supports axis0; a rank-one unit vector remains rank one.
Known rank with symbolic extents remains supported without requiring static
products.
Reshape handles zero-copy dimensions and one inferred extent without dividing
by a zero known product. Identity imports as existing `pd_op.assign`, which
IdentityOpClean can fold while updating graph outputs. ExternalPortCopy later
materializes independent caller outputs. Constant views use the shared pure
preparation rules, and native consumers also support residual view operations.


## Default reduction and legacy Softmax family

Default enables consumer-scoped Max DQ propagation and Mean/Sum QDQ binding in
the common frontend's tail, after its second shape inference. Only Default obtains the five-slot encoded Mean/Sum;
Max remains one code operand and changed output encodings stay requantize.
Softmax and LogSoftmax import normalize the ONNX axis. Opset <=12 (default axis 1)
uses `reshape(shape=[0, ..., -1])`, the corresponding single-axis normalization at
`axis=-1`, and a reshape back to the input shape. Opset >=13 keeps its single axis (default -1). Static
restoration uses a shape attribute, making older schemas with fully static,
positive dimensions available to TileCompiler without runtime shape operations.
TileCompiler rejects legacy dynamic/empty shapes; Default retains those forms.
Known-rank dynamic restoration
uses `pd_op.shape64(original_input)` as the final reshape's shape operand.
The Default Shape64 item writes current I64 dimensions at runtime; infermeta,
symbolic inference and reshape redispatch derive the target from that source
metadata, never from mutable constants or a not-yet-executed shape buffer.
Multiple unknown dimensions retain their original symbols. Reshape cancels
copied dimensions before inferring `-1`, including copied zero extents.
Both backends consume standard single-axis Softmax and LogSoftmax with unchanged output
shape and dtype, and surrounding views use their normal layout planning.

## Default-only extended normalization schemas

`pd_op.rms_norm`, `pd_op.simplified_layer_norm`,
`pd_op.skip_simplified_layer_norm`, `pd_op.instance_norm`, and `pd_op.group_norm`
carry ONNX semantics instead of the former unused Paddle training schemas.
RMS/Simplified use `axis`; spatial normalization uses explicit `channel_axis`,
and Group additionally records `groups`, `group_affine` (opset18/20), and
`round_normalized` (opset21+). Only FP32 `stash_type=1` is admitted.

RMS/Simplified operand slots are `[x, scale, xs, xz, ys, yz]`; Instance/Group
slots are `[x, scale, bias, xs, xz, ys, yz]`; SkipSimplified slots are
`[x, skip, scale, bias, xs, xz, ss, sz, ys, yz]`. Encoding slots are empty in
floating form. RMS, Instance and Group have exactly one Y result and no
`output_mask`. Only Simplified/SkipSimplified use `output_mask` to preserve
requested ONNX result positions.
Simplified's optional inverse RMS has every normalized suffix dimension equal
to one. Skip results are Y, zero mean, inverse RMS, and pre-normalization sum.
Omitted holes before a later result receive valid reduced tensor types; no
undefined result enters runtime memory planning.

Default-scoped QDQ binding preserves floating affine dependencies and only
fuses the primary output when all auxiliary results are unobserved. The
dispatch invokes separate DQ, floating normalization and Q kernels, using
FP16 intermediates with FP32 accumulation in externally planned worker buffers.
Default groups these items with LayerNorm in `spine_norm.cc` and uses one
compile-time-specialized norm dispatch. Each family retains a distinct public
floating kernel entry point; private typed policies share row mechanics and
preserve the family's arithmetic and output contract. Q/DQ remains dispatch
orchestration; no new quantized-normalization wrapper is introduced. Existing
TileCompiler LayerNorm floating/quantized kernel ABIs remain unchanged.
Shared frontend schema registration does not make these forms legal for TileCompiler: there
is no new TileCompiler capability, SPMD interface, lowerer or CodeGen call.
