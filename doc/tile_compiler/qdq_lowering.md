# Executable QDQ lowering

QDQ execution uses the ordinary operation interfaces in [Stage-2](qdq_representation.md).
There are no separate quantized Conv or MatMul IR operation names. Computational
operators select their quantized arithmetic from `precision=int8`; tensor dtype
controls storage, addressing, scratch width, and kernel templates. Floating-point
operators continue through the same scheduling and layout mechanisms with null
quantization operands.

Runtime-RHS QDQ MatMul outside a recognized floating Attention core preserves
both input DQs, floating MatMul and output Q.
The binder checks initializer identity before weight validation or mutation;
a runtime activation is not a symmetric weight merely because its zero point
is zero. This path remains entirely within TileCompiler and specializes to
`pd_op.matmul_mmt4d`; constant-weight INT8 MatMul remains eligible for
`pd_op.matmul_mmt4d_constant`. No Default backend fallback or new kernel ABI is
introduced. Existing runtime float rank, batch and bias constraints still apply.

The one named exception is `pd_op.requantize_linear`: a pure int8 -> int8 boundary
is not a computation whose arithmetic `precision=int8` could select, because its
result feeds a `precision=int8` operator whose slot ABI carries the *input*
encoding, not a second output encoding. Its five operands are the integer tensor
and the complete per-tensor map (`in_scale`, `in_zero_point`, `out_scale`,
`out_zero_point`), and it lowers to one `spe_requantize_2d` call per
foldable row block, so the f32 intermediate of an explicit DQ/Q pair never
exists. Before creating this operator, a matched scalar DQ/Q encoding may be
removed only when all 256 signed-byte codes survive the actual f32 DQ/Q
arithmetic, including finite reciprocal checks. Different encodings retain an
explicit conversion. Shared or exported DQ values are preserved; this rule does
not blindly delete existing standalone requant operators.

Single-path constant MatMul bias fusion may deliberately remove its private
pre-bias QDQ before binding, retaining the Add's final output map and a real f32
bias in the ordinary INT8 ABI. This authorized approximation is separate from
the identity proof above; see [frontend canonicalization](frontend_canonicalization.md).

## Real-output INT8 convolution

The shared QDQ binder handles constant symmetric INT8 weights and a per-tensor
INT8 feature DQ feeding Conv without an output Q. Conv precision remains INT8,
while its result is FP32 by default or explicitly FP16. Output encodings are
absent. Known bias DQ is folded to real FP32; runtime real bias remains an
explicit dependency. Unsupported encodings retain the floating source graph.

Shared Stage2 selects the existing MMT4D DEQUANT ABI for Conv1D/2D/3D and preserves
rank, groups and symbolic spatial extents. Constant pack/correction/scale work
stays in init. Default executes all three ranks; existing TileCompiler Conv2D
lowering uses input element widths for A/B packing and the result element width
for C addresses/pitches and kernel output type. DEQUANT clipping uses the
floating epilogue fields. No integer output zero point or HP requant is applied.
See [the preparation contract](qdq_representation.md) for target blocking and
FP16 intermediate-rounding limits. This does not add TileCompiler ND Conv lowering.

## Real-output INT8 MatMul

After Attention precision adjustment, `matmul_dequant_fusion_pass` absorbs a
private MatMul/DQ or complete MatMul/Split/quantized-bias-Add/DQ chain under the
[documented approximation policy](frontend_canonicalization.md#matmul-dequantization-epilogue-fusion).
MatMul retains signed INT8 inputs and input maps, with explicit FP16/FP32 output
storage and empty output map slots. Bias DQ/Concat/optional Add remain an
explicit constant preparation DAG and are materialized by prepack.

Specialization prepares FP32 `F_scale*W_scale`, real FP32 bias and existing
INT32 column-sum zero-point correction. Lowering selects the target's existing
`ADD_BIAS_MINMAXCLIP_DEQUANT` instance: K3 IME2 `m16n32k16` supports FP16/FP32,
and K1 IME1 `m8n16k8` supports the same FP16/FP32 outputs. FP16 is narrowed
once after FP32 scale, bias and clipping; no intermediate output buffer is needed.
The epilogue uses floating clip fields and no output zero point. Packed input
strides and scratch remain byte-sized INT8; output offsets/row strides use the
FP16/FP32 storage width. Kernel ABI argument order is unchanged. Artifact
selection validates the actual output dtype and epilogue together.

## Backend ownership and implementation rewrites

When TileCompiler is enabled, production compilation skips
`SpineGraphTransformer::Apply`. Backend
assignment and CINN region construction receive the shared-normalized semantic graph;
TileCompiler owns its import, normalization and optimization. This also applies
to nodes left outside CINN regions: the Default graph transformer is not run on
them after partitioning.

The legacy graph transformer expands DynamicQuantizeLSTM on its compatibility
path. The Default PIR importer instead lowers LSTM and DynamicQuantizeLSTM into
independent ops: the input projection `X * W` is an ordinary `pd_op.matmul`
(with `pd_op.dynamic_quantize_linear` and `pd_op.dequantize_linear` on X and
`pd_op.dequantize_linear` on encoded W for DynamicQuantizeLSTM), so weight
preparation follows the matmul pipeline, and `pd_op.lstm_recurrence` only runs
the recurrence. X is quantized as i8, which is the ONNX u8 encoding with the
zero point shifted by 128 and the same scale, so the dequantized values are
identical. The importer declares W and its per-gate scale and zero point
without the unit direction axis (`[K,4H]` and `[4H]`; the bytes are
unchanged) when every consumer reads them in those roles, so no squeeze sits
between the W dequantization and the matmul. For an i8 W that satisfies the
dynamic matmul QDQ conditions the dequantization then fuses into the matmul,
which runs as an integer `matmul_mmt4d_constant` on packed i8 W and no FP32
copy of W exists. A u8 W has no integer path: its dequantization stays in
constant preparation and the projection is an FP32 matmul. The recurrent
weight's chain (DQ, squeeze, permute) is constant preparation in both cases:
when R's scale keeps all 8-bit decoded values in normal FP16 range, R decodes
directly to FP16 so `pd_op.lstm_recurrence` runs `R * h` with the FP16 MV
kernel while keeping gate and cell arithmetic in FP32; otherwise R decodes to
FP32. Only the X-side quantize, the packed matmul (producing FP32 `xw`) and the
attribute-free `pd_op.lstm_recurrence` remain in Forward.

Nodes explicitly marked `IsFoldConstantCandidate()` retain Default compile-time
preparation ownership, even if a compiler backend supports their operator type.
This lets their values materialize before a downstream Default dispatch packs
weights. The marker is not a proof of constness: each operator still validates
its inputs before folding. Unmarked constant computations remain eligible for
compiler regions.

When TileCompiler is disabled, `Apply` runs before backend assignment and
includes `TransposeConvExpand` in its DefaultImpl optimization sequence.

Expansion requires the full direct DQ/Transpose/Q/DQ/Conv/weight-DQ/output-Q
closure to remain Default-owned. Activation encodings must be constant scalars,
finite and positive, with identical scales and signed i8 zero points across the
byte-copy transpose and convolution input. The raw i8 weight and encoding data
must be constants; bias must be an available real constant or a Default-owned
constant DQ marked for preparation. The storage-changing intermediates and the
pre-Q convolution output cannot be graph outputs or have side consumers.
Supported architecture, static ranks, permutation, kernel/stride, unit dilation,
group and balanced padding are checked before any mutation.

A nonmatching chain remains ordinary Transpose/Conv. In particular, a FLOAT input
without the required input DQ, unknown encoding, or CINN-owned Q/DQ neighbor must
not produce an implementation-only Expand op. Default hidden QDQ fusion may
optimize an executable graph, but its prerequisites cannot cross an opaque
backend boundary. The pass preserves `TransposeConvExpand` disabling and
validates graph invariants after rewriting.

## Runtime constants and preparation

The executable frontend imports native initializer bytes for QDQ regions. The
quantization context owns folded f32 bias; the session binds
appended initializer values in import order and retains their descriptors and
payloads through dispatch and execution.

An already real-domain f32 bias may also remain an explicit runtime input to
Conv, depthwise Conv, or MatMul (including the two retained SE-region FCs). Such values are not copied into the
quantization context or promoted to initializers. Existing constant bias DQs
are evaluated and folded to f32 first; an explicit DQ whose data/encoding cannot
be evaluated retains its previous rejection behavior. This does not add runtime
i32 DQ support. A Default-owned bias DQ may supply an ordinary f32 region input,
with the same runtime contract as a caller-provided bias.

Dense epilogue bias preparation runs on each Forward invocation, including
both integer FCs in the preserved SE chain; rebinding input buffers therefore
changes the next result. The shared runtime
bias fixture exposes expand, depthwise, project and both SE biases independently,
checks A/B/A with a fresh B allocation, and retains constant-DQ folding coverage.

Runtime bias normalization remains an explicit Forward ColScale operation and follows the
same boundary tile-domain legality as all other operators. Independent outputs
may share a group only when their actual split axes, roles, full extents, tile
sizes/counts and worker/loop domains agree. Untiled dimensions may differ. This
prevents a shared tile window from writing a short bias with a longer sibling's
extent; it neither increases the logical buffer allocation nor adds bias-specific
grouping rules. See [fusion tile strategy search](fusion_tile_strategy_search.md).

ONNX DequantizeLinear may omit its zero point (including ORT's constant i32
bias DQ). Tile backend capability accepts this form; the importer appends an
owned zero initializer with the input integer dtype and scale shape, preserving
PIR's three explicit operands. Original initializer bindings stay first, and
synthesized zero points follow them through the same session-owned binding path
as folded biases. Constant bias DQ therefore stays inside the compiler region
and folds to f32 before `col_scale(1, bias, out_scale)` enters module_init.
Runtime i32 DQ remains unsupported by TileCompiler lowering; shared Stage2
may retain it for Default, whose native DQ consumer supports it. An omitted
QuantizeLinear zero point still defaults to u8.

`module_init` is a dependency-ordered preparation DAG. Its arithmetic, packed
weights, and ColSum may consume original initializers or previous preparation
results. Only yielded values have forward tensor slots. Code generation binds
each tensor source explicitly, including scalar loads nested in call arguments;
private preparation temporaries use session-owned constant buffers. An unknown
or not-yet-produced source is an error.
Init lowering supplies complete untiled geometry: zero physical/global origins
and full tensor extents. Per-axis encoding lookup therefore uses the same
global-coordinate contract as runtime lowering. Nested serial loops preserve per-axis
scale/zp loads in scope; each preparation tensor is allocated once outside the
loops. Dependencies become available only after their top-level statement
completes, so a DQ loop must finish before a later pack reads its whole output.
Request construction and EmitC both validate this order from the current tree;
the runtime initialization ABI is unchanged.

Graph outputs have different ownership from prepared values. Stage-2 first
copies any directly exported initializer into owned preparation storage, then
emits a runtime `pd_op.copy` for each output index sourced from `module_init`.
Only the external output handle changes; internal consumers keep reading the
prepared source. This applies to constant-only regions and mixed runtime and
constant outputs, including repeated aliases that need distinct caller buffers.
Existing and newly discovered preparation is merged into one `module_init`.
An existing init must yield values produced by its body; directly yielding an
external initializer is rejected before rewriting because it does not establish
owned preparation storage.
Forward uses its ordinary grouped launch and Future to copy each output on every
invocation; Initialize and Prepare do not receive caller output pointers.
Runtime copies preserve bits and use each tensor's physical strides and the
worker's logical window. The complete contiguous zero-offset window retains
the initialization `spe_memcpy` path; tiled or strided windows use
`spe_memcpy2d` without duplicating full-buffer writes across workers.

An unfused real-valued convolution may still consume constant quantized weights.
Initializer-fed i8, u8 and i32 dequantization belong to the same preparation DAG
as their weight pack or bias consumers when the complete operand closure is
constant. A constant `pd_op.permute_single_axis` joins the same closure, so
weight layout changes (for example the transposed recurrent weight of
DynamicQuantizeLSTM) run once at init instead of on every inference. u8 storage
is a Default-path case: TileCompiler's DQ lowering still accepts only i8 and
constant i32. Public DQ uses f32 scale and a zero point matching integer storage.
An explicit DQ `dtype` FLOAT16/FLOAT32 selects its real result independently
of the f32 scale; Build and InferMeta preserve that choice. For an fp16 result,
specialization inserts f32 DQ followed by Cast and resets the intermediate DQ
dtype to FLOAT32, preserving
the scale and making the intermediate's ownership explicit. Runtime i32 DQ is
rejected at the backend and Stage-2 boundary; this constant preparation support
does not change the i8 activation contract.

ConvTranspose uses this same preparation closure for initializer-fed weight
DQ followed by `conv2d_transpose_mmt4d_pack_weight`. Its admission shares the
ordinary QDQ parameter validator and import additionally proves each DQ operand
is a real initializer. IOHW per-axis quantization retains its source axis;
there is no ordinary-Conv output-channel-axis rewrite. When native fusion is ineligible, activation DQ and output Q remain around
a floating ConvTranspose, whose matrix produces same-dtype col followed by
FP32 overlap. Eligible symmetric F32 QDQ uses the native contract below.

QDQ fusion therefore requires an absent, empty, or `None` string `activation`.
A nonempty activation such as `Clip`/`Relu`, or a non-string activation
attribute, keeps the real-valued computation and explicit QDQ. This check runs
before folded constants are registered. Stage-2 preserves supported real-domain
clip bounds in the float epilogue and hoists constant weight DQ plus packing to
init. `pre_minmax_params` alone does not reject fusion: it is encoding metadata,
not an additional real-domain activation.

`pd_op.col_scale(in_scale, weight_scale, out_scale)` with a `channels` attribute is the shared
requantization-scale preparation for dense, direct, depthwise convolution and
constant-weight matmul. All three operands are f32 tensors: input/output scales
are scalar; weight scale is scalar or a logical `[channels]` vector. The result
is always f32 `[channels]`; the op handles scalar weight-scale broadcast itself,
so specialization no longer builds multiply/divide/ones chains for scale.
It preserves f32 multiply-then-divide evaluation, without reassociating to
`in_scale / out_scale * weight_scale`.

Bias normalization uses the same operation: `col_scale(1.0f, bias, out_scale)`.
The middle operand may contain signed or zero f32 bias values; positivity is a
quantization-encoding constraint, not a ColScale arithmetic constraint. Both
bias and channel scale preparation use the same constant-dependency closure.

`ColScaleOp` is pure preparation. The existing constant-operand closure moves it
into `module_init` only when all three inputs are constant. Lower emits one
`spekernel_ext::scalar::spe_col_scale<float,float>` call. A standalone nonconstant
col_scale remains a full-vector forward operation with the existing atomic
SPMD interface and no scratch staging. Dense QDQ fusion's requirement for
constant encoding parameters is unchanged; this does not enable dynamic QDQ
fusion. Prepared scale consumers retain the existing bias-like channel slicing.

Bias, requantization scale, and ColSum are channel-dependent prepare inputs to
dense operations. They must be staged with the same channel origin and lifetime
as the corresponding packed weight slice. Scale/bias retain logical channel
extent; blocked tails need padding instead of a reshape that changes element
count. ColSum already has the packed `[nc,nb]` shape.
Channel-loop epilogue updates advance all three parameter pointers together.
Code generation deduplicates the epilogue declaration, but preserves every field
update in the chain; loop-local chains start at the declaration rather than
replaying invariant initialization.
Output zero-point is a scalar field loaded directly from its constant value;
it is never copied into a TCM prepare buffer. Scalar epilogue operands are
excluded from both prepare candidates and TCM capacity accounting, regardless
of whether they originate from initializers or hoisted preparation values.

## Integer arithmetic and physical layouts

Signed feature and weight values accumulate into i32. ColSum contributes
`-feature_zp * sum(packed_weight)`. The epilogue computes the normalized result
using `scale = feature_scale * weight_scale / output_scale` and normalized bias,
rounds to nearest even, adds output zero-point, then clips to the output integer
range `[-128,127]`. Same-encoding Relu/Clip fusion may narrow that interval:
specialized min/max operands hold encoded bounds as F32 scalars, and lowering
loads/converts them into the integer MinMaxClip fields. There is no real-domain
activation in this ordinary requantizing epilogue. Its output zero-point is
separate from bias. Default's inplace ConvAdd instead clips in real units
before residual addition; it is not enabled in TileCompiler. See its
[separate preparation and alias contract](qdq_representation.md#default-inplace-convadd).

Quantized MMT/Direct use their registered target blocks: K1 `m8n16k8`, K3
ordinary `m16n32k16`, and eligible K3 MMT HP `m32n32k16`. FP16 Direct retains
`m16n32k8`. Target capabilities, pack geometry, and retained
artifact selection must agree on the block. Algorithm selection remains shared
with float execution, including residency checks and the Direct disable override.

The ColSum kernel receives a contiguous-inner five-dimensional view of the
existing packed storage; no new weight pack or data transpose is introduced:

| Packed format | Kernel view |
| --- | --- |
| MMT `[nc,kc,nb,kb]` | `[nc,kc,1,nb,kb]` |
| MMT permuted `[nc,kc,kb,nb]` | `[nc,kc,kb,nb,1]` |
| Direct `[nc,kc,kh,kw,nb,kb]` | `[nc,kc,kh*kw,nb,kb]` |
| Depthwise `[nc,kh,kw,nb]` | `[nc,1,kh*kw,nb,1]` |

`spe_colsum<in_type,colsum_type=int32_t>` takes input/output base pointers,
`std::array<int64_t,5>` shape, input/output NC strides, NB count, and input-typed
feature zero-point. NC strides use elements of the corresponding tensor dtype;
base pointers already incorporate offsets. The kernel widens before negating
zero-point and summing, and rejects compensation outside i32 range.

## Pool, elementwise, and composite boundaries

Average window pool uses `spe_pool2d_avg_quantize_nc` with the existing row
table, element strides, and include/exclude-pad divisor. Plain average uses
`NONE`. The legacy `MINMAXCLIP` instance only implements real-domain ReLU.
Bounded Clip remains explicit and an empty window stores the output zero point.

NHWC global average and SE reduce `[H*W,C]` with
`spekernel_ext::spe_reduce_quantize_nc<int8_t, Out, spe_reduce_op::ReduceMean>`. NCHW global average
uses `_cn` over `[C,H*W]`. The 12 reads carry two byte-strided memrefs,
the active output count `c`, the reduction length `n=H*W`, and
`in_scale, in_zero_point, out_scale, out_zero_point`. Global average stores
INT8. SE stores an FP16 vector with neutral output encoding arguments, followed
by ext 2D unary/quantize/binary kernels and FP16 MV biases cast in module_init.
Only Avg divides by the spatial count. Quantized Sum fusion stays in Default.
Window max uses only `spe_pool2d_max_nc<int8_t,...>`. NHWC global max uses
`spekernel_ext::spe_reduce_nc<T, T, spe_reduce_op::ReduceMax>`, following the same layout contract
as extension global average. Both preserve the input encoding. Fusion moves
DQ after max and removes a matching output Q; differing output encoding stays
as explicit DQ/Q, selecting ext 2D boundaries for per-tensor encoding and
legacy public boundaries for per-axis encoding. Max lower contains no
`spe_binary_quantize` or scale/zero-point arithmetic.

Shared Add/Mul QDQ admission accepts immutable per-tensor INT8 zero points,
including nonzero output zero points such as -128. Scale/shift representability,
F32 real-domain and broadcast checks remain mandatory. These fused binaries
retain the existing SPE rounding contract: scalar rounds after output-zero
translation, while RVV uses fixed-point rounding before translation. The native
operator oracle retains its existing one-code allowance for tested encodings;
this is not a universal error bound for every admissible scale. Unary/PRelu
keep their zero-output-point restriction. Shared or externally observed DQ
values remain live for their other consumers; only dead boundaries disappear.

Binary and unary quantized kernels use shared 2D geometry and complete
rectangle coverage proofs. Quantized Add and Multiply call
`spekernel_ext::spe_binary_2d_quantize` scalar/RVV artifacts, including SE gating.
The 19 reads carry independent byte pitches, both input rows/columns and six
encoding values. A `[H,1]` operand provides a different scalar in each row;
`[1,C]` broadcasts rows. Mixed affine/broadcast folding is rejected. The ext
implementations preserve the corresponding public arithmetic and rounding.
Subtract and Divide retain float arithmetic with
explicit Q/DQ because public quantized artifacts for them are not registered.

The shared EfficientNet test reference explicitly selects public Mul arithmetic
from the same scalar/RVV artifact metadata as the E2E and benchmark runner.
Scalar rounds the normalized-plus-zp expression to even; the tested RVV
fixed-point path under RNU rounds before adding zp. For the fixture's exact
`.125` scales and `zp=3`, the latter is `floor(centered_product / 8 + .5) + zp`
followed by i8 saturation; the reference rejects other encodings in this mode.
The two modes agree on the original fixture but differ on the runtime-bias
`-32` perturbations, so those tests retain separate fixed numerical witnesses.
Q, Conv and unary rounding rules remain separate. Equal-scale final Add is
integral and agrees in both paths. This is an independently checked fixture
execution model, not a promise that arbitrary RVV worker rounding state is RNU.

Per-tensor standalone Q/DQ boundaries use the extension 2D kernels with ten
arguments: input/output pointer, byte offset and row pitch, row/column counts,
and scalar scale/zero point. FP16 Q retains FP32 scale. INT8 per-tensor DQ to
FP16 directly selects `spe_dequantize_2d<int8_t,_spe_fp16_>`; scalar/RVV compute
with FP32 scale and narrow directly into FP16 storage without an FP32 tensor or
separate Cast. Specialization preserves this already-FP16 DQ; it does not alter
real FP32 results or their consumers.

Per-axis boundaries retain the public fourteen-argument ABI (input/scale/zp/
output memrefs followed by n/c), with n=1 for each contiguous segment. Unsupported
half-output DQ forms (including i32 or per-axis) retain explicit FP32 DQ + Cast.
Scale/zp use persistent encoding storage. Per-axis parameters use the data axis's
global coordinate, including negative-axis normalization. `quantize_type`
distinguishes per-tensor and per-channel lookup; a missing axis denotes
per-tensor encoding, and per-channel lookup requires an explicit axis.
Blocked quantization remains rejected. Shape-only views retain zero-copy
storage semantics and have no precision attribute.

### DefaultImpl concat requantization ABI

The DefaultImpl `QDQRequant` concat route now binds `kernel_requantize_function`
to the ext `spe_requantize_2d<int8_t,int8_t>` selected from the runtime core arch.
Its 12 parameters are geometry first (input/output pointer, byte offset and byte
row pitch, rows, columns), then both scale/zero-point pairs. Each input retains
its own encoding and the original concat outer partition. The typed pointer is
independent of the incompatible legacy memcpy2d_quantize pointer. RVV binding
is compiled only when the core's RVV kernels are enabled; scalar remains the
fallback. Copy and DQ-only concat routes retain their existing behavior.

### Concat and Split encoding legalization

After composite matching, the shared frontend runs `CreateQdqLegalizePass`,
`CreateQdqPropagatePass`, then `CreateQdqFusionPass`. Legalization aligns Concat
inputs by selecting an exclusive
arithmetic producer's output encoding when possible, otherwise by explicit
Q/DQ conversions. Split retains explicit conversions. Existing integer bytes
and shared initializer payloads are never relabeled. The supported boundary is per-tensor i8
storage with known f32 scale, i8 zero point and f32 real values. Canonical
parameters must use scalar or one-dimensional `[1]` tensors; a single payload
element in a higher-rank tensor does not establish the supported scalar map. Parameter
equality includes type and payload, so independent equal initializers match.

For Concat, the output Q encoding is canonical. A mismatched input DQ may use
that encoding directly when both its result and its integer producer's result
have exactly one use and neither is a graph output. An ordinary Q also requires
matching old Q/DQ parameters and an exclusive, unexported arithmetic input.
An already quantized producer must expose the supported quantization operand
schema, with matching per-tensor output parameters. Its cloned operation changes
only the output scale and zero point; input encodings remain intact. MaxPool,
transparent storage operations, unsupported arithmetic, and explicit activation
bounds do not qualify. The old exclusive boundary is removed after replacing
Concat, so subsequent QDQ fusion can bind the new output encoding.

This encoding reassignment removes an intermediate rounding and saturation
step; it is not generally bit-exact with the exported QDQ graph. Single use
protects other observations but does not prove numerical equivalence. Model
validation must account for this changed quantization boundary.

Other inputs with a different DQ encoding receive an extra Q/DQ using the
canonical encoding. An ordinary
f32 input without DQ receives the same conversion. Inputs already matching
the encoding remain unchanged. The original Concat result must have only
direct Q consumers, all with the same encoding, and must not be a real graph
output. A real side consumer or conflicting output encodings retain the
original graph. The rewritten Concat and its conversions are placed before
the earliest output Q, after all its encoding dependencies, rather than
assuming that encoding constants are block arguments.

Exclusive-producer reassignment is an approximate quantization policy, not an
equivalence rewrite: `Q_b(DQ_a(Q_a(x)))` need not equal `Q_b(x)`. For
example, with zero points 0, scales `a = 0.6`, `b = 1`, and `x = 0.4`, the
original path produces code 1 while direct quantization to `b` produces code 0,
even without saturation. The same issue applies when `Q_a` is fused into a
compute producer. Validate error in the canonical integer encoding on the same
producer inputs separately from accumulated error in the final model output.
Single use alone establishes neither a universal two-code bound nor a bound
on final floating-point outputs; saturation and downstream amplification still
require model validation.

For Split, the input DQ encoding is canonical. Before each directly consuming
Q with a different encoding, legalization inserts a Q/DQ using the input
encoding. The original output Q and its conversion remain. Matching output
Q consumers and real-valued side consumers are untouched. Split's section
tensor stays in its original operand slot and all result shapes are preserved.
Running legalization again adds no conversions.

Every inserted canonical round trip must be an identity over the complete i8
domain. The proof uses f32 DQ arithmetic and per-tensor extension Q's
f32 reciprocal multiplication, round-to-nearest-even followed by zero-point
addition. Scales causing DQ overflow or reciprocal overflow do
not permit insertion or matching-Q elimination. Unknown canonical encodings
retain the original graph. A Concat input with an unknown encoding can still
receive an explicit conversion to a known output encoding without modifying
its original DQ. Invalid nonpositive or nonfinite scales fail validation.

Fusion transports DQ across Concat only when all input encodings match, and
across every result of Split using its input encoding. It creates an ordinary
i8 Concat/Split plus a DQ for each real result, then removes matching output
Q operations only when the same identity proof succeeds. Graph-output handles
and side consumers are redirected to the moved DQs; DCE removes only unused
boundaries. These byte-copy operations have no quantized arithmetic operands
or precision attribute.

Slice and Gather join the existing reshape/flatten/squeeze/unsqueeze/transpose
transport family: data operand zero becomes i8 while all integer controls
(including Gather indices) and original selection attributes stay unchanged.
The fixpoint moves DQ through a chain one operator at a time. Real fanout and
graph outputs retain a moved DQ; its per-tensor encoding keeps the same scalar
parameters, removes irrelevant axis annotations and clears old shape caches.
A matching terminal Q disappears only under the existing complete-code identity
proof. Different encodings remain explicit conversions. Gather's existing
scalar-index execution restrictions are not expanded by this frontend rewrite;
GatherND/Tile and operations that synthesize or combine values are not added.

A nearest Resize transports by the same rule: it selects one input element per
output element, so the i8 payload and its geometry survive verbatim, the operator
needs no quantization operands of its own, and an exported matching Q is removed
after the identity proof. Linear interpolation blends neighbouring codes, which
is a separate rounding of the f32 result rather than a relocation of one element,
so linear keeps its explicit boundaries and stays in the real domain.

Only FP32 DQ/Q arithmetic is eligible for the existing requantize rewrite.
An FP16 DQ result has a distinct half-rounding stage and retains its Q/DQ,
including on a repeated frontend optimization.
Requantization of admitted FP32 boundaries no longer stays in explicit DQ/Q
operations. After the separate propagation and binding fixpoints,
`CreateQdqFusionPass` absorbs every remaining
`pd_op.dequantize_linear -> pd_op.quantize_linear` pair whose halves are ordinary
per-tensor boundaries with readable scalar parameters into one
`pd_op.requantize_linear`, which lowers to the single-pass
`spe_requantize_2d` kernel (see [spe_kernel.md](spe_kernel.md#pointwise-2d)).
A pair is left alone when the real-valued middle is a graph output: folding it
would delete an observable f32 value. Per-channel and per-block encodings are not
absorbed, because the kernel applies one scalar map per call. The orphaned DQ of
an absorbed pair is removed by the pipeline's `GraphDeadCodeElimination`; it may
also still have real-domain consumers, in which case it stays.

Quantized SE promotes its internal GAP, FCs and activations to FP16. Matching
internal activation QDQ is intentionally omitted, while constant weights and bias
are evaluated using their original scale/zero point before preparation. Feature,
gate and output encodings remain explicit; the final gate is quantized before
the INT8 Multiply. Both Default and TileCompiler use this policy. F32/F16 SE
remains unchanged. Each activation independently selects `relu`, `swish` or
`sigmoid`, with absent attributes defaulting to Swish/Sigmoid. See
[the shared SE contract](qdq_representation.md#quantized-se-eligibility-and-fp16-interior).

The independent integer-chain oracle below describes unfused operators; it is
not the reference for the promoted SE interior. Active SE operator cases use a
separate half-interior numeric oracle, including per-channel parameter DQ and
nonzero feature/gate/output zero points.

The independent EfficientNet integer-chain oracle independently applies the documented
all-channel scale admission bounds using each original logical reduction K.
Rejected dense operations use ordinary F32 requantization; admitted operations
model dense HP preparation independently:
`scale_hp = half(Is*Ws/Os)` and
`bias_hp = half((-Iz*sum(W))*(Is*Ws/Os) + B/Os + Oz)`, using F32 preparation
arithmetic. Dense convolution then consumes the raw integer dot product and
these half parameters; it must not apply output zero point a second time.
The oracle selects dense HP arithmetic explicitly and independently of binary
Multiply rounding: host scalar uses F32 product/add, while native half scalar
and IME2 round the product and bias sum to half. Depthwise retains its ordinary
F32 requantization contract. Final model element indices are not stable probes
of an isolated Multiply tie; rounding behavior is verified at the operator
boundary and end-to-end outputs follow the selected complete contract.


For floating SE and the retained integer SE-region pool, global pool reads the full spatial image for each
batch. Final gating covers `TileOutput.iteration_region` intersected with its
own logical domain. Nonnegative output ordinals become absolute logical points;
`MapInputPoint` and each storage view's origin/element strides map input and
output addresses independently. This fills every in-image halo slot
needed by downstream spatial consumers without reading or writing past a window;
out-of-image slots remain the consumer's padding responsibility.

## Composite QDQ parameter equivalence

Swish may cross an internal QDQ wrapper under its approximation policy when Q and DQ use the same
encoding: the same SSA parameters, or equal typed constant payloads from the
frontend TensorDataContext. Exporters may use independent initializer IDs;
identity of those IDs is not required. Unknown distinct runtime parameters and
unequal parameter payloads retain their QDQ. No global initializer deduplication
or ordinary QDQ cancellation is performed.

Non-scalar encodings also require compatible normalized Q/DQ axes; equal bytes
alone do not establish the same per-axis map. This matching rule does not expand
the quantized operation binder's supported per-axis boundaries. Composite
matching runs after [full-domain pooling canonicalization](frontend_canonicalization.md#full-domain-pooling),
which exposes global reductions without changing SSA boundaries. Swish still
precedes SE, and both precede ordinary QDQ boundary binding; externally observed
intermediates remain preserved. The shared EfficientNet frontend fixture exercises
both shared encoding IDs and independent equal IDs. Its legacy integer-chain
oracle applies only to the unfused baseline; it is not the promoted-SE numeric
reference. The old E2E/benchmark targets remain excluded from CMake and require
that oracle migration before reenabling. Active Default SE tests use an
independent half-interior reference.

ORT may also duplicate DequantizeLinear for individual node-unit consumers.
Composite feature inputs can therefore use different DQ SSA results while
reading the same integer tensor. Swish's Sigmoid/Mul branches compare these single DQ conversions by integer-source identity, full
real-output type, encoding parameters and normalized axes. The comparison does
not merge or erase the DQ nodes, and does not equate different runtime integer
sources merely because their shapes match. Observable original branches remain
valid. The EfficientNet fixture retains shared-DQ and independent-parameter
controls and adds the combined independent-parameter/duplicated-DQ topology.

### Mutation-free quantized SE validation

The structural matcher requires a complete compatible feature/gate/output INT8
boundary and constant FC weight DQ. It bypasses only matching internal QDQ inside
the recognized composite. Both weight folds and bias evaluation are validated
before registering any initializer. Unknown constants, mismatched encodings,
partial encodings or an observable final real Multiply preserve the source graph.
Invalid encodings fail before commit and restore the temporary candidate edge;
outputs, initializer identities and payloads remain unchanged on rejection.
Observed internal results keep their original producer chains alongside fused SE.
Repeated common optimization does not fold already prepared SE parameters again.



Ordinary pointwise concat producers use the lowering-owned
`SupportsStridedPointwiseOutput` capability. Unary/binary and cast lowering,
including per-tensor Q/DQ, may write any static positive-rank row-major pitched
view with a contiguous innermost axis. The check uses the actual inner address
span (including row gaps), rejects overlap and arithmetic overflow, and is
independent of axis roles. Per-axis Q/DQ retains the previous layout path.
Consumer layout checks, external/shared ownership, complete invocation coverage,
and allocation/lifetime verification still apply. This output capability does
not add frontend rank support or extend Split/Slice family reconstruction or
reshape inversion.

For several dequantizations followed by a concat along the decoder's position
axis, each dequantization can inherit the concat destination's layout and its
section offset, so bufferization emits no concat copy action and allocation
starts the common root lifetime at the earliest redirected writer. The section
is a row range in the position-major (NWC) layout the operator now prefers and a
column range of every row in the channel-major (NCW) one: the first redirects on
the concat's own strides and a leading row offset, the second additionally on the
row pitch, which is why only the channel-major form needs the pitched-writer
capability. Each branch's scale, zero point and logical extent stay independent
of the shared physical layout either way.

## GELU unary binding

`DQ -> GELU -> Q` may bind to ordinary `pd_op.gelu` with `precision=int8` and
`x, x_scale, x_zp, out_scale, out_zp`. Its original `approximate` string selects
existing erf (`none` or absent) or tanh semantics. The existing quantized unary
lowerer supplies explicit GELU configuration and scalar map operands; artifact
selection already distinguishes the two kernels. Frontend binding does not
claim numerical or hardware validation of those execution paths.

## Quantized LayerNorm lowering

`DQ -> LayerNorm -> Q` can bind to seven operands
`x, gamma, beta, x_scale, x_zp, out_scale, out_zp` with `precision=int8`.
Only x/result use i8 storage; gamma/beta remain FP32 and both endpoint maps are
preserved. See [Stage-2 representation](qdq_representation.md#layernorm-quantization)
for suffix geometry, affine shape, epsilon/stash and private-result admission.

`LowerLayerNormalization` selects `spe_layernorm_quantize_nc<int8_t>` for INT8
precision. It validates FP32 affine parameters, scalar FP32 scales and INT8
zero points; encoding loads are passed by value (zero points widened to int32).
The first 15 arguments retain the floating strided NC ABI, followed by input
scale/zero point, output scale/zero point and workspace (20 arguments total).
Floating `spe_layernorm_nc<T>` has the same original 15 arguments plus a nullable,
currently unused workspace pointer (16 total).

Both scalar and RVV implement S8 -> FP16 -> S8: DQ narrows to a C-element
FP16 row, normalization retains FP32 accumulation, then Q encodes the rounded
FP16 result. Scalar invokes the existing FP16 LayerNorm in place; RVV fuses
DQ/statistics and affine/Q into two passes, retaining ordered reduction and
both FP16 rounding boundaries. External FP32 gamma/beta are converted once
per call into two adjacent C-element FP16 segments.
`MakeTempTensor` allocates `3*C` FP16 elements; the shared checked temp-buffer
contract budgets `6*C` bytes per worker. All rows reuse the data segment, with
no full-tile intermediate or hidden heap allocation.
The operation uses live rows from iteration/defined intersection and separately
proves full normalized-suffix availability, with C equal to the checked suffix
product. See [LayerNorm strategy](op_strategy.md#pd_oplayer_norm).
The same canonical suffix geometry is consumed by Default and TileCompiler;
normalization arithmetic and endpoint quantization maps remain unchanged.


## Native INT8 ConvTranspose

Generic `pd_op.conv{1,2,3}d_transpose` uses nine operands:
`x, weight, real_bias, x_scale, x_zp, w_scale, w_zp, y_scale, y_zp`, with
`precision="int8"`. Fusion requires signed INT8 storage, F32 positive finite
scales, constant symmetric IO[spatial] weight, per-tensor x/y encoding, and scalar
or axis 1 weight scales of length OCg. Negative axes normalize using actual
weight rank (3/4/5), so axis 1 is also -2/-3/-4. The OCg scale repeats across groups;
bias has global OC elements. F16 real-domain boundaries, nonzero weight zero
points, input-channel weight scales, observed real outputs and unsupported
activations retain floating QDQ. ConvTranspose is excluded from concat output
encoding retargeting: the original Q rounding/saturation remains observable.

Before fusion, actual weight L1 sums prove S32 matrix, zero-point correction,
and overlap partial sums safe. Only taps with equal dilation/stride residues on every spatial axis
can contribute to the same output. The bound uses the full centered INT8 range,
including -128. Failed proofs preserve floating QDQ. Specialization repeats the
proof for directly constructed qops and checks the prepared F32 multiply/divide
scale for overflow and underflow.

Prepared typed operands are `x, packed_w, normalized_bias, min, max, scale,
correction, x_zp, y_zp` (min/max absent for INT8). Pack is i8 to i8 in
`[G,T,NC,KC,32,16]`. ColSum flattens contiguous outer prefixes into
`[G*T*NC,KC,1,NB,KB]` and prepares `-x_zp*sum_IC(W)` separately for every tap.
ColScale prepares `x_scale*w_scale/y_scale` over OCg and optional
`real_bias/y_scale` over global OC. Runtime bias normalization remains runtime.

Public `spe_pack` produces i8 LHS and fills its aligned Kp pad row with x_zp.
Public `spe_mmt4d_quantize<i8,i8,i32,m16n32k16,false,NONE>` consumes per-tap
correction and writes i32 col. Integer col2im adds into private i32 output
state. After all taps, finalize performs separate F32 multiply/add, rounds to
nearest even before adding integer output zp, then saturates to i8 exactly
once. Bias is not narrowed to i32 or applied once per tap. Output holes receive
the same finalization. Scalar and K3 IME2 matrix implementations already exist;
col2im and finalize have scalar and RVV implementations.

Nearest payload transport applies to the dimension-specific `pd_op.resize1d`,
`pd_op.resize2d` and `pd_op.resize3d` operations. Default executes all three;
TileCompiler admission and lowering remain 2D only. Linear interpolation keeps
its explicit real-domain boundaries in every dimension.

## Default dynamic quantization boundary

`pd_op.dynamic_quantize_linear` is a three-result runtime operation: Y has X's
shape and U8 (standard) or explicit project I8 storage; scale and zero point
are logical scalars with F32 and Y's dtype. The Default DQ dispatch accepts
a runtime F32 scalar scale and a matching scalar zero point. It reads the
encoding during execution after the producer has run. Fixed-parameter QDQ
fusion still requires immutable encodings.

PIR import uses this boundary for the left operand of
`com.microsoft::DynamicQuantizeMatMul`. It uses the signed affine range
`[-128, 127]`, preserves each input weight's integer dtype on the right DQ,
and feeds the two decoded operands into floating-point MatMul with optional
column bias. Floating dequantization and MatMul may round differently from
scaling an integer accumulator.

Default enables `qdq.dynamic_matmul`. On its own this allows the extension
pass to bind the existing pair of DQs as a real-output INT8 MatMul for an
immutable symmetric I8 matrix with F32 scalar or column scales and safe INT32
accumulation and combined scale ranges. Introducing a quantizer on a floating
LHS additionally requires `QdqBinding::RealMatmul` and the activation safety
checks. An unpacked RHS with integer output requires its own
`QdqBinding::RuntimeMatmul` and `SupportsRuntimeMatmulQdq` proof.
Scaled MatMulInteger legalization also uses `qdq.dynamic_matmul` and runs
independently of `qdq.fuse`. Exact floating fallback remains available under
its integer partial-sum bound.
Specialization hoists packed I8 weights into module initialization. Forward
`ColScale` and `ColSum` compute `lhs_scale * rhs_scale` and
`-lhs_zp * sum(rhs)` from each invocation's LHS encoding. They feed the
existing scale and column-correction operands of DEQUANT with real FP32 bias.
DEQUANT computes in FP32 and stores either FP32 or a single FP16 conversion.
Default can fold a sole FP16 Cast when the FP32 MatMul value is internal to
the graph. A shared or externally visible FP32 result keeps its original type.
Explicit FP16 DQ inputs retain their input-side rounding before MatMul.
Default partitions runtime ColSum by complete NC blocks and ColScale by
contiguous output columns. Each worker writes a disjoint slice, and the
executor synchronizes before the consumer runs. ColsumColscaleHp also has a
Default dispatch that partitions complete NC blocks and writes logical channel
slices without per-group tail padding. The three operations support single-
worker preparation and select RVV when the target provides it.
Both packed K tails can be zero because the symmetric packed RHS is zero-padded. Shared DQ
results remain live for their other consumers. Ineligible encodings keep the
floating matrix path.

Default workers reduce disjoint contiguous physical input runs into externally
planned summary slots. Existing Spert synchronization precedes the worker-zero
include-zero min/max merge and scalar encoding writes, then a second sync
precedes disjoint 2D quantization. Empty worker chunks participate in both
barriers. One-worker prerun requires no Context or TCM. Scale is range/255,
with scale=1 for an all-zero range. The zero point is rounded in the U8 range
before rebasing an I8 encoding by -128. The quantization kernel divides in F32,
rounds to nearest even, adds the zero point and saturates. Finite, nonempty
input yielding a representable positive F32 scale
and reciprocal is a precondition. Detected nonfinite extrema or invalid
encoding fail uniformly after synchronization; arbitrary NaN/Inf inputs are
outside the contract, with neither execution nor rejection guaranteed.
This adds no TileCompiler DynamicQuantizeLinear consumer. SE retains its separate
composite precision-promotion and mutation-free validation contract above.

Default pointwise QDQ additionally preserves F16 source computation through an
explicit half bridge, with the same canonical F32 encoding slots; see
[Default source precision](qdq_representation.md#default-pointwise-source-precision).
This consumer-specific path does not authorize F16 pointwise QDQ fusion in
TileCompiler or change its emitted kernel ABI.


## Default reduction encodings

The Default-only binder accepts per-tensor signed INT8/F32 DQ -> Mean/Sum -> Q.
Its five operands are `x, xs, xz, ys, yz`; axes and keepdim stay semantic
attributes. The dispatch selects `spe_reduce_quantize_cn<int8_t, int8_t, op>` (`ReduceMean`/`ReduceSum`) for
contiguous trailing spans and gathered vectors and `_nc` for pitched rows.
Both accept the output count followed by the reduction length. Complete sums
use wide integer accumulation and a single final RNE/saturation step. Mean divides only the final centered sum.
Max has no encoding slots and preserves codes: the Default propagation pass
moves a proven per-tensor F32 DQ to its output, preserving real observers.
Same-encoding output Q cancels only with the existing full-code identity proof;
other encodings become ordinary requantize. F16 DQ is not transported by this
F32 proof. Shared TileCompiler QDQ lists are unchanged. Floating rounding may
be reassociated by encoded Mean/Sum; exact intermediate float bit patterns
are not part of the fused integer accumulation contract.

DynamicQuantizeLinear F16 input selects the existing F16 min/max kernel and
widens its two extrema to F32 for scale computation; output scale stays F32.
The scalar/include-zero merge and both synchronization phases are unchanged.

### Explicit ONNX23 quantization division

Default import resolves `quantize_dtype` independently of computation `precision`
and pointwise `compute_dtype`. ONNX19/21 F16 data/scale resolve to half division
as well; manual unversioned IR and older F32-scale graphs retain their existing
reciprocal arithmetic. Default Quantize dispatch selects the exact
F16/F32 division kernel once; unary/binary and extended normalization retain this
attribute when fusing. Native integer shortcuts and other Q-eliminating rewrites
cannot absorb it. Unsupported consumers keep Q explicit. Shared TileCompiler
admission and LowerElementwise reject explicit division metadata; its existing
kernel ABI and generated two-template-parameter Q declarations stay unchanged.
Constant Q operations use the same dispatch in the scalar/RVV prerun sequence.
