# Tile storage coordinates and invocation binding

Production lowering consumes `OpTileInvocation` and `TileLoweringContext`.
Logical geometry comes from tensor types, with execution windows in `GroupWindowPlan`
described in [tile_geometry.md](tile_geometry.md). This document specifies how
those facts bind to existing storage and become verified kernel arguments.
The former `TileTensor` core-relative offsets, global-origin recovery, and
per-family window reconstruction are no longer the production model.

PIR `DenseTensorType` dimensions remain logical even inside grouped regions.
A single `GroupWindowPlan` supplies scratch capacity before placeholder creation
and is reused for storage binding and coverage. Bufferized DDR and alias tensors
retain their full storage descriptors. Extract read demand never changes a PIR
tensor's logical type.

## Storage coordinates

`TileStorageView` describes an already-bound tensor view. It neither allocates
storage nor owns bufferization decisions.

| Field | Meaning |
|---|---|
| `tensor` | Existing physical view and its base address |
| `residency` | DDR, per-worker prepared TCM, or per-worker scratch TCM lifetime |
| `origin` | Logical coordinate represented by physical element zero on each axis |
| `strides_elements` | Actual physical strides, in elements |
| `capacity_shape` | Static physical allocation dimensions |
| `logical_domain` | Complete image-valid domain of this value |
| `available_region` | Logical data actually available to this invocation |

For a logical point `q`, offsets relative to the existing view base are:

```text
element_offset(q) = sum((q[a] - origin[a]) * strides_elements[a])
byte_offset(q) = element_offset(q) * dtype_bytes
```

A scratch view with origin `-1` stores logical element `0` in physical slot `1`.
Its negative logical origin is not a negative buffer offset. Slice and Concat
sections retain their own logical zero; the bound tensor already includes the
backing offset. Neither `ElemOffset` nor `ByteOffset` adds that view offset again.
Different layouts use their own axis mappings and strides, without borrowing
another tensor's origin or channel index.

`TileStorageStrides` reads existing view strides or derives dense strides from
the static allocation shape. An active tail never changes them. Static span and
byte arithmetic reject signed int64 overflow. `ElemOffset` and `ByteOffset` are
arithmetic interfaces, not proofs of availability; callers must establish the
required storage and read containment before use.

`BindTileStorageView` keeps rank-zero PIR values explicit: logical domain,
origin, capacity shape and strides all have zero axes, while the CINN backing
tensor is exactly `[1]`. The scalar occupies one element. A physical rank-one
tail of length one retains its logical axis and never becomes a scalar.

This storage contract preserves the existing supported operator set. Scalar
parameters and init-internal scalar values are supported (for example, a
constant scalar DQ result used as a Clip bound for rank-two runtime data).
Runtime DATA and graph-output domains still use the existing rank-one through
rank-four axis-role contract. A scalar init result exported as a graph output
requires a runtime Copy and is subject to that same restriction. The scalar
storage adapter does not add a new rank-zero SPMD planning path.

`Validate` checks ranks, logical domain, static positive strides/capacities, and
region consistency. Static contradictions fail. Any symbolic return value is a
mandatory precondition. `Contains` checks physical storage coverage;
`RequireAvailableRegion` additionally checks actual readable data and rejects
missing real input with `InsufficientDefinedRegion`. Unknown facts do not imply
validity.

## Binding planned regions

`BucketLower` reads each member's frozen operation plan and logical result
metadata, reconstructs the shared `GroupWindowPlan`, and instantiates its regions
at `worker * parallel_loop_size + inner`. It checks the frozen canonical grid
against dispatch and the scratch capacity against the physical allocation.

| Binding | Origin and capacity | Available data |
|---|---|---|
| Boundary input or existing constant | Logical zero; existing complete view capacity | Complete logical domain |
| Prepared operand | Logical zero; prepared static layout, including any ABI padding | Complete logical operand domain after preparation |
| Internal scratch | Materialized region beginning; planned static capacity | Producer's defined region |
| Escaping DDR output read inside its group | Logical zero; complete DDR view capacity | Only this invocation's producer-defined region |

DDR residency alone does not prove that a value has been written. In particular,
an escaping output's complete allocation cannot supply a neighbor worker's
unfinished halo. Scratch capacity may include positions outside the logical
image, but those positions do not become semantic-valid input data.

`TileOutput` adds separate `iteration_region`, `defined_region`, and optional
`owned_region` to its storage binding. Iteration controls emitted work; defined
records image-valid results; owned limits disjoint escaping writes. The binder
proves output containment and consistency, including equality of the producer's
available and defined regions and the escaping owned region where present.
Each result slot uses its own geometry and capacity. Every output binding sets
its storage availability to that result's defined region, including non-escaping
results backed by an existing DDR view. This output-role rule does not restrict
a boundary input's complete read domain. Atomic multi-result groups execute once
on one active worker, with complete per-result regions; every result has empty
output availability on inactive workers, even when a result has no consumers.

## Original operand slots

`SpineLoweredOp::operand_argument_indices` maps original PIR operand slots to
the runtime input segment. `MakeOpTileInvocation` preserves every slot, including
attributes and absent operands, and preserves every result slot. Two uses of
the same SSA value remain separate operand entries. No tensor-name lookup or
coordinate inference occurs in this factory.

A `LoweringOperand` contains its original index, `kTensor`/`kAttribute`/`kAbsent`
kind, an optional storage binding, explicit accesses, and optional `copy_sources`
for an implemented segmented tile-copy input. Symmetrically, `TileOutput` carries
optional `copy_destinations` for an implemented segmented tile-copy output.
Those physical leaves cover the logical operand/output with disjoint rectangles;
the original binding remains a logical descriptor. Only ops admitted by
`SupportsSegmentedTileCopyInput` / `SupportsSegmentedTileCopyOutput` (such as
group-local TCM concat and general-axis permute) may use these plans (see
`bufferization.md`). `RequireTensorOperand`,
`RequireOperandAccess`, and `RequireOutput` check those identities. An access ID
identifies one use within the operation; multiple accesses may refer to the
same tensor slot. Attribute and absent slots have no tensor accesses.

`VerifyOpTileInvocation` checks this structure, logical shape and dtype identity,
result ranks, access ranks, and mapped-axis validity. It does not replace storage
or semantic coverage verification. Production `LowerOpMulti(invocation, ctx)`
and each family lowerer consume the explicit invocation. Context contains target,
frozen scheduling, budget, and preparation state, not a geometry/name map.

## Output blocks and physical spans

`MakeOutputAxisBlock(output_interval, ordinal, step)` uses nonnegative ordinals:

```text
logical_begin = output.begin + ordinal * step
active_count = max(0, min(step, output.size - ordinal * step))
```

Logical halo beginnings belong in `output.begin`, never in the ordinal. Empty
or exhausted output intervals have zero count. Static overflow is rejected;
symbolic ordinal bounds must also justify the arithmetic. Output addressing
uses the resulting absolute logical point and that output's own storage origin.

Static allocation and schedule capacity remain independent of active counts.
DDR schedule capacity comes from the frozen nominal plan; scratch uses its
materialized capacity. The convolution declarers receive static
`nominal_extent` explicitly. Runtime Max/Min clipping is not parsed to recover
capacity, and an active tail does not reselect the frozen macro step.

Pointwise lowering uses `MakePointwiseLoopNest`, `NormalizePointwiseSpan`, and
`NormalizePointwiseOutput`. A vector suffix is legal only when every input's
explicit mapping and actual strides agree with a linear span or a scalar
broadcast, and the output span is contiguous. A repeated sub-vector stays behind
an outer loop. Per-axis quantization parameters keep their axis outside a vector
that would otherwise cross encodings. Noncontiguous views remain legal scalar
spans. `CanCoalesceAxes` is a conservative continuity/containment query; physical
continuity alone never certifies semantic availability.

## Window normalization and kernel ABI

`NormalizeWindow2D` takes an input storage view, the exact operand access, an
output block, explicit input H/W axes, and input-axis-aligned fixed coordinates.
It derives all input geometry from the shared access descriptor:

```text
requested_region = RequiredInputRegion(access, output_block, logical_shape)
semantic_valid_region = requested_region intersect logical_domain
required read condition: semantic_valid_region is contained in available_region
```

The requested first tap is frame zero. `valid_h/w_begin` and `valid_h/w_end`
measure semantic-valid positions in that requested frame. `base` points at the
first valid H/W position for the fixed batch/channel coordinates, and
`start_h/w` are the negated valid beginnings. The returned H/W strides and
`base_offset_elements` are in elements. Family adapters perform explicit byte
conversion only where their existing ABI requires bytes.

An all-padding window has no input data: it returns a null base and well-formed
empty bounds without forming an out-of-object pointer. For a symbolic empty
case, legal integer coordinates are selected before offset formation, and
`spe_row_ptr` emits short-circuit pointer selection. The pointer condition is
semantic `has_data` only. Missing image-valid data cannot be converted to a null
pointer or padding by adding `required_guard` to that condition.

The helper's `required_guard` includes storage validation, readable semantic
data, and the selected fixed-coordinate point. It is a mandatory proof
obligation, never a runtime padding mask. The same separation applies to
pointwise span/output guards.

Im2col, direct-convolution packing, depthwise convolution, and pooling adapt
this common frame to their existing gather, pack, or row-table ABI. The precise
valid span is retained on 1x1 paths, including leading halo and full padding.
Pad policy remains explicit in the family adapter: zero/default null padding,
pad-fill vectors, and pooling semantics retain their existing contracts.
Full pad vectors retain their original operand slot and access identity.

`MakeSpeCall` carries complete ordered reads, writes, and attributes. Element
pointers, byte offsets, element/byte strides, physical output row offsets, and
logical epilogue channel coordinates remain distinct ABI quantities. CodeGenCSpine
renders those explicit arguments; it does not recover geometry from tensor
names, shapes, or kernel names. See [spe_kernel.md](spe_kernel.md) for each call's
units and [bufferization.md](bufferization.md) for existing view-base ownership.

## Coverage certificate and emitted loop verification

The driver calls `VerifyInvocationCoverage` after all storage/output bindings
and prepared replacements are fixed. It proves storage, ownership, and every
complete operand access over the frozen worker/inner grid. Empty/inactive tiles
remain empty in this proof. Before per-tile replay, the existing exact integer
range prover may establish the predicate over the complete frozen grid box.
Only a true result with representable integer subexpressions and no unresolved
symbols bypasses replay. Boolean short-circuit truth alone cannot hide a
per-tile division error or overflow. Unknown results keep the original replay
and rejection behavior. The resulting `TileInvocationCoverage` is opaque;
callers cannot manufacture validity by setting a boolean flag.

`VerifyOperandAccess` consumes the certificate for the exact operation, slot,
and access and checks the current output/access facts against its independent
raw fact snapshot. It includes logical/physical regions, whole-region empty
flags, optional ownership, all access descriptor fields, and the actual backing
Tensor shape/dtype and Buffer stride presence/values. Scalar expression trees
are compared exactly, including signed widths, raw index flags, nested children,
and every variable name/tag/bound/flag; generic index algebra is not an exact
stale-binding test. Strong Tensor/Buffer handles preserve identity lifetime,
while independent value snapshots detect mutations through those same handles.
This avoids rebuilding and simplifying already-proved output/access guards at
every use. Changed facts require reverification even when they would simplify
to the same guard. Unsupported initial snapshot syntax keeps the complete
previous guard comparison for that invocation. A later unsupported node in an
exact certificate is stale, not a reason to downgrade its checks. Reuse is
limited to the same frozen lowering and symbolic-shape constraint context;
certificates are not retained across contexts.

Segmented copy sources (`copy_sources`) and segmented copy destinations
(`copy_destinations`) additionally have independent physical-binding snapshots
including their logical domain and dtype.
The verifier proves complete disjoint coverage and checks every leaf before
certification. At use, leaf count and each physical binding must still match,
even if an unrelated expression disabled the whole-invocation snapshot. The
ordinary guard-comparison fallback therefore remains available without dropping
the segmented source/destination checks.

`VerifyBlockAccess` and `VerifyPointwiseAccess` additionally
require normalized block predicates to hold within the complete proven access.
Static false or unresolved symbolic predicates fail. One normalization call may
reuse its own storage validation and whole-region emptiness expressions while
its inputs are unchanged; every new public call validates its inputs again.
This local reuse does not cache or bypass the independent proof snapshot check.
The production verifier
does not turn an unknown predicate into an unchecked assumption or padding.

Remaining output-block variables may contribute range facts only when created
as tagged pure ordinals by `MakeOutputAxisBlock`, with declared range
`[0, ceil(output.size / step))`. Composite expressions receive no guessed bounds,
and manually bounded ordinary variables cannot justify an access guard.
`IsTileOutputOrdinal` identifies the permitted proof facts after frozen-grid
substitution.

These declarations must match the emitted program. Before optimization,
`VerifyTileOrdinalScopes` checks each operation before the enclosing worker
loops exist. `VerifyTileLoopBounds` then verifies the complete group, including
worker preparation, and each initialization body. Only actual enclosing `For`
ranges supply worker bounds; ordinary variable annotations do not.
Every runtime use of a tagged ordinal must be dominated by a matching lexical
`For` with the same identity facts. CINN loops execute `[min, extent)`, where
`extent` is the exclusive end. Actual loop bounds must fit the declared range
or be provably empty; unknown containment, free uses, conflicting shadowing,
and same-name impostors fail. Let/Schedule bindings cannot redefine an active
ordinal. Tensor/buffer metadata is not a runtime use. Both IR variable-copy
paths preserve the tag. No ordinal proof range is stored in the lowering context.

Within one verifier visit, an actual enclosing `For` may remember successful
bounds comparisons for the exact Var objects already used in its body. Every
use still checks lexical domination; the first comparison is never skipped.
The remembered uses expire with that For and are not shared with sibling loops
or later verifier calls. Both operation-scope and complete-group verification
remain mandatory. Reuse requires folding to leave the original metadata intact:
before every folding entry point, new bounds are checked as pure scalar trees,
including all nested Var bounds. Unsupported nodes, unusual Var expression
fields, or cycles permanently disable reuse for that visit and clear earlier
successes before the original validation continues. This preserves the previous
path for arbitrary public IR, whose generic copying may share mutable metadata.

The current C emitter declares every For counter as `int32_t`, even when its
IR variable has int64 type. The verifier therefore also checks every actual
For minimum is representable and its exclusive end is at most `INT32_MAX`.
Conservative bounds through Min/Max, Select, and supported integer arithmetic
may prove a symbolic tail; a missing finite bound fails. This is the existing
backend counter limit, not an expansion of the kernel ABI.

Planned storage copies use `VerifyStorageCopyCoverage` before `LowerStorageCopy`.
They remain explicit bufferization effects rather than synthetic op descriptors.
Low-level APIs may return guards, but every production caller must discharge
them; there is no implicit runtime-assertion fallback for unknown coverage.

## Initialization and worker preparation

`LowerInit` binds full logical domains at origin zero and invokes the same slot
factory and lowering dispatch. Preparation-only operators have explicit full
runtime reads; literal fills have zero tensor accesses. Shared copy/cast/arithmetic
operators retain their explicit mappings over the full output. Initialization
has no worker tile loop, and descriptor construction does not advertise a
worker tiling path for init-only pack operations.

EmitC resolves each init Tensor slot to a pointer of that Tensor's element type,
as it does for Forward. A Tensor-plus-offset expression therefore advances in
elements even though initializer and constant-buffer tables store `void*`.
Explicit kernel memref offsets, strides, and `spe_memcpy` lengths retain their
existing byte units; the pointer cast does not change the public kernel ABI.

Compatible Init shape aliases retain their own logical shape and element
strides while sharing the explicit origin's identical dtype, byte base and span.
An Init read may therefore use the origin producer's constant pointer slot;
Forward retains the alias view's own slot. Readiness follows the explicit
origin and completed producer epoch, never a coincident arena offset. Init-only
raw initializer aliases must retain byte offset zero and bind the actual
initializer index; a Forward-visible view first materializes into owned storage.

Group preparation keeps the existing frozen capacity selection and lifetime:
whole weights, bias, and scalar/quantization operands selected by
`DerivePreparePlan` are copied once per worker before the inner tile loop. The
replacement is keyed by operation and original operand slot. The invocation
binds the actual prepared tensor with `kTcmPrepared`, its own static layout,
origin zero, and complete logical availability. Lowerers consume that bound
original operand slot directly. Logical shape and padded physical
capacity stay separate, and the existing ABI tail-storage policy is retained.

Matmul's unaligned-N bias preparation still reads the complete bias vector,
so the descriptor keeps a full bias envelope even for a narrow output N tile.
Packed RHS similarly keeps its full backing envelope while schedule facts price
actual block traffic. SE's GAP and gate retain separate accesses on slot 0:
GAP requires the complete boundary input, and worker batch ranges must stay
within its logical N domain. Its prepare reads are not restricted to the current
output tile. Existing once-per-worker preparation, frozen budgets, and kernel
algorithms remain independent of storage-coordinate normalization.

## Validation scope

The geometry, storage, invocation, pointwise and window-plan suites have been
removed. Their independent examples (origins, physical strides, byte overflow,
semantic padding versus unavailable real data, slot gaps and repeated operands,
result identities, empty tails, ordinal-loop bounds) no longer have a unit-test
entry point; the contract they specified is documented here and is exercised
only indirectly by the E2E model blocks. `TileCompilerOpTest` additionally
asserts the caller-port copy grouping. Helper tests never certified emitted ABI
arguments or a complete model run, so no validated property is lost at that
level. Integrated build, code-generation, kernel, and hardware checks are
separate validation steps; this document records no passing result for an
unexecuted run. Use [the build and verification skill](../../.agents/skills/build-verify/SKILL.md) for current test entry points.

## Pointwise 2D covered regions

`MakePointwise2DLoopNest` separates the contiguous column boundary from the
remaining outer-loop boundary. The first-row `loop.output_block` supplies an
address anchor only. `covered_block` retains all folded extents and is mapped
through every operand's `RequiredInputRegion`; availability, physical storage
and output defined-region guards cover the complete rectangle. Requantize and
Copy retain their established row partition but obtain the same full block via
`PointwiseCoveredBlock`. No first-row proof certifies a multirow call.
Each operand has its own element offset/row pitch, converted to bytes only at
ABI assembly. Broadcast is a logical singleton dimension, never a zero pitch
or a tail-size inference. Unknown affine equalities retain outer loops.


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


### Permute frame coalescing

A byte-transpose staging frame first proves the complete frozen output region
and its bijectively mapped available input region. For one adjacent prefix H
and matrix M=W, both actual storage views must satisfy
`stride_H = W_active * stride_W`; active W must cover the full logical width.
Then `t` maps to `(H_begin+t/W, W_begin+t%W)` and both byte addresses equal
the original rectangle base plus `t*stride_W`. The emission frame is
rank-preserving `[H,W]->[1,H*W]`, retaining all original axis names, origins and
worker ownership. The bound view's logical W coordinate is not enlarged;
flat `t` is a separately justified byte displacement.

A 128-wide kernel block can cross an old W boundary. Its proof is the complete
original rectangle plus the linear subinterval and bijection, never the first
row alone. Unknown strides, partial widths, row gaps or an unsupported
singleton relation prevent coalescing while retaining the valid staged path.
The current implementation always retains the original frame for W=1: the
previously irrelevant non-unit W stride must not become a contiguous scatter.
