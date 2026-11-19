# Logical tile geometry and group windows

The production geometry path is logical tensor types → explicit operand accesses →
`GroupWindowPlan` → storage binding → slot-preserving invocation → normalized
kernel arguments. Each value keeps its own logical coordinate system through
strided operators, layout changes, views and grouping. Physical allocation capacity is a separate window-plan fact.
[Tile storage coordinates](tile_tensor_offset_model.md) specifies binding,
addressing, coverage proofs, and preparation. [spe_kernel.md](spe_kernel.md)
remains the authority for individual kernel ABIs and units.

| Fact | Owner |
|---|---|
| Complete logical result shape | PIR `DenseTensorType::dims()` |
| Frozen nominal tile and worker decision | `spine.operation_tile_plan` |
| An original operand use's logical reads | `OperandAccess` |
| Required, materialized, defined, iteration, and owned regions | `AnalyzeGroupWindows` |
| Existing buffer base, logical storage origin, strides, capacity, availability | `TileStorageView` |
| Original operand/result slots and access identities | `OpTileInvocation` |
| Kernel frame and element/byte argument conversion | Shared access helpers and family lowerers |
| Validity of the bound invocation and emitted ordinal loops | Coverage verification and `VerifyTileLoopBounds` |

The former `TileTensor` core-relative coordinate recovery is no longer the
production contract. Historical halo formulas are retained in
[spmd_halo_rules.md](spmd_halo_rules.md) as background; they do not run alongside
an independent production window analysis.

## Logical shape ownership

PIR dense tensor types always describe the complete logical value, before and
inside grouping. Clustering reparents operations and freezes execution plans;
it does not replace result dimensions with tile capacities. `ReadLogicalShape`
reads the value's type directly. Each result of a multi-result operation keeps
its own rank and dimensions; an empty dimension vector is a scalar.

`ReadLogicalShapes` is a transient projection for planner inputs, not another
persistent shape store. It visits tensor results and positional/keyword block
arguments with IR uses. Unused optional initializer arguments may be empty and
are omitted without changing external binding order. Used arguments and tensor
results require static positive extents; rank-zero domains remain valid.

`extract_tensor` returns exactly its source type and symbolic shape/data. Its
`sizes` and `origin` describe a tile-zero read-demand envelope, including halo,
not a narrowed allocation or logical domain. Ordinary slice/reshape/transpose
results have their own logical dimensions. `insert_tensor` is a side-effecting
write marker: its value and destination retain complete types, while owned and
defined regions limit actual worker stores.

Before creating runtime placeholders, `BucketLower` builds one `GroupWindowPlan`
from the frozen member plans and current logical types. Unbufferized scratch is
allocated from that plan's `capacity_shape`. Existing bufferized DDR, alias and
atomic-output descriptors retain their full storage geometry. The same plan
then supplies binding and coverage proof; missing scratch capacity is an error.
`LowerInit` remains untiled and uses bufferized full tensors. The CINN singleton
allocation bridge for a scalar does not change its logical rank.

Operation cloning copies the logical type directly; no captured shape attribute
or shape-registry remapping is needed. Public frontend/Stage-2 entries reject
retired `spine.logical_result_shapes` and `spine.reshape_result_roles` before
rewrites: old grouped PIR may carry physical types and must be regenerated.
The unimplemented `Program::Parse` is not a supported interchange path.

Symbolic expressions and shape-tensor data remain in the existing typed shape
analysis. Upstream PIR/CINN passes retain their `sym_shape_str` diagnostic
attribute and its existing printing/cache filters. This first-result rendering
is not a logical-shape source for TileCompiler; shape-changing rewrites retain
their existing stale-diagnostic invalidation. Runtime operator serialization
excludes it. `ShapeConstraintIRAnalysis::PrintHook` provides current per-result
diagnostics, and typed `SymbolAttribute` values used by computation remain
supported.

## Frozen operation tile decisions

Before moving group members, clustering records each member's
`spine.operation_tile_plan`. Its versioned array contains the worker grid, tiles
per worker, slicing order, channel alignment, and nominal size array.
`ReadOperationTilePlan` reconstructs and validates the decision against the
preserved logical result shape. Halo remains a derived window fact.

The dispatch's `parallel_tile_sizes` describes the canonical escaping output.
It cannot reconstruct another member's nominal tile through a strided consumer.
Both clustering and `BucketLower` use the member decisions with
`AnalyzeGroupWindows`; lowering does not rerun strategy selection on tile types.
The actual tile ID is `worker * parallel_loop_size + inner`.

Schedule capacity is an explicit static fact, separate from an active region's
symbolic size. Search and DDR output lowering use the frozen nominal tile;
scratch lowering uses the materialized `capacity_shape`. Convolution declarers
receive both active `extent` and static `nominal_extent`. A clipped expression
such as `Max(0, Min(origin + size, full) - Max(origin, 0))` is not a capacity
encoding. NN lowering and convolution declarers do not recover capacity with
`NominalTileExtentOf`.

## Regions and operand accesses

`AxisInterval` denotes `[begin, begin + size)` in logical element coordinates.
`TensorRegion` is the Cartesian product of its axes. A zero-sized axis makes
the whole region empty; its explicit `empty` predicate also distinguishes an
empty rank-zero request from the scalar singleton. Consumers use `RegionIsEmpty`.
Intersection clamps sizes to zero. Cover ignores an empty box on every axis,
so unrelated coordinates of an empty request cannot enlarge another box.
Cover is a bounding box, allowing gaps between taps or consumers to be
materialized when necessary.

`SimplifyTileExpr` folds static geometry and compares int64 predicates exactly.
It checks constant addition, subtraction, and multiplication for overflow
before generic folding, and handles static Min/Max without converting integer
comparisons through `double`. Empty requests skip unused mapped coordinates.
Symbolic arithmetic still requires representable bounds from the frozen grid
and verified output ordinals.

Ordinary scalar Int64 and Bool literals reuse the visitor's exact checked
scalar operations without constructing transient binary IR or visiting the
folded operands again. Other types retain the existing factory/folder path.
`RequiredInputRegion` keeps one mapping equation for literal and symbolic
coordinates, including every intermediate overflow check. Literal empty
predicates avoid a temporary OR tree while still validating every axis, even
after an empty flag or zero extent. Empty requests still validate their access
descriptors before skipping unused coordinates. Boolean folding evaluates
both operands; a constant Select evaluates only its chosen branch. These
representation optimizations do not change candidate selection or its facts.

Every `OperandAccess` names the original `operand_index`, an operation-unique
`access_id`, and the `output_index` whose iteration induces the read. Input axes
are described explicitly:

| Axis kind | Logical read |
|---|---|
| `kMapped` | `scale * output[output_axis] + shift + tap_stride * tap`; scale, tap stride, and tap count are positive |
| `kBroadcast` | Logical coordinate zero on a singleton input axis |
| `kFull` | Complete logical input axis, independently of the output tile |

For an output interval `[o, o + n)`, a mapped axis's bounding request begins at
`scale * o + shift` and, for nonempty output, has size
`scale * (n - 1) + tap_stride * (tap_count - 1) + 1`.
`RequiredInputRegion` computes this request; `MapInputPoint` applies the same
descriptor to a point. Full-read and tap coordinates remain input-axis aligned.
Empty output requests remain empty, including full, broadcast, and scalar
reads. Descriptors contain no physical pointers or strides.

`SpmdParallelInterface::FullOutputAxes` separately declares axes of result zero
that each executing tile must own completely. It defaults to empty. LayerNorm,
Softmax and LogSoftmax return their normalized reduction axis. All three retain
the activation coordinate roles; full-axis access and coverage checks enforce
complete reduction rows independently of those roles.
`TileStrategySearchSpace::full_output_axes` excludes these axes from splitting
and spatial search bounds; operation planning also honors them without role
metadata. Frozen window analysis rejects a plan that tiles a constrained axis
with `WindowPlanRejection`. Untiled axes materialize as complete logical axes.
An input `kFull` access alone does not imply this output ownership constraint:
full reads may also serve partially owned outputs.

Complete reduction ownership does not prohibit recomputing independent rows.
For example, a MatMul partitioned along output N can require the full normalized
lhs on every worker. Such a fused candidate is legal, but its materialized rows
and repeated input reads must be charged by the work model; the normalized
producer's axis index must not be copied onto the consumer's different N axis.

`DescribeTileAccess` uses explicit family registrations. Runtime inputs come
from `CompatibleInfo::RuntimeOperandIndices`, preserving attribute and absent
slots. Unsupported descriptions cannot silently become identity accesses.
Window geometry reads the original PIR `Int32Attribute`/`Int64Attribute` arrays
as int64, including generic dilation, rather than the narrowing legacy CINN
attribute projection.

The registered access envelopes preserve these preparation and execution rules:

- Pointwise, Q/DQ, and single-axis permutation use explicit axis and broadcast
  mappings. Global pooling and reductions mark their complete reduction axes.
- Convolution, depthwise convolution, and window pooling describe stride,
  padding phase, dilation, and taps in the input's own coordinates.
- Packed Matmul maps lhs M and keeps K full. Packed RHS retains a full backing
  envelope. Bias also remains full because tail-N preparation copies the whole
  vector before compute; frozen schedule facts retain exact block traffic.
- SE feature slot 0 has a full-domain GAP access with ID 0, including batch,
  and a separate mapped gate access with ID `op.num_operands()`. Its existing
  boundary-feature requirement remains. Worker preparation may restrict batch
  reads only within that complete logical input domain.
- Resize declares a full input envelope and retains its dedicated sampling
  formula and kernel ABI.
- Atomic view, data-movement, and multi-result families explicitly describe
  full reads for each relevant result slot. Their frozen plan has one active
  worker and one tile. Every result uses its own complete logical shape and
  capacity, including unequal Split sections.
- Initialization-only pack and preparation registrations describe full runtime
  reads. A `pd_op.assign_value` literal has zero tensor accesses. Shared runtime/init
  operations retain their explicit ordinary mappings over a full init output;
  initialization does not receive an invented worker tiling path.

An explicit legacy marker remains a diagnostic for an unsupported interface;
it is not permission for production invocation lowering to guess coordinates.

## Group window analysis

`AnalyzeGroupWindows` consumes an unchanged topological group DAG, full logical
shapes, frozen per-operation plans, escaping outputs, and execution axis roles.
It runs during candidate evaluation and again before final materialization.
It is also the lowerer's source of regions after grouping.

The analysis anchors compatible escaping outputs to the canonical frozen grid.
It propagates each consumer's access backward, retaining operand and access
identities while combining demand for the same SSA value. Positive affine
scales compose across strided chains. Different moving frames cannot be
silently unioned; incompatible frame or ownership demands reject a candidate.

A nonescaping producer covers both its frozen nominal region and downstream
requirements before its own input reads are propagated. Spatial halo may
therefore enlarge its materialized region and static capacity. Fanout combines
all demands. Escaping outputs keep their worker-owned nominal region; consumers
inside the group may read only the region that this worker produces. A full DDR
allocation does not authorize reads of another worker's unfinished output.

For every value, the resulting plan separates:

| Region or size | Meaning |
|---|---|
| `nominal_region` | Frozen nominal tile in this value's logical frame |
| `required_region` | Cover of consumer requests |
| `materialized_region` | Chosen execution/storage window, including permitted spatial halo |
| `iteration_region` | Actual producer execution interval |
| `defined_region` | Image-valid data produced by that execution |
| `owned_region` | Optional disjoint escaping output domain |
| `capacity_shape` | Static allocation dimensions; never an active tail expression |

For escaping outputs, the materialized, iteration, and owned regions are clipped
to their own logical domain. Scratch retains its materialized spatial window;
nonspatial execution axes are clipped to the logical domain. Its defined region
is the image-valid part of its iteration. Static capacity and physical strides
stay unchanged on partial or inactive tiles. Inactive tile predicates propagate
through requests, so halo cannot revive an empty output tile.

Boundary inputs expose their complete logical storage. A planned read region
and tile-zero Extract attributes describe demand without narrowing that storage
binding. Every operand's semantic-valid region is its request intersected with
its own logical domain. This region must be contained in producer-defined data.
Only the request outside the logical domain is semantic padding.

Static relative-frame containment proves internal coverage for every active
tile: both endpoints move by the same positive scaled canonical origin. A full
stationary logical axis contains every semantic-valid request. The exhaustive
`GroupWindowPlan::Verify` diagnostic is separate from candidate search; search
uses the static proof, not a tile-zero sample.

## Schedule and budget ownership

The new analysis preserves existing capability cuts, nominal-core eligibility,
macro-step constraints, frozen feature plans, and allocation/lifetime policy.
`ProjectLegacyHalos` projects derived windows into the existing budget and
schedule interfaces; it does not perform another propagation. For a tiled
scratch axis, the projection satisfies
`capacity = nominal + before + after`, with nonnegative before/after. Untiled
axes retain their complete size. Search adds this projection once; lowering
already has the materialized capacity and does not add halo again.

The remaining `PropagateInputTiles` entry is a non-overridable budget adapter:
it reads logical shapes, calls `DescribeTileAccess` and `RequiredInputRegion`,
and covers multiple accesses at each original slot. Attribute/absent slots
remain empty. Only the budget boundary projects rank-zero tensors to a unit
axis. Atomic additional results use their own full domain. The former
`ForwardFullShape`, unit-probe `DeriveInputTileAffine`, and independent
`ComputeGroupHalo` algorithm have been removed; no family maintains a second
set of window formulas.

Structural errors, missing metadata, invalid descriptors, and arithmetic
overflow fail explicitly. Search catches only designated `WindowPlanRejection`
legality failures. Disabling halo materialization is a debugging option and does
not waive the binder's requirement to reject missing real input.

## Binding, proof, and validation boundary

The driver instantiates planned regions on the actual worker/inner grid, binds
storage and original operand/result slots, then proves the complete invocation
before calling `LowerOpMulti(invocation, ctx)`. Normalization derives each kernel
block from the output's own iteration. The opaque coverage certificate is tied
to the bound operation and access/output facts; changed bindings require a new
proof. Unknown coverage fails.

After the initial proof, the certificate independently snapshots the raw scalar
binding expressions and actual Tensor/Buffer shape, dtype, and stride fields.
Subsequent accesses compare the exact node types, values, ordered children,
raw index flags, and variable names/tags/bounds/flags, together with original
slot/access/result identities and output ownership. Tensor/Buffer handles only
retain identity lifetime; aliased mutable fields have separate snapshots.
Unchanged facts reuse the initial proof without rebuilding its output/access
guards. Every normalized block and actual loop still requires its own checks.
If any initial expression lies outside the private snapshot grammar, the
entire invocation retains the existing guard-copy/rebuild comparison. An exact
certificate encountering a later changed or unsupported expression is stale;
it cannot downgrade into that compatibility path without fresh certification.
Certificates are consumed within the same frozen lowering and symbolic-shape
constraint context; they are not a cross-context or persistent proof cache.

Whole-parameter kernels retain their complete logical-output ABI.
`VerifyWholeOutput` checks the bound output proof and proves on its frozen grid
that every nonempty iteration covers the complete logical domain in both the
iteration and defined regions. It permits inactive workers, but rejects active
partial outputs and unknown predicates. The transform lowerer guards the whole
call, including pointer arguments, with the iteration's nonempty condition.
Constant initialization remains an unguarded whole-output call when that
condition is statically true; runtime `col_scale` still runs once per invocation.

`MakeOutputAxisBlock` marks a pure ordinal variable and declares
`[0, ceil(output.size / step))`. Composite expressions receive no guessed range.
Only tagged output ordinals may justify remaining block predicates after grid
substitution. Declared bounds alone are insufficient: before optimization,
`VerifyTileLoopBounds` checks the actual lexical `For` and every runtime use's
dominating loop. CINN's `For::extent` is the exclusive end, so the actual
`[min, extent)` must fit the declaration or be provably empty. Unknown bounds,
free uses, conflicting shadowing, or a same-name variable with different tag or
bounds fail. Variable copying must preserve the tag.

The current C emitter declares every For counter as `int32_t`, even when its
IR variable has int64 type. The verifier therefore also checks every actual
For minimum is representable and its exclusive end is at most `INT32_MAX`.
It checks the original endpoint arithmetic before normalization can cancel an
unsupported divisor or erase an overflowing intermediate. Constant Select
conditions check only the executed branch. The shared geometry folder also
rejects constant zero divisors with symbolic numerators before calling the
generic arithmetic normalizer.
Conservative bounds through Min/Max, Select, and supported integer arithmetic
may prove a symbolic tail. Remainders require a positive int32-representable
constant divisor and a scalar signed numerator with finite, representable bounds
from actual enclosing loops. Nonnegative ranges can use quotient-bucket bounds;
ranges that may contain negative values cover both signed C++ remainder and the
C emitter's power-of-two bitmask. Unknown operands and arithmetic overflow fail;
a missing finite endpoint bound fails. This is the existing
backend counter limit, not an expansion of the kernel ABI.

The geometry, storage, invocation and window-plan contract suites have been
removed: they asserted compiler-internal facts rather than observable behaviour,
and their coverage overlapped the executable suites. This document keeps
specifying the contract; it no longer names a unit-test entry point. The
observable consequences are checked by the frontend optimization and E2E suites
(access envelopes by the halo-dependent model blocks, unavailable real data by
the padded pool geometries, ownership by the view cases), and by
`TileCompilerOpTest` for the caller-port grouping and backend ownership.
Kernel, emitted-code, and K3 checks validate the complete integration separately.
This document does not assert that a particular build or test run has passed;
current suite boundaries are in [the build and verification skill](../../.agents/skills/build-verify/SKILL.md).

## Gather output coordinates

Gather keeps its source gathered axis Full and maps retained source axes to the
matching output prefix/suffix. Logical index axes map to the inserted output
coordinates; a marked scalar uses a Full parameter read without inventing an
output axis. RequiresBoundaryFeatureInput prevents non-affine index selection
from propagating a tile into the source producer while preserving output tiling.
The stripe lowering intersects each worker's iteration region with the logical
output and forms addresses from bound view origins/element strides.

Gather retains outer-first independent-output partitioning, including splitting
retained axes when there are fewer indices than workers. Within each worker,
lowering joins retained suffix axes only when their actual source/output strides
equal the accumulated clipped suffix extent and no index coordinate varies.
This turns a contiguous rectangle into one kernel stripe without changing worker
ownership. A partial inner dimension leaves row gaps and prevents joining its
outer axis, even if the underlying tensor is dense. Unproven continuity and
signed/noncontiguous views retain the strided loop.
