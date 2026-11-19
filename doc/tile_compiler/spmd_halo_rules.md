# Tile Compiler SPMD Halo 规则集

本文记录统一窗口分析、halo 所有权与 kernel adapter 的当前规则。
当前完整规范为 [tile_geometry.md](tile_geometry.md) 和
[tile_tensor_offset_model.md](tile_tensor_offset_model.md)，新增感受野算子须按这两个
契约声明逻辑读取和存储证明。

## 当前显式窗口分析

`framework/spine_group_window_plan.h/.cc` 提供纯分析 `AnalyzeGroupWindows`，
输入为不变的 group DAG、完整逻辑 shape、冻结的逐 op tile plan 和外逃结果。
Complete logical shapes remain in PIR tensor types. Grouping freezes each
member's nominal tile, worker grid, tiles per worker, slicing order and alignment
in `spine.operation_tile_plan`. `ReadOperationTilePlan` validates that decision
against the logical type; it never copies the primary output's decision to all
members. Halo is derived by analysis. Types and frozen execution attributes
survive cloning; malformed or missing decisions fail explicitly.
每个 value 独立保存 nominal、required、materialized、defined、iteration 区域以及
静态 capacity；外逃结果额外保存 owned 区域。每条读取按原始 operand slot 和
access ID 保存 requested / semantic-valid 区域，重复引用同一个 SSA value 不会合并 slot。

分析沿拓扑逆序传播完整的 producer 执行窗口，使用 `DescribeTileAccess` 和
`RequiredInputRegion` 的共同访问契约。当前已支持 family 都显式声明访问；
新 family 未注册时必须 fail loud，不能猜测 identity 映射。`ProjectLegacyHalos` 仅从最终窗口投影
before/after，不运行另一套 halo fixpoint。

**scratch nominal 的宽度来自 producer tile plan，移动原点来自 consumer 的访问关系。**
例如 H=18 的 producer 经 k3s2p0 生成 H=8，两个 worker 的 producer nominal=9、
consumer nominal=4。第二个 scratch 是 `[8,17)`，容量为 9；不能把 producer 自身
grid 的 `[9,18)` 当作 nominal 再与需求合并，否则会无故扩大到容量 10。此规则同样
适用于串联 stride 和共享 producer，不能只在首 tile 检查窗口。

group search、输入 extract 和预算消费 `AnalyzeGroupWindowFootprint`，
lowering 消费 `AnalyzeGroupWindows`。两者共用私有 `AnalyzeGroupFrames` 静态核心：
先确定移动 frame、容量、访问和所有权，再投影所需表示。footprint 只保存 capacity、
逐原始 operand/access 的 tile 0 requested shape、boundary slice 和 halo；只有完整 plan
生成符号 nominal / required / materialized / defined / iteration 区域。常量投影仍使用
冻结 tile plan 的坐标函数和公共 `IntersectRegions` / `RequiredInputRegion`，不重推
logical shape 或复制 affine 公式。搜索不构造 worker 符号树，也不改变既有 plan、prepare
和 schedule cache 的完整 key。逐 access 同时保存完整执行需求 `requested_shape` 和
冻结 nominal 输出对应的 `nominal_requested_shape`；两者调用相同 descriptor 和
`RequiredInputRegion`。既有 unscheduled operand-0 DDR surcharge 仅用后者，避免
把窗口迁移变成成本政策调整；实际提取、容量和覆盖仍使用完整执行需求。
`ComputeGroupHalo` 独立算法已删除，before/after 仅来自
同一 frame 的公共投影（完整 plan 的兼容入口为 `ProjectLegacyHalos`）。预算保留的 `PropagateInputTiles` 是基类唯一兼容 adapter，
通过 `DescribeTileAccess`、`ReadLogicalShape` 和 `RequiredInputRegion` 推导；
同 slot 多 access 使用 cover，属性/缺省 slot 仍保留原位置。原子算子在搜索和冻结物化阶段都使用 `grid=1, k=1`；每个
result 的容量来自自身 logical shape，Split 不再借用 result 0 的 section 大小。

The shared static analyzer checks descriptor operand/output indices and absent
operands before using them. After collecting descriptors, it rejects internal
tensor-read edges with incompatible rank, tile count or worker grid before the
reverse window traversal. Atomic plans keep their existing exemption. This moves
the existing ownership rule earlier; nominal-read containment and the full
moving-frame proof still run for surviving candidates. Both public projections
use this same implementation, with no separate scorer-side geometry rule.

Operation-local `FullOutputAxes` constraints are checked against every frozen
plan before moving-frame propagation. A constrained output axis cannot appear
in `tile_axes`; the candidate is rejected with `WindowPlanRejection`. Softmax and LogSoftmax
use this contract to keep the reduction axis complete while partitioning
independent axes. Their input access declares that same axis `kFull`, but full
input reads and full output ownership remain separate facts. Existing untiled
axis materialization supplies the complete stationary domain; no normalization
specific halo expansion or globally propagated reduction role is needed.

候选验证使用静态移动坐标关系与相对端点包含关系，一次证明所有 active tile：
完整静态逻辑轴覆盖该轴所有 semantic-valid 请求，移动轴则必须属于同一 frame，且
producer 的相对区间包含读取范围。外逃结果仅提供 owned core；非空间轴不能通过
扩大 halo 绕过跨 worker 所有权。搜索仅捕获显式 `WindowPlanRejection`；缺少 metadata、
陈旧 shape、未注册 descriptor 和算术溢出仍直接失败。`Verify()` 保留为显式诊断，
枚举冻结 grid 和一个 inactive tile；候选搜索不运行这项穷举检查。

`boundary_inputs` 保存共享的 semantic-valid 读取包络及 tile 0 的 extract 属性。
它不限制 DDR storage：group input 的 materialized/defined 域仍为完整逻辑域，每条
operand access 独立映射其实际请求。全图读取可覆盖同输入的局部读取，例如 SE 的
GAP 与 gate；两个 access ID 和用途仍然保留。packed matmul RHS 和 bias 显式提供完整
backing 包络；N tail 的准备步骤会复制完整 bias，不能仅声明当前输出 N 片。精确 packed
分块读取继续由冻结 schedule 的 access ledger 计价和发射。

`ModuleInit` 中的 pack、col_sum 和 `pd_op.assign_value` 使用专属准备接口。pack 和
col_sum 完整读取原始 runtime operand，`assign_value` 直接从属性取得字面量，没有
张量读取。这些算子的准备接口只在 init 环境可用。
同时可用于 runtime 的 copy、cast、算术、col_scale 与 DQ 保留各自的显式描述，init
以完整输出域实例化。准备闭包由 `IsConstantPreparationOp` 决定，注册访问描述不会
扩大该闭包或允许 init-only 算子进入 group search。

预算 adapter 和候选 footprint 的常量几何通过 `SimplifyTileExpr` 的不可变常量路径
求值。普通 scalar Int64 / Bool 字面量与 visitor 共用精确 checked scalar 运算，
不重建临时 binary IR 或重复访问已折叠操作数；其他类型保留原有 factory/folder 路径。
`RequiredInputRegion` 的常量与符号坐标仍使用同一映射公式和中间溢出检查。
全字面量空状态不构造临时 OR 树，但即使前轴已空或 empty=true，后续每轴仍须验证；
空请求也不能绕过 descriptor 校验。Bool 两侧仍立即求值，常量 Select 只求值选中分支。
这些表示开销优化不修改共享输入、候选、费用或冻结事实；没有另一套静态映射算法。

区域的整体空状态由 `TensorRegion.empty` 独立保存。符号空条件不再重复嵌入每个轴的
size；轴字段只在区域非空时表示数据范围，调用方通过 `RegionIsEmpty` 同时检查整体
标记和零长度轴。静态已空请求仍返回零长度轴，并在坐标算术前短路。此表示避免连续
intersect / access mapping 把跨轴空条件反复展开，候选和 lower 继续使用同一份区域语义。

符号几何仅作精确幂等收敛：相同 interval / region 的 intersect 与 cover 复用输入，
纯整数/Bool 的重复 And、Or、Min、Max 项按原次序去重。相等判断保留变量的 name、
type、tag 和 bounds，不能隐藏互相冲突的证明声明；Call、Load 和浮点不参与这些规则。
`RegionIsEmpty` 保留整体标记和全部轴条件，不把 unknown 当成非空；rank-zero 的空状态
与静态空域零轴约定保持。此收敛不移动指针、算术或 guard 的执行位置。

scratch 的物理容量保持 nominal cover。执行窗口根据同一 `AxisRoleMap` 裁剪
非空间轴的 live tail，空间 halo 继续完整物化；allocation shape 和 stride 不从
clipped extent 推导。`InstantiateTileRegion` 将计划符号替换为实际 worker/tile
表达式并作公共几何化简，lower binder 无需重建坐标关系。

窗口计划的独立单元测试（`tile_compiler_window_plan_test.cc`）已删除：它断言的是
plan 内部量（独立 tap、显式容量、冻结 physical shape），而这些量的可观察后果由 E2E
模型块承担——halo 是否正确由 A1/A2 的跨 tile 数值与 A4 的 SE→DW halo 断言暴露，
容量与裁剪由前端 `CompleteSpatialResidualCanShareOneGroup` 与 `TileCompilerOpTest`
的 caller-port 分组断言暴露。本节描述的规则本身不变；语义模型的构造方式仍来自共享
builder，经过真实 importer/frontend/Stage2/grouping。

## Output ownership and materialization

A worker executes the frozen tile IDs in its assigned batch. Spatial tiling may
split both H and W; the same rules apply on each axis. A producer materializes
the covered requests of all consumers together with its nominal capacity policy.
Fan-out uses a union envelope, not a sum of halo widths. Only spatial axes may
materialize halo. A full-channel reduction cannot read another worker's channel
strip by labelling it channel halo; an incompatible candidate is rejected.

An escaping result owns only its core intersected with its logical domain.
Its DDR allocation cannot justify an overlapping write or an in-group read
outside that worker's defined result. Internal scratch may have a negative
logical origin, but its physical offset is relative to its own materialized
origin and stays within its priced allocation.

`TileOutput` supplies iteration, defined and optional owned regions separately.
The binder proves their containment against storage and rejects insufficient
producer data. A lowering's use of a helper alone is not proof: every normalized
read predicate and the emitted ordinal loop must satisfy the checked contract.

## Output blocks and address conversion

All loops use nonnegative ordinals. `MakeOutputAxisBlock` computes
`begin = iteration.begin + ordinal * solved_step` and the active element count.
The logical window beginning is added once, independently of the macro step.
`LoopAxis::min`, `SpanHaloWindow`, `HaloWindowBlockBase` and
`halo_origin_in_base` have been removed.

The existing `allow_macro_steps_with_halo` and `ConstrainLoopAxisForHalo`
restrictions remain schedule policy. They do not encode an address origin or
permit a lowerer to reselect a frozen schedule. Capacity is an explicit static
input to declarers; it is not inferred from a tail-clamped runtime count.

Each tensor uses its own layout mapping, origin and physical strides. A
permutation maps the output block through its descriptor before computing the
source address. A depthwise channel block maps its logical C to the input's
logical C; dense convolution describes a full-channel input read. Physical C
in one scratch tensor is never an input coordinate in another tensor.

The only storage address formula is:

```text
element_offset = sum((logical_point[a] - storage.origin[a]) * storage.strides_elements[a])
byte_offset = sizeof(dtype) * element_offset
```

Bufferization has already applied the Slice/Concat backing byte offset to the
view base. The normalizer never adds it again. Pointwise coalescing requires
linear mappings and contiguous physical strides for every operand and output;
a logically broadcast axis or strided view retains the necessary loop.

## Consumer padding and kernel adapters

A requested tap outside the input logical domain is semantic padding. A tap
inside that domain requires actual available producer data. Missing graph data
fails with `InsufficientDefinedRegion`; allocation capacity, padding values or
an address clamp cannot substitute for that data.

`NormalizeWindow2D` derives the valid input plane, relative window start and
required storage predicates from the shared access map. ABI adapters consume
these facts according to their existing kernels:

- Im2col and direct pack receive a base and relative window/padding parameters
  in the same local frame. Stride and phase are applied once.
- Depthwise and window pooling use row tables over the existing DDR or scratch
  storage. Null rows and valid column ranges represent invalid taps. Padding
  does not enter the average-pool denominator, max accumulator or depthwise
  FMA as an ordinary stored zero.
- The 1x1 `spe_pack` path has no lower-bound check. Its valid input span and
  output shift are adjusted together, so skipping leading padding does not
  move real columns into adjacent output slots. The trailing read count is
  bounded as well as the first address.
- Pointwise and copy kernels receive only proven linear spans; their ABI does
  not perform implicit bounds checking.

No dense feature staging is introduced by this coordinate model. Direct row
reads, parameter preparation, kernel selection and the existing macro-step
restrictions keep their established ownership. Kernel ABI declarations remain
in the kernel registry; the adapters do not change them.

## Empty tiles and proof scope

An inactive tile remains empty through intersection, cover and access mapping,
including full reads, broadcast reads and rank-zero scalars. A halo cannot
revive it. The group guards tile execution with its frozen tile count; worker
preparation has its own existing lifetime and active-worker guard.

`VerifyInvocationCoverage` proves all full bindings on the frozen worker/tile
grid. `VerifyBlockAccess` and `VerifyPointwiseAccess` prove newly introduced
block predicates using certified output ordinal bounds. Unknown predicates
fail instead of becoming assumptions.

`VerifyTileOrdinalScopes` checks each operation's emitted ordinal use. Before
optimization, `VerifyTileLoopBounds` checks the complete group, including
preparation and its enclosing grid, and each initialization body. Actual
`For` loops must dominate matching ordinals and stay within their declared
half-open ranges; nested grid-name shadowing is rejected. Actual enclosing
loop ranges also prove the current C emitter's int32 counter limit. No second
IR rewrite adds halos, shifts origins or reconstructs full shapes afterward.

## Validation responsibilities

Geometry tests compare request envelopes with independent tap enumeration and
check empty/scalar behavior. Window-plan tests check frozen capacities,
consumer coverage, fan-out and illegal ownership. Storage/invocation tests
check independent origins, strided aliases, slot identity, byte/element units,
missing data, ordinal scope and buffer bounds.

E2E tests use independent numerical references for padded convolution,
nonlinear producers, pooling include/exclude-pad behavior, negative max-pool
inputs, QDQ encodings, Resize sampling, channel tails and view copies. Worker
counts include 1, 2, 4 and 8, with inactive workers and multiple tiles per worker.
Prepared-output cases rebind caller buffers and check output canaries. The
execution protocol and available suites are maintained in [the build and verification skill](../../.agents/skills/build-verify/SKILL.md).


### Permute matrix blocks

Permute keeps output-axis mappings on canonical outer and matrix block axes.
Halo widening is applied once before emission-frame normalization; fixed
128x128 block axes permit widening while retaining max_scale=1. The kernel
clips each active block and never reads padding. A subsequent stride-proven
`[H,W]->[1,H*W]` frame must not be halo-widened again: its singleton axis is
a normalized coordinate, not new ownership. Partial widths or an unproved
relation on either endpoint retain the original per-outer-row staged frame.
Complete original-region coverage and the flat-coordinate bijection prove
blocks that cross old row boundaries without expanding required input regions.

Direct permute has only outer loop axes. Search passes each matrix dimension's
`before+after` halo explicitly to `DeclarePermuteSchedule`, which prices the
complete direct read rectangle; generic widening still widens the outer axes
once. Staged M/N axes use generic widening instead and ignore these additions.
Lowering supplies the already active rectangle and uses zero additions. This
keeps `scheduled_read_operands={0}` valid for both algorithms: the replaced
group input read is fully represented, including matrix halo.

### DepthToSpace full-domain boundary

DepthToSpace registers the existing forbidden-merge interface: input axes are
all `kFull`, with one materialized full result assigned to one worker. Its
operation plan has `tile_count=1` and `parallel_grid=1`; zero temporary budget is
registered explicitly. `VerifyWholeOperand` proves the declared PIR input domain
is identical to the bound logical domain and fully covered by storage and
availability for every active invocation. An intersected access proof alone
cannot justify this operator: it can hide a clipped input. `VerifyWholeOutput`
requires the complete result for each active invocation. The emitted nonempty
output guard dominates all pointer expressions and copy loops on inactive
workers. Tests cover this guard and the atomic plan independently of numerical
equality, which by itself could hide duplicate identical writes.


## Runtime MatMul parameter backing

For `matmul_mmt4d`, LHS/RHS free axes map to output M/N according to the
transpose flags, while every contraction axis remains full. Optional operand
2 is a `[N]` bias vector and retains full backing. Other tensor slots are not
implicitly admitted as epilogues. Specialization derives N from RHS and checks
it against the logical output, then normalizes FP16 bias to the float AddBias
ABI. Lowering rejects malformed specialized ops with non-FP32 bias.

Full bias backing is required even when the output partitions N: the kernel
indexes bias using global `n_start`, and N-tail preparation copies the complete
logical vector. RHS differs: its input free axis follows the output tile,
its packed allocation uses the shared nominal tile capacity, and packed reads
use tile-local N block ordinals. Active symbolic tails control valid source
reads only. DDR outputs use the frozen nominal plan; TCM outputs use their
materialized capacity, including any allocated halo.


## Standalone ReduceMean access

Normalized reduction axes are `kFull` reads on every worker; only retained
output axes map to independently partitioned input coordinates. `keepdims`
changes the output-axis numbering, not reduction ownership. Mean declares
zero temporary scratch because NC/CN kernels consume the bound input directly.
Bufferization must materialize a section whose physical reduction span cannot
be flattened; a logical list of consecutive axes does not prove physical
contiguity. This uses `AcceptsSectionStorage`, the same storage-legality gate as
other layout-constrained consumers.

## ConvTranspose inverse-stride boundary

`conv2d_transpose_mmt4d` declares N as a mapped feature axis and H/W/C as full
reads. `RequiresBoundaryFeatureInput` is true: an internal producer cannot
satisfy this request by supplying only its local tile. The materialized DDR
boundary is required even though each output worker owns a disjoint tile.

This is a conservative access contract, not a forward convolution window:
`ih=(oh+pad_top-kh*dilation_h)/stride_h` also needs exact divisibility. The
current mapped-axis algebra cannot express this inverse-stride phase. Lowering
checks divisibility and original input bounds, then narrows the per-tap source
column interval to the output owner. A zero-length interval forms no pointer
and issues no data kernel. Group/channel slicing is explicit in both feature
and packed-weight pointers. There is no cross-worker output accumulation.

The four data buffers and FP16 zero-row buffer are private to the
output owner. Col2im receives
original input size, current col origin/extent, tap interval, global output
origin/extent and independent element strides. It must not reconstruct a
logical size from a physical pitch or infer the input size from output padding.

Gather is a boundary-input operation rather than a ForbiddenMerge atomic copy.
Its selected input axis is a full read and its other input/index coordinates have
explicit output-axis maps. A single scalar index therefore does not restrict the
output to one worker; the existing output-region partition owns all worker splits.
No temporary Gather staging buffer or second kernel-level partition is introduced.
