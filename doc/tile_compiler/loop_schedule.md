# Tile-body loop scheduling

This document describes the implemented loop-scheduling contract. The source
interfaces are `src/paddle/cinn/hlir/spe/loop_schedule.h`,
`loop_schedule_declare.h` and `loop_schedule_declare.cc`. Search consumes them
through `src/paddle/cinn/hlir/framework/spine_loop_schedule_analysis.cc`;
operator lowering binds calls in `src/paddle/cinn/hlir/spe/nn.cc`.

## Decision ownership

Micro-tiles come from target capabilities. Group fusion and tile strategy search
own group membership, worker tiles and TCM headroom. The loop scheduler owns
axis order and macro steps inside one tile body. It neither reorders operations
across groups nor changes a kernel's internal algorithm or ABI.

The search and lowering share one `LoopScheduleProblem`: calls, axes, scratch
footprints and optional staged operand identities. Declarers return calls with
empty IR expressions. Lowering fills `SpeCallDecl::call` by stable call `id`
and does not redeclare dependencies, read/write volumes or footprint formulas.
Axis identity is the variable name, not a vector position.

## Axes, placement and legality

`LoopAxis::block == 0` denotes an element axis; a positive block denotes a
blocked axis. Every emitted loop starts at ordinal zero. `MakeOutputAxisBlock`
maps that ordinal into the output iteration interval and derives active counts.
Halo changes logical coordinates, not the loop's lower bound.

`LoopScheduleDecision::axis_order` contains the full outer-to-inner axis order;
`steps` records block sizes by axis name. Empty fields mean declaration order
and base steps. `staged_read_operands` records the selected residency alternative.
The old block-only decision and positional-axis migration proposals are not
current interfaces.

Call placement is derived from its addressing dependencies:

```text
placement(call) = max(index of each loop dependency in the selected order)
```

Calls independent of an inner axis are hoisted outside it. `DeriveSwappableAxes`
checks legal adjacent exchanges: element axes retain relative order; block axes
cross element axes only with `allow_interchange`; order-sensitive output writes
lock dependent axes; scratch producer/consumer dependencies prevent RAW hazards.
`writes_disjoint_output` is an explicit output non-aliasing contract, not an
inference from scratch reads. Lowering must retain declared call order where
placements coincide.

## Capacity and traffic

A `ScratchFootprint` has a base byte count and named affine growth terms.
`SolveLoopScheduleScored` compares legal full-axis orders and macro-step
multiples subject to total scratch capacity. `requires_full` can constrain an
axis to grow only after another axis covers its full range. Halo eligibility
is separately controlled by `allow_macro_steps_with_halo`.

Capacity and access volume are distinct facts. `LoopScheduleTraffic` records
DDR reads, TCM reads/writes, transform work and compute operations. Execution
counts come from placement; declared scaling and tail clipping determine the
active work. Fixed scratch is counted once for capacity, while repeated calls
still incur traffic. Group scoring applies the target's bandwidth/compute
weights and uses the same per-buffer footprints as physical allocation.

Unknown or non-positive extents cannot justify a solved schedule or suppression
of ordinary group reads. A known base schedule that exceeds capacity still has
a traffic ledger but is unsolved. A static element-only problem has an identity
schedule with complete traffic; zero search dimensions do not imply zero work.

Convolution declarers receive runtime `extent` and independent static
`nominal_extent`. Capacity comes from the frozen plan or materialized storage,
not from pattern-matching runtime tail clamps. Search widens nominal geometry
once; lowering receives the already materialized capacity. Frozen decisions
are replayed, including residency, rather than selected again with different
headroom. The detailed contracts below describe the operator-specific facts.

## 4. 调度域边界与三层驻留（已落地）

### 4.1 loop schedule 的作用域止于 tile body

solver 只决策 tile body **内部**的结构：循环轴序（`axis_order`）与 block 轴宏步长（`steps`）。
凡是必须**越过 tile 循环**存活的量，都不在调度域内：

- **per-worker 常量（kTcmPrepared 层）**：conv 族 whole-staged 的 weight + bias（A 级集合），由
  BucketLower 的 **group_prepare 段**在 tile 循环之前每 worker 拷贝一次。它不进 loop schedule 的
  facts（无 `kCallWeightCopy` 条目、footprint 不含 weight），TCM 占用由 A 级预算**唯一计价**——
  由此消除「A 级 + solver footprint 各计一次」的双计税。prepare 开关 = declarer 的
  `weight_full_fits` 容量规则（经 `DerivePreparePlan`，单一出处，搜索与执行同判），不是 per-op
  名单；k=1 / k>1 是同一「per-worker prepare + per-tile compute」结构，无特判。
- **per-tile 数据（kTcmScratch 层）**：im2col / pack / feature 帧等 macro-step scratch——solver 的
  唯一管辖对象。
- **kDdr 层**：组边界张量，由逻辑 output block 与自身 storage origin/stride 寻址。

`Residency` 三态定义在 `tile_tensor_view.h`，仅表示位置和生命周期；prepared origin 为 0，
producer scratch origin 为自身 materialized begin，可读域由各自 available region 明确给出。
prepare 的 dst 按 source op 和原始 operand slot 绑定到 `OpTileInvocation`，weight
据该 slot 的 residency 跳过 staging copy，bias 的 `AddBias.bias` 直接引用绑定的 TCM 缓冲。**misaligned OC
的 bias 在 prepare 段即按补齐布局驻留**（candidate 的 `resident_bytes` 是
`ceil(oc/nb)·nb`，拷贝只搬真实 oc 个值，补齐区可读垃圾——与 bias_pad 同一 kernel 契约），
tile 内不再有任何 bias 补齐拷贝；per-block 形态才保留每条带的 `bias_pad` staging。

### 4.2 feature source（dwconv / window pool / im2col）

window op 只保留 direct read：operand 0 若来自 group boundary，访问记到 DDR；若来自 fused producer，
访问记到 TCM tensor read。im2col 同样按 source residency 声明每个 M/K window 的读量。Level-C 仍
负责 producer 的一次 materialized write，但被 schedule 精确覆盖的 consumer read 不再按“一次完整
遍历”重复计价。

### 4.3 决策回传

搜索收敛的 per-op decision 经 `parallel_dispatch` 的 `external_loop_schedule` 属性
（`EncodeLoopSchedules` / `DecodeLoopSchedules`，按组程序序）回传；lowering **replay** 而非重解。
存在 stamped decision 时直接使用该决策，跳过 `SolveLoopSchedule`；只有
`external_loop_schedule` 缺失时才调用求解器。两条路径仍由 `ApplyLoopSchedule`
校验轴序、声明依赖与真实调用的寻址依赖。
`operation_schedule_budgets` 与 `external_loop_schedule` 按相同的 compute-op 程序序冻结，
lowering 绑定到克隆后的对应 operation；每项必须是非负且不超过目标容量的 int64，数量必须完整匹配。
旧 IR 缺少该向量时使用标量 `schedule_budget`，显式零预算保持为零，只有缺省预算才读取目标容量。
独立的 `prepare_capacity` 重放 prepared 集合；已解 level-B 不再扣第二次。容量为 0 时 solver 回退默认序，
但默认序的 DDR/TCM/compute traffic 仍进入 group cost。

条目编码由**单一** codec（`EncodeScheduleEntry` / `DecodeScheduleEntry`）读写：决策恒占
`<order>|<steps>` 两槽，窗口算子的 feature plan 追加 `<source>|<staging>` 两槽——**steps 槽在
无宏步长时也保留**（`"n,h,ci,wi||ddr|line"`），解析器按位寻址 source/staging，plan 的存在性
不依赖决策形态。历史缺陷：编码器在 steps 为空时跳过该槽产生 3 字段条目，两个各自假设字段数的
解析器一侧丢 plan、一侧丢 steps——回放协议静默退化为本地重推导。3 字段视为非法并 fail loud。

变体可用性两侧一致的两条规则：

- **line-buffer 变体**：环形缓冲需要编译期 tile 宽度，lowering 侧 W extent 仅在 W 未被
  SPMD 切分时折叠为常量（切分轴保持运行时 `min(core, full − iter*core)` 尾钳制）。搜索侧
  声明用的是常量 nominal extent、看不到切分，故由 `LineBufferAvailable`（nominal tile W ==
  全图 W）在 `SelectScheduledProblem` 里排除——不可声明的变体**不被选择、不被定价**，而不是
  盖章后在 lowering 侧丢弃或空发射。lowering 侧保留 fail loud：选中的变体若为空 problem
  直接报错（搜索与 lowering 对变体可用性分歧）。
- **direct（kTcmScratch）变体的通道宏步长**：固定为基块 nb（与 mmt4d 声明器的 N 步 ABI 规则
  同源）。staged 变体（frame/line）的 feature buffer 按 n_tile 构造、宏步长回放已验证；direct
  发射在 ci 步长 > nb 时出现 **仅 F16** 的数值发散（F32 正确、任意非基步长、确定性，机制未
  定位），在定位前求解器不提供该步长（`DirectAxes`）。

## 5. 2D 全窗物化调度（a_materialized，已落地）

conv 族的第三种 problem 形态：整窗折叠进**一个** full-M A 矩阵——`im2col + pack`（或
`1x1 s1` 的直接 pack）外提到所有循环之上（facts `loop_deps = {}`），`ocb` 循环只重跑 weight
staging + 计算。问题轴只剩 `[n, ocb]`（无 `oh/wi`），mmt4d 的 `m` 参数即全窗（内核按 mb
内部分块）；`spe_direct_conv2d` 的 `h × m` 亦由内核内部遍历。三种 feature 形态全覆盖：

- 显式 im2col（非 1x1 几何）：`temp_im2col`（M_local×K）→ `temp_pack`；
- `1x1 s1` 直接 pack：无 im2col 暂存，输入 `[n*h*w, ic]` 平面即 A 矩阵（四轴 pointwise
  因行跨越 W 边界 stride 不均匀而无法折叠 H，物化形式恰好解锁该折叠）；
- `conv2d_direct`：整窗 pack 成输入行 slab `[packed_h, mc, kc, mb, kb]`
  （`packed_h = kh + (H_win−1)·sh`，`mc = ceil(W_win/mr) − 1 + mc_window`）。

### 5.1 容量：求和视图与候选仲裁（唯一合法共享视图）

per-op level-B 模型把一个 op 的**所有** buffer 放在同一 op 点上，无法表达 op 内部的相位
生命周期。因此物化 footprints 必须把全部相位 buffer **求和**定价：im2col 暂存 +
packed A + 一个 weight N-block（+ bias pad），weight_prepared 时再加 staged-constant 集
（prepared weight 与两个相位共存，由 Level A 扣除）。物理 layout 的真实峰值更低（im2col
在 weight staging 诞生前已死），但求和是其上界——省略暂存曾让搜索接受物理 layout 溢出的组
（resnet mid s2 f16：prepared weight 262144 + im2col 100352 + pack 106496 = 471040 > 393216）。
空窗 veto（W-halo、W 切分等）不能漏进求和 gate：零和恒 fits，会盖出空 2D 决策。

在图搜索侧（`DeclareLoopSchedule`），`prepare_capacity` **只**决定整权重准备开关
`weight_prepared`（与 `DerivePreparePlan` 保持单一真源），而不再充当 2D 物化的容量门：
当 2D 物化在几何上合法时，`DeclareLoopSchedule` 以四轴问题为主候选（最小回退占用），并将
2D 物化问题作为预算无关的 `alternatives` 一并交给 `SolveLoopScheduleCandidates` 按实际
`operation_budget`（`tcm - Level A - Level C`）仲裁。这样可以避免在 `prepare_capacity == 0`
（例如 OC 切分 tile）或部分 prepare 阈值下误杀 2D 物化，同时在 Level C 占用收紧预算时安全
回退到四轴形态。无外部决策的独立 lowering 仍走 declarer 自身基于 `ctx.TcmCapacity()` 的求和门。

### 5.2 halo 与 W 窗约束

2D 问题无 `oh/wi` 轴，`WidenLoopScheduleForOutputHalo` 触碰不到它——consumer halo 经
`DeclareLoopSchedule` 直达 declarer，gate/footprints 按 `nominal ⊕ halo` 定价。`1x1 s1`
的平面 pack 还要求 W 窗是**一条完整图像行**：当展开多行（`oh_nominal + halo_h > 1`）时必须
同时满足 `halo_w == 0` 且 `ow_nominal == in_w`（W 未被切分），由 declarer 与
`DeclareLoopSchedule` 共同强制；W 被切或带 W-halo 时有效列不连续，保持四轴（im2col gather
与 direct pack 按轴越界检查，无此约束）。

### 5.3 回放：stamped decision 双向钉死形态

lowering 侧 declarer 调用不带 staged-constant 集，容量输入与搜索侧不同——**未钉死**的
gate 可能返回另一种形态，apply 侧轴数校验即拒绝 stamped order。回放规则：materialized
决策的 axis order 恒写全且无 `oh/wi`（cluster pass 补全）；四轴决策含 `oh/wi` 或空序。
lowering 据此把 `a_materialized_replay` 设为 true/false 双向钉死，nullopt 才走自身 gate。

### 5.4 物化窗口、输出 ordinal 与存储坐标

`TileOutput.iteration_region` 是输出执行区间；`MakeOutputAxisBlock` 将非负 ordinal
映射为该输出自身的逻辑起点与 active count。输入窗口由该 block 的 `OperandAccess`
和 `NormalizeWindow2D` 推导，输入、输出地址分别通过各自 `TileStorageView` 的
origin 与实际元素 stride 转换。1x1 pack/compute 共同使用精确有效 span，leading halo
只调整逻辑起点和有效数量；图内缺失输入必须拒绝，不能缩小计算来把缺失数据当 pad。

SE gate 使用输出执行区间的 image-valid 部分，GAP 仍读取完整 boundary input；
worker preparation 的 batch 范围和生命周期保持原规则。Unary/Cast/Copy、permute、
Resize 同样使用自身输出域的非负 ordinal。逻辑 halo 起点可以为负，ordinal 不为负。

`LoopAxis::min`、`SpanHaloWindow`、`HaloWindowBlockBase`、`halo_origin_in_base`、
`LegacyOutputAxisInterval` 和旧 `TileTensor` 兼容重载均已移除。
`allow_macro_steps_with_halo` 仅保留首轮冻结的宏步资格，不承担坐标语义。
静态容量单独来自 DDR frozen nominal 或 scratch materialized capacity，
不能从 clipped active extent 的表达式结构反推。

1x1 stride-one 的直接 pack 仅用于 top/left/bottom/right 全为零的 padding。
任一侧有 padding 时保留 im2col 路径，因为图像外 tap 对应的合法输出仍须计算
bias/epilogue。SE 和 Resize 在整个输出 region 非空时才进入返回的计算体；
这个守卫保留独立的 `TensorRegion.empty` 以及任意空轴，且支配指针形成。
SE 的 worker preparation 仍保持原来的 worker-entry 生命周期。

NN lowering 直接取 declarer 的 `LoopAxis.var` 构造输出 block，使认证 ordinal
和实际发射的 `For` 共享同一节点；同名的新 Var 不能替代这项绑定。
四轴 im2col/pack 显式声明 batch 地址依赖 `{n, oh, wi}`；固定轴关系中
`n` 已在 `oh/wi` 外，因此补齐该依赖不改变冻结的 placement、宏步或成本。

`MakeOutputAxisBlock` 为纯 ordinal Var 标记已知半开范围；完整 worker grid 的
coverage proof 与 block guard proof 消费该范围。实际生成的 For 还必须通过
`VerifyTileLoopBounds` 检查词法支配和真实循环上下界，未知证明失败。
`OutputBlockOrdinalsCoverTheSameOrderedLogicalPoints` 使用独立逐点序列检查起点、
空窗、尾块及步长；`WidenedScheduleUsesZeroOrdinalsAndRetainsMacroLimits` 检查实际
For 下界和冻结宏步限制。完整绑定契约见 [tile_geometry.md](tile_geometry.md) 与
[tile_tensor_offset_model.md](tile_tensor_offset_model.md)。

### 5.5 扩展卷积：`[n, oh]` 问题（`conv2d_expand_im2col_mmt4d`）

扩展 int8 卷积的 A 侧是**一次**融合的 `spe_im2col_pack_2d`（无 `temp_im2col` 暂存、无单独的
`spe_pack`），它每次调用写**整条对齐输出行**，所以 W 与 C 都不能成为循环轴。问题轴只有
`[n, oh]`：`oh` 以 1 行为基步、宏步上限取 H 的常量 extent，M = 行数 × 窗口全宽；W 固定为
窗口全宽，C 一次覆盖（**没有 `ocb`**）。K 用**扩展后**的 `kh × kw_expand × channel_align`，
与零扩展权重包的 K 一致。

权重没有 per-block staging 形态：没有 `ocb` 循环就不存在更小的重复切片，所以整份放得下就在
全部循环之上 memcpy 进 TCM，否则由 compute 直接从 DDR 读——declarer 不会声明一个 lowering
永不发出的拷贝。`weight_full_fits` 的容量门用**一步 A 的最小驻留**（一行输出的 packed A）
而非整窗，因为放大 `oh` 宏步是求解器的决定。

问题轴之外的约束（W/C 不切）由本 op 自己的契约承担，而不是给通用 im2col 算子加隐藏标记：
通用算子的四轴/materialized 形态与它的 1x1 s1 直接 pack 都不适用。

## 6. Direct 卷积的紧凑打包与尾块成本

### 6.1 单 W 步的紧凑行与物理读取保护

当已知的 nominal W 不超过 `mr=mb/sw`、输出没有 W halo，且有效感受野
`(W-1)*sw+kw <= mb` 时，direct-conv 的有效输出只使用一个 packed W block。
但 IME2 仍会为无效 M lane 无条件读取第二个 block，不能直接缩短分配。

`DeclareConv2dDirectSchedule` 在原 `mc_window==2` 的这一类窗口上使用
`mc_window=1`，并返回 `pack_guard_rows=1`。物理 pack 行数为
`kh+(h_tile-1)*sh+pack_guard_rows`，而 compute 的 `h_count` 仍由有效输出 H
决定。现有 pack 调用显式打包额外一行（图像内数据或 padding），因此最后一次
无条件读取有合法、已初始化的存储；其它行的额外读取落入下一 packed 行，仅对应
无效输出 lane。

同一声明器同步修改全窗 gate、pack 访问事实和 scratch footprint：基础占用为
`(kh+1)*kc*mb*kb*elem_bytes`，H 每增长一步增加 `sh*kc*mb*kb*elem_bytes`。
Lowering 直接消费声明结果，不重新判断几何条件。额外行属于物理存储与 pack
写入量，不增加逻辑输出和计算行数。

未知 W、多 W 步、W halo 和感受野跨两个 block 的窗口继续使用保守布局。
Specialization 的最小驻留检查和 SPMD 预估仍采用保守上界，本规则不扩大算子支持
范围。回归覆盖宽度/stride 边界、halo 反例，以及板端保护页和 NaN guard 检查。

### 6.2 按内核契约计算宏块尾部

`SpeCallDecl::compute_tail_clipped_axes` 是 `compute_scale_axes` 的子集，
声明内核对该轴最后一个宏块只执行实际剩余的基础块。该轴必须同时属于
`loop_deps`，且具有静态 extent 和正的基础 block。成本计算把该轴的
`ceil(extent / macro_step) * scale` 替换为 `ceil(extent / base_block)`；
只影响计算量，打包、访存和调用开销仍使用实际调用次数。

Direct convolution 的 H 参数为 `min(h_tile, remaining_h)`，内核逐行循环，
因此其 `oh` 轴声明此契约。W/N 仍执行完整 IME2 微块，不作尾部裁剪估算。
例如 H=7 时，H 步长 1、2、3 都只计算 7 行；最后一块的打包缓冲区仍按
名义步长分配和填充。这避免把不存在的尾行计算作为扩大 H 步长的惩罚。

## Logical parameter extents under channel tiling

Per-channel epilogue safety uses the full logical output channel count. An
aligned nominal worker window does not prove that the final tensor boundary
is aligned to `nb`. The convolution schedule declares an unprepared padded
bias copy from `conv.output_channels()`, matching lowering, and accounts for
the complete f32 copy in both materialized-A and four-axis schedules. Tile
extents still determine iteration and weight-window geometry. Prepared bias
is already padded and does not receive a duplicate tile-body copy.

The Conv classifier E2E case covers aligned and unaligned logical outputs
across floating and QDQ precisions and 1/2/4/8 threads. The full MobileNet V1
classifier provides a separate production geometry with 1001 output channels.

## Fixed boundary input windows

Boundary offsets, global origins and extents have the tensor's rank, including
rank-changing views and packed operands. Group origins supply only mapped axes;
unmapped axes start at zero with their own full extent. A moving anchor indexes
the original group coordinate vector through its explicit group-axis mapping.

A boundary input axis with a fixed affine start is independent of the group
output tile. Its physical and global origins are zero and its extent is the
input tensor's complete logical dimension. In particular, an output-channel
tile of an expanding convolution must not move the input-channel origin of
an upstream injective producer. A fixed anchor is distinct from missing
geometry. Direct fixed maps require the supported zero-start full-read
contract. An axis whose group origin is provably constant zero has a fixed
canonical anchor, so an identity consumer and a full-read consumer can share
that boundary. Conflicting consumers with genuinely moving origins are rejected.

Moving boundary axes retain the consumer-output coordinate frame. Gather
kernels apply their own stride and padding; boundary addressing must not
apply those factors again. A propagated halo shift also does not change the
fixed boundary's core origin.

## Pool image shapes and channel windows

All pool geometries preserve batch and channel axes. Their full output N/C
come from the full feature shape, while input tile N/C start and size follow
the output tile. Ordinary avg/max pool uses the existing stride, asymmetric
padding and effective-kernel formula for H/W. Global avg/max pool reduces only
H/W: these input axes start at zero and cover the complete spatial plane,
while output H/W are one. A channel tile of width one is still a channel tile,
not evidence of a channel reduction.

The generic and Stage-2 pool interfaces use these same semantics for floating
and QDQ precision. Pad, scale and zero-point operands keep their complete
shape and zero origin. Full-shape inference never substitutes the pool's
scratch-window channel count for its logical channel count. The existing
unsupported-ceil-mode check remains in force.

The shared `BuildPoolChannelTail` fixture places a pool before a normal Mul
consumer so the pool is an intermediate in a channel-tiled group. Frontend
checks cover its full shape, explicit final-channel mapping, actual nonzero
channel tiles and a one-channel tail; E2E checks cover avg/max, ordinary/global,
FP16/QDQ and 1/2/4/8 threads.

## View data and shape metadata

A single-result contiguous Reshape, Flatten, Squeeze or Unsqueeze aliases
operand zero's full data buffer. Its shape/axes operand may be a separate
extracted region input; region input count therefore does not determine the
number of aliases. Lowering finds the full destination through the compute
result's `output_full_values` mapping, verifies equal dtype and full element
count, and registers only that destination-to-data association. Shape metadata
keeps its own binding and existing validation.

Logical view dimensions remain distinct from physical buffer identity.
`ResolveViewSource` peels extraction wrappers; `ResolveBufferSource` follows
view aliases to the ultimate storage. An internal view chain emits no data
movement when bufferization proves compatible contiguous stride chunks.
Otherwise bufferization materializes a copy, including incompatible pitched
sources and external view outputs that require separate caller-buffer ownership.

`BuildViewMetadataTail` covers a size-one transpose followed by raw
`Reshape(data, i64_shape)` and Gemm, with an attribute-only control. The tests
retain real i64 shape payloads and INT64 ONNX dumps, verify independent data
and metadata bindings, and compare FP16/FP32 execution at 1/2/4/8 threads.


## Shared constant-matmul rows

The frontend first applies the reusable [tensor and linear canonicalization rules](frontend_canonicalization.md)
and preserves the natural logical rank of constant MatMul. In
`RunPassesTargetSpecialization`, the CINN `matmul_rows_pass` runs immediately before
algorithm specialization. Its target argument feeds the same
`DecideInnerTileMMT4D` selector used by specialization; it has no separate tile
table. For static positive `[batch..., M, K] -> [batch..., M, N]`, let `B` be the
batch product and `mb` the selected M microblock. The pass merges the leading
dimensions into `[B*M,K] -> [B*M,N]` only if
`B*ceil(M/mb) > ceil(B*M/mb)`, and then restores the original output shape.
This strictly reduces padded matrix blocks. Integer division and remainders
avoid overflow in rounded sums; validated row/element products bound the
remaining arithmetic. Aligned M, an effective batch of one and tails with no
net block reduction keep their natural rank.

The pass requires matching input/output prefixes, representable element
counts, compatible K/N, and non-transposed A. Bias is absent or `[N]`; row/batch
broadcasting is not reinterpreted. Rank-two, dynamic, empty, overflowing and
quantized cases keep their existing frame. The float path is limited to
FP16/FP32; runtime or batched weights are not candidates.

Generic attributes and parameter operands retain their meaning; rewritten
results carry their new logical dimensions directly in the tensor type. A private, single-use Relu/scalar
Clip following MatMul is moved into the same row frame before restoring shape,
preserving adjacency and the existing Relu epilogue fusion opportunity. This
does not add MatMul Clip fusion. Exported intermediate values and additional
consumers remain observable. SPMD and the existing schedule/lowering support
both the natural batch frame and a normalized matrix; kernel ABI and K
contraction remain unchanged.

When collapsing multiple non-singleton row axes of an external activation, the
restoring reshape preserves the original MatMul output's rank-default semantic
signature `[batch..., spatial, channel]` in `result_axis_roles`. Single
non-singleton row prefixes (such as sequence-first `[S, 1, C]`) and
producer-defined activations leave the restoring reshape unannotated so
`RunAxisRoleAnalysis` preserves the producer's proven row-axis roles instead of
overwriting them with a batch/spatial fallback. The shared dialect
setter/reader validates a single dense reshape result, matching rank and legal
role enums. Only an annotated reshape result is a semantic boundary; its
declared roles are not propagated backward onto the flat matrix. Shape-changing
rewrites must update or remove this declaration, rather than copy stale roles.
Ordinary unannotated reshapes retain the existing fold/unfold relation.
Constant-matmul operand zero also uses the ordinary matrix input signature when
resolving a mixed-role input fold; its packed RHS is never interpreted as an
activation.

The inserted reshapes use the existing stride proof and copy fallback; the
pass does not infer physical contiguity from logical dimensions. They also
introduce grouping boundaries, so a canonical row frame is not a guarantee of
whole-graph speedup. Pitched sources, neighboring pointwise
operations and small geometries require numerical and performance regressions.

## Bounded permute and post-schedule matrix coalescing

`DeclarePermuteSchedule` preserves the original matrix M/N and every outer
axis. Unstamped staging requires a one-byte IME2 artifact in the selected output
kit inventory (not necessarily the compiler host inventory), at least
49,152 bytes of independent `schedule_headroom`, and full-operator logical
family admissibility. It reserves three fixed 16,384-byte Level-B buffers;
otherwise the family declares a valid zero-workspace direct problem. The
framework passes `prepare_capacity` separately for weight residency rules.
A stamped zero headroom is zero, never an invitation to use the raw TCM size.
The one-byte direct algorithm is explicitly vector-only at emission: its
`spe.permute_vector_only` integer attribute disables IME in the selector's
local target copy while preserving compiled RVV/scalar fallback. Staged byte
calls keep IME2 eligibility; this choice does not alter the schedule ledger,
physical pitches, loop order or the eight runtime arguments.

`PermuteStagingAdmissible` selects only the rank-four staged family; other legal
ranks retain the direct path. Axis and block validity checks still fail loudly.
Direct execution retains the existing contiguous matrix-inner-axis contract,
not arbitrary inner strides. Eligibility uses the complete operator shape. Full N
must reach block.n, and full M may multiply one common adjacent logical prefix
to reach block.m. M must exceed one to join a prefix; batch and N never join,
and multiplication is checked. Unknown shapes do not authorize staging.
This family policy is invariant across an op's candidate tile sizes within the
same fitting resource interval. Shrinking nominal H/N must not expose a direct
competitor merely because the current traffic model lacks architecture-specific
strided-RVV/IME2 throughput. Capacity-short candidates retain the existing direct
fallback. The original nominal tile still owns all axes and traffic facts.

Full-op admissibility does not prove that any particular worker executes a
complete IME2 block. A worker may execute RVV tails, and actual storage gaps
may preserve the original staged frame. Lowering still independently proves
both endpoint strides, full active width and the complete covered rectangle.
The conservative 128x128 family screen excludes the existing pure 128x16 fast
path and some profitable RVV staging; it does not guarantee speedup. Halo only
expands the read ledger and never changes logical family eligibility.
With no stamp, lowering uses the same helper on the bound full logical domain,
independently of an extracted read-demand envelope. A present stamp bypasses family selection:
short tails, halo and failed coalescing preserve its resource-validated algorithm.

Staged replay writes the complete canonical axis order including real
`m_block/n_block`, both fixed at 128 with max_scale 1; direct has neither axis.
A present external stamp must have a complete nonempty axis order; only an
absent stamp permits local planning. Malformed/partial axis sets or nonfixed
steps fail loudly. Missing step entries
(including an empty steps field) use the fixed 128 base; every explicitly supplied
step must name a unique block axis and equal 128. Stage-out retains
the conservative output-order lock. Workspace is never selected again during
replay and its budget is not subtracted twice. The existing budget-interval
cache cannot reuse a staged schedule below 49,152 or cache a capacity-dependent
direct choice as unconditional declaration absence.

For cost, each original outer rectangle contributes
`ceil(M/128)*ceil(N/128)` nominal blocks. Each block prices input read plus
A/B/C writes and A/B/C reads; C is always charged even when that original tail
would use RVV. Final output writes remain in the group output/Level-C ledger,
and scheduled operand 0 reads replace the ordinary boundary/Level-C input walk.
Workspace is exact; these nominal byte and call counts are explicit upper bounds.
For direct calls, explicit M/N total halos enlarge the embedded read rectangle;
only outer axes use generic widening. Staged block axes use generic widening
for all dimensions. Active lowering extents pass zero additional matrix halo.

Lowering may prove a single adjacent-prefix frame reshape `[H,W]->[1,H*W]`
on both physical views after validating the original stamp. Singleton W is
kept uncoalesced: a stride irrelevant for one element cannot be assumed
contiguous after flattening. Its original
covered rectangle and coordinate bijection are preserved; only emission axis
extents change before `ApplyLoopSchedule`. Because
`ceil(H*W/128) <= H*ceil(W/128)`, every nominal access/call upper bound stays
valid and the same buffers are reused. The canonical problem is never repriced
from folded extents. This is a family-local equivalence proof, not permission
for arbitrary post-solver call changes. Hardware retention still requires real
block and full-model paired measurements; the cost model does not predict a
universal benefit for small rectangles.

### Static identity schedules and unknown traffic

A problem with only static positive element axes has one legal identity order;
even a whole call with no axes executes once and has a complete priced ledger.
`SolveLoopScheduleScored` therefore returns finite traffic/cost for these cases,
with `solved` recording whether the fixed workspace fits. Insufficient capacity
must not erase known traffic. All element axes are checked before solving,
including symbolic outer axes alongside ordinary block axes: unknown or
non-positive extents return an undetermined, infinite-cost result. Fusion search
requires finite schedule cost before suppressing ordinary input reads; an
unknown ledger cannot make a candidate appear free.

## Constant MatMul macro tiles and RHS residency

A constant matrix kernel's `mb`/`nb` are internal microblocks, not limits on
an external call. The declarer exposes all positive M/N macro multiples up
to the worker tile's block ceilings. Packed A occupies
`Mstep * ceil(K/kb) * kb * element_bytes`; its pack depends on batch and M.
The packed non-permuted RHS family also has a staged candidate with an
`Nstep * ceil(K/kb) * kb * element_bytes` scratch buffer and an N-dependent
copy. The existing dependency rules determine loop order and copy/pack reuse.
The permuted RVV family retains direct RHS reads.

Direct and staged problems exist independently of budget. They use the same
cost weights, halo widening and solver; the cheapest feasible candidate wins,
with direct winning a tie. If none fits, the primary remains explicitly
unsolved with its known traffic. The selected problem owns the per-buffer
footprint used for group admission and cache reuse. A cached winner may be
reused only at a smaller budget that still accommodates that footprint.
There is no shape-specific full-M preference: full M is selected only when
its pack, staged weights, parameters and group intermediates fit together.

`LoopScheduleProblem::staged_read_operands` travels with the decision. Existing
one/two/three-field schedule encodings remain unchanged; a residency decision
adds a fourth field, `order|steps|source|operand_indices`. The source slot is
empty when there is no feature-source plan. Constant MatMul accepts only
an empty list or `[1]`. Lowering replays this field and the named M/N steps;
it never reselects residency from the remaining capacity. All solver wrappers,
including identity and unsolved decisions, retain the field.

Aggregation changes launch count, but does not eliminate the kernel's internal
microblock accesses. Constant MatMul declares A, RHS and epilogue reads with
both M/N scales and per-access tail clipping. The shared volume calculation
replaces `ceil(extent/macro_step) * macro_scale` with
`ceil(extent/base_block)` on clipped axes. For example, 197 rows at mb16 and
Mstep64 represent 13 microblocks, not 16. Optional slot-aligned
`read_scale_axes` supersedes the older single `read_scale`; clipped axes must
be defined, unique, known, scaled loop dependencies with static positive
extents. The compute ledger uses the same calculation.

Capacity and write traffic are distinct. Staged RHS allocates the whole Nstep
but copies only `ceil(active_N/nb)` packed blocks. Its explicit
`write_tail_clipped_axes` uses `write_numel` and `write_scale` to charge that
actual copy volume. Other writes retain the existing full-footprint rule:
A pack clears every allocated mc row, including padding. A's source reads
are a microblock-rounded upper bound. All these are modeled kernel accesses,
not measured cache misses or physical DDR counters.

Operand-zero residency comes from the existing group-boundary rule: only a
non-exported value with entirely internal consumers is TCM scratch. Once the
schedule describes this source and the RHS/parameters, the ordinary group
ledger suppresses their reads to avoid charging them twice.

The constant-matrix pack uses the existing `kGatherWriteCost` transformation
proxy (8), because IME2 `spe_pack` performs row gathers and layout conversion.
Real-TCM pack/copy calibration shows this work cannot be priced as only raw
contiguous traffic. The value is a conservative proxy, not an exact measured
multiplier. For the selected IME2 FP16 m16k8 pack, explicit
`operation_bytes` measures transformation work in 64-element K chunks,
including partial chunks: the kernel still performs a full vector transpose.
`operation_scale_axes` and `operation_tail_clipped_axes` charge only active M
microblocks; pure M-padding blocks perform zero stores but no transpose.
Physical writes still cover the complete allocation. This explicit work
replaces the pack write multiplier, avoiding duplicate charges. Both planner
and lowering pass the same kernel target to the declarer; artifact selection
must actually choose that family. Other families retain the existing proxy. Existing convolution sites retain their historical `kPackWriteCost`
assumption and have not been recalibrated, even where they share the kernel.
This distinction changes costs, not kernel semantics. Repeated A packs can
therefore outweigh RHS reuse; both candidates and every legal order remain
available. Thread partitioning also consumes the corrected cost, so a large-K
matrix can prefer smaller M worker tiles over repeatedly packing all rows.

### Consistent local and group cost units

Local schedule facts describe one tile. Let `T` be the anchor tile count and
`Q = ceil(T / active_workers)` the slowest worker's tile count. The final group
objective charges DDR traffic `T` times against SoC bandwidth and TCM,
transformation work and compute `Q` times against per-core rates.
`GroupTileScheduleCostModel` therefore scales only the local DDR coefficient
by `T/Q`. Multiplying that local objective by `Q` reproduces the variable part
of the final objective. Using worker count directly would be wrong for
underfilled or uneven grids (for example, five tiles on two workers use 5/3).
All declared schedules use this normalization. Cache identity includes integer
`(T,Q)` as well as geometry, residency and halo, so schedules solved under a
different cost ratio cannot be reused. Setup and boundary terms are unchanged.


## Runtime MatMul tile capacity and bias

`DeclareMatmulMmt4dSchedule` receives both active `extent` and static
`nominal_extent`. Its returned `rhs_nc = ceil(nominal_N / nb)` is the shared
capacity for the RHS scratch footprint, `MakeTempTensor`, and `spe_pack`
output size. Planning supplies `BuildNominalTileShape(plan)`; lowering supplies
`OutputScheduleCapacity`, which uses the frozen plan for DDR output and the
materialized allocation capacity for TCM output. A symbolic or clipped active
tail never determines allocation capacity. The existing schedule cache includes
nominal tile geometry.

The RHS pack begins at the tile's logical N origin, reads only active N and K,
and zero-fills the remaining allocated blocks. Compute indexes the packed RHS
using tile-local `ni`; output and epilogue coordinates retain global N.
Declared RHS input traffic is the nominal bound `nominal_N * K`, while scratch
writes include all padded blocks. Dimension and packed-byte products are checked.
The contraction remains complete within each worker, for either transpose layout.

Runtime bias is optional and must be a logical `[N]` vector, where N comes from
RHS and `transB` and agrees with the output's final dimension. FP16 bias
is converted to FP32 during specialization: initializer-fed casts can move to
`module_init`, while runtime casts remain in forward. Direct malformed
specialized ops fail lowering unless bias is FP32. The existing float AddBias
ABI uses global N offsets and a byte stride of `nb * sizeof(float)`; a tail
stages the full logical bias vector into padded full-N backing. Neither bias
storage nor that full-vector copy becomes a tile-local slice.

### Constant projection row-coordinate constraints

The program axis-role solver treats a constant last-axis projection as a row
relation with independently declared input K and output N channel contracts.
Established LHS prefix roles survive unchanged. Projection-local per-axis
queries share the complete reshape solver's fold interval and singleton rules;
they may resolve the row prefix even when the final contracted reshape axis
merges head and channel roles. Queries traverse exact shape-preserving unary,
reshape/flatten and permutation relations only, and consume existing resolved
facts before inspecting relations. Unknown noncontracted coordinates defer;
no unresolved runtime contraction is guessed. Reverse projection propagation
keeps the prefix and independently names its input K feature coordinate.
External equal-shape residual constraints consume these facts per axis before
forward propagation: output N remains a known channel even when some projection
prefix coordinates are unknown. Only known coordinates constrain an external
input; an unknown prefix is not replaced with a rank-default semantic fact.
The existing runtime-matrix inverse likewise consumes only known output M/N
facts for its external free coordinates, never contraction or batch coordinates.
Normal forward propagation still requires every result coordinate to be known
before publishing an operation role list. This prevents an external cast from
fixing a fallback role before an independently known residual feature constraint.
The external rank fallback and interface-only signature remain available, but
cannot overwrite established producer roles. Existing broadcast and mixed-fold
checks remain in force. This changes semantic planning facts, not kernel ABI
or numerical computation.

### Runtime MatMul row halo

Runtime MatMul's `mi` axis permits halo widening at its existing fixed `mb`
block and `max_scale=1`. Extra rows add pack/compute iterations, each bounded
by one LHS microblock and its active row count. RHS packing remains once per
batch over unchanged N, so neither packed capacity nor its traffic grows with
M halo. This does not enable macro-block scaling or loop interchange. The `ni`
axis retains its prior restriction: nominal RHS capacity/traffic do not yet
carry column halo. General halo contract assertions remain enforced.

## Optional DirectConv RHS residency

`DeclareConv2dDirectSchedule(..., stage_rhs)` describes local weight staging
independently from whole prepared constants. Effective local staging requires
`stage_rhs && !weight_prepared`. Unprepared search supplies two complete
problems, staged first and DDR second; exact ties retain staging. Both use the
same macro-step solver and boundary-read suppression. Prepared constants keep
one problem and the existing Level-A eligibility rule.

`staged_read_operands={1}` freezes local RHS staging; an empty list means no
local copy. Lowering rejects other lists and a prepared/local-staged conflict.
Replay also pins materialized `[n,ocb]` versus four-axis geometry, regardless of
lowering headroom. A DDR candidate has neither weight scratch nor a weight-copy
call. Its bound packed operand retains its original storage origin.

The direct kernel rereads a packed RHS microblock for every effective output
row, W microblock and N microblock. Both DDR and TCM compute reads therefore
cost `H*ceil(W/mr)*ceil(N/nb)` blocks. Four-axis metadata scales and clips
`oh,wi,ocb`; materialized metadata embeds `H*ceil(W/mr)` and clips `ocb`.
Allocation capacity and copy placement remain separate from these active reads.
All per-read metadata arrays stay aligned when INT8 adds scale/correction slots.

## ConvTranspose ordered tap recurrence

`DeclareConv2dTransposeMmt4dSchedule` declares N/output-H/output-W/output-C
loops. H remains one output row; C remains one `nb` block. The W base step is
`stride_w * mb`, with capacity-bounded integer macro multiples. This provides
`mb` useful source positions for stride-expanded outputs without a geometry-
specific table of spatial tile sizes. Grouped convolution uses OCg as the C
problem extent and a declared group axis over the owner's whole groups. This
axis prices every group iteration while reusing the same four data buffers and optional pack zero row.

One `SpeCallDecl` with `lowered_stmts` contains clear, all conditional tap calls,
and finalize. Every output ordinal is a dependency, and distinct ordinals own
disjoint output rectangles. Keeping this ordered composition prevents a legal
outer-loop interchange from moving the epilogue through a partial accumulation.
The col2im `ir::Call` itself includes the accumulator in both reads and writes.
No atomic update, barrier or split reduction is needed.

The shared declaration carries all data/pad scratch footprints and byte-unit
read/write volumes, because input and column/accumulator widths differ.
Native INT8 inputs use four-byte col and accumulator storage, and add explicit
scale, per-tap correction and zero-point reads.
It prices feature packing, weight staging, MMT4D, overlap accumulation and
finalization, plus optional FP32 bias reads for every output pixel. Explicit
write volumes opt into the evaluator's clipped-volume accounting, including
each tap's writes to the same reusable buffers. Matrix scratch reads use a
per-output-element upper bound, so the shared declaration does not depend on a
private RVV register grouping or VLEN; register reuse reduces physical traffic. Tap work uses a conservative
boundary-independent stride/dilation phase bound:
`ceil(KH / (SH / gcd(SH,DH))) * KW`; actual lower-time empty windows are skipped.
It does not bill KH*KW GEMMs for every K8S8 output row. Boundary clipping can
reduce real traffic below this nominal bound. Only an actually selected public IME2 artifact uses the matching FP16/INT8
matrix throughput estimate; public scalar keeps the generic compute estimate. The FP16 pad row is
cleared once per compound invocation and its reads/writes are priced explicitly.
Its aligned capacity comes from the same allocator used by physical lowering.

See [ConvTranspose strategy](op_strategy.md#convtranspose) and
[workspace capacity](tcm_budget_fusion_schedule.md#convtranspose-workspace).
