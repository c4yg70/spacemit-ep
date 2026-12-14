# Group 间 Bufferization

`RunSpineBufferization` 在 `RunGroupCluster` 后、group lowering 前规划 DDR
和 Init 存储。组内 TCM Tensor、prepare 副本和 kernel scratch 继续由 group
lowerer 及后置 TCM 分配器管理。

## 流水线

| 阶段 | 产物 |
| --- | --- |
| Stage 2：特化、epilogue、预处理 | `_2_pir.txt` |
| Stage 3：AxisRole、group clustering | `_3_pir.txt` |
| Stage 3 后：Bufferization | `_3_bufferization.txt` |
| Stage 4：group lowering、composer、module builder | `_4_ir.txt` |

新 dump 包括 Buffer 所有权、外部端口、容量、视图 shape/dtype/stride/字节偏移、
forward 区间放置和逐 group 复制动作。规划与分组后的 PIR 属于同一次编译；PIR
边界或类型变化后必须重新规划。

Stage 3 的区间打分与 Stage 4 的 group lowering 由同一个临时线程池并行执行
（`TileCompilerOption::compile_threads`）。Bufferization 本身**不并行**：全局 arena、
view 生命周期与字节偏移是全局不变量；并行阶段只读它的结果。Group 之间的值→名字表
（`SpineValueNames`）在扇出前按程序序建好并只读共享，因此并行 lowering 不会给同一个
值在不同 group 取到不同的名字。

Stage 4 composer 直接只读各 group 的参数、临时空间和临时 buffer 元数据，按值
合并参数并重映射临时空间的参数索引；元数据收集不复制整份函数。用于构造结果与
循环变量替换前的既有 `IRCopy(LoweredFunc)` 调用保留，每 G 个 group 共 G+1 次。
该复制接口当前共享 `body_block`，本流程保持这一语义，不提供 statement 树隔离。

Group lowering 的写出核验从实际 `body_block` 一次收集循环名及 Evaluate 中带
`spe.kernel` 标记的直接 Call 的 Tensor `write_args` 名，供各 op 按原元数据顺序核验。
事实在第一个需要检查写出的 op 处才收集，保留缺少 tile id 或 store 名的快路径；
不从 store 元数据推导实际写出。遍历保留 For、If 两分支和其他 statement 子块，
名称仍使用 `NormalizeStoreName` 规范化；每个 op 分别检查自己的循环名与所有输出。
元数据、tile plan、origin/extent、空体与 body kind 的检查顺序、缺循环/缺写出的
诊断保持不变。并行结构与 scratch 越界仍独立验证，事实不跨验证调用缓存。

## 存储与视图

```text
PIR Value -> ViewId -> Tensor / BufferView -> BufferId -> 字节存储绑定
```

PIR tensor types retain complete logical dimensions through grouping.
`extract_tensor` aliases the full source descriptor; its read-demand attributes
do not narrow that type. Ordinary group-local scratch is allocated later from
`GroupWindowPlan::capacity_shape`, while init and boundary descriptors retain
their existing full bufferized geometry.

`SpineBufferPlan` 描述底层字节存储，不带 Tensor dtype 或统一 shape。
`SpineBufferView` 描述类型、shape、元素 stride 和相对 Buffer 的字节偏移。
一个 Buffer 可以承载不同类型、rank、shape 和 stride 的多个 Tensor。

每个 View 有独立的 CINN Tensor/带类型 ir::Buffer 兼容描述符。描述符名称由稳定
ViewId 生成，IRCopy 保留该名称；显式名称到 ViewId 表负责解析，不通过名称推导
alias。同一 View 的跨 group 用途使用相同描述符，不同 View 不因底层 Buffer 相同
而合并参数。

```text
view_base = buffer_base + offset_bytes
address(i) = view_base + sizeof(dtype) * sum(i[a] * strides_elements[a])
```

静态偏移在运行时视图绑定应用一次，DDR 兼容描述符的 `elem_offset` 为零。
`TileStorageView.origin` 与 `TileOutput.iteration_region` 负责动态逻辑位置和执行窗口；
寻址为 `view_base + sizeof(dtype) * sum((logical[a] - origin[a]) * strides_elements[a])`，
不重复应用静态 alias 偏移。完整契约见 [tile_tensor_offset_model.md](tile_tensor_offset_model.md)。

非空视图的包围跨度为：

```text
span_bytes = sizeof(dtype) * (1 + sum((shape[a] - 1) * strides_elements[a]))
```

Rank-zero PIR values retain `shape=[]` and `strides_elements=[]` in the view,
so this span is one element. The CINN compatibility tensor uses `[1]` backing;
`BindTileStorageView` preserves the scalar's empty logical geometry. Reshape
between scalar and one-element views preserves the same storage element.
The same rule covers BOOL and UINT8, which each occupy one byte and retain
distinct PIR types. A zero extent never acquires a scalar backing axis.
Unknown rank must be resolved before allocating storage.

跨度用于容量检查，不等于实际访问集合。两个 channel 分段可以具有相交的包围
跨度，同时逐 pixel 访问不相交。共享不是数值类型转换，cast/QDQ 仍由对应 op 执行。

## BSSC stride 契约

对 `[B,H,W,C]`，以字节为单位：

- 必须满足 `HStride == W * WStride`。
- 不要求 `WStride == C * sizeof(dtype)`。
- 不要求 `BStride == H * HStride`。

BufferView 保存元素单位，等价条件为 `sH == W * sW`，不要求 `sW == C` 或
`sB == H * sH`。C 轴保持已有 NHWC 连续访问约定。Split/Concat 继承真实 pitch，
不按分段的逻辑 shape 重算稠密 stride。已有 pack 格式及连续 prepare operand
保留其布局，feature 视图的规则不自动推广到权重和预处理 operand。

## 外部端口与视图动作

Graph 输入输出都是调用方持有的 Buffer，在规划开始时作为固定锚点登记。
容量固定为外部端口声明的大小，派生视图越界直接拒绝，不能扩大调用方容量。
每次 Forward 在执行首个 group 前绑定本次 inputs/outputs 指针；较早的 concat
生产者也通过本次输出基址寻址。外部 Buffer 不参与无关内部临时量的复用。

- **输入 Split**：从输入 Buffer 正向派生分段，继承 stride 和分段偏移。内部消费者
  直接读取视图；内部 Value 不改变外部输入所有权。
- **静态正步长 Slice**：导入时读取整数 initializer，规范化负轴和负索引、
  裁剪上下界并验证输出 shape。BufferView 的切片轴 stride 为源 stride 乘以 step，偏移增加
  `Σ(start[axis] * stride[axis] * element_bytes)`。H/C 切片满足消费者布局时
  alias；缩窄 W 导致 `sH != newW * sW` 时物化。长度为 1 的轴不参与连续性
  判定，因此 `[1,4,8400] -> [1,2,8400]` 保持零复制。固定外部输出仍需复制
  到调用方 Buffer。显式 steps 必须来自已折叠的整数 initializer，且每项为正；省略时为 1。
  输出长度按区间长度除以 step 向上取整，验证最后一个采样点不越界；
  零步长、反向和空结果不在该视图契约内；地址及 stride 算术必须可表示。分段存储族重定向仍仅接受单位步长。
- **Slice 到 Concat 的复制转发**：在最终视图与额外输出确定后、arena 分配前，
  私有、单消费者 Slice 物化可以并入后续 Concat 的复制。Concat 直接从原始
  strided section 读取，保留偏移及物理 stride；Slice 不再复制，Concat 复制仍保留。
  两段动作必须完整同 shape/dtype，且没有额外 destination start。共享、导出、
  alias、受保护 section 或源与目标重叠时保留原计划；从 Slice 到 Concat（含端点）
  的 kernel 写入与复制目标都必须和源不相交。分配器按改写后的动作延长源生命周期。
  此规则不改变分组、TCM 驻留或 kernel 输出布局契约。
- **输出 Concat**：从输出 Buffer 反向建立目标分段，合法的内部生产者直接写入。
  固定在其他输出或无法重定向的来源使用分段复制。直接写入成功的分段不重复复制。
- **调用方端口适配（前端）**：绑定 graph input / graph output 的 concat 操作数与 split 结果先由
  前端 `ExternalPortCopyPass` 换成 `pd_op.copy` 的产物，因此这里的「无法重定向来源」只剩经视图 op
  传递的间接情形；直接端口的分段搬移不再进入原子视图组。
- **已有公共存储的 Concat**：地址关系一致时重建整体视图。不同外部端口不能强行
  合并，因此 `input -> split -> concat -> output` 仍保留必要搬运。
- **Reshape**：按实际 stride 的连续区段推导新视图；非稠密不意味着一定复制。
  不能直接 alias 时，在最终目标 Buffer 上构造与源同 shape 的稠密写入视图，
  复制后通过最终 shape 的视图提供结果，不增加中转分配。
- **重复输出**：每个端口保留独立目的视图和必要写入。

复制以 `SpineCopyAction` 表达同 shape、同 dtype 的两个视图及窗口归属，统一
通过统一 storage-copy lowering 的 `spe_memcpy` / `spe_memcpy2d` 实现。Reshape、split 和 slice 保持 atomic
group。Concat standalone 执行保持 atomic，沿用完整窗口 DDR alias/copy 行为；内部 concat 可在输出不逃逸且
访问映射、所有权与 TCM 容量均成立时加入多算子 group。此时 lowering 将每个输入 section 显式写入组内 TCM
结果，组内消费者在该 group 结束前读取它。组内结果不能作为 group 或 graph 输出；不符合条件时继续走原
DDR concat 路径。Group-local concat 是真实 reader/writer，不是 empty-body view，其访问参与覆盖和同步规划。
Standalone concat 的完整窗口复制默认只由 tile 0 执行一次（调用方端口上的边已由前端换成 `pd_op.copy`，见上）；
**例外**：空体 view op 的复制集合无读写依赖，且完整窗口复制可证明为单条静态长度的连续拷贝或静态行数的二维跨步拷贝时，分别按连续元素段或行段分给
全部 worker（各段互斥，由执行规划在后续存在存储冲突时插入 barrier 定序），语句发在 tile guard 之外，详见
`op_strategy.md` 的复制一节。普通计算的额外输出复制继承该输出 tile 的归属。
View op 是否为空以最终 lowering 函数体的执行效果为准。带复制的 group 保留执行，
其真实源/目标读写参与同步规划；是否插入 barrier 取决于后续组的存储冲突。

Group 输出通过 insert 的目标和 yield 连线解析，不按 insert 遍历序号匹配结果。
Atomic op 保留每个结果的完整 shape，包括未导出的不等长 Split 分段。

## Split / Slice 分段存储族重定向

内部计算结果经同 channel 轴的 Split、静态单位步长 Slice 或它们的组合形成的视图，
统一表示为普通 producer 的 ViewId 加根相对 channel 起点。Slice 的负索引已由导入器
按直接父 shape 规范化，组合链只累加这些已规范化起点；不按根 shape 重新解释索引。
只有实际 BufferView 与正向 Section 方程相符的边才是 alias：首次 `PlanViews(false)`
尚未记录 copy，不能用空 copy 列表认定 Slice 没有物化。

同一个 Concat 中，来自该 root 的全部操作数必须构成唯一连续区间，按源区间顺序
完整覆盖根逻辑 C 一次。设各源区间起点为 `u[i]`，目标前缀为 `t[i]`，从首段取
`q=t[0]`，验证 `u[0]=0`、相邻分段无缺口及 `t[i]=q+u[i]`。不等长分段和非零 q
均支持；缺段、部分覆盖、重排、重复或交叠 selected 区间保留原复制。两个不同
Slice ViewId 指向同一区间也算重复，不能只按 Value 去重。

通过后 root 保持原 shape/C，改用 Concat 输出的物理 stride 和 q 对应的基址。
所有中间和旁路 Split/Slice view 一起更新；未选入 Concat 的只读 Slice 可以与
selected 区间重叠，R/R 重叠不是写冲突。普通 producer 仍写完整根逻辑域，绝不
将逻辑 count 扩大成物理 pitch，也不为了只选取部分 Slice 而裁剪 producer。

当前范围是内部 forward source/target、单结果普通 writer、rank-4 BSSC 或 rank-2
末轴 channel、静态正 shape。外部锚点、额外导出、不支持的 view、跨轴裁剪或实际
物化的旁路 view 使整族回退；Slice 自身原有 H alias/W 物化规则保持不变。

`AcceptsSectionStorage` 默认允许，但对以下输入 slot 显式校验步长契约：
- `pd_op.attention` / `pd_op.swin_attention` 的输入 slot `0..2`（Q/K/V）：3 输入 `attention` 要求 rank 3 或 4，
  `swin_attention` 与带 mask 的 4 输入 `attention` 要求 rank 4；均要求最内轴步长为 `1`、
  行轴（rank 3 为轴 1，rank 4 为轴 2）步长为正且各外轴步长正且无重叠，
  与 `AttentionForward` 的 `Packed<T>` 契约对齐，避免步长视图静默退化到 `Reference<T>`。
- `pd_op.rotary_embedding` 的输入 slot `0..2`（数据为 rank 3/4，cos/sin cache 为 rank 3）：
  均要求最内轴步长为 `1` 且外轴步长正且无重叠。
- `pd_op.permute_expand_single_axis` 的输入 slot `0`：要求 rank 4、末轴步长为 `1` 且外轴步长正且无重叠。
- `pd_op.permute_single_axis` 的输入 slot `0`：当命中转置微核路径（`PermuteMoveAdmissible`）时，
  要求矩阵输入行轴 `max(from, to)` 步长为 `1`（或长度为 `1`）且外轴步长正且无重叠。
- `pd_op.mean` / `pd_op.sum` 的输入 slot `0`：归约轴区间需保持物理连续。
- `Softmax`/`log_softmax` 输入 slot `0` 从规范化后的 axis 开始（含 axis）需连续；
  `YoloDecode` 输入 slot `0` 从 axis 1 起连续——这是布局无关的「除 batch 外全密」，
  `data_format` 的 NCW 与 NWC 都满足，算子自己按声明的轴序解释这两根轴。前缀轴可以有 padding；
  singleton 轴不移动地址，不要求其 stride，后缀尺寸和乘积需合法。
其他 Op、辅助参数和输出仍默认允许，不恢复全局 dtype/rank 白名单。通过不替代 lowering 自身契约。

LayerNorm also checks feature input slot 0, output slot 0 and affine slots before
the default acceptance branch. Its normalized suffix must collapse to one
positive channel step, with unit step for affine and singleton strides ignored.
`LayoutAccepted` checks the actual producer result slot as well as every
consumer. Rejected input aliases retain dense storage and existing copy actions;
incompatible writer-to-concat redirects are declined before committing the
transaction. Prefix padding remains legal, and no logical extent is expanded
to a destination pitch. Lowering retains its independent coverage checks.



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

`LayoutAccepted` 在普通 producer 重定向和 view alias/join 的提前返回之前，按
该 ViewId 的真实 consumer slot 检查候选完整 view；整族事务的最终检查仍保留。
对于非空间行张量，`LayoutAccepted` 除原有的 rank-4 BSSC（`sH == W * sW`）与 rank-2
末轴 `kChannel` 外，同样放行 rank-3 序列张量（如 `[B, S, C]`，末轴为 `kChannel`、
最内轴步长为 `1` 且满足 `HasNonOverlappingPositiveStrides`），使 3D QKV `Split(axis=2) → Attention`
等场景无需物化拷贝即可直接以跨步视图读取。
Concat→YoloDecode 检查的是 Concat 完整输出，而不是把 CW 条件传给每个上游
section。YoloDecode runtime 原有按每轴 byte stride 读取的能力保持不变，CW 是
此处的 planner 准入策略。最终输入可以直接共用 Concat 目标，但上游 materializing copy 仍可能存在。
Split/Slice 整族规则仍不扩展 rank-3/Reshape 反推；上述普通 pointwise writer
准入与整族重建范围独立。普通 DDR writer 和保留下来的 copy 才参与写集合；
Split/Slice 纯 view 不重复计为 writer。复用 `BufferViewsDisjoint`（在
`spine_zero_copy_analysis.{h,cc}` 独立模块中维护）的对称行网格证明检查实际
W/W 和同 op R/W；对于 whole-op，输出步长需先经 `SupportsStridedWholeOperatorOutput`
校验，且同 op R/W 与多输出 W/W 同时检查包围字节区间不重叠，以对齐 group lowering
中的 `VerifyWholeOperatorStorage`。

规划使用未 materialize 的私有状态副本重放同一 `PlanViews(true)` 和额外导出逻辑，
验证全部相关访问后一次发布源及整族 view。失败不改变原计划，既有合法 ordinary
producer 直写仍保留。成功的 root 使用普通 producer ViewId 保留身份，按逆 group
稳定顺序选择目标；后续普通重定向也必须维护已批准的存储关系。最终正向重放不能
更改锁定的输出布局或引入未证明的 alias。全部关系在分配和并行 lowering 前冻结。

新增诊断 `section_root=... concat_view=... accepted/rejected: ...` 出现在现有
bufferization dump 中。它描述规划决策；最终是否零复制仍以实际 copy 和 lowered
body 为准。目标提前存活、较宽行间距和更短 pointwise 向量段可能增加 arena 峰值
或调用次数，复制量减少不代表整网耗时必然降低。

## Copy-driven destination constraints

Zero-copy view planning, section-family redirection, copy-driven destination
constraints, single-consumer slice-copy forwarding, layout checks and disjointness
proofs live in `spine_zero_copy_analysis.{h,cc}`, invoked by
`RunSpineBufferization`.

After forward view planning and extra-output copies, each full-window
`SpineCopyAction` is a destination request. The request is independent of the
operator that introduced it: a reshape export and a concat section use the same
solver. Group membership, worker partitioning and kernel call shapes remain
schedule decisions; sharing a DDR buffer does not imply TCM fusion.

The first inverse relation is complete logical reshape. The planner finds the
single non-view writer of the source buffer and proves that the copy source is
its full reshape, including element count, dtype, base offset and actual
strides. It inverts the destination strides into the writer's logical shape.
A common BufferId alone is not this proof. Partial slices, multiple writers,
external source owners, conflicting exports and nonrepresentable inverses keep
the original materialization.

Each request runs on a private plan. The planner relocates the writer, freezes
the destination anchors, rebuilds all forward views and copies, and checks every
old source-family member and its consumers. Split and Slice descendants use
the existing forward equations; retained side copies continue to read their
updated physical source. The transaction is accepted only when all locked
layouts survive, actual writer/read and writer/write accesses are disjoint,
no new logical copy is introduced, and total copied payload strictly decreases.
Committed source members and target anchors remain locked for later requests.
A successful request locks its writer and removes at least one copy, bounding
the fixed point without an arbitrary iteration limit.

A pitched Permute destination is admitted by
`SupportsStridedPermuteOutput`, beside the lowering capabilities. The transpose
output matrix row remains contiguous and positive outer pitches must not
overlap (including 1-byte `int8` transposes: `LowerPermuteSingleAxis` clears
`ime2` via `spe.permute_vector_only = 1` when output strides are non-default,
and the staged path scatters each output row using the destination DDR pitch).
A WholeOperator destination is gated by `SupportsStridedWholeOperatorOutput`
(for `PermuteExpandSingleAxis`, rank 4 with unit innermost stride `strides_elements[3] == 1`
and non-overlapping positive outer strides, matching its pitched pixel write
path), and replay validation additionally checks whole-operator read/write and
multi-write bounding-span disjointness. This is
a real writer writing a supported destination, not a claim that every op is a
metadata view. Existing direct/staged lowering and kernel ABIs remain
authoritative, and the planner capability is conservative for general axis moves.

Overlap checking (`BufferViewsDisjoint`) can prove disjoint byte residues in a
common row period symmetrically across positive row strides from either view,
including different logical ranks such as `[N,C,H,W]` and `[N,C,HW]`. Every
outer step must be a multiple of the period, and each inner bounding interval
must fit without wrapping. Unproved overlap rejects the transaction. All
arithmetic uses the checked extent/byte helpers in `spine_zero_copy_analysis`.

Arena placement happens after the fixed point. A target's lifetime starts at
its earliest relocated writer, and external capacities remain fixed. Removing
copies can therefore increase the arena peak; copy payload and peak allocation
must be evaluated separately. The dump records accepted requests as
`destination_constraint writer=... saved_copy_bytes=...`.

At the single-view `SpineBufferView` layer, each value still describes one
strided buffer. An arbitrary piecewise concat, a reshape crossing incompatible
pitches, and consumers whose footprints cross worker boundaries cannot be
expressed by a single strided view and are handled either by the segmented
tile-copy rules below (with explicit per-consumer layout legality, ownership,
and complete lifetime proofs) or by materialization.

Temporary TCM pointer declarations are emitted by first-write epoch and then
physical offset (with buffers never written by an `ir::Call` ordered last by
physical offset), after the approved layout has been verified. Process-address
suffixes in temporary names do not order declarations. Placement, lifetimes and
kernel calls retain their approved order; this keeps unrelated compiler heap
activity from changing generated register usage through declaration ordering.

## Segmented reads and writes on tile-copy ops

`spine_copy_composition.{h,cc}` runs inside `RunSpineZeroCopyAnalysis` after
write-side destination constraints and slice-copy forwarding, and before arena
allocation. It applies two symmetric fixed-point rules:

1. **Read-side segmented composition (`ReadSegments`)**: bypasses a copy-written
   internal buffer when every actual reader is an implemented tile-copy consumer
   (`SupportsSegmentedTileCopyInput`: group-local TCM `pd_op.concat` and
   general-axis `pd_op.permute_single_axis` with `!PermuteMoveAdmissible`). The
   plan belongs to `(consumer op, operand slot)` and maps disjoint logical
   operand rectangles to physical source leaves.
2. **Write-side segmented composition (`WriteSegments`)**: bypasses a copy-read
   internal buffer when every actual writer is an implemented tile-copy producer
   (`SupportsSegmentedTileCopyOutput`: general-axis `pd_op.permute_single_axis`
   with `!PermuteMoveAdmissible`) and every actual reader is a disjoint plain
   copy. The plan belongs to `(producer op, result slot)` and maps disjoint
   logical output rectangles to physical destination leaves.

Producer/consumer kinds are determined by physical copy actions and kernel
writes/reads, independent of op names. Other consumers/producers and external
bindings retain materialization.

Both directions share the same geometry engine (`MatchSplitLayout` +
`DecomposeInterval`): reader/writer views may match the canonical rank directly
or split canonical axes across a rank-changing `Reshape` (including singleton
axes), and each intersected canonical interval decomposes into disjoint
sub-boxes with exact physical leaf strides. Read-side composition supports
mixed `kernel_writer + copy_writer` buffers (retaining kernel-written boxes as
self-leaves while deleting copies and redirecting copy-written boxes upstream).
Write-side composition proves every destination leaf is disjoint from all other
non-deleted writes and all reads across `[producer.epoch, copy_reader.epoch]`
inclusive, and pairwise disjoint across all leaves of the output slot. External
port aliases, Init, ambiguous coordinate composition, unsupported side
reads/writes, and group dumps anchor the existing storage. Per-slot segment
expansion (and the read×write product on a single op) is bounded at 16 leaves
(`kMaxReadSegmentsPerOperand`).

Lowering binds physical leaves in `LoweringOperand::copy_sources` and
`TileOutput::copy_destinations`; the original tensor stays as logical metadata
only and is not exposed as a device function argument once replaced. The
invocation verifier checks complete nonoverlapping segment coverage and
snapshots every physical binding independently of the optional whole-invocation
snapshot. Physical leaves are registered as DDR function arguments so temporary
buffer discovery never misclassifies them as TCM scratch. `CopyOperandRegion`
expands each source/destination pair once, intersects the already planned tile
region, and relies on the existing pointwise coverage proof on the frozen worker
grid.

The emitted calls reference real leaf tensors, so physical dependency analysis
sees their exact RAW/WAR/WAW effects. Arena allocation tracks actual runtime
accesses (non-view compute ops, retained copies, segmented-read sources,
segmented-write destinations, and init ops; conservative group-boundary liveness
is retained when `enable_group_dump` is enabled). Any `kForward` buffer with no
runtime reader or writer is downgraded to `SpineBufferOwner::kUnmaterialized`
with zero arena bytes; `Verify()` and EmitC fail loud if an unmaterialized
buffer reaches any runtime copy, read/write segment, or forward slot binding.
Diagnostics record `tile_read_composition` / `tile_write_composition`, removed
copy payload, and each `read_segment` / `write_segment` edge. Kernel ABIs stay
unchanged.

## DDR 复用与 Init

内部 forward 需求使用确定性的 largest-first 区间放置，闭区间端点重叠时不能
复用相同字节。相关视图先建立共享关系，再保守合并其存活区间；首版不在这些
相关视图的空隙中继续放置无关数据，不做通用仿射访问搜索。

最终 forward 分配是一个字节 Buffer，所有内部视图通过偏移访问；不同 dtype 的
独立需求可以在生命周期不相交时复用相同字节。放置记录单独保留用于冲突校验。
DDR 对齐采用 executor 的 `SPINE_CACHE_LINE`；与 TCM 共享纯区间放置函数，TCM
自身仍使用原有对齐和指令级生命周期。

Init/Prepack 使用独立的 ConstantBuffer byte arena，与 Forward arena 共用区间放置和
视图绑定规则。按 Init PIR op 顺序建立闭区间；Forward 使用的 packed weight、bias、
scale、colsum 等延长到 Init 终点，因此彼此不复用。仅供 Init 使用的 DQ/Cast 等临时
结果在最后一次读取完成后可以与后续结果复用字节，不要求 dtype/shape 相同。

Init reshape/flatten/squeeze/unsqueeze uses the checked `ReshapeStrides` rule
before Forward view planning and allocation. Compatible views share prepared
root storage while retaining distinct PIR values, ViewIds, shapes and Tensor
descriptors. An explicit view-to-source relation resolves `InitOrigin`;
identical final arena offsets never establish provenance. All alias uses extend
the shared root lifetime, including Forward-only alias uses that pin the root
through the Init endpoint.

An Init-only view may borrow an immutable raw initializer at its zero byte base.
If that view escapes to Forward, it first materializes into owned Init storage;
later compatible views may share that owned root. Incompatible layouts and
fixed independent destinations retain the existing source-rank copy path.
Borrowed aliases never enter EPC Forward constant records. No-op aliases still
register their Tensor descriptors, but emit no synthetic preparation writer.

Init reads resolve completion through the explicit origin and bind its real
producer slot after validating identical dtype, byte base and span; their IR
Tensor retains the alias shape/strides. Forward retains each view's own constant
slot. Both request construction and current-IR EmitC require an actual producer
completed before a prepared read. Preparation ranges still declare actual copy
destinations and real lowering writes, with strict exact-write, missing-producer
and unfinished-statement checks.

EmitC 的 `constant_allocation_blocks` 序列化该规划。Init 只分配一次 arena，在执行
首个预处理调用前绑定所有 `constant_buffer[index] = base + offset_bytes`，每个
Prepack 调用只填充对应视图。Init/ForwardPrepare 使用相同的分配代码生成逻辑。
Init 调用依赖校验仍按实际 lowered statement 的完成顺序；常量索引是视图身份，
不表示生产顺序。常量 arena 持有到 executor 生命周期结束，不与 Forward arena 复用。
`_3_bufferization.txt` 同时输出常量 arena 容量和 `constant_placement` 生命周期。

## EmitC 生成单元的文件划分

一个 region 的 EmitC 产物包含一个头文件和两份源文件，写入该次编译的 `<stem>.d/` 目录。
ORT 在后端合法化前按各 fused subgraph 计算内容指纹，作为 region id 和生成符号的后缀。
临时文件路径还包含进程 ID 和编译序号，使内容相同的 region 或并行编译的执行器各自使用独立目录。

- `<hex>.h` 装载两份源文件共享的全部定义：kernel 声明、`cinn_min`/`cinn_max`、
  `kSpinePackPadZero`、`kSpineFillVal_*`。两份源都 include 它；头里唯一的**定义**是那两组
  常量，它们是 `static`——每份源各自持有一份副本。不能用 `inline`：`kSpineFillVal_*` 的
  类型不是平凡可构造的，`inline` 会引入动态初始化和守卫变量，生成产物由宿主 `dlopen`
  （同一进程里会装好几个），初始化期经 GOT 读它会在第二次 dlopen 时段错误；而且这些名字
  不带 region id，两个 region 不同的填充值会共用先加载的那一份。
- `<hex>_init.cc` 只装 `SpineTileCompilerInit_<hex>`：常量 arena 的打包。
- `<hex>.cc` 装 `SpineTileCompilerForwardPrepare_<hex>`、`SpineTileCompilerForward_<hex>`
  和 ABI 戳 `SpineTileCompilerABIVersion_<hex>`。两份源之间没有任何符号引用。

划分的理由是这两份源不是同一种代码：Init 在宿主 GP 核上跑一次，把权重打进常量 arena；
Forward 在 CC 核上跑每个 tile。HOST_CXX 自动取当前系统 PATH 中的 g++/clang++，
HOST_MARCH 按当前执行架构确定；DEVICE_CXX / DEVICE_MARCH 可通过 provider options、
环境变量或 EPC CLI 覆盖，默认值结合执行模式、机器架构和 backend 解析。
编译器只有 host/device 两种角色：rv64 时 HOST_CXX 等于解析后的 DEVICE_CXX，
包括外部指定的编译器；x86 的 HOST_CXX 仍独立自动选择。host/device ISA 参数分别确定。

x86 JIT 的两份源都使用 x86_64 kit；x86 EPC 的 Init 使用 x86_64 kit，Forward 使用
riscv64 kit。rv64 JIT/EPC 都使用 riscv64 kit。kit 在 `ccpkg/lib/<machine>` 下，
共享 `ccpkg/include`；`target.txt` 仅包含 `machine`、`kernel_caps` 两项。
`kernel_caps` 始终包含 `scalar`；K3 为 `scalar,rvv,ime1,ime2`。
DEVICE 默认 march 固定为 `-march=rv64gcv_zfh_zvfh_zba_zicbop_zihintpause`，
由运行时 DEVICE_MARCH 覆盖，不依赖构建 toolchain。
解析先于 lowering：schedule 与 Forward EmitC 使用同一个 device inventory；Init 使用
host inventory 与 host arch，但复用已经确定的 device 权重布局、block 和常量 arena。
跨架构 EPC 仅加载/执行 Init，Forward 只校验 ELF 并导出，不能在 x86 调用它的 ABI getter、
ForwardPrepare 或 Forward。目标设备的 loader 负责加载 Forward 并校验 ABI。

链接拓扑按用途分：非 EPC（进程内运行）两份目标文件链成**一个 so**；EPC 下各自链成
**一个 so**，Init 那份只活在编译期临时目录，不随 bundle 发布——运行时不调用 Init。
ABI 戳放在 Forward 源里而不是共享头里：它必须在 loader 打开的那份 so 里恰好出现一次，
而头里的 `inline` 定义没有任何 odr-use，编译器不会发出来。

## EmitC runtime context 与内存所有权

宿主与生成代码共同 include `spacemit_epc_core.h`，使用公共的
`mlir::speir::SpineCompilerRuntimeContext`（ABI 1）；类型不属于 region namespace。
`SpineTemp` 和 `MakeSpineUnaryConfig` 由共享 context 头提供。
整算子描述符 `DLTensor` 来自 `spacemit_ep_core.h` 引用的 DLPack 头。
每个 region dispatch 仍持有独立 context 和 `internal_executor`。
`constant_buffer`、`intermediate_buffer` 是 `void**` 连续指针表，对应的 `int64_t`
`constant_buffer_count`、`intermediate_buffer_count` 表示视图槽位数，不表示字节数或初始化状态。
表中元素仍是已规划的 `arena_base + offset`；指针表本身不进入 bufferization 的容量或偏移规划。
`contrib_operator_ctx` 是同形的第三张表，但表中元素**不是** bufferization 规划的视图：
每个槽位由该调用点的 whole operator 在自己的 Prepare 里用裸分配器申请，Init 负责清零、
发布与在下一代边界释放。它的 count 是 whole-operator 调用点个数。契约见
[operator_call.md](operator_call.md#调用点上下文)。

指针表与张量 arena 都通过 context 的 `alloc_with_id_fn(handle, id, size_bytes, memory_type)`
分配。宿主的 `noexcept` 本地回调直接调用 executor 的 `AllocateDataWithId`，异常返回
`nullptr`；生成代码不通过同名动态符号分配，因为 Spert 的弱 `spine_alloc_with_id`
会忽略 executor 与 ID，无法保证管理和复用。executor 提供宿主可写、worker 可读写且满足
数据对齐的内存，并拥有所有分配；context 只借用地址。

| 分配 | request/codegen 的具名 ID | 大小 |
| --- | --- | --- |
| Forward arena | `kForwardArena = 1000` | forward 规划容量 |
| Constant arena | `kConstantArena = 2000` | constant 规划容量 |
| Constant 指针表 | `kConstantPointerTable = 3000` | `constant_count * sizeof(void*)` |
| Intermediate 指针表 | `kIntermediatePointerTable = 4000` | `intermediate_count * sizeof(void*)` |
| Whole-operator 槽位表 | `kContribOperatorCtxTable = 5000` | `contrib_operator_ctx_count * sizeof(void*)` |
| Whole-operator 公共工作区 | `kContribOperatorWorkspace = 6000` | `grid_size * max(site.worker_bytes) + 63`（仅当存在非零外部工作区需求） |

ID 在每个 region executor 内独立，互不推导。codegen 验证 arena 与指针表 ID 全局唯一、
每张表 `[0, count)` 的绑定完整且唯一、视图偏移合法，并拒绝无视图或非正容量的 arena。
count 非负，表大小同时受 `INT64_MAX` 和目标 `SIZE_MAX` 限制；目标指针大小由生成源的
`sizeof(void*)` 计算并通过 `static_assert` 校验。零槽位发布 `nullptr + 0`，不分配零字节表。

- Init 校验参数后，先用当前仍发布着的槽位表对上一代 whole-operator 上下文调用 `free_fn`，
  再失效两张旧表，以局部常量表完成分配、全部视图绑定及预处理，同时申请、清零槽位表，
  成功后才发布 constant 指针和 count（以及槽位表指针和 count）。Init-only 临时量仍按
  原有生命周期复用 arena。
- ForwardPrepare 失效 intermediate 表，验证 constant 表与槽位表，分配或复用 forward
  指针表及 arena；每次都重新绑定全部视图，成功后才发布 intermediate 指针和 count。
  随后按站点序号调用每个 whole operator 的 Prepare（宿主线程、早于任何 launch），
  每个站点只分配自身元数据块并记录对齐后的单 worker 外部工作区需求，任一返回非 0 即整体失败并返回 `-3`。
  全部站点成功后调用通用基建入口
  `mlir::speir::speoperator::BindContribOperatorWorkspace(runtime, kContribOperatorWorkspace)`，
  按全部站点的最大单 worker 需求一次性通过 `alloc_with_id_fn` 分配并绑定共享外部工作区（需求全为 0 时不分配）。
- Forward 校验 ABI、执行参数和三表 count/空指针条件，逐站点校验槽位非空并把槽位读进
  局部量。lambda 只捕获两张表地址、槽位局部量和输入输出参数；不复制整表，也不提前
  展开每个 tensor 指针。

Init/Prepare 尝试前，宿主将 `prepared_` 清为 false；只有 Prepare 成功才置 true。
`initialized_` 单独记录 Init 成功，Init 失败后必须重新成功 Init 才允许 Prepare，
即使该 region 没有常量。参数/ABI 错误返回 `-1`，分配失败返回 `-2`，异常返回 `-8`。
失败后的已分配块由 executor 保留供重试复用或析构释放，不承诺恢复旧 arena 内容。

`free_with_id_fn(handle, id, buffer)` 是三参数 `noexcept` 回调，宿主当前提供空实现；
生成代码在正常、失败和退出路径均不调用它。实际释放在 executor 析构阶段统一发生，
将来启用 free 必须重新定义所有权契约，不能替换成 Spert 的四参数直接释放接口。

当前 ABI 1 保留一对**裸分配** hook：`alloc_fn(handle, size_bytes, memory_type)` 与
`free_fn(handle, buffer, memory_type)`，直接对应 executor 的 `AllocateData` /
`ReleaseData`：不按 ID 键控复用、不零初始化，只登记进 executor 的分配追踪以便析构时兜底。
whole operator 在 Prepare 期用它申请自己的调用点上下文，生成的 Init 在下一代边界用
`free_fn` 逐一释放上一代的最终非空槽位；这是生成代码**唯一**会调用 free 的
场合。两套 hook 不可混用：`alloc_with_id_fn` 的返回值只能由 executor 自己的 ID 键控
teardown 释放，不能交给 `free_fn`。已序列化的 whole-op Prepare 可在成功分配并构造更大
单块后发布 replacement slot，再通过 plain `free_fn` 释放旧块；失败保持旧 slot 和 metadata。
块内 worker scratch 由 checked offset/stride 定位，不能另建需要嵌套析构的 owned allocation。
Init/EPC teardown 只释放最终发布的那一块；调用者成功重新 Prepare 后重读 slot。

Init、Prepare、下一次 Launch、重建及销毁必须等待前一次 Future 完成。两张表、arena、
输入输出参数数组和 JIT artifact 都必须覆盖异步执行生命周期；executor 的分配锁不保证
表重绑定与 Forward 并发安全。两个独立 context 不能共用一个固定 ID 命名空间的 executor。

## 诊断和验证

带 stride 的 group dump 按逻辑索引收集字节后调用既有 dump hook，避免读取相邻
分段和 padding 空隙。收集发生在原有 dump barrier 窗口内，仅诊断开启时执行。

验证使用保留的四类 TileCompiler 测试。`BuildViewBlock` 的 split/concat case
（`kSplitConcat`、`kSplitReshape`、`kOutputConcat`、`kMixedOutputConcat`、`kBatchGap`）
覆盖外部输入 Split、内部生产者直写外部 Concat、独立分支输出所需的混合复制、
strided reshape 导出，以及 batch 间距大于逻辑 H 平面跨度时的寻址；
`BuildExternalPortConcatBlock` 覆盖 caller 端口物化，其分组结论由
`TileCompilerOpTest.CallerPortCopiesGetTheirOwnTiledGroup` 断言。
ConcatSplit、YoloV8Block 和预处理输出测试覆盖 FP32、FP16、QDQ int8、多个消费者和反复重新绑定。
视图块本身按上面的精度例外保持浮点专用。

## Whole operator 边界

[Whole operator](operator_call.md) 保留完整输入/输出 view，使用 bufferization 的实际
base 字节偏移和 stride 构造 `DLTensor`，其 stride 以元素为单位。其输出可以接受已规划的非连续布局，
lowering 必须验证输出元素无重叠且不覆盖输入；不能套用普通 tile 的容量或 halo 推断。

## Group execution and synchronization

After each group's final lowering (including storage copies, preparation and
scratch allocation), `AnalyzeSpineGroupEffects` collects executable work and
storage reads/writes. The execution planner consumes these facts before region
composition. Logical group IDs remain stable for diagnostics; empty groups do
not become executable entries.

An access resolves through its frozen ViewId to a physical buffer, byte offset,
shape and byte strides. Arena offsets are applied once. Aliased views and
reused arena regions therefore participate in the same dependence checks.
Read/read overlap does not require synchronization. A read after a write (RAW),
a write after a read (WAR), or overlapping writes (WAW) requires a barrier
unless the byte regions are proven disjoint. Equal-pitch row sections can be
proven disjoint without enumerating rows, even when their enclosing intervals
overlap. Offsets from distinct possibly aliased external pointers cannot prove
disjointness. Worker-local allocated scratch is excluded only with explicit
allocation evidence; unresolved shared accesses are opaque.

The planner retains all effects since the last uniform barrier. It compares
each executable group with this pending set, emits one barrier if any conflict
exists, then begins a new pending set. Empty groups neither insert barriers nor
clear the pending effects. Unknown calls preserve execution and conservative
ordering. This handles nonadjacent dependencies and physical storage reuse,
which cannot be inferred solely from neighboring group IDs or PIR edges.

For dependencies `{G0,G1} -> G2 -> {G3,G4} -> G5`, with independent storage in
each parallel pair, the plan is:

```text
Run G0, Run G1, Barrier, Run G2, Barrier,
Run G3, Run G4, Barrier, Run G5
```

Every worker encounters barriers outside tile/worker guards. There is no normal
trailing group barrier; public launch/Future completion retains its existing
contract. Diagnostic dumping has explicit ready and release barriers: all
workers finish writes, worker 0 dumps, and a release barrier protects the dump
from later storage reuse when further groups execute. Diagnostic barriers are
identified separately from data-dependence barriers.

The composer follows explicit Run/Barrier/Dump entries. For a proven empty
view group it emits no group-specific loop, guard, declaration, profile or dump
shell. It retains required external and initialization roots while pruning
empty-only internal arguments and remapping temporary argument indices. If all
groups are empty, the public entry still performs its ABI-compatible empty
launch, with zero execution scratch; it is not an absent module/function.

SPE kernel parameters need context-sensitive analysis: row-pointer arrays and
epilogue bias/scale tensors inside kernel read arguments are memory reads,
even though their standalone constructors only build metadata. Writes are not
subtracted from reads, since in-place kernels can read and write the same
storage. See [whole-operator effects](operator_call.md#group-execution-effects)
for descriptor update chains.

## Call-local pointwise staging

Bufferization's section decision is a storage contract, not a promise that each
consumer should compute directly on that pitch. The Stage-4 execution refinement pass may
create transient compact tiles after physical binding, without rewriting any
`SpineBufferView` or external argument. Alias admission and group effect analysis share `DescribeSpineStorageAccess`
and `SpineStorageMayOverlap`: arena identity alone is insufficient, and disjoint
periodic channel sections remain disjoint even if their bounding spans overlap.
Unknown external-pointer separation remains conservative. TCM operands retain
their existing producer/preparation lifetime; staging temporaries have fresh
names and are included in the ordinary group allocator and effect analysis.

Refinement resolves exact tensor names to frozen views. A shared arena buffer
name is not an unambiguous view and cannot prove separation. Unknown ownership
or ambiguous mappings keep direct execution. Local scratch roots come from the
complete function temporary list. No bufferization decisions are recomputed.

`PointwiseExecutionPass` owns ranking direct and compact-row candidates through
`PointwiseExecutionPlan`. Materialization declares one row-chunk axis with ordered
copy/compute/writeback effects and uses `ApplyLoopSchedule` to emit that fixed
schedule; it does not start a second loop-order search. Capacity is checked on
the materialized statements and temporary buffers, and rejected candidates
restore the original statements and temporary list.

### Pointwise cost calibration

`PointwiseExecutionCost` in `src/paddle/cinn/hlir/spe/pointwise_execution_policy.h`
is calibrated for K3 A100 RVV per-tensor int8 Add with 1/2/4/8 workers and real
TCM. `ResolvePointwiseExecutionProfile` checks the selected implementation,
dtype, semantics, hardware and vector length. Missing profiles retain direct
execution; an RVV namespace alone does not certify performance or equivalence.

For R rows, C columns, V int8 vector elements, S staged endpoints and chunk T:

- direct vectors: `R * ceil(C/V)`; compact vectors: `ceil(R*C/V)`;
- calls: direct 1, staged `ceil(R/T)*(1+S)` plus a possible independent tail call;
- copied rows: staged `R*S`;
- DDR proxy KiB: `R * sum(DDR endpoint physical pitches) / 1024`;
- stream proxy: direct DDR proxy, staged proxy multiplied by
  `max(0, log2(max(1, T * sum(endpoint pitches) / 4096)))`.

The pitch-based quantities are empirical traffic proxies, not exact bytes
transferred by the cache. Nonnegative relative least-squares fitting selected
the 4096-byte stream window from 4/8/16/32/64 KiB candidates. Coefficients in
microseconds are 0.0631754674/call, 0.1229017284/vector iteration,
0.0067918451/copied row, 0.0045694669/(DDR KiB * workers), and
0.0007834497/(stream KiB * workers). Relative training RMSE is 19.37%; the
conservative admission threshold requires estimated cost at most 60% of direct
(approximately twice that error as headroom). It is a heuristic guard, not a
statistical performance guarantee. Whole-model paired validation remains required.

Candidates start at `V/gcd(V,C)` rows and grow by powers of two, bounded by
geometry and physical TCM; full rows are also considered when feasible.
No detector identity or fixed 256-row policy is used. Unsupported targets and
worker counts outside the calibrated 1..8 range keep direct execution. Cost
uses maximum active rows and configured workers conservatively; it does not
claim exact modeling of inactive-worker or tail imbalance.

### DepthToSpace storage

DepthToSpace produces a materialized result with storage separate from its
input. It is neither a reshape view nor a section alias, and its group is a
full-domain fusion boundary. Lowering uses bound `ByteOffset` and element
strides, so legal padded physical pitches and nonzero storage offsets are
preserved. Logical domains still begin at zero under the existing view
contract; a shifted/clipped logical domain is not a substitute for the complete
PIR tensor. The operator introduces no TCM scratch or bundle-format change.

### Constant Concat preparation

A constant-fed Concat may be hoisted into `module_init` together with its
consuming cast. Concat results use owned, materialized allocations and do not
participate in forward producer redirection. Compatible shape views may share
that allocation under the explicit Init origin rule above; a view is not another
Concat writer. Bufferization records every required
section as a `SpineCopyAction`, validating normalized axis, rank, dtype,
non-concat extents, full coverage and checked offset arithmetic. Forward copies
retain auxiliary section views. Init copies retain the canonical output ViewId
and specify `destination_start` in per-axis logical element coordinates, so all
sections share one preparation producer identity.

An empty `destination_start` means equal-shaped copy endpoints; otherwise the
full source is copied into that source-shaped destination subregion. Verification
checks its bounds and actual byte span for alias overlap. Generic copy lowering
binds the canonical destination with the source logical domain and `origin =
-destination_start`. Its real capacity, pitch and existing base offset remain
unchanged; the section offset is applied exactly once. `LowerInit` consumes the
copy plan without inspecting concat attributes. This supports multidimensional
strided sections and rank-one Split bias vectors. A runtime operand prevents
hoisting; forward bufferization retains its existing alias/copy decisions.

A multi-call init preparation retains one explicit, top-level `Schedule` with
no iteration bindings and full `BufferRange` read/write declarations. The
Concat section copies share that logical producer. Its output becomes
available only after the entire statement completes. Init binding and EmitC
both revalidate the current IR: actual accesses must be declared, every output
must be written, nested/tiled groups are rejected, and unfinished outputs cannot
be read inside the group. Repeated writes are legal only within that same
explicit producer; independent calls, ordinary loops and separate groups retain
the single-producer check. Bindings remain per SPE call, with the same destination
constant slot and capacity. Rendering expands only these validated init groups,
leaving their real serial loops intact; general Schedule emission is unchanged.
Alias readers resolve readiness to the actual Concat producer, so reading an
alias inside that producer's unfinished Schedule is also rejected. EmitC checks
current producer-slot completion epochs even with a request built before an IR
mutation; alias token differences cannot bypass this check.
