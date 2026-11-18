# Fusion / Tile 策略搜索与 Group 代价模型

> 状态：已实现，本文档记录当前规则式打分、tile 策略与调度回放接口。
> 前提：先读 `tcm_budget_fusion_schedule.md`（GroupCost 双层搜索 + 带宽时间化 + headroom 注入 + lifetime 复用）。
>
> 权威依据（落码前回读源码核对，禁止凭印象）：
> - 聚类：`src/paddle/cinn/hlir/dialect/operator/transforms/spine_group_cluster_pass.cc`（`RunGroupCluster`）
> - tile plan：`src/paddle/cinn/hlir/framework/spine_operation_tile_plan.{h,cc}`（`BuildOperationTilePlan` / `DeriveNominalTiles`）
> - 窗口与访问：`src/paddle/cinn/hlir/framework/spine_group_window_plan.{h,cc}`（`AnalyzeGroupWindows`）与 `SpmdParallelInterface::DescribeTileAccess`
> - 预算：`src/paddle/cinn/hlir/framework/spmd_temp_buffer_analysis.{h,cc}`（`AnalyzeTempBuffers`）
> - loop schedule 代价模型：`src/paddle/cinn/hlir/spe/loop_schedule.{h,cc}`（`SolveLoopScheduleScored` / `TrafficOfOrder`）
> - 轴角色：`src/paddle/fluid_meta/pir/dialect/operator/interface/axis_role.h`（`AxisRole`）、`axis_role_analysis.cc`

## 共享窗口与冻结计划

候选的 nominal、worker grid 和 alignment 确定后，`AnalyzeGroupWindows` 一次生成
materialized capacity、输入读取包络及 owned-domain 证明。候选 cost、Level C、
extract and runtime scratch allocation use the same facts，schedule declarer 的旧 halo 参数只由该计划投影。
非法候选只通过有类型的 `WindowPlanRejection` 拒绝；元数据或接口错误不能当成
另一种合法 strategy。静态 frame/端点证明不枚举 tile 数，完整 `Verify()` 仅用于诊断。

原子 hard-cut 算子从候选阶段起即使用 `grid=1, k=1`，与冻结物化规则一致。
（口径差：原子组的整窗存储拷贝在 lowering 里可能按行切给全部 worker，见
`op_strategy.md` 的复制一节，因此"单 worker 完整域"对该拷贝是**高估**；该差尚未进入计价，
登记为已知口径差。）
旧实现曾在候选阶段按多 worker nominal 估值，物化才改为完整域；该不一致已修复，
原子组仍只含单个算子，实际执行及其自身的 hard-cut 边界不变，成本按单 worker 完整域计算。
这是旧计价错误的修正：full-read operand 不能按不存在的多个 tile 重复收取整份输入费用。
外层 DP 仍以 `double` 累加前缀成本并作严格比较；修正前缀可能使后续理论同价的融合候选
从相差一个浮点 ULP 变成精确平价，进而改变后续分组。此类拓扑变化应单独核对费用来源和
候选重放，不能宣称与旧计划完全等价，也不能通过虚构多 tile 费用或修改比较 epsilon 恢复旧赢家。
非原子组保留已有 nominal-cover、切分顺序、alignment 和 schedule 决策；冻结后
Only replay is allowed after freezing; logical PIR types never substitute for
physical capacity or trigger another strategy selection.

## 1. Current implementation

| 项 | 状态 |
|---|---|
| `AxisRole` 标注（kBatch/kSpatial/kChannel/kReduce/kSingleton）+ `DeriveNominalTiles` 按 role 切 batch/spatial/channel | ✅ 已落地；搜索同时比较 spatial-first 与 channel-first，reduce/singleton 不切 |
| `OperationTilePlan` / `BuildTileCoordinates/Origins/ActualTileExtents` / `BuildNominalTileShape` | ✅ 已落地 |
| `SpmdParallelInterface::DescribeTileAccess`（逻辑读取契约） | ✅ 已落地；预算用唯一 `PropagateInputTiles` 兼容入口投影，无 family 独立反推公式 |
| `AnalyzeTempBuffers`（A/B/C 三级统一 first-fit lifetime 复用 + `schedule_available`） | ✅ 已落地；统一口径的 interval 构造已提取（`BuildGroupScratchIntervals`），`EvaluateUnifiedFootprint` 以 solver 的 level-B 重估同一模拟——cluster score 与 alloc pass 共用一个 simulator |
| `SolveLoopScheduleScored` + `TrafficOfOrder`（per-op 宏步长 + block order 代价模型） | ✅ 已落地；DDR/TCM/变换成本/compute 分账，搜索侧预算按当前算子的 live-C 或 uniform peak-C 方案扣除全部 residents，决策经 `external_loop_schedule` 回传并 replay |
| 带宽参数进 `TargetCapabilities`（ddr/tcm bytes_per_sec + cost 权重） | ✅ 已落地（声明默认常量，backend ABI 出现后再接管） |
| residency 与 headroom 注入 | ✅ 已落地；`prepare_capacity` 独立选择 level-A 集合，`operation_schedule_budgets[i] = tcm − resident_A − live_C[i]` 只约束 level-B，保留统一 peak-C 预算候选；预算与 prepare 集合均 stamp 到 dispatch，lowering 原样 replay |
| lifetime 复用（`SpmdAllocTempBuffersPass` 连续累加 → interval） | ✅ 已落地；WalkOps 对 dispatch 层循环（worker/tile_inner）透明 descend，op 边界 = tile guard IfThenElse（结构判据，非循环变量名），prepare memcpy / barrier 各占独立 op 序号 |
| 宏步长决策纯函数化（`DeclareXxxSchedule` 抽出，`LowerOp` 收外部 decision） | ✅ 已落地（`framework::DeclareLoopSchedule` 共享入口 + `external_loop_schedule` 回传） |
| imbalance / halo 量纲 | ✅ 最慢 worker 的 tile 数已直接进入 TCM/compute wall time；imbalance 与 halo 不再单列重复计税 |
| DDR/TCM 访问账本 | ✅ 已落地；边界 activation/output、scheduled weight/bias/feature read、prepared DDR→TCM、组内 TCM producer/consumer read 全部分账，unsolved default 也保留流量 |
| fusion 搜索（BFS 拓扑区间） | ✅ 按硬切点分段，动态规划比较完整区间的总成本；不以局部 append 的失败提前剪枝，复用 per-op plan 缓存 |
| score 锚定 | ✅ 搜索空间与 tile_count 锚定**组输出 producer**（与 3a 的 parallel_tile_sizes 取法一致），不再取 `candidate.front()` |
| `TileStorageView` + `OpTileInvocation` | ✅ 已落地；origin/stride/available 与输出 iteration/defined/owned 分离，prepare dst 按 op + 原 operand slot 绑定，lower 不按名字重找 |
| SPMD 接口注册表 fail loud | ✅ 已落地；`GetSpmdParallelInterface` / `GetSpmdTempBufferInterface` 未注册直接抛错——identity（单射/零预算）语义只能来自**显式注册**（elementwise 家族在注册表里点名），不再有静默回退把感受野/gather 算子误当恒等传播 |
| TileCompiler capability coverage | Implemented: backend capability admits executable import/specialize/lower paths. Representative frontend and E2E cases, including QDQ, verify this integration; `TileCompilerOpTest.BackendClaimsEveryRetainedOperator` asserts that every retained operator stays claimed. |
| 搜索侧轴角色事实 | ✅ 已落地；`RunGroupCluster` 直接吃 `RunAxisRoleAnalysis` 的程序级表（与 lowering 同一份事实），anchor 无表项即 fail loud。旧的「per-op `AxisRoleInterface` + 未知 anchor 全 kSpatial 静默回退」已删除——elementwise/reshape anchor 不再把 batch/channel 当可切空间轴 |
| 轴角色的双向求解 | ✅ 已落地；`RunAxisRoleAnalysis` 是**前向 + 反向的不动点**，不是单遍前向。签名类算子（conv/pool/常量权重 matmul）自己定角色；运行时 matmul 从 lhs M 与 rhs N 的自由轴继承角色，前导维按矩阵 batch 处理，反向求解不猜测被收缩的 K 轴；view/elementwise 类算子只把「算子↔操作数」的关系写成约束，哪一端先说出结论就用哪一端。reshape 折叠出混合角色（attention 头合并回特征）时**不再直接报错**，而是等消费它的算子（残差 add、投影 matmul）命名；无人命名才带着折叠细节报错。角色列表必须与结果 rank 一一对应（少一条会被所有按轴索引的规则越界读） |
| NC blocking 单一决策点 | ✅ 已落地；nb 由 specialization 写入 op 属性（dwconv 固定 `kDepthwiseNb=32`、pool RVV 形状覆写 `tile.nb=32`、conv 家族 `DecideInnerTileNC` 按 VLEN/dtype），声明器（`DeclareDwConvSchedule`）与 lowering（`LowerDwConv`）只**读/校验** `dw.nb()`——lowering 校验 nb=32（v2 kernel 实例化面），越界 fail loud |
| 不可变 GroupPlan | ✅ 已落地；管线固化为 **AnalysisFacts → Search → GroupPlan（冻结）→ Verify → PIR Materialize → Lowering Replay**：搜索收敛结果（ops 程序序 / 冻结 tile plans / loop schedules / feature plans / strategy 标量 / 边界 outputs）一次性冻进 `GroupPlan`，`VerifyGroupPlan` 在任何 PIR 构建前校验结构不变式（非空、输出 producer 有 plan、atomic 单算子、decision 键属于组内），物化**只读**该结构——旧的五个平行结构（按索引的 raw 组表、per-op 侧信道 map、物化期重建 plans）已删除。边界 **inputs** 不冻结（前序组物化会重接 value，物化期从当时操作数推导）；outputs 可冻结（只重接 uses，defining_op/type 稳定） |

用户本轮新增的三点（相对 `tcm_budget_fusion_schedule.md`）：
1. **BFS 遍历**（而非贪心 + 局部扰动）。
2. **切分顺序由代价选择**：batch 始终优先，随后同时枚举 spatial → channel 与 channel → spatial。
3. **parallel_loop_size 可增长**（tile_count = k × num_threads，当前固定 k=1）。

## 2. 三层决策栈（规则式）

```
轴角色标注（一次） ──► Tile 策略枚举（外层） ──► Group 代价打分（外层）
                              │                        ▲
                              ▼                        │
                        loop schedule（内层：宏步长 + block order，SolveLoopSchedule）
```

- **外层**：选融合边界 + tile 策略（切分 + parallel_loop_size），用 Group 代价模型打分。
- **内层**：给定 tile 策略，per-op `SolveLoopSchedule` 选宏步长 + block order；其结果（footprint）回填外层做 TCM budget 约束与 tcm_time。
- 外层/内层靠 `tcm_budget_fusion_schedule.md` 的**固定点迭代**闭环（宏步长 ↑ → level_B ↑ → headroom ↓ → 宏步长 ↓，单调有界必收敛）。

## 3. Tile 策略枚举（batch 固定优先，spatial/channel 双顺序）

Packed matrix column alignment is a coordinate constraint, independent of
logical axis roles. `OperationAxisAlignments` assigns `nb` to the output N axis
of either mmt4d form. `TileStrategySearchSpace::axis_alignments` combines these
constraints with role-based alignment using a checked least common multiple.
Anchor strategy enumeration and each materialized operation plan call the same
helper. The frozen operation plan records the resulting nominal tiles; runtime
replays those tiles without recomputing alignment. Runtime matrix `nb` no longer
contributes to the group's channel alignment: a pairwise score's N axis is a
position, while a feature projection's N axis is a channel.

### 3.1 规则：切分优先级

```
spatial_first = { kBatch: 0, kSpatial: 1, kChannel: 2 }
channel_first = { kBatch: 0, kChannel: 1, kSpatial: 2 }
```

- **只切 extent > 1 的轴**；kReduce / kSingleton 永不切（reduce 整轴读，singleton 是广播 size-1）。
- 分配 tile budget 时按 priority 升序：高优先级轴先分到 tile，耗尽（extent 已切到 1 或 budget 用尽）才轮到低优先级。
- **batch 优先切的规则式依据**：卷积/pool 的 receptive field 不跨 N 轴，所以切 N 轴**零 halo**（零重算、零 over-produce），是唯一「负载均衡零代价」的切分维度。这取代「kBatch 不切」的旧语义——旧语义是保守正确性假设，代价模型应按零 halo 这一访问事实推导，而非硬编码不切。
- spatial-first 把 feature plane 分给 worker，但高通道常量可能被每个 worker 重读；channel-first 让 worker 读取互不重叠的输出通道权重块，但每个 channel strip 会重新遍历所需 feature。两者只由 DDR/TCM/compute 账本裁决，不使用 H/W/C 阈值。
- 同一 role 的轴保持原始顺序；两种 policy 产生相同 nominal tile 时去重，平局保留 canonical spatial-first。

### 3.2 parallel_loop_size

- `tile_count = k × num_threads`，`k = parallel_loop_size ∈ [1, max_k]`（max_k 由切分轴 numel 上限与块对齐决定）。
- `k > 1` 时每个 worker 拥有 k 个 tile，lowering 时 `iter = dispatch_iter × k + inner(0..k-1)`。
- `k` 增大 → tile 更细 → 负载更均衡、DDR/TCM 局部性可能更好，但 spatial 切分更细 → halo over-produce 比例上升（重算增加）。这是 `k` 的代价 tradeoff，由 Group 代价模型裁决，不是硬编码 1。

### 3.3 块对齐

- N/channel 轴 nominal_tile 须对齐 `nb`；M/spatial 块轴对齐 `mb`。对齐是正确性约束（mmt4d 按 n_start/nb 选块），不参与代价比较。
- 一个 group 内所有携带 `nb` 的 op 取 `lcm(nb...)` 作为共同 channel alignment；generic epilogue anchor 与 algorithm producer 必须使用同一 channel grid。该 alignment 与 slicing order 一起进入 plan-cache key 并冻结到 `GroupPlan`，物化阶段只能回放，不得重选。

### 3.4 枚举空间

- 每 `k` 枚举 spatial-first 与 channel-first 两个主策略并按实际 tile shape 去重。枚举空间 O(2 × max_k × num_axes)，可穷举打分。
- 去重阶段若两种 policy 生成相同 tile shape，保留先枚举的 canonical spatial-first；对实际进入打分的不同 shape，候选冻结采用确定性的字典序：先比较 `GroupCost::total`，严格更低者胜；总成本精确相等时按以下链裁决——**prepared weight/bias 字节数更多者胜**（tie 意味着流量模型无差异，prepared 形态是 canonical 外提：常量每 worker 付一次、per-block 每 tile 付一次，k==1 恒等、k>1 严格更差）；若双方都已达「全部可 prepare 常量均已 prepare」且 prepared 字节相同，**schedule_budget 更大者胜**（组已定型时剩余容量没有保留价值，留最多 solver headroom；该规则只作用于确有可 prepare 常量的组，无常量组的平局仍走下一条）；然后 spatial-first 胜过 channel-first；成本、prepared 字节与 slicing order 都相同时保留先枚举候选，因此同一 order 的递增 `k` 稳定性不变。已访问的严格更低成本候选仍然胜出；完整搜索规则见 §5.2；全量 prepare 优先访问不构成提前停止条件。

## 4. Group 代价模型（六维度，访问事实 → 规则）

对候选 `(group, tile 策略, 各 op loop schedule decision)` 打一个标量代价。**每个维度是规则式公式，输入是「访问事实」**（哪个 tensor 是 DDR boundary / TCM scratch、tile 字节数、kernel FLOPs、halo over-produce 字节），不是 case-by-case 特判。

```
GroupCost = w_ddr·ddr_time + w_tcm·tcm_time + w_compute·compute_time
          + w_balance·imbalance + w_halo·halo_time + budget_penalty
```

| 维度 | 规则式公式 | 事实来源 |
|---|---|---|
| `ddr_time` | `system_total(read + write bytes) / ddr_bw_per_soc` | boundary + `SpeCallDecl::ddr_reads`；weight/bias/feature 由实际 placement、宏步长、tile 数决定 |
| `tcm_time` | `(setup_per_worker + tiles_per_worker·tile_traffic) / tcm_bw_per_core` | prepared 写入、loop-local scratch、组内 tensor read、Level-C producer write |
| `compute_time` | `tiles_per_worker·Σ(tile_compute_ops(op) / implementation_flops(op))` | conv/matmul 的真实 K/M/N 运算量；LN 的固定算法工作量；未声明族按输出元素回退 |
| `imbalance` | 已包含在 `tiles_per_worker` 的最慢 worker wall time，不再重复计税 | tile 数 |
| `halo_time` | halo 已进入物化 Level-C read/write 与 boundary window，不再单列重复计税 | `GroupWindowPlan` materialized / semantic-valid windows |
| `budget_penalty` | `fits ? 0 : +∞`（硬约束）；紧度 `headroom_frac` 可作软项 | `AnalyzeTempBuffers` |

- 权重 `w_ddr / w_tcm / w_compute / w_balance / w_halo` 与带宽常数进 `TargetCapabilities`（**恢复被 revert 的带宽字段**），规则式常量，不硬编码在 cluster pass 里。
- `budget_penalty` 是硬约束：`fits=false` 的策略直接剪枝，不进入打分（等价「塞不下必不融合」的旧语义，但提升到策略级）。

### Fixed normalization work

LayerNorm has no macro-loop search, but declares a fixed work ledger through
`DeclareLoopSchedule`. Its independent row count uses nominal extents plus the
materialized prefix halo, bounded by the logical domain; every axis of the
complete normalized suffix is never split or enlarged. C is the checked suffix
product. The estimate bounds tail tiles, rather than
pretending that allocation padding is additional active work.

Per element, the arithmetic proxy counts sum/square accumulation (three
operations), normalization and gamma (three), optional beta (one), and for
INT8, DQ subtract/multiply (two) plus Q multiply/clamp/clamp/zero-point add
(four). Row statistics contribute eight scalar operations. INT8 additionally
converts gamma and optional beta once per kernel call, charged as one operation
per affine element. Kernel call count is the product of materialized extents
in the prefix before the lowering's batched row axis (one call when the prefix
is empty). Finer tiles
therefore pay their repeated affine setup even when total row work is unchanged.
These counts use the existing target throughput assumption; other conversions, ordered reductions,
private workspace turnover and measured instruction latency are not calibrated
by this model. A cost change is not evidence of a measured speedup.

The feature ledger follows actual DDR/TCM residency, including escaping
in-group producers that remain DDR-backed. Floating LN reads the feature twice;
INT8 reads the external S8 feature once. Scheduled operand 0 replaces its
ordinary boundary traversal, so multiplying the declared traffic by group tile
count charges replicated reads for every rank. Affine and encoding parameters
retain their existing fallback accounting. The declared fixed INT8 scratch is
`LayernormQuantizeWorkspaceElements(C) * sizeof(_spe_fp16_)`, preserving the
same `6*C` capacity used by lowering without mistaking it for traffic volume.

For LN followed by MatMul, output-N partitioning can cause each worker to
normalize the same complete lhs. This remains a legal candidate; its repeated
work competes with row-partitioned fusion and materializing LN separately.
`FullOutputAxes` protects reduction completeness, not profitability.

## 5. BFS 拓扑区间融合搜索

保留两个确定性的 BFS 拓扑序，分别优化后比较总成本：

1. **Op BFS**：按原程序序选取一个零入度根，用局部 FIFO 处理它新解锁的后继，
   队列耗尽后才选择下一个根。后继按程序序入队，重复 operand 的依赖边去重；
   join 必须等所有前驱完成才能入队。这是原搜索序，始终保留。
2. **线性链 BFS**：仅在 `u` 有唯一后继且 `v` 有唯一前驱时把 `u -> v` 收入同一
   极大线性链；度数只统计当前候选 universe 内的去重依赖。链作为商图节点，
   去重跨链边，按链头原程序序逐根 FIFO 遍历后展开链内 Op。线性链收缩不引入环；
   分叉和汇合仍在商图中保留。展开序与 Op BFS 相同则不增加第二次搜索。

例如 `R -> A,B; A -> a; B -> b` 的 Op BFS 为 `R,A,B,a,b`，
线性链 BFS 为 `R,A,a,B,b`，后者使 `A,a` 与 `B,b` 都能进入完整评分。
链只是遍历单元，**不强制融合**；链内部仍逐 Op 检查硬切点与完整策略合法性。
候选内除首个 op 外，每个新增 op 必须与已有成员存在直接 producer–consumer 边；
共享外部输入、同层或拓扑序相邻都不构成连接。每个序单独对连通前缀连续区间做 DP：
`best[end] = min(best[begin] + score([begin,end)))`。每个区间内部仍联合搜索
外层 tile、prepare 容量及各 op 的 loop schedule。序内总成本相同时保留更早起点；
两个序的总成本相同时保留原 Op BFS。原候选集合及其最优成本不会被新遍历丢弃。

两个序的候选按**精确有序 Op 序列**去重，避免重复昂贵评分；不能仅按成员集合去重，
因为公共评分回调允许依赖输入顺序。保存 `order/begin/end` 与候选 ID，滚动哈希只定位
桶，桶内做精确比较解决碰撞；不保存所有候选的完整副本。区间数量与元数据空间均为
O(n²)，不是任意连通子集的指数搜索；回调与精确序列比较的耗时不包含在空间界内。
这是两个拓扑连续区间最优划分中的较优者，不混合两序的部分划分，也不声称是所有
DAG 分组方式的全局最优。只有选定获胜序之后才移动完整策略、loop/feature plan。

不能因为一次 append 暂时更贵、甚至当前候选不合法就终止该起点：加入后续
消费者会改变中间值的逃逸状态、DDR 流量、halo 与 scratch 生命周期。
例如两层 Conv/Swish 与 residual Add，在消费完整分支前可能暂时比拆开贵。
连通前缀断开或单调的语义硬切点终止区间枚举，TCM/坐标域/成本由各完整候选独立判断。
回溯后、物化前验证每个 op 恰好归属一个组、组内连通前缀成立以及所有跨组依赖
均朝前。评分器仍按原程序序建立生命周期与物化计划，不把 BFS 顺序当作存储生命周期。

- **硬约束只表达语义/ABI 合法性，不表达 profitability**：atomic、incompatible shared input frames、跨 worker 的 escaping-output 读取、实际边界切分域冲突仍切；相邻 op 不再要求相同 full extent，而是要求同一 worker/tile grid，随后用 `AnalyzeGroupWindows` 的 descriptor 映射和静态移动 frame 包含关系验证 consumer window 与 producer core。stride/layout 的 scale/shift 由 affine window 传播，224→112→56 这类正常尺度链可进入 cost 比较。需要 full feature 的 op 通过 `SpmdParallelInterface::RequiresBoundaryFeatureInput` 声明：permute（layout frame）和 SE（完整 GAP/FC）都在自身之前切组；这不等于 atomic，SE 仍可写 spatial tile，permute 也可作为组头与下游计算融合。搜索侧 feature-source 必须镜像 lowering 的逃逸规则：producer 在组内但结果外流（或为图输出）时是 DDR 而非 scratch。
- **External fan-in**: a predecessor in an earlier completed group may supply
  a DDR operand to a fused residual consumer. Topological group intervals
  preserve execution order. When multiple members consume one boundary value, search and materialization
  share `GroupWindowPlan.boundary_inputs`: cover the image-clipped read envelopes,
  including propagated consumer halo. Moving axes must retain identical
  affine scale, output-axis mapping and tile step. Untiled axes may have
  different full-read versus identity mappings. A Conv halo read and residual
  Add core read can therefore share an extract. Ownership, output escape and
  memory constraints still apply. Direct convolution can read
  producer scratch through the normalized image-clipped pack frame.
- **Multiple consumers and outputs**: a result may escape to a later group
  while remaining an input inside its producer group. It is still written
  directly to DDR. After halo convergence, `HasLocalBoundaryReads` propagates
  every consumer's widened output window and requires reads of escaping values
  to stay within the producer's owned tile on each tiled axis. This permits
  pointwise fan-out and windows over untiled axes, but rejects direct or
  transitive halo reads from another worker. No inter-worker synchronization
  is introduced. Materialization rewrites only external uses to dispatch
  results, preserving internal SSA edges. The same rule applies to every dtype.
- **Strategy-specific legality**: default-plan ownership and full-spatial-plane
  prefilters have been removed. Candidate plans themselves prove ownership
  and compatible boundary steps before costing; a rejected default slicing
  order must not hide another legal order or parallel loop size.

- **实际切分域合法性**（`HasCompatibleBoundaryTileDomain`）：每个候选 strategy 的 per-op plans 建立后，所有逃逸输出必须与实际 `group.outputs[0]` anchor 共享同一元素坐标域。按顺序比较实际 `tile_axes` 的轴索引、轴角色、完整 extent、nominal tile 和 tile count，同时比较 `parallel_grid`、`parallel_loop_size` 和总 tile count；两侧的实际切分轴集合必须完全一致。只比较实际切分轴，未切轴的完整尺寸可以不同，rank 必须相同，即使两侧均不切分；lowering 当前共享一个固定 rank 的输出坐标向量。此检查在 cost 计算之前拒绝不兼容 strategy；它取代全空间平面相等的提前剪枝，`VerifyGroupPlan` 冻结时复核相同不变式；内部 scratch 仍通过 affine/halo 传播。当前 lowering 没有独立边界输出坐标映射，因此不能把首个输出的 tile 原点与 extent 套给不同切分域。单 worker 的 `k > 1` 仍可能切分，不能按线程数豁免。

### 5.1 编译期重复计算与容量下界

区间评分共享的缓存仅存活于一次 `RunGroupCluster`，其间 op、target、线程数及
axis-role 表不变，不跨图或物化阶段复用。

搜索分三阶段执行，串行与并行采用相同的双序候选集合、代价比较和平局规则：

1. **串行枚举**两序的合法区间，在连通性断开或第一个硬切点处 break，得到候选 ID 行并做精确有序去重；
2. **并行打分**：按 resolved compile worker 数创建任务，每个任务持有一份 scorer，
   动态领取多条 `begin` 行并复用上述缓存；任务之间不共享可变缓存。保留每个区间的**完整** `FusionCandidateScore` 而不是
   只留 total，于是"被定价的策略"就是"被冻结的策略"；
3. **串行 DP + 冻结**：分别优化两序，严格较低成本才替换原序，最后只冻结获胜划分的完整 payload。

因此并行不改变任何决策：`plan_cache` / `budget_cache` / `prepare_cache` /
`schedule_cache` / `calibration_cache` 都是纯 memo（键完整）。每个 scorer 在自己的
多条行之间复用缓存，串行路径只有一份 scorer；所有结果仍写回固定区间槽位。
scorer factory 与候选评分的异常都归属该唯一候选首次出现的行，全部任务完成后
先按原 Op BFS 的最低 `begin`、再按线性链 BFS 的最低 `begin` 重抛，保证失败可复现。宿主侧 fan-out 由 `TileCompilerOption::compile_threads`
控制。

- prepare 缓存按 `(op, nominal tile shape)` 保存全容量候选集合及原有单调规则的
  最小开启容量。相同 tile 不再随每个融合区间重复二分并构造调度声明；
  `DerivePreparePlan` 仍是阈值的唯一定义，halo 和 feature 驻留不属于该函数输入。
- loop schedule 缓存按 `(op, nominal tile shape, feature source, prepare capacity,
  halo before, halo after)` 隔离。每份结果记录已求解的容量上界，以及该决策实际
  scratch footprint 所需的容量下界。在这个闭区间内可复用相同决策、traffic 和
  cost：减小容量只会删去其他候选，当前最优仍然可行，枚举顺序与平局规则不变。
  无可行解时，更小容量仍使用同一 fallback。超出已证明区间必须重新求解，
  不对预算取整、不用近似相等合并上下文。lookup 在 declaration 构造前执行；缓存
  normalized decision、traffic、逐 buffer 的 solved B、setup writes、原始 read operand
  slots 及必要的 feature plan，命中直接 replay，不保存完整 call IR。无声明的静态
  fallback 也缓存；halo、escaping 和全组 layout 不借用这个 op-level key。
- 单次共享输入检查中，每个 consumer 仅传播一次完整输入窗口列表，仿射输入映射
  也按 op 延迟计算并复用；各 operand 仍分别做图像裁剪和共享坐标框架验证。
- 在完整窗口分析前，按当前 tile plan 计算不可避免的 computed worker residents；
  仅此常驻集合已超过 TCM 就拒绝当前 tile，setup ledger 随后跨 prepare capacity 复用。
  可选 prepared weights 不作为否决所有 residency 分支的下界。
- 固定 tile 和 prepare 集合后，若 `prepared_A + computed_resident + intermediate_C`
  已大于 TCM，直接拒绝该策略，无需构造或求解 level B。此下界只裁剪当前策略，
  不终止更大融合区间或其他 tile/prepare 集合的搜索。
- 调度创建的普通 iterator 不应为符号识别反复编译正则。IR 变量仍按完整的
  `S[0-9]+` 名称判定 symbolic constant，直接扫描 ASCII 数字保持原有语义。

### 5.2 Complete spatial strategy search

Within each canonical tile strategy, visit full TCM prepare capacity first, then
all remaining thresholds in their original ascending order. Tile generation and
deduplication retain their canonical representatives. Exact-cost ties retain the
original strategy/capacity rank, independently of visit order.

Evaluate every distinct strategy in the shape-derived search space, even when
all weights and biases fit in a small fraction of TCM. Full constant residency
bounds neither intermediate halo storage nor kernel schedule cost: a smaller
outer tile can release intermediate storage and enable a cheaper inner schedule.
The former full-prepare early return could therefore reject profitable fusion.
Only the existing legality/capacity lower bounds reject candidates; plan and
schedule caches reuse equivalent work without changing the chosen minimum.

Compare Stage3 time and final grouping/schedules together with actual inference
performance. Reduced candidate counts alone do not establish inference quality.

## 6. parallel_loop_size 接线

- `OperationTilePlan` 加 `parallel_loop_size`（= `tile_count / parallel_grid`）。
- `ParallelDispatchOp` / `RunGroupCluster` 记录 k（由 `parallel_tile_sizes` 反推 `tile_count` 再除 `num_threads`）。
- lowering：`BucketLower` 把 `iter` 拆成 `dispatch_iter × k + inner(0..k-1)`，inner 是新增的 tile 内层循环；`BuildTileCoordinates` 的 `tile_id` 域从 `[0, num_threads)` 扩到 `[0, k·num_threads)`。

## 7. 与 storage / invocation / ctx 的关系（residency + headroom 注入）

- `prepare_capacity` 决定哪些 whole constant 进入 `kTcmPrepared`。逐算子的 `operation_schedule_budgets` 只供对应 tile-body loop solver 使用，标量 `schedule_budget` 保留统一 peak-C 基线和旧 IR 回放；把 solver 预算反过来判断 prepare 会把同一份常量扣两次。
- 逐算子预算复用统一 lifetime 分析的 live-C；prepared residents 保守预留。完整 uniform 候选先求解、计价，local 候选独立执行相同流程；两个方案都必须通过 unified per-buffer first-fit，避免局部 headroom 忽略物理碎片。
- 搜索枚举 `DerivePreparePlan` 发生翻转的全部 capacity 阈值；每个阈值下重新计算 `prepared_A`、level-B schedule、访问流量和总 cost，不含模型 pattern。
- `TcmCapacity()` 返回该算子的 stamped budget，缺少向量时回退标量 `schedule_budget`；显式零保持零，未指定才使用目标容量；`BucketLower` 以 stamped `prepare_capacity` 重放同一 prepare 集合。
- halo 成本和容量来自 `GroupWindowPlan`。`ProjectLegacyHalos` 仅给仍需 before/after 的预算与 schedule 接口提供兼容投影；`ComputeGroupHalo` 和 family 独立传播已删除。Static materialized capacity determines scratch allocation; active tails do not change physical strides.
- `OpTileInvocation` 保留原始参数与结果 slot。`TileStorageView` 承载自身逻辑 origin、实际 stride、完整 logical domain 和实际 available region；完整 worker grid 与实际输出 block 的 coverage proof 在发射前验证。ctx 只携带 target、冻结 schedule、预算与 prepare 生命周期事实。

## 8. 模块划分 + 落点清单

| 新模块 | 职责 |
|---|---|
| `spine_tile_strategy.{h,cc}` | Tile 策略枚举（切分优先级 + parallel_loop_size + 块对齐） |
| `spine_group_cost_model.{h,cc}` | 六维 Group 代价模型（访问事实 → 规则式公式，时间化） |
| `spine_fusion_search.{h,cc}` | Op/线性链双 BFS 连通区间动态规划，分组验证与完整候选评分 |
| `target_capabilities.{h,cc}` | 恢复带宽字段 + 代价权重常量 |
| `spine_operation_tile_plan.{h,cc}` | 加 `parallel_loop_size`；`DeriveNominalTiles` 改切分优先级 |
| `spine_group_cluster_pass.cc` | Phase 1 调用区间搜索；halo 与共享输入窗口统一推导 |
| `loop_schedule.{h,cc}` / `nn.cc` | 宏步长决策纯函数化，`LowerOp` 收外部 decision |
| `spmd_alloc_temp_buffers_pass.cc` | 连续累加 → interval（lifetime 复用） |
| `spine_group_lowering.cc` / `spine_op_lowering_impl.cc` | headroom 注入 + parallel_loop_size 内层循环接线 |

## 9. 边界与不覆盖

- 不引入外部 MILP solver；BFS 区间 DP + 有限策略搜索（含全量 prepare 局部早停）+ 内层精确调度是自足的结构式优化。
- 不碰 spine-kernel / call 内部；不做 polyhedral 变换。
- 硬约束（atomic / boundary-feature / tile-ownership / 块对齐）是正确性约束，永不被代价模型放宽。
- 带宽与权重是固定常量，不做 runtime 标定（后续可在 `BackendInfo` 扩展后回填）。
- E2E 以 `ResNetMidS2F16` 和 `ResNetHeadF16/F32` 覆盖跨 stride、direct→im2col、stem halo 与多线程策略一致性。

## DirectConv 的驻留与计算代价

DirectConv 和 im2col/Depthwise 一样，内部非逃逸 feature 以 `kTcmScratch`
传入声明，避免将组内读取误计为 DDR。带 H halo 的 DirectConv 使用非负循环
ordinal 加 `window_start` 计算物理起点，H 宏步长仍可大于 1；尾部 extent 按
ordinal 计算，不能用已经偏移的起点再次扣除 halo。

Unprepared DirectConv offers complete staged-RHS and DDR-RHS schedule
alternatives through the existing candidate solver. Both suppress the same
modeled boundary reads and count actual H/W/N RHS microblock visits. Prepared
eligibility and its Level-A costs remain an outer prepare-capacity choice.
The winner freezes local RHS residency together with materialization geometry.

`TargetCapabilities::ComputeFlopsPerSecond` 按实现族选择计算速率，内层 solver
和外层 group cost 使用同一结果。IME2 INT8 矩阵算子估计为每核 600 GOP/s，
FP16 矩阵为 400 GFLOP/s，FP32 与其他实现保留 20 GOP/s 通用回退值。
这些是 K3 有效计算速率校准值，不是硬件峰值声明。矩阵速率仅用于
`conv2d_direct`、`conv2d_im2col_mmt4d`、`matmul_mmt4d_constant`
的 signed INT8 / FP16 输入且目标具备 IME2；其他 dtype、非矩阵算子和
无 IME2 目标不借用矩阵吞吐率。pack 和 epilogue 的搬运仍走独立流量账本。
已声明 kernel 将运算量先换算为秒，未声明算子继续按回退速率计费。
更大融合仍需权衡 halo 重算与驻留，不强制把所有合法相邻算子放进同一组。
