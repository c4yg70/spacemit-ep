# 融合与分块策略搜索及分组代价模型

> 本文记录已实现的规则评分、分块策略与调度回放接口。
> 请先阅读 `tcm_budget_fusion_schedule.md`，了解 GroupCost 双层搜索、按带宽折算时间、注入剩余可用容量及按生命周期复用存储的方式。
>
> 开始编码前请查阅以下权威源码，逐项核对实现，不要凭印象判断。
> - 聚类逻辑见 `src/paddle/cinn/hlir/dialect/operator/transforms/spine_group_cluster_pass.cc`（`RunGroupCluster`）
> - 分块计划见 `src/paddle/cinn/hlir/framework/spine_operation_tile_plan.{h,cc}`（`BuildOperationTilePlan` / `DeriveNominalTiles`）
> - 窗口与访问规则见 `src/paddle/cinn/hlir/framework/spine_group_window_plan.{h,cc}`（`AnalyzeGroupWindows`）及 `SpmdParallelInterface::DescribeTileAccess`
> - 预算分析见 `src/paddle/cinn/hlir/framework/spmd_temp_buffer_analysis.{h,cc}`（`AnalyzeTempBuffers`）
> - 循环调度代价模型见 `src/paddle/cinn/hlir/spe/loop_schedule.{h,cc}`（`SolveLoopScheduleScored` / `TrafficOfOrder`）
> - 轴角色见 `src/paddle/fluid_meta/pir/dialect/operator/interface/axis_role.h`（`AxisRole`）、`axis_role_analysis.cc`

## 共享窗口与冻结计划

确定候选的标称分块、工作线程网格和对齐方式后，`AnalyzeGroupWindows` 一次生成物化容量、输入读取包络及所属域证明。
候选代价评估、C 级预算、输入提取及运行时临时存储分配使用同一组数据。调度声明器的旧版 halo 参数只从该计划投影得到。
非法候选仅通过带类型的 `WindowPlanRejection` 拒绝。元数据或接口错误不能视作另一种合法策略。
静态坐标框架和端点证明无需逐个枚举分块，完整的 `Verify()` 仅用于诊断。

原子算子构成硬切点，从候选阶段起即使用 `grid=1, k=1`，与冻结后的物化规则一致。这里有一处已知的估值差异。
原子组的整窗存储复制可能在 lowering 中按行分给全部工作线程，详见 `op_strategy.md` 的复制一节。
因此，按单个工作线程处理完整域会**高估**该复制的代价，当前代价模型尚未计入这一区别。
旧实现曾在候选阶段按多个工作线程的标称分块估值，到物化时才改用完整域，这一差异已修复。原子组仍只含单个算子，实际执行方式及其硬切边界不变，代价按单个工作线程处理完整域计算。
需要读取全部数据的操作数不应按实际并不存在的多个分块重复计入整份输入的开销。外层 DP 仍以 `double` 累加前缀代价并严格比较。
修正前缀后，后续理论上同价的融合候选可能从相差一个浮点 ULP 变为完全相等，进而改变后续分组。
此类拓扑变化应单独核对代价来源和候选回放，不能宣称与旧计划完全等价，也不能通过虚构多分块费用或修改比较用的 epsilon 恢复原先的选择。
非原子组保留已有的标称覆盖范围、切分顺序、对齐和调度决策。计划冻结后只能回放，不能用逻辑 PIR 类型替代物理容量或重新选择策略。

## 1. 当前实现

| 项 | 状态 |
|---|---|
| `AxisRole` 标注（kBatch/kSpatial/kChannel/kReduce/kSingleton），`DeriveNominalTiles` 按角色切分批量、空间和通道轴 | ✅ 已实现。搜索同时比较空间优先与通道优先两种顺序，不切分归约轴和单例轴 |
| `OperationTilePlan` / `BuildTileCoordinates/Origins/ActualTileExtents` / `BuildNominalTileShape` | ✅ 已实现 |
| `SpmdParallelInterface::DescribeTileAccess`（逻辑读取约定） | ✅ 已实现。预算通过唯一的兼容入口 `PropagateInputTiles` 投影，各算子族不另设反推公式 |
| `AnalyzeTempBuffers`（A/B/C 三级统一按生命周期以首次适配法复用空间，并提供 `schedule_available`） | ✅ 已实现。`BuildGroupScratchIntervals` 统一构造区间，`EvaluateUnifiedFootprint` 按求解器的 B 级结果重新运行同一模拟，聚类评分与分配变换共用一个模拟器 |
| `SolveLoopScheduleScored` 和 `TrafficOfOrder`（每个算子的宏步长及块顺序代价模型） | ✅ 已实现。分别统计 DDR、TCM、变换和计算代价。搜索根据当前算子的 live-C 或统一的 peak-C 方案扣除所有常驻数据，再通过 `external_loop_schedule` 回传和回放决策 |
| 将带宽参数纳入 `TargetCapabilities`（DDR/TCM 的 bytes_per_sec 和代价权重） | ✅ 已实现。按 `spacemit-k3` / `spacemit-k1` / `spacemit-k3-x100` 从 `src/core/target_hardware_profile.h` 填充 |
| 注入驻留方案与可用容量 | ✅ 已实现。`prepare_capacity` 独立选择 A 级集合，`operation_schedule_budgets[i] = tcm − resident_A − live_C[i]` 只约束 B 级，同时保留统一的 peak-C 预算候选。预算和准备集合均写入派发算子，由 lowering 原样回放 |
| 按生命周期复用（`SpmdAllocTempBuffersPass` 从连续累加改为按区间分配） | ✅ 已实现。WalkOps 穿过派发层循环（worker/tile_inner）继续向内遍历，用分块保护条件 IfThenElse 的结构判定算子边界，不依赖循环变量名。准备阶段的 memcpy 和 barrier 各占独立的算子序号 |
| 将宏步长决策提取为纯函数（抽出 `DeclareXxxSchedule`，由 `LowerOp` 接收外部决策） | ✅ 已实现。通过共享入口 `framework::DeclareLoopSchedule` 调用，借助 `external_loop_schedule` 回传 |
| 负载不均和 halo 的计量 | ✅ 已将最慢工作线程的分块数直接计入 TCM 和计算耗时，不再单独重复计入负载不均和 halo 的代价 |
| DDR/TCM 访问统计 | ✅ 已实现。分别统计边界激活和输出、调度中的权重及偏置和特征读取、准备阶段 DDR → TCM 的传输，以及组内 TCM 生产者与使用方的读取。未求解时采用的默认方案也保留流量统计 |
| 融合搜索（BFS 拓扑区间） | ✅ 按硬切点分段，用动态规划比较完整区间的总代价。局部追加失败时不提前剪枝，复用各算子的计划缓存 |
| 评分基准 | ✅ 搜索空间和 tile_count 以**组输出的生产者**为基准，与 3a 中 parallel_tile_sizes 的取法一致，不再取 `candidate.front()` |
| `TileStorageView` 和 `OpTileInvocation` | ✅ 已实现。存储的原点、步幅和可用范围与输出的迭代域、定义域和所属域分开表示。准备操作的目标按算子和原操作数槽位绑定，lowering 无需按名称重新查找 |
| SPMD 接口缺失时显式报错 | ✅ 已实现。若 `GetSpmdParallelInterface` 或 `GetSpmdTempBufferInterface` 未注册，直接抛错。恒等语义（单射、零预算）必须通过**显式注册**获得。注册表逐一列出逐元素算子，不再静默回退，避免将涉及感受野或 Gather 的算子误当作恒等传播 |
| TileCompiler 能力覆盖 | ✅ 已实现。后端能力检查只接受具有可执行导入、特化和 lowering 路径的算子。包含 QDQ 的代表性前端及端到端用例验证了这些路径的集成，`TileCompilerOpTest.BackendClaimsEveryRetainedOperator` 断言后端仍接收所有保留的算子 |
| 搜索所用的轴角色信息 | ✅ 已实现。`RunGroupCluster` 直接读取 `RunAxisRoleAnalysis` 的程序级表，与 lowering 共用同一份信息。若基准算子缺少表项，则立即报错。已删除原先逐算子调用 `AxisRoleInterface` 并对未知基准算子静默回退为全 kSpatial 的逻辑，逐元素或 Reshape 基准算子不再将批量轴和通道轴误当作可切分的空间轴 |
| 轴角色的双向求解 | ✅ 已实现。`RunAxisRoleAnalysis` 通过**前向与反向传播求不动点**，不能只做一次前向遍历。具有固定签名的算子（卷积、池化、常量权重 MatMul）自行确定角色。运行时 MatMul 从左操作数的 M 和右操作数的 N 两个自由轴继承角色，前导维度按矩阵批量处理，反向求解不猜测被收缩的 K 轴角色。视图和逐元素算子将算子与操作数之间的关系表示为约束，任一端先确定角色即可用于求解。若 Reshape 折叠后混合了多种角色（例如将注意力头合并回特征），则**先等待使用方给出角色**，例如残差 Add 或投影 MatMul。若仍无法确定，再附上折叠细节报错。角色列表必须与结果各轴一一对应，否则所有按轴索引的规则都可能越界读取 |
| NC 分块的唯一决策点 | ✅ 已实现。特化阶段将 nb 写入算子属性，深度卷积固定 `kDepthwiseNb=32`，池化的 RVV 形状覆写为 `tile.nb=32`，卷积族由 `DecideInnerTileNC` 根据 VLEN 和数据类型选择。声明器（`DeclareDwConvSchedule`）和 lowering（`LowerDwConv`）只**读取和校验** `dw.nb()`。lowering 根据 v2 kernel 实例化范围校验 nb=32，超出范围即报错 |
| 不可变的 GroupPlan | ✅ 已实现。固定流程为 **AnalysisFacts → Search → GroupPlan（冻结）→ Verify → PIR 物化 → lowering 回放**。搜索收敛后，将程序顺序排列的算子、分块计划、循环调度、特征计划、策略标量和边界输出一次性冻结到 `GroupPlan`。在构建任何 PIR 之前，`VerifyGroupPlan` 检查结构不变量，包括组非空、输出生产者有计划、原子组只有单个算子、决策键属于组内。物化对这一结构**只读**。依赖五个并行结构的旧做法已删除，包括按索引访问的原始组表、逐算子的旁路映射，以及物化期间重建计划。边界**输入**不冻结，因为前序组的物化会重连值，须在物化时从当前操作数推导。边界输出可以冻结，因为仅重连使用位置，defining_op 和类型都保持稳定 |

结合 `tcm_budget_fusion_schedule.md` 中的预算约束，搜索采用以下三项策略。
1. 采用 **BFS 遍历**，取代贪心搜索与局部扰动的组合。
2. **切分顺序由代价决定**。批量轴始终优先，随后同时枚举空间轴 → 通道轴和通道轴 → 空间轴两种顺序。
3. **按代价选择 parallel_loop_size**。原子组固定 k=1，普通组可为每个工作线程分配多个分块（tile_count = k × num_threads）。

## 2. 三层规则决策

```
轴角色标注（一次） ──► Tile 策略枚举（外层） ──► Group 代价打分（外层）
                              │                        ▲
                              ▼                        │
                        loop schedule（内层：宏步长 + block order，SolveLoopSchedule）
```

- **外层**选择融合边界及分块策略（切分方式和 parallel_loop_size），并用分组代价模型评分。
- **内层**根据给定的分块策略，为各算子调用 `SolveLoopSchedule` 选择宏步长和块顺序，再将内存占用结果反馈到外层，用于检查 TCM 预算和计算 tcm_time。
- 内外层通过 `tcm_budget_fusion_schedule.md` 中的**不动点迭代**相互反馈（宏步长 ↑ → B 级占用 ↑ → 剩余容量 ↓ → 宏步长 ↓，单调有界保证收敛）。

## 3. 分块策略枚举（批量轴优先，空间与通道轴按两种顺序切分）

打包矩阵的列对齐是一项独立于逻辑轴角色的坐标约束。对于两种 mmt4d 形式，`OperationAxisAlignments` 均将输出 N 轴的对齐量设为 `nb`。
`TileStrategySearchSpace::axis_alignments` 通过计算带溢出检查的最小公倍数，将这些约束与基于角色的对齐要求合并。
枚举基准算子策略和物化每个算子的计划时调用同一个辅助函数。冻结的算子计划记录最终标称分块，运行时原样回放，不重新计算对齐量。
运行时矩阵的 `nb` 不再计入组的通道对齐要求。成对打分时 N 轴表示位置，特征投影时 N 轴才表示通道。

### 3.1 切分优先级规则

```
spatial_first = { kBatch: 0, kSpatial: 1, kChannel: 2 }
channel_first = { kBatch: 0, kChannel: 1, kSpatial: 2 }
```

- **只切分长度大于 1 的轴**。kReduce 和 kSingleton 永不切分，因为归约轴需整轴读取，单例轴是长度为 1 的广播维度。
- 按优先级数值从小到大分配分块预算。先给高优先级轴分配分块，将其切到长度为 1 后再轮到低优先级轴，预算用尽即停止。
- **优先切分批量轴**的依据是卷积与池化的感受野不跨 N 轴，因此切分 N 轴时**没有 halo**，无需重算或额外生成输出。它是唯一能以零代价均衡负载的切分维度。
  此前不切分 kBatch 是为了保守地保证正确性。现在代价模型根据无 halo 这一访问特性推导切分方式，不再固定禁止切分。
- 空间优先策略将特征平面分给各工作线程，但通道数多时每个线程可能重复读取大量常量。通道优先策略让各线程读取互不重叠的输出通道权重块，但每个通道条带都会重新遍历所需特征。
  两者只按 DDR、TCM 和计算代价比较，不使用 H/W/C 阈值。
- 角色相同的轴保留原始顺序。若两种策略生成相同的标称分块，则去重，平局时保留规范的空间优先策略。

### 3.2 parallel_loop_size

- `tile_count = k × num_threads`，`k = parallel_loop_size ∈ [1, max_k]`。
  非原子组以目标平台的上限为起点。若有可切分的空间轴，还要把上限扩大到至少能将首个可切分空间轴按每块一个元素划分。切分结果按分块形状去重。
- `k > 1` 时，每个工作线程负责 k 个分块，lowering 中使用 `iter = dispatch_iter × k + inner(0..k-1)`。
- 增大 `k` 会细化分块，使负载更均衡，并可能改善 DDR/TCM 局部性。不过，空间切分越细，因 halo 而额外生成的输出比例越高，重算也越多。
  分组代价模型据此权衡选择 `k`，不将其硬编码为 1。

### 3.3 块对齐

- N/通道轴的 nominal_tile 必须对齐 `nb`，M/空间块轴对齐 `mb`。
  这是正确性约束，因为 mmt4d 按 n_start/nb 选择块，不将对齐要求纳入代价比较。
- 组内所有带 `nb` 的算子取 `lcm(nb...)` 作为共同的通道对齐量。通用尾处理的基准算子和算法生产者必须使用相同的通道网格。
  对齐量和切分顺序共同组成计划缓存键，并冻结到 `GroupPlan`，物化阶段只能回放，不可重新选择。

### 3.4 枚举空间

- 每个 `k` 都枚举空间优先和通道优先两种主策略，按实际分块形状去重。枚举空间为 O(2 × max_k × num_axes)，可穷举评分。
- 若两种策略生成相同的分块形状，去重时保留先枚举的规范空间优先策略。对于实际参与评分的不同形状，按确定的字典序选择待冻结的候选项。
  先比较 `GroupCost::total`，代价严格较低者胜。总代价完全相等时，**优先选择已准备权重和偏置字节数较多的方案**。
  平局表示流量模型无法区分两者，此时采用将常量提前准备的规范形式。
  每个工作线程只需为常量付费一次，逐块处理则在每个分块付费一次，k==1 时两者相同，k>1 时逐块处理代价严格更高。
  若两者已准备的常量都覆盖全部可准备常量，且准备字节数相同，则**优先选择 schedule_budget 更大的方案**。
  组已确定后无需继续保留剩余容量，应让求解器尽量使用。这条规则只适用于确有可准备常量的组，无常量组平局时直接应用下一条规则。随后优先选择空间优先策略。
  若代价、已准备字节数和切分顺序均相同，则保留先枚举的候选项，保证同一顺序下的 `k` 递增枚举仍然稳定。已访问的候选项若代价严格更低，仍会胜出。
  完整搜索规则见 §5.2。优先访问全量准备方案不构成提前停止条件。

## 4. 分组代价模型（从访问特性推导六个维度的规则）

为每个候选 `(group, tile 策略, 各 op loop schedule decision)` 计算一个标量代价。
**每个维度都根据实际访问信息套用统一公式**，包括张量属于 DDR 边界还是 TCM 临时存储、分块字节数、kernel FLOPs 和因 halo 额外产生的字节数，无需逐例特判。

```
GroupCost = w_ddr·ddr_time + w_tcm·tcm_time + w_compute·compute_time
          + w_balance·imbalance + w_halo·halo_time + budget_penalty
```

| 维度 | 计算规则 | 数据来源 |
|---|---|---|
| `ddr_time` | `system_total(read + write bytes) / ddr_bw_per_soc` | 边界和 `SpeCallDecl::ddr_reads`。权重、偏置及特征的读取由实际存放位置、宏步长和分块数决定 |
| `tcm_time` | `(setup_per_worker + tiles_per_worker·tile_traffic) / tcm_bw_per_core` | 已准备数据的写入、循环内局部临时存储、组内张量读取和 C 级生产者写入 |
| `compute_time` | `tiles_per_worker·Σ(tile_compute_ops(op) / implementation_flops(op))` | 卷积和 MatMul 的实际 K/M/N 运算量、LN 的固定算法工作量。未声明的算子族按输出元素数估算 |
| `imbalance` | 已计入 `tiles_per_worker` 对应的最慢工作线程耗时，不重复计算 | 分块数 |
| `halo_time` | halo 已计入物化后的 C 级读写和边界窗口，不再单独计算 | `GroupWindowPlan` 中的物化窗口和语义有效窗口 |
| `budget_penalty` | `fits ? 0 : +∞`（硬约束）。可将余量比例 `headroom_frac` 用作软约束 | `AnalyzeTempBuffers` |

- 权重 `w_ddr / w_tcm / w_compute / w_balance / w_halo` 和带宽常量放在 `TargetCapabilities` 中（**恢复此前回退的带宽字段**），作为统一规则的常量，不硬编码在聚类变换中。
- `budget_penalty` 属于硬约束。若 `fits=false`，直接剪除该策略，不参与评分。这将原有的容量不足就不能融合的规则应用到策略层。

### 归一化的固定工作量

LayerNorm 不搜索宏循环，而是通过 `DeclareLoopSchedule` 声明固定工作量。独立行数按标称长度加上物化的前缀 halo 计算，并限制在逻辑域内。
完整归一化后缀的各轴均不得切分或扩大。C 是经校验的后缀维度乘积。估算会限制尾块的有效范围，不把分配时的填充算作额外的实际工作量。

估算每个元素的算术工作量时，求和与平方累加计三次操作，归一化及乘 gamma 计三次，可选的加 beta 计一次。
对于 INT8，另计 DQ 的减法和乘法两次，以及 Q 的乘法、两次裁剪和加零点共四次。每行的统计量计算计八次标量操作。
INT8 每次调用 kernel 还要转换一次 gamma 和可选的 beta，每个仿射参数元素计一次操作。
kernel 调用次数等于 lowering 中批处理行轴之前的前缀各维物化长度之积，前缀为空时调用一次。
因此，即使行计算总量不变，较细的分块仍会产生重复准备仿射参数的开销。这些计数沿用现有目标吞吐率假设，模型没有校准其他类型转换、有序归约、私有工作区周转以及实测指令延迟。
代价变化本身不能证明实际加速。

特征访问按实际的 DDR/TCM 驻留情况统计，包括结果流出组外、仍使用 DDR 存储的组内生产者。浮点 LN 读取特征两次，INT8 只读取一次外部 S8 特征。
对第 0 号操作数，调度中已统计的读取替代常规边界遍历，因此无论秩是多少，将声明的流量乘以组分块数即可计入重复读取。仿射和编码参数仍沿用原有的回退统计方式。
INT8 声明的固定临时空间为 `LayernormQuantizeWorkspaceElements(C) * sizeof(_spe_fp16_)`，与 lowering 使用的 `6*C` 容量一致，不将其误计为流量。

当 LN 后接 MatMul 时，沿输出 N 轴切分可能导致每个工作线程都对同一个完整左操作数做归一化。
这仍是合法候选，其重复计算代价要与按行切分的融合方案及单独物化 LN 的方案比较。`FullOutputAxes` 只保证归约完整性，不保证收益。

## 5. BFS 拓扑区间融合搜索

保留两种确定性的 BFS 拓扑序，分别优化后再比较总代价。

1. **算子 BFS** 按原程序顺序选取一个零入度根节点，用局部 FIFO 队列处理它新解锁的后继，队列清空后才选择下一个根节点。
   后继按程序顺序入队，重复操作数的依赖边去重。汇合节点必须等所有前驱完成才能入队。始终保留这一原有搜索顺序。
2. **线性链 BFS** 仅在 `u` 有唯一后继且 `v` 有唯一前驱时，将 `u -> v` 纳入同一条极大线性链。度数只统计当前候选集合内去重后的依赖。
   以链为商图节点，去重跨链边，按链头在原程序中的顺序逐根进行 FIFO 遍历，随后展开链内算子。线性链收缩不会引入环，商图中仍保留分叉与汇合。
   展开后的顺序与算子 BFS 相同时，无需第二次搜索。

例如，`R -> A,B; A -> a; B -> b` 的算子 BFS 顺序为 `R,A,B,a,b`，线性链 BFS 顺序为 `R,A,a,B,b`，后者使 `A,a` 和 `B,b` 都能进入完整评分。
链只作为遍历单元，**不强制融合**。链内仍逐个算子检查硬切点和完整策略的合法性。候选内除首个算子外，每个新增算子必须通过直接的生产者与使用方依赖边连接已有成员。
共享外部输入、位于同一层或拓扑序相邻都不构成连接。
每种顺序单独对前缀连通的连续区间做动态规划，递推式为 `best[end] = min(best[begin] + score([begin,end)))`。
每个区间内部仍联合搜索外层分块、准备容量及各算子的循环调度。同一顺序内总代价相等时保留起点更早的方案。两种顺序的总代价相等时保留原算子 BFS。
新遍历不会丢弃原候选集合及其最优代价。

两种顺序的候选按**完全一致的有序算子序列**去重，避免重复执行开销较高的评分。由于公共评分回调允许依赖输入顺序，不能只按成员集合去重。
仅保存 `order/begin/end` 与候选 ID，不保存所有候选的完整副本。滚动哈希只用于定位桶，桶内通过精确比较处理冲突。
区间数量与元数据空间均为 O(n²)，无需对任意连通子集做指数级搜索。回调和精确序列比较的耗时不计入该空间界限。
最终选择两种拓扑连续区间最优划分中较好的一种，不混合两种顺序的局部划分，也不保证在所有 DAG 分组方式中全局最优。只有选定获胜顺序后才移动完整策略、循环计划和特征计划。

不能因为一次追加后代价暂时增加，甚至当前候选不合法，就终止从该起点开始的搜索。加入后续使用方会改变中间值的逃逸状态、DDR 流量、halo 及临时存储的生命周期。
例如，两层 Conv/Swish 与残差 Add 在完整分支尚未纳入时，代价可能暂时比拆开执行更高。当前缀不再连通或遇到具有单调性的语义硬切点时，才终止区间枚举。
每个完整候选独立检查 TCM、坐标域和代价。回溯后、物化前验证每个算子恰好归属一个组，组内各前缀均连通，且所有跨组依赖都指向前方。
评分器仍按原程序顺序建立生命周期和物化计划，不依据 BFS 顺序判断存储生命周期。

- **硬约束只规定语义和 ABI 合法性，不衡量收益**。原子算子、共享输入坐标框架不兼容、跨工作线程读取逃逸输出、实际边界切分域冲突时仍须切组。
  相邻算子的完整维度可不同，但必须使用同一工作线程和分块网格。
  随后根据 `AnalyzeGroupWindows` 的描述符映射及移动坐标框架的静态包含关系，检查使用方窗口与生产者核心区域。
  仿射窗口传播步幅及布局的缩放和偏移，因此 224→112→56 这类常见尺度链可以参与代价比较。
  需要完整特征的算子通过 `SpmdParallelInterface::RequiresBoundaryFeatureInput` 声明要求。
  Permute（布局坐标框架）和 SE（完整 GAP/FC）均在自身之前切组，但不属于原子算子。SE 仍可写入空间分块，Permute 也可作为组首与下游计算融合。
  搜索时选择特征来源必须遵循 lowering 的逃逸规则。若生产者在组内但结果流向组外或作为图输出，则数据来自 DDR，而非临时存储。
- **外部输入汇合**。已在前序组完成的前驱可以向融合后的残差使用方提供 DDR 操作数。按拓扑顺序划分的组区间保证执行顺序。
  当多个成员使用同一边界值时，搜索和物化共用 `GroupWindowPlan.boundary_inputs`，覆盖裁剪到图像范围内的各读取包络，包括由使用方传播而来的 halo。
  移动轴必须保持相同的仿射缩放、输出轴映射和分块步长。未切分的轴可以分别使用整轴读取和恒等映射。
  因此，卷积的 halo 读取和残差 Add 的核心区域读取可以共用一次提取。归属、输出逃逸和内存约束仍适用。
  直接卷积可以通过经规范化且裁剪至图像范围的打包坐标框架读取生产者的临时存储。
- **多个使用方和输出**。结果可以在流向后续组的同时作为生产者所在组的内部输入，此时仍直接写入 DDR。
  halo 收敛后，`HasLocalBoundaryReads` 传播每个使用方已扩大的输出窗口，要求对逃逸值的读取在每个分块轴上都落在生产者所属的分块内。
  这允许逐点结果分发到多个使用方，也允许在未分块轴上开窗，但禁止直接或间接读取其他工作线程的 halo。不会引入线程间同步。
  物化时只将外部使用位置重连到派发结果，保留内部 SSA 边。所有数据类型都遵循相同规则。
- **按策略检查合法性**。已移除基于默认计划归属和完整空间平面的预筛选。每个候选计划在计价前自行证明归属和边界步长兼容。
  默认切分顺序被拒绝时，仍须检查其他可能合法的顺序或并行循环大小。

- **实际切分域的合法性**由 `HasCompatibleBoundaryTileDomain` 检查。
  为每个候选策略建立逐算子计划后，所有逃逸输出都必须与实际的基准输出 `group.outputs[0]` 共用同一元素坐标域。
  按顺序比较实际 `tile_axes` 中的轴索引、轴角色、完整长度、标称分块及分块数，同时比较 `parallel_grid`、`parallel_loop_size` 和总分块数。
  两侧实际切分的轴集合必须完全一致。只有实际切分的轴需要比较，未切分轴的完整长度可以不同。
  即使两侧都不切分，秩也必须相同，因为当前 lowering 共用一个固定秩的输出坐标向量。该检查在计算代价前拒绝不兼容的策略，取代要求完整空间平面相等的提前剪枝。
  `VerifyGroupPlan` 冻结时复核同一不变量，内部临时存储仍通过仿射映射和 halo 传播。
  当前 lowering 没有独立的边界输出坐标映射，不能将首个输出的分块原点与长度套用于其他切分域。单个工作线程在 `k > 1` 时仍可能切分，不能按线程数豁免检查。

### 5.1 编译期重复计算与容量下界

区间评分共享的缓存只在一次 `RunGroupCluster` 调用中有效，期间算子、目标、线程数及轴角色表均不变。缓存不跨图或物化阶段复用。

搜索分为三个阶段，串行与并行执行使用相同的双序候选集合、代价比较及平局规则。

1. **串行枚举**两种顺序中的合法区间，在连通性断开或遇到首个硬切点时停止，得到各行候选 ID，按精确有序序列去重。
2. **并行评分**时，按已确定的编译工作线程数创建任务。每个任务持有一个评分器，动态领取多条 `begin` 行，并复用上述缓存。任务间不共享可变缓存。
   保留每个区间的**完整** `FusionCandidateScore`，包括总代价和策略详情，保证评分和冻结使用同一策略。
3. **串行动态规划与冻结**阶段分别优化两种顺序，只有代价严格更低时才替换原顺序，最后只冻结获胜划分的完整数据。

并行执行不改变任何决策。
`plan_cache`、`budget_cache`、`prepare_cache`、`schedule_cache`、`calibration_cache` 都使用完整的键，仅缓存计算结果。
每个评分器在自己处理的多行之间复用缓存，串行路径只有一个评分器。所有结果仍写回固定的区间槽位。创建评分器和评估候选时出现的异常，都归属去重后该候选首次出现的行。
全部任务完成后，先按原算子 BFS 中最低的 `begin`，再按线性链 BFS 中最低的 `begin` 重新抛出异常，使失败可复现。
主机端并行度由 `TileCompilerOption::compile_threads` 控制。

- 准备缓存按 `(op, nominal tile shape)` 保存全容量下的候选集合及原有单调规则下的最小启用容量。
  对相同分块，无需为每个融合区间重复二分查找并构造调度声明。阈值仍只由 `DerivePreparePlan` 定义，halo 和特征驻留均不属于该函数的输入。
- 循环调度缓存按 `(op, nominal tile shape, feature source, prepare capacity, halo before, halo after)` 隔离。
  每份结果都记录已求解的容量上界，以及该决策的实际临时存储占用所要求的容量下界。在此闭区间内可以复用同一决策、流量和代价。
  缩小容量只会排除其他候选，当前最优方案仍然可行，枚举顺序和平局规则不变。若无可行解，更小的容量仍使用同一回退方案。
  超出已证明的区间必须重新求解，不对预算取整，也不以近似相等为由合并上下文。构造声明前先查询缓存。
  缓存保存规范化后的决策、流量、各缓冲区求解后的 B 级占用、准备阶段写入、原始读取操作数槽位及必要的特征计划。命中后直接回放，不保存完整的调用 IR。
  未声明调度时的静态回退方案也会缓存。halo、逃逸情况和整组布局不借用这一算子级缓存键。
- 单次共享输入检查中，每个使用方只传播一次完整输入窗口列表。仿射输入映射也按算子延迟计算并复用，但每个操作数仍须分别做图像裁剪和共享坐标框架验证。
- 在完整窗口分析前，根据当前分块计划计算工作线程必须通过计算生成的常驻数据。若仅这部分常驻数据就已超出 TCM，则拒绝当前分块。
  后续在不同准备容量之间复用准备阶段的统计数据。不把可选的预备权重计入否决全部驻留分支的容量下界。
- 固定分块和准备集合后，若 `prepared_A + computed_resident + intermediate_C` 已大于 TCM，直接拒绝该策略，无需构造或求解 B 级调度。
  该下界只剪除当前策略，不终止对更大融合区间或其他分块及准备集合的搜索。
- 识别符号时，不应为调度创建的普通迭代器反复编译正则表达式。IR 变量仍按完整的 `S[0-9]+` 名称判断是否为符号常量，直接扫描 ASCII 数字即可保持原有语义。

### 5.2 完整的空间分块策略搜索

对每种规范分块策略，先尝试将全部 TCM 容量用于准备，再按原有升序遍历其余阈值。生成分块和去重时保留规范代表。
代价完全相同时沿用原始的策略与容量顺序，不受实际访问顺序影响。

即使全部权重和偏置只占用少量 TCM，也要评估由形状推导出的搜索空间内每种不同策略。全部常量驻留既不能约束中间 halo 的存储量，也不能约束 kernel 调度代价。
缩小外层分块可以释放中间存储，使内层能选用代价更低的调度。因此，过去在全量准备方案成功后提前返回，可能会排除有收益的融合。仅使用既有的合法性检查和容量下界拒绝候选。
计划与调度缓存可复用等价的工作，不改变最终选出的最小值。

应将 Stage3 耗时、最终分组和调度与实际推理性能一起比较。仅候选数量减少，不能证明推理效果改善。

## 6. parallel_loop_size 的传递与使用

- `OperationTilePlan` 增加 `parallel_loop_size`，其值等于 `tile_count / parallel_grid`。
- `ParallelDispatchOp` 和 `RunGroupCluster` 记录 k。
  先由 `parallel_tile_sizes` 反推 `tile_count`，再除以 `num_threads`。
- lowering 时，`BucketLower` 将 `iter` 拆为 `dispatch_iter × k + inner(0..k-1)`，其中 inner 是新增的分块内层循环。
  `BuildTileCoordinates` 的 `tile_id` 范围从 `[0, num_threads)` 扩大到 `[0, k·num_threads)`。

## 7. 驻留方案及剩余容量与存储、调用和上下文的关系

- `prepare_capacity` 决定哪些完整常量进入 `kTcmPrepared`。
  逐算子的 `operation_schedule_budgets` 只供对应的分块循环求解器使用，标量 `schedule_budget` 保留统一的 peak-C 基线并支持回放旧 IR。
  若反过来用求解器的预算决定准备集合，就会对同一份常量扣减两次容量。
- 逐算子预算复用统一生命周期分析得到的 live-C，对已准备的常驻数据保守预留。先完整求解并评估统一预算候选，再对局部预算候选独立执行相同流程。
  两种方案都必须通过按缓冲区执行的统一首次适配检查，避免仅考虑局部可用容量而忽略物理碎片。
- 搜索枚举 `DerivePreparePlan` 会改变决策的全部容量阈值。
  对每个阈值重新计算 `prepared_A`、B 级调度、访问流量和总代价，不依赖特定模型的模式。
- `TcmCapacity()` 返回已写入的逐算子预算，缺少预算向量时回退到标量 `schedule_budget`。显式指定的零值保持为零，未指定时才使用目标容量。
  `BucketLower` 根据已写入的 `prepare_capacity` 回放同一准备集合。
- halo 的代价和容量来自 `GroupWindowPlan`。`ProjectLegacyHalos` 只为仍需要前后两侧 halo 的预算和调度接口提供兼容投影。
  `ComputeGroupHalo` 及各算子族的独立传播逻辑已删除。临时存储按静态物化容量分配，尾块的实际有效长度不影响物理步幅。
- `OpTileInvocation` 保留原始参数和结果槽位。`TileStorageView` 携带自身的逻辑原点、实际步幅、完整逻辑域及实际可用区域。
  生成代码前验证完整工作线程网格及实际输出块的覆盖证明。上下文只携带目标、已冻结的调度、预算及准备数据的生命周期信息。

## 8. 模块划分与实现位置

| 新模块 | 职责 |
|---|---|
| `spine_tile_strategy.{h,cc}` | 枚举分块策略，包括切分优先级、parallel_loop_size 和块对齐 |
| `spine_group_cost_model.{h,cc}` | 按访问信息和统一公式计算六维分组代价，并折算为时间 |
| `spine_fusion_search.{h,cc}` | 对算子 BFS 和线性链 BFS 的连通区间做动态规划，验证分组并评估完整候选 |
| `target_capabilities.{h,cc}` | 恢复带宽字段和代价权重常量 |
| `spine_operation_tile_plan.{h,cc}` | 增加 `parallel_loop_size`，调整 `DeriveNominalTiles` 的切分优先级 |
| `spine_group_cluster_pass.cc` | 第 1 阶段调用区间搜索，统一推导 halo 与共享输入窗口 |
| `loop_schedule.{h,cc}` / `nn.cc` | 将宏步长决策提取为纯函数，`LowerOp` 接收外部决策 |
| `spmd_alloc_temp_buffers_pass.cc` | 从连续累加改为按区间分配，依据生命周期复用空间 |
| `spine_group_lowering.cc` / `spine_op_lowering_impl.cc` | 注入剩余容量，接入 parallel_loop_size 内层循环 |

## 9. 适用范围与限制

- 使用 BFS 区间动态规划、有限策略空间内的完整搜索和内层精确调度即可完成结构优化，无需外部 MILP 求解器。
- 不改动 spine-kernel 和调用内部逻辑，不做多面体变换。
- 原子算子、边界特征、分块归属及块对齐均属保证正确性的硬约束，代价模型不得放宽。
- 带宽和权重使用固定常量，不做运行时标定。后续可在 `BackendInfo` 扩展后回填。
- 端到端测试用 `ResNetMidS2F16` 和 `ResNetHeadF16/F32` 覆盖跨步长、直接卷积转 im2col、网络起始层的 halo 以及多线程策略一致性。

## DirectConv 的驻留与计算代价

与 im2col 和深度卷积一样，DirectConv 将组内不逃逸的特征以 `kTcmScratch` 传入声明，避免将组内读取误计为 DDR 访问。
带 H 轴 halo 的 DirectConv 用非负循环序号加 `window_start` 计算物理起点，H 轴宏步长仍可大于 1。
尾部长度按循环序号计算，不能用已偏移的起点再次扣除 halo。

未预先准备权重的 DirectConv 通过现有候选求解器提供两种完整调度选择，可暂存右操作数，或直接从 DDR 读取右操作数。
两者都排除模型中相同的边界读取项，并统计实际访问 H/W/N 右操作数微块的次数。能否预先准备以及对应的 A 级代价，仍由外层根据准备容量选择。
获胜方案将右操作数的局部驻留方式与物化几何参数一起冻结。

`TargetCapabilities::ComputeFlopsPerSecond` 按实现族与目标硬件画像（`TargetHardwareProfile`）选择计算速率，内层求解器和外层分组代价模型使用相同结果。
在具备 IME2 或 IME1 的目标上，`conv2d_direct`、`conv2d_im2col_mmt4d`、`matmul_mmt4d_constant` 的有符号 INT8/FP16 实现以及对应 `conv2d_transpose_mmt4d` 矩阵实现（K3 IME2 `spe_mmt4d`、K1/K3-X100 RVV `spe_mmt4d_transb` 与 IME1/IME2 `spe_mmt4d_quantize`）采用各自目标的矩阵有效吞吐率（例如 K3：INT8 600 GOP/s、FP16 400 GFLOP/s、FP32 20 GOP/s；K1：80 / 12 / 6；K3-X100：120 / 20 / 10）。
这些参数为各目标有效计算速率的校准值，不代表硬件峰值；其他数据类型和非矩阵算子保留各自目标的 `per_core_flops_per_sec` 通用回退值。打包与尾处理的数据搬运仍单独统计流量。
已声明调度的 kernel 先将运算量换算为秒，未声明的算子继续按回退速率计入代价。扩大融合范围仍须权衡 halo 重算和数据驻留，不强制将所有合法的相邻算子放入同一组。
