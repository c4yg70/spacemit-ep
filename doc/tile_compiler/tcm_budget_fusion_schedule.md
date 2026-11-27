# Tile-Compiler TCM Budget 闭环与全局 Fusion 调度

> 本文档冻结 tile-compiler 的「TCM 预算 → loop schedule → fusion 分区」三者的关系，作为落码依据。
> 它回应三条架构要求：
> 1. loop schedule / group cluster 分析时**已经定好 TCM 使用 budget，后续 lowering 不允许溢出**；
> 2. lifetime 复用与 budget 分析必须**消费 loop schedule 的结论**，是**迭代式循环优化**，不是一次性 pass；
> 3. op1 融合 op2 会**改变整个调度策略**，融合更多 vs 不融合要**全局比较代价**，不能逐 op 贪心。
>
> 权威依据（落码前回读源码核对行号，禁止凭印象）：
> - 聚类 + 预算：`src/paddle/cinn/hlir/dialect/operator/transforms/spine_group_cluster_pass.cc`（`RunGroupCluster` Phase 1）
> - 预算分析：`src/paddle/cinn/hlir/framework/spmd_temp_buffer_analysis.{h,cc}`（`AnalyzeTempBuffers`）
> - 预算接口：`src/paddle/cinn/hlir/framework/spmd_temp_buffer_interface.{h,cc}`（`SpmdTempBufferInterface::GetBudget`）
> - 分配实现：`src/paddle/cinn/optim/spmd_alloc_temp_buffers_pass.cc`（`SpmdAllocTempBuffersPass`）
> - loop schedule：`src/paddle/cinn/hlir/spe/loop_schedule.{h,cc}`（`SolveLoopScheduleScored` / `TrafficOfOrder`）
> - 代价模型带宽参数：`src/paddle/cinn/hlir/framework/target_capabilities.{h,cc}`（`TargetCapabilities`）
> - 驱动编排：`src/paddle/cinn/hlir/framework/tile_compiler.cc`（`RunGroupCluster` → `RunSpineBufferization` → `SpineGroupLoweringDriver`）

## 窗口事实的预算来源

`AnalyzeGroupWindows` 是候选和冻结物化的共同几何来源。Level C 使用其
`capacity_shape`；临时预算接口所需 before/after 由 `ProjectLegacyHalos` 投影，
没有第二套 halo fixpoint。scratch 的逻辑 tail 裁剪不改变静态分配容量或物理 stride。
输入 extract 仅是读取包络，不能缩减 DDR 的可读定义域。

`schedule_budget`、`prepare_capacity`、A/B/C 寿命和 allocator simulator 的所有权
保持不变。已有 `scheduled_read_operands` 继续排除精确 schedule 已计价的读取；
未声明 family 的重复边界读取附加量从窗口计划取得，不再调用旧反向传播，也不新增
独立 halo penalty。packed RHS 的 full envelope 不替代精确 packed schedule 账本。
原子算子在候选阶段和物化阶段都使用单 worker 完整域，修复旧的 tiled candidate
估值与 untiled execution 不一致。（已知口径差：原子组的整窗存储拷贝在 lowering 里可能按行
切给全部 worker，见 `op_strategy.md` 的复制一节，故"单 worker 完整域"对该拷贝是高估。）

## Current implementation

- `EvaluateUnifiedFootprint` / lifetime first-fit **只**计算 per-worker TCM 峰值并提供 `fits`；峰值占用不再冒充一次 TCM read 和一次 TCM write。
- `TrafficOfOrder` 按 call placement、宏步长和执行次数分别累计 DDR read、TCM read/write、变换 byte-equivalent 与 compute ops；unsolved default 也通过同一函数计价。
- DDR traffic 是所有 worker 的 **per-SoC 总字节数**。除边界 activation/output 外，weight、bias、boundary feature 的真实 scheduled read 也进入账本；prepared source 按 worker 副本数读取一次。
- TCM traffic 分 setup 与 tile 两域：group_prepare destination write 每 worker 一次；tile scratch、in-group tensor read 与 Level-C producer write按最慢 worker 的 tile 数放大。被 schedule 精确覆盖的 consumer read 不再按完整 Level-C traversal 重复计价。
- `prepare_capacity` 选择 level-A residency 集合。`operation_schedule_budgets[i]` 冻结每个算子的 level-B solver headroom：`TCM − prepared_A − computed_residents − live_C[i]`；同时完整比较原有 peak-C 统一预算候选。标量 `schedule_budget` 保留保守基线及旧 IR fallback。搜索与 lowering 按相同 operation 程序序 replay 向量。
- `parallel_loop_size` 的上界由首个 spatial 轴的实际 extent/worker 数导出，并去重相同 tile shape；因此更细 H tile 只在 footprint 需要或 cost 更低时出现，不再被固定 `max_k=4` 截断。

## 1. Unified budget ownership

Candidate scoring, loop scheduling and physical allocation share the same
per-buffer lifetime and capacity facts. The group owns residency selection and
per-operation headroom; lowering replays that decision. A local scratch plan
must not independently assume the full device TCM capacity. Fusion compares
boundary traffic and scheduled work as well as feasibility: fitting in TCM
alone is not evidence that a larger group is cheaper.

## 2. Group-scoped scheduling and two-level search

把三要点收进一个框架。**内层**是 per-group 固定点迭代（要点 1+2），**外层**是 fusion 分区搜索（要点 3）。

```
GroupCost(g) = min over (macro_steps, axis_order):
                   TrafficOfOrder(...)              # 访问账本（规则式），时间化
                 + boundary_cost(g)                 # 新增：DDR round-trip（写回 + 读回）
               subject to:
                   level_A + level_C_peak(lifetime) + Σ level_B(macro_steps) ≤ TCM
```

外层每试一个切分，内层跑一次固定点迭代出 `GroupCost`，外层比较。

### 2.1 收敛性（为什么迭代而非一次性）

内层固定点迭代的变量是各 op 的宏步长向量。关键性质：

```
宏步长↑ → level_B↑ → headroom↓ → 宏步长↓   （单调有界）
```

单调有界保证**固定点迭代必收敛**，不是启发式。这正是「迭代式循环优化」而非「一次性 pass」的物理依据：
loop schedule 的宏步长决策会改变 budget，budget 又反过来约束宏步长，两者必须迭代到不动点。

## 3. 带宽建模（target 参数，已落地）

`TargetCapabilities`（`target_capabilities.h`）新增两个固定 K3 硬件参数，供损失建模做**时间化**：

| 字段 | 值 | 物理含义 |
|---|---|---|
| `ddr_bandwidth_bytes_per_sec` | `30 GB/s` | DRAM 带宽，**per SoC**（所有 CC core 共享） |
| `tcm_bandwidth_bytes_per_sec` | `100 GB/s` | TCM 带宽，**per core**（每 worker 独占） |
| `per_core_flops_per_sec` | `20 GOP/s` | FP32 与未单独校准实现的通用回退估计 |
| `per_core_int8_matrix_flops_per_sec` | `600 GOP/s` | K3 IME2 signed INT8 矩阵实现的有效计算估计，非硬件峰值 |
| `per_core_fp16_matrix_flops_per_sec` | `400 GFLOP/s` | K3 IME2 FP16 矩阵实现的有效计算估计，非硬件峰值 |

代价模型把字节量换算成 wall time：`time = bytes / bandwidth`。这样两类异质代价可比：

- **DDR round-trip**（外层 fusion 决策）：`system_total_boundary_bytes / ddr_bandwidth`。DDR 是
  per-SoC 共享，不能再把带宽除以 worker 数，否则分片 activation/output 会被重复乘 worker 数。
- **in-TCM scratch traffic**（内层 `TrafficOfOrder`）：`max_worker(read_bytes + write_bytes) /
  tcm_bandwidth`。TCM 是 per-core，不摊分；read 与 write 都由 call 访问事实计算。

> 带宽是固定硬件常数，放 `TargetCapabilities`（编译期决策 bundle）而非 `spert::BackendInfo`：
> `BackendInfo` 是 runtime 查询资源，不含带宽，且改 `spine-runtime` 子模块需独立 feature 分支。
> `BackendInfo` 未来扩展带宽字段后，`MakeTargetCapabilities` 改一处即可覆盖。

## 4. 内层迭代闭环（要点 1 + 2）

### 4.1 当前闭环（per-group）

```
for tile_strategy in canonical_tile_strategies:
    computed_residents, setup = WorkerPreparation(all plans)
    if computed_residents > TCM: continue
    check ownership; propagate windows; derive level_C_peak
    for prepare_capacity in [TCM] + remaining ascending flip thresholds:
        prepared_A = DerivePreparePlan(all ops, prepare_capacity)
        if prepared_A + computed_residents + level_C_peak > TCM: continue
        schedule_budget = TCM - prepared_A - computed_residents - level_C_peak
        for budget_mode in [uniform_peak_C, operation_local_C]:
            budgets[i] = schedule_budget + (peak_C - live_C[i] if local else 0)
            macro_steps[i] = SolveLoopScheduleScored(access_facts[i], budgets[i])
            fits = UnifiedFirstFit(prepared_A, solved_level_B, level_C, setup) <= TCM
            score DDR/TCM/compute traffic and keep the best visited complete choice
```

- `level_C_peak` 由 tile plan + transitive halo 决定；`prepared_A` 随 capacity 阈值变化；level-B 由每个候选的 macro decision 精确推出。
- threshold 集合覆盖现有单调 prepare 接口可表达的全部集合，不做 2^N 暴力枚举，也不加模型 pattern。
  完整 prepare 不是后续 tile 成本的下界，不能据此早停；更小中间窗口可能释放更大的 kernel schedule 空间。
  A 使用真实 packed/padded resident bytes（含 bias、常量及各 op 的实际副本），不是原始权重大小。
  computed residents 和 prepare workspace 始终参加完整布局。
- 最终 `GroupPlan` 冻结 residency、budget、loop decision，后续只 replay。
- 容量循环得到每个 plan 的 prepared candidate `resident_bytes` 列表后，同一份事实同时用于
  `prepared_A` 64 字节按 buffer 对齐求和与 `EvaluateUnifiedFootprint` 的 per-tensor level A。
  可选的 `prepared_buffers_by_plan` 按 `plans` 排列；未 prepare 为空，已 prepare 为各 candidate
  的 `resident_bytes`（每个 prepared tensor 一条 `[0, last_epoch]` 区间，与物化侧按 tensor 64B
  对齐和布局一致），长度与非负性由 evaluator 校验；兼容重载仍保留标量 `prepared_bytes_by_plan`。
  A/B 数组均按对应 plan 的实际位置读取，`plans` 可与这两份数组同步重排，而 `ops` 仍保留执行顺序；
  同一个 `source_op` 的重复 plan 显式拒绝。未提供时仍按 `prepare_capacity` 解析原有 prepare 规则，
  并在 `SpmdTempBufferCalibrationCache` 中同步保留 per-tensor `constant_buffers`。
- `RunGroupCluster` 还在本次搜索内按 immutable op identity 与完整 nominal output shape
  缓存 `GetBudget`，这正是该接口消费的全部输入。缓存不跨运行，不包含求解结果，且不替代
  prepare、halo、feature source 或 schedule cache 各自的完整键。
- 静态 `AnalyzeTempBuffers` 可另接收 `SpmdTempBufferCalibrationCache`（默认 `nullptr`），
  按 `(op identity, 完整 nominal shape, 精确 int64 TCM capacity)` 复用原
  `CalibratedLevelBytes` 成功返回的 A/B。它与上述 raw `GetBudget` 缓存分离，不能将
  calibrated A 替换成 raw A，或反过来。lookup 仍在原逐 op 校准位置，先执行所有
  plan/source/shape 验证；失败查询不写默认值或“不适用”条目，也不降为候选不可行。
  缓存仅由一次 unchanged search 的 worker scorer 持有、跨其领取的区间行复用，包含不变的 operand/provenance、logical-shape、
  target 与 registry 上下文；物化、重连或销毁 op 后不得复用。相同 nominal 的不同
  worker grid/inner-loop plan 可共享 A/B，但完整计划仍逐次验证，worker preparation
  必须按当前计划计算，其 ledger 在该计划的 prepare-capacity 循环内复用。完整 A/B/C interval 构造、静态 allocator 及全部错误检查和结果字段
  均保留；halo、group lifetime、solver 结果不进入该缓存。uniform-grid overload 与
  `EvaluateUnifiedFootprint` 继续走各自既有默认路径。

### 4.2 residency 与 headroom 注入

- `parallel_dispatch` 携带 `prepare_capacity`、保守标量 `schedule_budget` 和逐 compute-op 的 `operation_schedule_budgets`。预算向量与 `external_loop_schedule` 同序，长度、int64 类型及 `[0, TCM]` 范围严格校验；缺少向量的旧 IR 使用标量。
- `BucketLower` 单独用 prepare capacity 调 `DerivePreparePlan`。`TcmCapacity()` 使用 optional 预算：显式 0 返回 0，只有 absence 才返回硬件容量；permute 也通过该接口消费冻结预算。
- live-C 来自统一 allocation interval 的同一 inclusive producer/last-consumer 扫描，包含 halo 与长寿命分支。local 方案可能因碎片失败，必须保留完整求解和计价的 uniform 方案；最终物理分配仍是容量门禁。
- 窗口算子 lowering 不重解 residency 或 macro step（Stage-4 pointwise refinement 见文末）；任何搜索/执行口径漂移都会由 frozen plan、scratch 上限或 replay 校验 fail loud。

### Computed preparation before tile execution

The shared interval construction reserves a preparation phase followed by tile
compute. `GetWorkerPreparation` reports one byte count per persistent tensor and
per workspace tensor. Computed attention lives from its prepare write through the
end of the inner tile loop; activation workspace lives only in its preparation
phase. Static admission and solver-aware footprint evaluation use the same facts.
The loop solver subtracts computed residency as well as staged constants and
Level-C demand, but preparation workspace does not consume tile-compute headroom.

SE attention is priced per owned batch: setup DDR is system-total, while setup
TCM and `setup_compute_ops` describe the busiest worker. The tile schedule models
only Multiply, including its feature/attention reads and halo window. Setup costs
are added once, not multiplied by `tiles_per_worker`. Initializer-staging
preferences remain independent of the computed-attention cache size.

### 4.3 lifetime 复用落地（已实现）

`SpmdAllocTempBuffersPass` 按真实 lowering IR 的访问生命周期分配临时 buffer。
`ComputeSpmdScratchLayout` 构造每个 buffer 的闭区间 `[first write, last read/write]`，
再调用 `SimulateSpmdAllocation`（64 字节对齐，不同时存活的 buffer 共享字节偏移）。
`SimulateSpmdAllocation` / `SimulateBufferAllocation` 采用两条确定性系统规则避免碎片与口径漂移：
1. **全局冲突驻留优先（universal-conflict first）**：任何正字节区间若与所有正字节区间均存在
   冲突（`birth <= min_death && death >= max_birth`，如跨整个 dispatch 存活的 prepared 常量），
   不可能与任何其他 buffer 共享偏移；将其优先连续放置于 arena 基址 `[0, sum)`，可证明不劣于
   任意合法布局，并杜绝中小常量落入 arena 中部形成不可移动的“常量墙”割裂瞬态空洞（同时使
   逐 tensor 常量布局与连续基址完全等价）。
2. **两序确定性选择（largest-first + bottleneck-pressure-first）**：第一序按「全局冲突优先、
   bytes 降序、birth/death/name 全序」做精确 first-fit；若已达到精确同时存活下界
   （`global_max_live`）则直接返回。否则按各 `birth` epoch 的同时存活总字节计算每个区间的
   峰值压力（`peak_pressure`），以「全局冲突优先、peak_pressure 降序、再按第一序」做第二序
   first-fit，仅当第二序严格降低 `peak_bytes` 时采纳（平局保持第一序），消除单靠 bytes 降序
   的贪心非单调碎片。

alloc pass 对实际分配前 IR 只计算一次 layout，
用其 offsets 分配 buffer，并通过可选的 `std::size_t* peak_bytes` 返回同一结果的 peak；
driver 直接写入 `local_scratch_bytes`，不再另算布局。该输出由调用方持有，必须在对应
同步 `Run` 期间保持有效；无临时 buffer 时输出 0，非空时在分配完成、清空 `temp_bufs`
后写回。pass manager 原有的 Expr/Stmt 转换顺序保持不变，因此最终 admission 的 peak
与物理偏移来自同一个实际分配结果；region 仍取各 group peak 的最大值。

实际 lifetime 提取遵循以下规则（`spmd_alloc_temp_buffers_pass.cc`）：

1. **条件中的顺序语句保持独立阶段**：`IfFusionPass` 可合并相同条件的 guard。条件本身先占
   一个读取阶段，true/false 分支各自的顺序语句递归保留阶段，嵌套 If 也遵循此规则；不能把
   合并后的多个调用压成一个同时存活点。两条分支按顺序嵌入分析区间，取 may-access 的最早
   write 与最后 read/write；后续共同读取会继续延长生命期。条件表达式内的 tensor 引用
   只计 read，不建立 birth。
2. **计算循环保持保守阶段**：guard 内遇到的 For 整体占一个阶段，循环内的全部参数与条件
   读取都落在这个阶段，不能重新进入 `IsDispatchFor` 分类。这样不会把跨迭代仍需读取的数据
   与同一循环中的后续 workspace 重叠。guard 外的 dispatch 层仍按既有结构规则遍历。
   hoist 到计算循环外的 preamble Evaluate、准备与计算语句分别保留阶段，不再把 preamble
   强行合入后续计算；这也保留已有 materialized conv 的独立 im2col/pack/weight 阶段。
3. **访问收集遍历整个表达式**：`CollectIRNodes` 找出 Call 参数和 If 条件中全部 tensor 引用，
   包括 Load、`cond ? tensor+offset : nullptr`（`spe_row_ptr`）及嵌套表达式。计算 For 内的
   If 条件也必须计读，否则 buffer 可能在条件求值前被复用。
4. **串行 dispatch 循环的不变量延寿**：每个 worker 重复 `tile_inner` k 次；birth 在循环外、
   read 在循环内的 buffer（group_prepare 常量）每次迭代都要重读，death 必须延长到循环末。
   循环内产生、每次迭代重写的数据仍按已有 per-iteration interval 处理。

同时三条预算口径与物化对齐（`spmd_temp_buffer_analysis.cc` / `spmd_temp_buffer_interface.cc`）：

- **level A 只对 staged 路径计价，且按 per-tensor 区间建模**：RVV mmt4d（`perm_inner == true`，f32 路径）直接从 DDR 读 packed rhs，
  weight 零驻留——level A 为空。prepared 路径按每个 prepared candidate 发射一条独立区间
  （`const_<i>_<b>`，跨 `[0, last_epoch]`），而非合并为单一 `const_buffer`，与物化侧逐 tensor
  64B 对齐和放置口径一致。
- **level C 按物化形状计价**：每个 in-group 值的 bytes = producer 的 nominal tile ⊕ halo
  （Phase C 重定型 PIR 结果、lowering 实际分配的就是这个形状）。halo 是**传递性**的——
  stride-2 pool 的输出经 1x1 conv 被 3x3 conv halo 读，pool 输出自身也要加宽；
  「消费者传播窗口的并集」模型漏掉这条反向传播，会把搜索放进物理布局随后拒绝的组。
- **level B 按每 buffer、多阶段计价**：搜索分数侧通过 `EvaluateScratchPhases`（`loop_schedule.cc`）
  依据与 `ApplyLoopSchedule` 相同的 `loop_deps.empty()` 规则，将 `outermost` preamble 调用映射为
  独立顺序阶段（`0..P-1`）、将循环内调用合为一个保守阶段（`P`），同时导出 `input_last_phase`
  （最后一个带 `tcm_tensor_reads` 的阶段，默认末阶段）和 `output_first_phase`（首个计算/写输出阶段）。
  `EvaluateUnifiedFootprint` 按 op 的阶段序列构建 `op_base[i]`，将 level B buffer 置于
  `[op_base[i] + birth_phase, op_base[i] + death_phase]`，将 level C 边置于
  `[op_base[p] + output_first_phase[p], max(op_base[c] + use_phase)]`（operand 0 用 `input_last_phase`，
  其余 operand 保守取末阶段），使搜索侧的 2D materialized conv 等多阶段算子与物理 `WalkOps` 拥有
  相同的每 tensor 字节粒度与阶段重叠图。

后续批次又对齐了四条同构口径（effb1 f32 / irv2 t4 / 全 f16 链的根因）：

- **分数侧必须按程序序索引**：搜索以 BFS 序累积候选，物化按程序序发射；区间构造、per-op
  plan 向量、stamp 全部按「传入顺序」索引。多分支图（inception mixed 层）上两种顺序不同，
  某个值的 death 槽位随之漂移——irv2 t4 曾以「定价 355328 / 物化 393728」相差一个 38400B
  pack 槽。修复：score 入口先 `SortAndUniqueByProgramOrder` 一次（`spine_group_cluster_pass.cc`）。
- **实际布局与搜索共享同一阶段语义与模拟器**：`SpmdAllocTempBuffersPass` 保留独立 preamble
  语句阶段与保守计算 For 阶段；搜索侧通过 `EvaluateScratchPhases` 导出等价阶段图，两者共享
  同一确定性 `SimulateSpmdAllocation`（全局冲突驻留优先 + 两序放置）。
- **无 declarer 的 op 由静态 GetBudget 兜底，且该预算必须真实**：`se_module` 曾注册为
  identity（level B = 0），而 `DeclareLoopSchedule` 没有 se_module 分支——搜索对其 scratch
  分文不计（effb1 f32 单 op 组 622400 > 393216 直接在 dispatch 爆）。修复分两半：
  (a) f32 行主序 SE 权重不再进 TCM——mv 每个权重元素每 batch 恰好读一次，staging 纯增流量
  无复用可摊销（wide SE 头的 [c0*C] 区本身 > 整个 TCM），与 packed fp16 路径一致直接从
  DDR 常量流式读取（`nn.cc` LowerSEModule）；(b) 剩余 [C]+[c0] 向量由
  `SEModuleTempBufferInterface` 以 (C+c0)*elem 计价（tile 无关，与 lowering 分配同源）。
  identity 注册清单的含义随之收紧：**列在 identity 里的 op 必须真的零 scratch**，
  否则要么给它 declarer，要么给它真实 interface（softmax 的 [c]/[n*(c+1)] f32 temp 曾是
  同类缺口，已由 `SoftmaxTempBufferInterface` 按同一模式计价：trailing 轴 [c]、leading 轴
  [n*(c+1)]，恒 f32（kernel 以 float 计算）。中间轴折叠为 [outer,c,inner]，
  逐 outer、inner 列调用 CN（n=1，stride=inner*element_bytes），
  复用 [c+1] f32 scratch，避免整个空间平面的 exp 临时量超出 TCM）。
- **bias_pad / mm_bias_pad 计入 declarer footprint**：mmt4d epilogue 每个 block 固定读 nb 个
  bias（kernel ABI，与 tail clamp 无关），OC/N 不整除 nb 时物化侧有一份
  [ceil(n/nb)*nb] 的 f32 staging 拷贝；declarer 的 footprint 现在包含它，否则恰好卡在
  padding 上超预算的 plan 被接受（iv3 f16 曾以 393728 vs 393216 差一份 [128]f32）。
  **判据里的 n 是「本次声明的那个问题」的通道数**：grouped conv 用 `ocg = OC/group`
  （`ConvGroupProblemChannels`），不是整张量的 `OC`。真实 grouped 模型恒有
  `OC % nb == 0` 而 `ocg % nb != 0`，按 `OC` 判会**声明不需要这份 staging**，而 lowering
  仍需要——没有 fact 可绑定的 staging 调用会被直接丢弃，pad buffer 分配了却从不填充，
  epilogue 读到未初始化的 shared memory（resnext50 实测）。同一判据也适用于 int8 的
  scale pad（`DeclareDenseSchedule` 的 `problem_channels`）。
  同类：**该拷贝的字节数按 bias 自身的 f32 宽度**计算，不是输入 elem 宽度（fp16 下前者
  会只拷一半，尾 block 读未初始化内存——数值 bug）。
  **prepare 模式下该 staging 整体消失**：prepared bias 由 group_prepare 按补齐布局驻留
  （candidate 的 `resident_bytes` 计 padded 尺寸，拷贝仍搬真实 n 个值），declarer 不再声明
  `kCallBiasStage` fact 与 `bias_pad` footprint，compute 直接读 prepared 缓冲；level A 的
  计价（`CalibratedLevelBytes`）同样按 candidate 的 resident 之和，与物化侧同一份缓冲。
- **整权驻留规则按 staged 常量集合计价**：conv declarer 的 `weight_full_fits` 曾只比
  weight 本体，漏掉 bias 与 whole-read 标量；现在比「GetPrepareCandidates 之和 +
  最小 feature 驻留」（`staged_constant_bytes` 参数，搜索侧与 DerivePreparePlan 同源传入）。
  与之配套的两个边界口径：lowering 侧 `weight_full_fits = weight_prepared ||
  decl.weight_full_fits`（prepared 权重本身就是整权驻留，budget 侧标志不该否决已发生的
  staging）；fits 判定取**非严格** `<=`（与 solver 的 FitsInSharedMem、dispatch 的
  `scratch_bytes <= shared_bytes` 同口径，严格 `<` 会拒绝恰好占满 TCM 的合法布局）；
  schedule_budget 为 0 是合法值（solver 退回 base block），不再 throw。
- **Direct-conv specialization admission** uses
  `DirectConvMinimumFeatureResidencyBytes(mb,kb,kh,kw,sw,ic,elem)` against
  `PerCoreTcmBytes()`, per group. This conservative threshold includes only
  `kh*mc_window*ceil(ic/kb)*mb*kb*elem`: packed RHS may remain in DDR.
  Compact rows may require less than this threshold. Admission does not prove
  the complete schedule fits; unified layout still prices halo, physical read
  guards, constants and epilogue scratch. An im2col fallback is not guaranteed
  to fit either.
  Unprepared DirectConv declares staged and DDR RHS candidates; whole-prepared
  eligibility remains an outer prepare-capacity decision. The selected
  `staged_read_operands` and materialized/four-axis shape are frozen together.

### 4.4 宏步长决策纯函数化（解耦决策与 IR）

现在 `SolveLoopSchedule` 内嵌在 `LowerOp`（`nn.cc` 5 处：im2col-mmt4d / direct-conv / dwconv / pool /
mmt4d-constant），决策→`n_tile`→生成 IR 一气呵成。要迭代，决策必须能反复预演而不生成 IR：

- 把「宏步长决策」抽成纯函数 `SolveXxxLoopSchedule(ctx, ...) → LoopScheduleDecision`；
- `LowerOp` 接受外部 decision（迭代循环传入收敛结果，默认走内部求解器保兼容）。

## 5. 外层 fusion 搜索（要点 3）

### 5.1 边界代价模型（先补缺口）

`TrafficOfOrder` 负责 group 内 call 访问；跨 group 的 DDR 写回 + 读回由 GroupCost 的 boundary
walk 与 scheduled tensor reads 共同累计：

```
boundary_cost(g) = Σ over g 的 DDR 边界张量:  system_total(write_back_bytes + read_back_bytes) / ddr_bandwidth_per_soc
```

不建模就无从比较「融合（省 round-trip 但 macro step 收缩）」vs「不融合（macro step 拉满但付 round-trip）」。

### 5.2 BFS 拓扑区间动态规划

当前保留 Op BFS 与极大线性链商图 BFS 两序，均逐根以 FIFO 展开就绪后继；
仅唯一后继/唯一前驱边构成链。链展开后，候选新增成员仍必须直接连接已有成员。
对硬切点之间满足连通前缀的连续拓扑区间评分，用前缀动态规划选择总成本最低
的划分；比较两序最优总成本，平局保留原 Op BFS。链内硬切点仍生效，有序候选
去重后只评分一次，完整策略 payload 在选定获胜序后才冻结。单次 append 暂时更贵或不合法，不代表加入完整消费者链后仍然如此；
因此不使用该条件提前结束区间枚举。每个候选内部联合选择外层 tile、prepare
容量和 loop schedule；§4.1 的全量 prepare 启发式仅能结束该固定 membership 的策略搜索。详见 [融合与切分搜索](fusion_tile_strategy_search.md#5-bfs-拓扑区间融合搜索)。

Atomic 和需要边界输入的算子决定硬切点；ownership、逃逸输出、TCM 容量按
完整候选校验。长度 n 的硬切段最多评分 O(n²) 个区间，增加编译工作以比较
跨越短期成本上升的融合机会。

## 6. 落点清单

| 项 | 文件 | 动作 |
|---|---|---|
| 带宽参数 | `target_capabilities.{h,cc}` | ✅ 已落地（`ddr/tcm_bandwidth_bytes_per_sec` + 访问器） |
| headroom 注入 | `tile_op_strategy.h` `TileLoweringContext` | 加 `schedule_budget`，`TcmCapacity()` 返回 headroom |
| headroom 计算 | `spine_group_cluster_pass.cc` | 搜索时扣除 residents 和逐 op live-C，保留 uniform 方案，lowering 只回放冻结预算 |
| lifetime 复用 | `spmd_alloc_temp_buffers_pass.cc` | 连续累加 → interval 分配（复用 delta 生命周期） |
| 宏步长决策纯函数化 | `nn.cc` 5 处 + `loop_schedule.cc` | 抽 `SolveXxxLoopSchedule`，`LowerOp` 收外部 decision |
| 候选容量门禁 | `spine_group_cluster_pass.cc` | 每个完整预算方案求解宏步长、回填逐 buffer level B，再经统一 lifetime 分配检查 |
| 边界代价模型 | `loop_schedule.cc` / 新 `fusion_cost` | `boundary_bytes / ddr_bandwidth`（时间化） |
| 外层搜索 | `spine_group_cluster_pass.cc` | BFS 拓扑区间动态规划 |

## 7. 现状 vs 规划

| 项 | 状态 |
|---|---|
| 带宽参数进 `TargetCapabilities` | ✅ 已落地（本轮） |
| lifetime 复用（alloc interval 分配 + 三条提取规则） | ✅ 已落地；level A 只对 staged 路径计价、level C 按物化 nominal⊕halo 计价（与 alloc 同一模拟器） |
| 三层预算统一为一条链（headroom 注入） | ⏳ 阶段 1 |
| 宏步长决策纯函数化 + per-group 固定点迭代 | ⏳ 阶段 1 |
| 边界 DDR round-trip 代价模型（时间化） | ✅ 已落地（per-SoC 总流量口径） |
| fusion BFS 拓扑区间搜索 | ✅ 已落地，完整候选成本比较 |
| 验证（x86 lowering 单测 + K3 `onnx_test_runner -e spacemit` 正确性 + resnet50 溢出修复） | ⏳ 阶段 3 |

## 8. 边界与不覆盖

- 不引入外部 MILP solver（HiGHS）；声明式内层调度 + 拓扑区间动态规划是自足的结构式优化。
- 不碰 call 内部、不做 polyhedral 变换。
- 外层搜索的硬约束（atomic / full-feature 边界 / tile ownership）是正确性约束，不参与代价比较，永不被
  搜索放宽——放宽它们会破坏「tile 对齐」「halo 几何稳定」等既有不变式。
- 带宽是固定常数，不做 runtime 实测标定（后续要更准可在 `BackendInfo` 扩展后回填）。

### External residual inputs and direct packing

Fusion candidates are connected-prefix contiguous intervals of either seeded Op BFS or maximal-chain quotient BFS.
Each order retains its own interval DP; the original BFS wins equal total costs. Chains never force fusion,
and exact ordered candidate deduplication preserves the scorer contract and avoids repeated scoring.
An outside predecessor has already completed in an earlier group; its DDR
input alone does not require cutting a residual Add. Each candidate strategy
must still satisfy ownership, escaping-output, shared boundary-extract frame
and TCM-budget constraints. Shared inputs require identical nominal extract
sizes and origins for every consumer; incompatible strategies are rejected
before materialization. The materializer retains its assertion as a final check.

Direct convolution no longer requires a DDR feature solely for packing. Its
lowering normalizes the same image-clipped input frame used by other receptive
field consumers. The schedule prices pack reads at the actual DDR/TCM source;
pack scratch occupancy remains explicit and independent of source residency.
SE and layout-changing consumers retain their full-feature boundary contracts.

### Shared outputs inside a group

Multiple DDR outputs and multiple consumers are legal when their actual tiled
steps agree. Search validates each strategy rather than prefiltering with the
default tile plan or requiring equal untiled spatial extents. A boundary output
keeps its DDR residency and core-only writes; a fused consumer may read that
core after the producer completes on the same worker. Reads extending into
another worker's core remain illegal. This check uses converged transitive
halo windows, including halo propagated through pointwise intermediates.
External uses are rewired to dispatch results; internal uses retain the producer
SSA value, which lowering aliases to the same full output allocation.

The full-shape forward sweep must seed escaping producer values from their
full DDR output types before processing internal consumers. Their region-local
types describe only one tile. Treating those types as the image shape can make
later workers compute a negative pack window even though ownership and TCM
capacity checks passed. The reverse sweep keeps the seeded DDR core frame;
it does not merge consumer scratch halos into an escaping output.

A scratch tensor keeps its nominal physical capacity and strides, including
spatial halo. Its non-spatial logical extent is clamped to the remaining image
extent at the current global origin. A partly occupied last channel tile must
not schedule padded blocks as live output; otherwise a downstream kernel can
receive a negative channel count. The residual/convolution/depthwise E2E fixture
covers full input-channel reads and a partly occupied scratch channel tile.

Packed Matmul uses global output-channel coordinates for weight blocks and
bias/scale/colsum indexing, and physical coordinates for output addresses.
These coordinates coincide for DDR outputs but differ for a fused TCM output.
Its bias preparation uses the full logical channel count, while output strides
use the scratch allocation shape. The QDQ classifier-tail E2E case verifies
this distinction across thread counts.


### Permute fixed Level-B workspace

The framework declaration receives prepare capacity and schedule headroom as
separate arguments. Permute uses only the latter for its optional three-buffer
workspace. A staged problem contributes three 16,384-byte intervals, each
at the same op lifetime; `EvaluateUnifiedFootprint` and final buffer allocation
therefore retain the same granularity and 64-byte alignment. Direct contributes
zero Level-B bytes. Proven matrix coalescing changes only execution geometry,
not these allocations or group ownership. Input residency comes from the same
non-escaping in-group producer rule as other scheduled tensor reads.

Nominal pre-coalescing access traffic is priced per block, including internal
cache reads and writes; this does not add another allocation or subtract the
solved Level-B again from stamped headroom. Final DDR/Level-C output writes
remain owned by the existing group ledger.

## Stage-4 pointwise refinement after physical binding

Convolution and permute continue replaying Stage-3 residency and macro-step
choices. Pointwise refinement consumes actual calls after ordinary lowering and
Optimize, when section pitches and the complete worker body are available.
It cannot change group membership, grids, windows, halos, prepared residency,
`schedule_budget` or `prepare_capacity`.

One `FuncPassManager` pipeline runs `PointwiseExecutionPass`, group validation,
and `SpmdAllocTempBuffersPass`. Expr-to-Stmt conversion happens once on entry;
Stmt-to-Expr synchronization happens once on exit. Each profitable candidate
locally replaces one original call and appends fresh scratch buffers. Existing
producer and preload buffers are retained. Candidates do not re-lower PIR,
reconstruct invocations, deep-copy functions or run Optimize again.

`ComputeSpmdScratchLayout` analyzes the **entire current worker body**, including
preparation, live producers and previously accepted sites. Admission uses the
backend's physical per-worker `shared_mem_size`, not residual schedule budget.
Rejection restores the site and temporary list and tries the next ranked chunk.
Accepted IR and buffers are the final allocation input. A group-local optional
approved layout carries all byte offsets and the peak; the allocator recomputes
with the same analysis and compares both before stamping any physical offset.
There is no pointwise-specific getter on the op lowerer.

New scratch reaches SPE codegen through explicit Alloc statements; no new
function argument or buffer-cast metadata is needed. The existing effects
planner sees the added copies and owns synchronization. No pointwise-specific
barrier is inserted.

## ConvTranspose workspace

Search, minimum-budget reporting and lowering all call
`DeclareConv2dTransposeMmt4dSchedule` and its `PlanConvTransposeScratch`
allocator model. For a solved output width Wm that is an
integer multiple of `stride_w*mb`, define `Mp=Wm/stride_w` and
`Kp=ceil(ICg/kb)*kb`. Four data buffers and an FP16/INT8 pad row are simultaneously live.
`C` is the column dtype (F16/F32 matching floating input, I32 for INT8);
`A` is the accumulator dtype (F32 for floating input, I32 for INT8):

| Buffer | Bytes |
|---|---|
| Packed feature | `Mp*Kp*sizeof(T)` |
| Current tap's columns | `Mp*nb*sizeof(C)` |
| Owned output accumulator | `Wm*nb*sizeof(A)` |
| Current tap/N weight block | `Kp*nb*sizeof(T)` |
| FP16 zero / INT8 input-zp row on every target | allocator-aligned `Kp*sizeof(T)` |

The weight is staged one tap/N block at a time. There is no whole-weight
prepared residency and no KH*KW multiplier in column capacity. Bias is a
read-only FP32 vector with an explicit valid channel count, so channel tails do
not need a padded bias scratch buffer. Output physical pitch is independent of
the packed accumulator pitch. Runtime tail extents limit writes, while buffer
capacity comes only from the frozen schedule.

Specialization fixes public FP16 16x32x8, FP32 8x32x8 and INT8 16x32x16 layouts before
weight preparation; target capability masks only choose the public matrix
architecture. The FP16 pad capacity uses `SimulateSpmdAllocation` alignment,
so a logical Kp=8 row is allocated and priced as 64 bytes. Schedule and lower
use the same physical footprint on scalar and IME2 targets. A minimum plan
that exceeds TCM fails with ResourceExhausted. There is no private MB8 FP16
fallback: for example, ICg=4096 and stride_w=8 require 418816 bytes for the
public FP16 minimum, exceeding a 393216-byte budget. This intentionally
narrows the former private matrix's feasible set.

Lowering also validates the replayed decision against its exact schedule
headroom. An unsuccessful solver result never authorizes emitting the base
plan, and checked storage overflow is always an error.

Blocked weight sizes, padded channel roundups, scratch products and schedule
traffic sums use checked int64 arithmetic shared by the typed init operation
and the schedule declaration. A representable raw tensor is not sufficient:
padding or a minimum packed feature block can exceed the storage range. Such
geometry raises ResourceExhausted before allocation or schedule search. The
declared maximum macro footprint and whole-tile access bound are checked too,
so the shared schedule evaluator never receives overflowing ConvTranspose
counters.
