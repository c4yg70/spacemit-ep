---
name: tile-compiler-perf
description: K3 性能回归（完整模型或模型块）的闭环归因与优化：TileCompilerBackend vs DefaultLegacy 分阶段 profile、gap 排名、可对账 loss ledger、通用规则优化与完整模型回配对账。适用「K3 性能回归」「tile 比 default 慢」「模型/算子块性能优化」「perf regression」
---

# Tile Compiler Performance

For routine EPC catalog benchmarks, artifact publication or checker-case
maintenance, use `.agents/skills/epc-model-maintenance/SKILL.md`. The workflow
below applies when regression diagnosis or optimization is requested.

默认实际执行“完整模型归因 → 真实块基准 → 根因量化 → 通用优化 → 完整模型回传”的闭环，而非只给建议。所有命令、原始输出、trace、表格、评审和迭代决策写入 `.agents/workspace/<run-dir>/`，`<run-dir>` =
`.agents/workspace/perf-<slug>-<yyyymmdd>`（Rule 14）；并发 run 各用独立 `git worktree` 或串行执行，不得共用工作树与 git index。K3 是唯一权威性能环境；x86 只用于构建、正确性和筛选 smoke。构建、部署、设备空闲检查及测试遵循 `.agents/skills/build-verify/SKILL.md`，Block benchmark protocol is defined below; whole-model catalog measurements follow
`doc/tile_compiler/model_benchmark.md`.

The native comparison baseline is now named `default_legacy`. Select it with
provider option `SPACEMIT_EP_IMPL_BACKEND=default_legacy`; `default` selects the
PIR implementation in `src/backend/default/`. Keep the selected identity explicit
in measurement commands and reports.

## 工作流与门禁

1. **预声明协议和退出条件，再测完整模型。** 在查看优化结果前固定提交与新鲜构建、输入/数据、亲和性与后端选项、生产线程配置及 benchmark 当前完整的 1/2/4/8 线程集合、暖机/采样/交错顺序、独立重复轮次、统计量、配对置信区间算法与置信水平、实际有意义的最小收益阈值和回归集合；不得事后挑线程、样本、统计量、算法、置信水平或阈值。先在 K3 对完整模型分别运行 `DefaultLegacy` 和 `TileCompilerBackend`，验证输出并保存端到端样本及 profile。DefaultLegacy 的 node 事件与 Tile 的 `tile_group`/per-tile 事件口径并不天然相同；只能用相同边界计时、受控 A/B 或明确映射比较，禁止简单求和后宣称差距来源。
2. **排名再选择。** 建立可比较的阶段/模型块表，至少列边界、default/tile 绝对耗时、gap、总 gap 占比、波动、映射方法及证据。未映射部分单列。选择对总差距贡献最大、跨重复运行稳定且能落到可行动层级的块；不得只说“找到一个慢 group”。
3. **分类后固化真实块。** 优化前先判定最大 gap 是 Tile region 内部问题，还是 partition/capability/fallback 问题；不得为满足测试而丢弃后者。在 `test/common/spine_model_test_builder.{h,cc}` 忠实抽象所选块，保留影响调度或性能的 topology、shape、dtype、layout、attrs、fan-in/fan-out、边界条件和数据模式，并在 `test/benchmark/tile_compiler/tile_compiler_e2e_bench_test.cc` 建立数值校验及 default-vs-tile K3 baseline。前一类要求 tile path 为单一 `CINN` 区域；后一类必须保留并断言预期 mixed partition/backend 节点结构，必要时扩展 benchmark harness 以接收 expected partition contract。
4. **建立可对账的 loss ledger。** 定义观测 gap `G = tile_median - default_median`，正值表示 Tile 更慢。可加总账目只放按声明顺序通过受控 A/B 得出的、互斥的 incremental attributed losses；相关或重叠因素另列为 gross effects，不得重复加总。覆盖 fallback/partition、DDR/TCM traffic、kernel compute、同步/worker imbalance、dispatch/runtime，并以 trace/counter、bytes/cycles 模型或受控 A/B 支撑。bytes/cycles 换算时间必须使用 K3 校准的带宽/吞吐，无法校准则给区间。报告绝对值、占比、分配顺序、误差/置信区间和不确定性，避免伪精确，并强制在误差/置信区间内满足 `sum(attributed losses) + residual = G`。没有闭合到可检验根因链的证据，不得优化。
5. **只改证据指向层。** 可落到 compiler schedule/fusion/cost model/pass/lowering/codegen/runtime 或 `spine-kernel-ext`。涉及 kernel 时，先读 `.agents/skills/kernel-ext-dev/SKILL.md` 与 `doc/okf-helper/SKILL.md`（从 `references/INDEX.md` 进入）。规则必须由 semantics、geometry、dataflow、traffic、硬件能力或 resource limits 推导，并覆盖满足条件的整类输入。禁止模型身份或无语义的 exact-tuple equality；允许通用规则使用由 shape 推导的 `tile_bytes`、reuse、halo、workers 等指标，但必须用 fixture 之外的另一正例及边界/反例证明泛化。

   坏：`if (H==56 && W==56 && C==64) use_fast_path;`

   好：`if (contiguous && tile_bytes <= tcm_budget && reuse_bytes > spill_bytes) use_resident_tile;`

6. **大改先审并保持设计闭环。** 若新增/修改/删除/重排 pass，改变 partition/capability/dispatch 策略，改变 fusion/schedule/cost-model/tile-attribute inference 语义，进行重大 lowering/codegen/kernel 算法变化（即使 ABI 不变），改变既有 ABI/interface 或 runtime，涉及跨层协调，或影响无法由局部不变量界定，立即停止实现。将可复现证据、量化损失、根因链、通用规则、备选权衡、受影响契约/文件、风险、测试和文档计划交给
`tile-compiler-architect`（委派方式与审查清单见 `.agents/prompts/tile-compiler-review.md`，角色定义
`.agents/agents/tile-compiler-architect.md`）；`FAIL` 回设计，只有 `PASS` 才实现。若实现偏离批准的根因、规则、接口或影响面，停下重新送审；完成后还须核对实现与批准设计一致。实现后审查不能替代前置门禁。
7. **逐轮验证和淘汰。** 每轮覆盖 correctness、新增块 benchmark、生产线程及 1/2/4/8 完整线程集合、完整模型和预声明回归：fixture、本规则类另一非 fixture 正例、边界/反例、受影响子系统既有测试。同步受影响的 `doc/tile_compiler/` 或 `doc/okf-helper/`。定义配对收益 `I = G_before - G_after`；只有按预声明算法与置信水平计算的置信区间下界超过预声明阈值，且生产线程下完整模型同样满足，才保留改动。否则撤回该假设对应改动，记录证据并继续根因分析。

## Quick Reference

| 阶段 | 不可缺少的产物/退出条件 |
|---|---|
| Profile | 同协议双后端完整模型原始数据；可比较 gap 排名 |
| Isolate | region 内部断言单 CINN；partition 根因断言预期 mixed contract；两者都有 baseline |
| Diagnose | 互斥 incremental losses 与 gross effects 分列；`Σloss + residual = G` |
| Gate | architect `PASS` 在实现前；偏离设计须重审，完成后核对一致性 |
| Validate | 按预声明算法/置信水平计算的配对收益下界越过阈值；生产完整模型同样满足 |

## Common Mistakes / Red Flags

- 用模型身份、无语义 exact-tuple equality 或无解释 magic number 特化；不要误禁 shape 推导的通用指标。
- 混加不同 profile 口径、只看最慢 group、不按总 gap 贡献排名，或以相关性代替受控证据。
- 把重叠 gross effects 重复计入 ledger，或用未经 K3 校准的 bytes/cycles 给伪精确时间。
- 强迫 partition/fallback 根因变成单 CINN，或未建 default baseline 就开始调 schedule/kernel。
- 大改先实现后评审，或只报告局部 microbenchmark 提升。
- 看到结果后再选择样本、线程、统计量、置信区间算法/置信水平或阈值，或静默跳过 K3、完整模型、回归及文档。

## 完成证据

交付时逐项列出具体构建/部署/测试/benchmark 命令及退出状态、预声明协议与退出条件（含独立轮次、统计量、置信区间算法/置信水平和阈值）、双后端原始 profile、gap 排名与可对账 loss ledger、模块和完整模型 before/after 及配对置信区间、正确性/partition contract/泛化与既有回归、architect 批准及一致性核对、文档更新和所有未验证项。任一关键项缺失时只能报告未完成或受限，不能声称优化成功。

## Maintained block benchmark protocol

The historical `spacemit_ep_tile_compiler_e2e_bench_test` harness is source-only
at `test/benchmark/tile_compiler/tile_compiler_e2e_bench_test.cc`; neither tests
nor benchmarks enabled currently builds it. Migrate its removed mixed-executor
APIs and verify numerical/partition contracts before using this block protocol.
For executable whole-model baselines use the profiling and EPC tools described
above and in `build-verify`; do not report an archived harness as executed.
After migration, select cases with `--gtest_filter` and enumerate them with
`--gtest_list_tests` in the migrated executable.
Do not copy a historical fixture catalog into a new run.

Each model/thread configuration compiles separate Default/Tile executors with
identical data. The default is 1/2/4/8 workers, 3 warmups and 100 Predict samples
per backend, alternating backend order. Compilation, allocation, warmup,
validation and output writing are outside timing. `RESULT` reports microsecond
min/median/mean and Default median divided by Tile median. There is no built-in
speedup pass threshold; declare the acceptance policy before measurement.

`SPACEMIT_EP_BENCH_THREADS`, `SPACEMIT_EP_BENCH_WARMUP` and
`SPACEMIT_EP_BENCH_RUNS` override the protocol. `SPACEMIT_EP_BENCH_REPEATS`
repeats measurement with the same compiled executors, not independent processes.
`SPACEMIT_EP_BENCH_SAMPLES_PREFIX` saves paired CSV samples;
`SPACEMIT_EP_BENCH_DUMP_PREFIX` saves typed outputs and JSON metadata. Create
parent directories and use distinct prefixes for independent processes.

Warm/final output checks are enabled by default. Default is normally the
reference; integer-chain fixtures can use an independent arithmetic oracle.
`SPACEMIT_EP_BENCH_SKIP_VALIDATION=1` is explicitly performance-only evidence.
For real-payload stems, consult `SPACEMIT_EP_BENCH_STEM_DATA_DIR` handling in the
benchmark source for exact files and shapes; preserve source/input hashes and
never label synthetic data as original-model payloads. K3 freshness and idle
checks remain mandatory under build-verify. x86 runs are smoke checks only.
