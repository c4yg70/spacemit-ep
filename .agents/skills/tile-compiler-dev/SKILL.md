---
name: tile-compiler-dev
description: 追踪和实现 TileCompiler 的导入、专化、lowering、调度、融合、TCM、SPMD、代码生成与验证。
---

# TileCompiler 开发与复核

先查 [TileCompiler 设计索引](../../../doc/tile_compiler/README.md)，只打开触及的契约。任务流程由所选 Prompt 控制。L2 和 L3 的分界与独立架构检查见 `.agents/shared/risk.md`。

## 定位改变行为的层

| 问题 | 入口或依据 | 应核对的消费者 |
|---|---|---|
| 共享前端、QDQ、规范化 | `src/paddle/frontend/`、`doc/tile_compiler/frontend_canonicalization.md`、`qdq_representation.md` | PIR、Default 与 Tile 的实际支持条件、源节点映射 |
| 算法专化、权重准备 | `src/paddle/cinn/hlir/dialect/operator/transforms/`、`doc/tile_compiler/op_strategy.md` | 初始化、动态 shape 重推、共享结果及 fallback |
| lowering 与调用装配 | `src/paddle/cinn/hlir/spe/`、`doc/tile_compiler/operator_call.md` 和 `spe_kernel.md` | 生成调用、注册、实际 kernel 和 scalar |
| 调度与分块 | `loop_schedule.md`、`fusion_tile_strategy_search.md`、`tile_geometry.md` | 合法候选、编译期开销、真实选中项和回退 |
| 资源、别名和线程 | `tcm_budget_fusion_schedule.md`、`spmd_halo_rules.md`、`bufferization.md` | 带重叠生命周期的峰值、跨线程依赖、halo 和尾块 |
| 生成与运行 | `src/paddle/cinn/backends/codegen_c_spine_ir.cc`、`doc/tile_compiler/spine_epc_runtime.md` | 目标架构、部署 bundle、库和最终输出 |

表中单列文件名的文档均位于 `doc/tile_compiler/`。先用当前树定位定义和直接使用处，不依据目录名推断真正执行的后端。

## 设计和实现

1. 对相同输入保存原 IR 和路径。列出合法性条件、可调的收益选择、保持行为和不应命中的输入。证明局部参数变化没有重新定义资源或合法性。
2. 涉及调用时逐项核对 `MakeSpeCall` 的 reads、writes、attrs、参数顺序、`MakeSpeArray` 和 epilogue。EmitC 按注册表渲染。对照生成代码、lowering 装配、真实扩展 kernel 及 scalar。以接口条目核对 stride 单位，不能根据函数名重建参数。
3. 涉及融合时画清 SSA 消费者、同源视图、最后读和首次写。对照新旧分区、访存、工作区、同步及 TCM 峰值。拒绝用例要真正保留旧值的消费者。
4. 仅调整责任层。若实际需要改共享约定，返回主 Agent 重判风险。同步上述被影响的设计文档及 `doc/pir_op_def.md` 等相应契约。

## 定向验证

- 按 `doc/testing/tile_compiler_optimizer.md` 从源图驱动真实流程。先证明目标节点存在，再验改写、属性、结果消费者与输出。新分支和原路径都要能直接观察。
- 用 `build-verify` 构建，先列出 `spacemit_ep_test_backend_tile_compiler` 当前用例。Conv1d 专化可选 `--gtest_filter='OptimizerConvSpecialization.Conv1dDepthwise*'`，另外用 `spacemit_ep_test_backend_default` 的 `--gtest_filter='OperatorConvDepthwise1d.*'` 核对执行结果。例子仅适用于对应改动。检查实际命中数。
- 影响整模型执行时核对 AOT EPC。JIT 只用于单测。当前 `doc/testing/README.md` 记录的旧混合执行器测试不可作实测依据。涉及性能时参照 [performance-analysis](../performance-analysis/SKILL.md) 复验，K3 双后端差距另查 [tile-compiler-perf](../tile-compiler-perf/SKILL.md)。
