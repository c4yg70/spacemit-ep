---
name: modelzoo-maintenance
description: 新增、更新、迁移或验证 modelzoo 条目、ONNX 变体、golden 数据集、CI 用例、EPC bundle 或基准记录时使用。
---

# Modelzoo 维护

以 [Modelzoo 管理指南](../../../doc/modelzoo_management.md)为目录布局、golden、CI 用例
和数值验收的规范。先确认用户指定的模型版本、精度和变更范围，模型、数据、构建产物
和测量记录分别标明身份。

1. 核对 ONNX 及外部权重的 SHA-256，记录真实 I/O 名称、dtype 和形状。相同内容可归并，
   不同版本保留独立 ID 和匹配的 golden。用例以 `test_case_N/` 存放，参考来自独立执行器，
   记录版本、输入来源和预处理。缺失 golden 时仅跳过对应精度配置并说明原因。
2. 按指南维护入口 JSON 与分片，保留既有模型 ID。使用 CI 加载器只读校验后，
   仅验证本次影响的模型、配置和目标。参考生成或诊断用 [ONNX runner](../onnx-test-runner/SKILL.md)。
   整模型验收用 [build-verify](../build-verify/SKILL.md) 的 AOT EPC 流程，
   数值比较用 [EPC checker](../epc_model_checker/SKILL.md)。
3. 整模型验收需要新 bundle 时，只编译或刷新相应的 target/线程数组合，按
   [EPC catalog](../../../doc/tile_compiler/model_benchmark.md)记录编译器、运行时、产物和
   数据摘要。仅新增 checker 用例时，用已确认身份的现有 bundle 验证更新的数据，
   保留旧计时关联的原始输入身份，未改变的产物和性能结果继续沿用。
4. 仅在任务涉及性能时，测量前固定矩阵、输入、计时边界、重复次数、验收标准和无效样本处理。
   Default 原生基线与 AOT EPC 使用同一空闲设备、相同输入和运行条件，按轮次交替顺序。
   保留原始样本、配置、退出码、负载和亲和性证据。隔离受干扰的测量并重做受影响的完整对照。
   同后端跨版本测量遵循 [performance-analysis](../performance-analysis/SKILL.md)。仅对 K3 双后端差距叠加 [tile-compiler-perf](../tile-compiler-perf/SKILL.md)。
5. 发布完整产物前保留旧版本及其证据，传输后核对文件摘要，最后更新目录索引和结果。
   保留复现所需的命令、产物/数据身份、参考来源、原始输出和报告。
   分开记录编译、执行、数值和性能状态，标明失败、跳过和未验证项。
   临时产物按 [运行约定](../../shared/run.md)放入本次工作目录。
