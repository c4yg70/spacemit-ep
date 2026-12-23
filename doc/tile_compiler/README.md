# TileCompiler 维护指南

本目录记录现行的编译器约定、运行时接口和模型目录。实现变更时，请同步更新对应文档。临时计划、评审、调试日志和实验报告放在 `.agents/workspace/`，已移除的历史文档可从 Git 历史中查阅。

## 编译器约定

| 主题 | 参考文档 |
| --- | --- |
| 前端导入、规范化与逻辑秩 | [前端规范化](frontend_canonicalization.md) |
| 分组前的量化表示 | [QDQ 表示](qdq_representation.md) |
| 可执行的量化语义 | [QDQ lowering](qdq_lowering.md) |
| 各算子的 lowering 与操作数约定 | [算子策略](op_strategy.md) |
| 分块计划、逻辑形状与组窗口 | [分块几何](tile_geometry.md) |
| SPMD 访问、halo和输出归属 | [SPMD Halo 规则](spmd_halo_rules.md) |
| 物理视图、偏移与调用绑定 | [存储坐标](tile_tensor_offset_model.md) |
| 缓冲区、分配、同步与生成单元 | [Bufferization](bufferization.md) |
| 融合搜索、候选分块及分组代价 | [融合与分块策略](fusion_tile_strategy_search.md) |
| TCM 容量、生命周期和调度预算 | [TCM 预算](tcm_budget_fusion_schedule.md) |
| 分块内的执行顺序、宏步长与回放 | [循环调度](loop_schedule.md) |
| 标量表达式复用和求值作用域 | [标量共享](tile_scalar_sharing.md) |
| 整算子调用与预备上下文 | [整算子](operator_call.md) |
| 内核 ABI 和生成的调用约定 | [SPE 内核 ABI](spe_kernel.md) |

修改导入或优化逻辑前先阅读前端和量化表示文档。修改分块逻辑前需结合阅读几何、存储和预算文档。ABI 细节以内核声明与实现为准。

## EPC 产品和模型维护

| 主题 | 参考文档 |
| --- | --- |
| 部署包加载、编译、并发、C/C++ 与 Python API | [EPC 运行时](spine_epc_runtime.md) |
| 机器可读的部署包格式 | [部署包模式定义](spine_epc_bundle.schema.json) |
| 模型基准测试与发布规范 | [模型基准](model_benchmark.md) |
| 编译器、校验器、ImageNet 命令行工具和数据集约定 | [EPC 工具](../tools/README.md) |

## 源码入口

- `src/backend/tile_compiler/` 实现独立的图执行器、编译会话和运行时。
- `src/backend/spine_compiled_memory.*` 与 MLIR 共用内存所有权管理逻辑。各后端仍使用自己的回调句柄。
- `src/backend/spine_executor_factory.*` 在会话级选定后端实现并派发 `CheckAndLegalizeGraph`，不做后端分区。
- `src/backend/tile_compiler/spine_tile_compiler_capability.*` 校验 TileCompiler 图，包括在检查节点前物化不可变的形状和轴。
- `src/paddle/cinn/hlir/dialect/operator/transforms/` 包含前端和分组处理流程。
- `src/paddle/cinn/hlir/framework/` 分析计划、窗口和预算。
- `src/paddle/cinn/hlir/spe/` 负责调度、存储绑定和内核 lowering。
- `src/paddle/cinn/backends/codegen_c_spine_ir.cc` 生成内核调用。
- `tools/epc_cli/` 和 `src/epc_runtime/` 分别负责编译 EPC 和独立执行。

## 验证和维护流程

构建目标、定向测试与 K3 部署见 [build-verify](../../.agents/skills/build-verify/SKILL.md)。
- `test/optimizer/` 与 `test/e2e_models/` 维护共享前端优化器单测和整模型 E2E 测试。用所选测试程序列出当前用例，历史数量仅供参考。

回归归因和分块基准测试见 [tile-compiler-perf](../../.agents/skills/tile-compiler-perf/SKILL.md)，部署包发布与性能数据更新见 [modelzoo-maintenance](../../.agents/skills/modelzoo-maintenance/SKILL.md)，用例准备和数值校验见 [epc_test_runner](../../.agents/skills/epc_model_checker/SKILL.md)。
新测量结果及对应产物标识一起记录在模型目录中，本目录不收录按日期编写的报告。

## 执行器职责边界

将提供程序选项设为 `SPACEMIT_EP_IMPL_BACKEND=tile_compiler`。
`SpineTileCompilerGraphExecutor` 导入完整的融合后 SpineGraph，持有 PIR 会话、JIT 产物和 `SpineTileCompilerRuntime`。
目标特化后，由同一组有序且仍在使用的初始化器来源决定缓冲区索引、生成的 Init 所用数量和传给主机端 Init 的临时指针数组。
Init 将预处理后的权重打包写入常量内存区。编译成功且诊断转储完成后，执行器释放对原始数据和折叠结果的引用。

常规 JIT 的副本可能在 ORT 回调返回后才首次编译，因此使用图持有的不可变源数据。其他副本各自持有引用，直到自身 Init 完成。
Tile EPC 同步导出，可在 ORT Compile 期间借用已对齐的数值初始化器。

首次得到具体形状时只编译和准备一次。仅地址改变时复用产物，后续形状变化时拒绝执行。
每次同步 Predict 都持有一个 SpeRT 流，并等待其前向计算的 Future。
生成代码的分配、性能分析和转储回调均将同一句柄解释为本实例的 `SpineTileCompilerRuntime`。
按 ID 管理的缓冲区保留到后端销毁，普通分配需显式释放。回调通过现有 ABI 返回失败信息。
组性能分析计入副本的 lane 偏移，诊断用 JIT 文件名带有每次编译的序号，避免复用模块路径。

本机和交叉编译 EPC 时，导出端均选择仅编译模式。ORT Compile 回调提供静态端口元数据，执行主机端 Init，导出打包权重和设备端 Forward DSO。Forward 由独立运行时加载并执行。
