---
name: default-operator-dev
description: 为 Default 后端新增 ONNX 算子、扩大已有算子的支持范围，或修改其 PIR 导入、Item、dispatch、布局和运行时行为时使用。
---

# Default 后端算子开发

以 [Default 算子开发指南](../../../doc/operator_development_guide.md)为实现和接口依据。
按[风险协议](../../shared/risk.md)核对变更边界和评审要求。共享 PIR 需要核对两个后端的消费者。涉及编译器时参阅 [TileCompiler 开发](../tile-compiler-dev/SKILL.md)。

## 1. 明确语义和支持范围

- 找一个同族实现，从 ONNX 源节点追到实际 kernel。写清 domain、opset、输入输出槽位、可选输入、
  属性缺省值、dtype、形状、布局及常量要求。先选一个能区分正确与错误结果的独立参考用例。
- 核对 `SpineOpManager` 的共享候选条件，以及 `CheckAndLegalizeDefaultGraph` 对实际分区的校验。
  共享白名单不保证各后端都能编译，也不能保证已交给 EP 的节点自动回退到 CPU。
  仅 Default 支持时，按各后端实际能力记录范围。
- `SpineGraphImporter` 将源节点转换为 PIR，保留端口、可选槽位和结果顺序。
  优先复用已有 PIR 语义。新增或修改 schema 时，核对注册、验证、形状推导及所有受影响的消费者。
  共享前端改动同时核对 TileCompiler。

修改秩限制时，分开核对 [DDim 的表示范围](../../../doc/supported_operators.md#default-rank)、
源算子准入和消费者限制。对 Reshape，形状向量的长度决定目标秩，验证时让末轴影响输出形状，并保留超限拒绝用例。

## 2. 实现 Item 和 dispatch

| 层级 | 处理方式 |
| --- | --- |
| Item | 在 `OperatorManager` 按实际 `pd_op.*` 名称注册 `OperatorSpec`。单纯转发使用现有工厂适配器。需要按精度或槽位选择时，使用读取 `DispatchInputs` 的具名工厂，并在 `operator_def.h` 声明跨文件接口。 |
| Dispatch | 将工厂声明放在 `impl/operator_dispatch.h`，实现放在同族 `impl/*.cc`。按当前描述更新调度几何、任务划分和临时存储，通过 `WorkspaceBytes()` 报告所需外部工作区。 |
| Kernel | 从 [OKF 索引](../../../doc/okf-helper/references/INDEX.md)查实际注册的实现，核对 dtype、stride 单位、对齐、连续性、尾部和别名。缺少 kernel 时收窄准入范围，或按 [扩展 kernel 开发](../kernel-ext-dev/SKILL.md)补齐。 |

例如，ONNX `Sub` 导入为 `pd_op.subtract`，经 `SelectBinaryDispatch` 和
`CreateBinaryDispatch` 进入二元计算。左标量广播用例可检查操作数顺序是否被误换。

同签名调用可以复用执行计划。`Run` 从当前绑定的 `DLTensor` 取地址，避免缓存上一次的输入输出地址。
静态形状在分区编译期完成派发与分配。动态签名未命中时，核对 `PrepareShape` 与 `KernelReDispatch` 是否刷新形状、布局、工作区和任务划分。
图端口使用紧凑张量，用合法的内部视图验证带间距的访问。对量化算子逐输入核对 scale、zero point、
编码轴和舍入边界。涉及常量准备时，沿 `pd_op.module_init` 确认准备结果及其运行期消费者。

## 3. 验证并更新文档

- 用 `spacemit_ep_test_backend_default` 加 `--gtest_filter` 选择受影响的算子、准入或布局用例。
  新增测试文件时，在 `test/backend/default/CMakeLists.txt` 显式登记。
  通过 `GraphBuilder`、`RunGraph` 和独立参考断言输出值、dtype、形状。
  验证计划选择时断言 dispatch 名称。如果 `Run` 仍可能回退，再用调用记录或断点证明实际路径。
  调整协作调度时检查无输出行的参与者和逻辑任务多于物理线程的情况。
  见 [Default 形状与调度用例](../../../doc/testing/README.md#default-rank-and-attention)。
- 修改重绑或动态形状时，用 `RunGraphSequence` 在同一执行器上验证同签名换地址，
  以及受支持的形状 A → B → A。改动内部布局时，选运行时用例验证输入和输出各自的 pitch，以及未写区域。
- 新增 ONNX 支持时，用独立参考的最小 Default 子图核对实际 EP 分区。
  全 EP 用例可关闭 CPU 回退，混合用例核查实际分区。整模型验收按
  [构建和验证](../build-verify/SKILL.md)走 AOT EPC。
- 按实际支持更新 [ONNX 算子支持表](../../../doc/supported_operators.md)，PIR schema 变化同步
  [PIR 算子定义](../../../doc/pir_op_def.md)。交付时记录注册点、已有证据和未验证范围。
