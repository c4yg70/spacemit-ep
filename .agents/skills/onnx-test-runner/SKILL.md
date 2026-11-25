---
name: onnx-test-runner
description: 使用 onnx_test_runner 生成 ONNX 参考输出、核查模型输入和 golden 数据，或取得 CPU、Default 基线时使用。
---

# ONNX 测试工具

`onnx_test_runner` 用于生成 ONNX 参考输出、核对数据和诊断 CPU 或 Default 基线。
用与当前构建相匹配的 ONNX Runtime 公共 SDK 和 EP 库。整模型验收走
[build-verify 的 AOT EPC 流程](../build-verify/SKILL.md)，在导出的 bundle 上验证。
精确参数以 [ONNX runner 文档](../../../doc/tools/onnx_test_runner/README.md)和 `--help` 为准。

## 数据和调用

数据根下的每个模型目录含一个 ONNX 文件和一组 `test_case_N/` 目录。
也可直接传单个模型目录。用 `-n` 选择模型目录名，可重复。输入 `input_N.npy` 与
可选参考 `output_N.npy` 按模型 I/O 位置从零编号，检查实际数据类型和形状。
无 NPY 输入的旧用例仍可读取 TensorProto。目录和参考数据的维护见
[modelzoo-maintenance](../modelzoo-maintenance/SKILL.md)。

在能找到 runner 和对应运行库的 shell 中，将 `MODEL_DATA_DIR` 设为模型目录，
`OUTPUTS` 设为数据集之外的可写目录。生成候选参考时指定独立执行器并记录其版本。

```bash
onnx_test_runner -e cpu --output_dir "$OUTPUTS" "$MODEL_DATA_DIR"
onnx_test_runner -e cpu -a 1e-4 -t 1e-4 "$MODEL_DATA_DIR"
```

Default 对照使用 `-e SpacemiTExecutionProvider -l "$EP_LIBRARY"`，其中
`EP_LIBRARY` 为匹配目标环境的 EP 库路径。用 `-i 'SPACEMIT_EP_IMPL_BACKEND|default'`
明确选择后端，线程和其他 provider options 见[配置参考](../../../doc/configuration_reference.md)。
`-c` 指定数据集并发数，`-r` 指定重复次数。优先用 `--output_dir` 单独导出，
单独使用 `-I` 会在各用例目录写入 `actual_output_N.npy`。

## 容差和工具限制

[统一数值验收口径](../../../doc/modelzoo_management.md#数值验收口径)以每个输出为单位：

- FP32：`-a 1e-4 -t 1e-4`，逐元素比较。
- FP16：`-a 1e-3 -t 1e-3 --cosine=0.999`，该输出逐元素通过或 cosine 达标即通过。
- INT8：量化值逐元素绝对误差不超过 1（±1），或 `cosine >= 0.99`。
  runner 对整数只做精确比较，`--cosine` 只适用于浮点输出。需要 INT8 口径时，
  将实际输出导出至数据集之外，与同一输入的参考数据做独立比较，先扩宽整数再相减。
  INT8 模型的浮点输出如预先选用 cosine 口径，可使用 `-a 0 -t 0 --cosine=0.99`。

逐元素使用 `abs(actual - expected) <= atol + rtol * abs(expected)`。
`--cosine` 的默认阈值是 0.999。类型、形状不匹配不能通过 cosine 放行。
CLI 容差作用于所有输出。混合判据时导出并逐输出核验。ONNX runner 的逐元素比较
接受匹配的 NaN 和同号 Inf，数值验收还须检查输出和参考的有限性。
报告命令、参考来源、判据、每个输出的结果和 `Unchecked outputs`。
仅导出或缺少参考只证明可运行。出现差异时先检查数据、预处理与参考来源，
保留原始参考数据和失败日志。
