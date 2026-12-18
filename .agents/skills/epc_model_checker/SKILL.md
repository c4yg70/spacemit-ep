---
name: epc_model_checker
description: 使用 epc_test_runner 验证 AOT EPC bundle、比较 ONNX 或 NPY 参考输出，或导出输出做数值检查时使用。
---

# EPC 模型验证

整模型验收使用 AOT EPC bundle。ONNX 路径可生成或检查参考、提供 Default 对照。
模型和用例维护走 [modelzoo-maintenance](../modelzoo-maintenance/SKILL.md)。

## 数据与模型分离

标准布局为 `modelzoo/{model_type}/{model_name}/{dtype}`。`--dataset` 指向精度目录，
模型路径通过 `--onnx_model` 或 `--epc_model` 单独传入。精度目录可同时包含 ONNX 文件、
`epc_model_k3_t1`、`epc_model_k3_t4` 等 bundle 和测试用例。独立数据集也可只包含用例。

```text
test_case_0/
  input_0.npy
  input_1.npy       # 多输入模型
  output_0.npy      # 可选参考输出
test_case_1/
  input_0.npy
  input_1.npy
```

仍可读取历史模型目录的 `checker/case_N` 布局。测量与验证结果记录在 modelzoo 的
`_benchmarks/<run-id>/` 证据目录；`doc/tile_compiler/model_benchmark.md` 只定义协议规范。

新增用例时：

- 每组样本放在一级 `test_case_*` 子目录中；输入按模型 IO 顺序从 `input_0.npy`
  连续编号，数量、数据类型、形状匹配模型。不要从模型名的 q/f16 推断输入数据类型。
- NPY 使用 C order、小端数值类型；支持范围和动态形状规则见
  `doc/tools/README.md`。已有 TensorProto 数据可按原 dtype/shape
  转为 NPY；不要仅重命名 `.pb`。
- 参考输出同样按模型 IO 位置编号。记录模型来源/哈希、输入来源、参考后端及版本、
  预处理方式；保留原始参考数据，不能用待测结果覆盖参考来消除失败。
- 工具先加载全部样本再执行。日志和 `--output_dir` 产物放到数据集之外，避免污染参考。

## 运行与判定

构建、安装、K3 部署和设备空闲检查遵循 `.agents/skills/build-verify/SKILL.md`。
执行前确认 checker、依赖库和 EPC bundle 的架构及版本匹配。精确 CLI 契约以
`epc_test_runner --help` 和 `doc/tools/README.md` 为准。

| 模型参数 | 比较参考 |
| --- | --- |
| 仅 `--epc_model` | 数据集内已有的 `output_N.npy` |
| 仅 `--onnx_model` | 数据集内已有的 `output_N.npy` |
| 两者都有 | ONNX 执行结果；忽略数据集参考输出 |

至少指定一个模型。ONNX 默认走 CPU；`--spacemit` 才启用 EP，
`--options 'KEY|VALUE KEY|VALUE'` 只在启用 EP 时传给 provider。
`-x` 是 ORT intra-op 线程数；`--context` 是独立会话数，尽量等分样本，
每个会话在自己的线程中运行。验证多进程部署时，让每个进程创建自己的会话，
并分别记录运行结果。

示例中，`DATASET` 指向含 NPY 用例的目录，`MODEL` 和 `BUNDLE` 指向相应模型和 bundle，
`OUTPUTS` 为数据集之外的可写目录。按模型和输出精度选用相应命令。

```bash
epc_test_runner --onnx_model "$MODEL" --dataset "$DATASET" \
  --context 1 -x 1 --atol 1e-4 --rtol 1e-4

epc_test_runner --epc_model "$BUNDLE" --onnx_model "$MODEL" \
  --dataset "$DATASET" --context 1 -x 1 --atol 1e-3 --rtol 1e-3

epc_test_runner --epc_model "$BUNDLE" --dataset "$DATASET" -I --output_dir "$OUTPUTS"
```

`-I` 跳过参考加载和比较。配合 `--output_dir` 写出
`$OUTPUTS/epc_model/test_case_N/output_K.npy`。
ONNX 模式写到 `$OUTPUTS/onnx_model/` 对应路径。

## 容差和工具限制

按 [统一数值验收口径](../../../doc/modelzoo_management.md#数值验收口径)逐输出判定：

- FP32：`--atol 1e-4 --rtol 1e-4`。
- FP16：逐元素用 `--atol 1e-3 --rtol 1e-3`，或按 `cosine >= 0.999` 验收。
  CLI 每次只选一种模式，`--atol nan --rtol nan` 为固定门限的 cosine 模式。
  需要逐输出的“或”判定时，分别按同一产物、数据和参考取得两个模式的逐输出结果，
  或在导出结果上独立计算两个条件。两个进程的总退出码不能替代逐输出合并。
- INT8：量化值逐元素绝对误差不超过 1（±1），或 `cosine >= 0.99`。
  有限容差模式仍对整数做精确比较，CLI 的 cosine 门限无法设为 0.99。
  结构匹配且运行完成后，可用每个输出的 `max_abs` 与 `cosine` 按口径另行判定，
  或用 `-I --output_dir` 导出后独立比较。门限边界用原始张量计算，避免日志舍入。
  INT8 模型若输出浮点，按预先声明的数值口径比较，±1 仅用于量化值。

有限非负 `atol`/`rtol` 默认均为 `1e-5`。只传一个 NaN 是配置错误。
输出数据类型和形状必须一致。NaN/Inf 判为失败。零范数可走逐元素验证。
CLI 容差作用于所有输出。混合判据时导出并逐输出核验。
cosine 模式的 `mismatches` 是精确元素差异统计。

报告实际命令、参考来源、比较模式、样本/输出数量、`failed`、`unchecked` 和退出码。
另行比较时保留 CLI 原始结果和按统一口径计算的逐输出判定。
`0` 为执行及已有比较通过，`1` 为数值失败，`2` 为配置/输入/运行错误。
没有参考的输出只证明可运行；`unchecked > 0` 不能宣称全部输出正确。
未执行 K3 时明确标注，不将主机 ONNX 检查或交叉编译成功当作板端 EPC 通过。
