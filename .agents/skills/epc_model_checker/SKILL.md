---
name: epc_model_checker
description: 使用 epc_test_runner 对 EPC bundle 或 ONNX 模型运行 NPY 数据集、写出推理结果或比较参考输出。适用于 atol/rtol 和 cosine 判定。
---

# EPC Test Runner

For recurring catalog updates, paired performance measurements and publication
of model/checker artifacts, use `.agents/skills/epc-model-maintenance/SKILL.md`.
This skill owns checker invocation and numerical/data-format semantics.

## 数据与模型分离

The standard layout is `modelzoo/{model_type}/{model_name}/{dtype}`. Point
`--dataset` at the dtype directory. Pass a model path independently with
`--onnx_model` or `--epc_model`. The dtype directory can contain the ONNX file
and `epc_model_k3_t1`, `epc_model_k3_t4` bundle directories alongside the cases.
Standalone datasets can contain just the cases.

```text
test_case_0/
  input_0.npy
  input_1.npy       # multi-input models
  output_0.npy      # optional reference
test_case_1/
  input_0.npy
  input_1.npy
```

The historical model-catalog `checker/case_N` layout remains readable.
Record model, bundle and dataset hashes and validation status in
`doc/tile_compiler/model_benchmark.md`.

新增 case 时：

- 每组样本放在一级 `test_case_*` 子目录中；输入按模型 IO 顺序从 `input_0.npy`
  连续编号，数量、dtype、shape 匹配模型。不要从模型名的 q/f16 推断输入 dtype。
- NPY 使用 C order、小端数值类型；支持范围和动态 shape 规则见
  `tools/README.md`。已有 TensorProto 数据可按原 dtype/shape
  转为 NPY；不要仅重命名 `.pb`。
- 参考输出同样按模型 IO 位置编号。记录模型来源/哈希、输入来源、参考后端及版本、
  预处理方式；保留原始 golden，不能用待测结果覆盖参考来消除失败。
- 工具先加载全部样本再执行。日志和 `--output_dir` 产物放到数据集之外，避免污染参考。

## 运行与判定

构建、安装、K3 部署和设备空闲检查遵循 `.agents/skills/build-verify/SKILL.md`。
执行前确认 checker、依赖库和 EPC bundle 的架构及版本匹配。精确 CLI 契约以
`epc_test_runner --help` 和 `tools/README.md` 为准。

| 模型参数 | 比较参考 |
| --- | --- |
| 仅 `--epc_model` | 数据集内已有的 `output_N.npy` |
| 仅 `--onnx_model` | 数据集内已有的 `output_N.npy` |
| 两者都有 | ONNX 执行结果；忽略数据集参考输出 |

至少指定一个模型。ONNX 默认走 CPU；`--spacemit` 才启用 EP，
`--attr 'KEY|VALUE KEY|VALUE'` 只在启用 EP 时传给 provider。
`-x` 是 ORT intra-op 线程数；`--context` 是独立会话数，尽量等分样本，
不是每个样本重复运行次数。先用 `--context 1` 验证；测试并发前确认目标 EPC
runtime 允许多会话重叠执行，不能把单会话通过说成并发通过。

示例（`DATASET`、`MODEL` 和 `BUNDLE` 分别指定）：

```bash
epc_test_runner --onnx_model "$MODEL" --dataset "$DATASET" \
  --context 1 -x 1 --atol 0.01 --rtol 0.01

epc_test_runner --epc_model "$BUNDLE" --onnx_model "$MODEL" \
  --dataset "$DATASET" --context 1 -x 1 --atol nan --rtol nan

epc_test_runner --epc_model "$BUNDLE" --dataset "$DATASET" -I --output_dir "$OUTPUTS"
```

`-I` 跳过参考加载和比较，写出 `$OUTPUTS/epc_model/test_case_N/output_K.npy`。
ONNX 模式写到 `$OUTPUTS/onnx_model/` 对应路径。

有限非负 `atol`/`rtol`（默认均为 `1e-5`）使用逐元素误差判定，整数要求精确相等。
两者同时为 `nan` 时改为 **cosine >= 0.999 通过**，不是跳过正确性验证；
只传一个 NaN 是配置错误。零范数或含 NaN/Inf 的张量在 cosine 模式下失败。
cosine 模式的 `mismatches` 是精确元素差异统计，不决定是否通过。

报告实际命令、参考来源、比较模式、样本/输出数量、`failed`、`unchecked` 和退出码：
`0` 为执行及已有比较通过，`1` 为数值失败，`2` 为配置/输入/运行错误。
没有参考的输出只证明可运行；`unchecked > 0` 不能宣称全部输出正确。
未执行 K3 时明确标注，不将主机 ONNX 检查或交叉编译成功当作板端 EPC 通过。
