# onnx_test_runner

基于 ONNX Runtime **公共 C++ API** 的精简精度测试工具，仅支持 CPU 和标准 plugin EP。
不编译、包含或链接 ONNX Runtime 的内部源码；TensorProto 解析使用独立的 ONNX/protobuf。
最低支持 ONNX Runtime 1.31.1 SDK（默认使用项目配置的预编译 SDK）。

## 构建

项目构建通过 `SPACEMIT_EP_BUILD_TOOLS=ON` 启用，`scripts/build.sh` 默认启用。
安装和发布包中的路径为 `bin/onnx_test_runner`。

也可从本仓库单独构建工具，只需工具代码和已安装的依赖。

```bash
cmake -S tools/onnx_test_runner -B build/onnx_test_runner \
    -DCMAKE_BUILD_TYPE=Release \
    -DONNXRUNTIME_INSTALL_DIR="$ORT_SDK" \
    -DONNX_DIR="$ONNX_PREFIX/lib/cmake/ONNX" \
    -DProtobuf_DIR="$PROTOBUF_PREFIX/lib/cmake/protobuf"
cmake --build build/onnx_test_runner --parallel
cmake --install build/onnx_test_runner --prefix "$INSTALL_PREFIX"
```

交叉编译时另传 `-DCMAKE_TOOLCHAIN_FILE=...`；三个依赖必须面向相同目标平台。
ORT SDK 的公共头文件可位于 `include/` 或 `include/onnxruntime/`。
ONNX/protobuf 的静态或动态链接方式由其安装包决定；运行时需能找到对应动态库。
CPU 模式不加载 EP，也不需要 SpeRT。

## 数据与运行

支持直接指定模型文件，或递归搜索包含模型的目录：

```text
classification/resnet50/fp32/
├── resnet50.onnx
├── test_case_0/
│   ├── input_0.npy
│   └── output_0.npy
└── test_case_1/
    └── input_0.npy
```

每个模型目录应有一个 `.onnx` 或 `.ort` 文件。NPY 按模型的输入和输出顺序编号，
输入从零连续编号且须覆盖全部模型输入。输出参考按索引独立提供。未提供参考的输出
仍会执行，汇总在 `Unchecked outputs` 中。旧 `test_data_set_*` 和 PB-only 用例仍可读取，
PB 按 TensorProto 名称匹配，空名称按编号匹配。同一用例出现 NPY 输入时使用 NPY 参考。

可用 `tools/onnx_test_runner/create_onnx_test_runner_cases.py` 为静态形状的 ONNX 模型生成 NPY 输入和
CPU 参考输出。运行环境需要 Python、NumPy 和 ONNX Runtime。脚本会重建目标目录，
请将 `OUTPUT_DIR` 设为专用目录。

```bash
python3 tools/onnx_test_runner/create_onnx_test_runner_cases.py \
    -m "$MODEL_PATH" -o "$OUTPUT_DIR" -n 5
```

```bash
export LD_LIBRARY_PATH="$ORT_SDK/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# CPU reference comparison.
onnx_test_runner -e cpu "$MODEL_DATA_DIR"

# Plugin EP comparison; SpeRT must also be on the loader's search path.
onnx_test_runner \
    -l "$SPACEMIT_EP_LIB" -e SpacemiTExecutionProvider \
    -i "SPACEMIT_EP_INTRA_THREAD_NUM|4 SPACEMIT_EP_INTER_THREAD_NUM|2" \
    -C "session.qdqisint8allowed|1 session.inter_op.allow_spinning|0 session.intra_op.allow_spinning|0 optimization.disable_specified_optimizers|WeightBiasQuantization" \
    -c 2 -r 3 "$MODEL_DATA_DIR"
```

EP 通过 `RegisterExecutionProviderLibrary` 注册，从 `GetEpDevices` 中选择首个名称匹配的设备，
再通过 `AppendExecutionProvider_V2` 加入 Session。`-e` 必须是 factory 返回的完整名称。
选择 `SpacemiTExecutionProvider` 且 `-C` 未指定 `optimization.disable_specified_optimizers` 时，
工具默认将它设为 `WeightBiasQuantization`，避免 ORT 提前把浮点偏置舍入为 INT32。
显式传入的完整禁用列表优先。CPU 和其他 EP 沿用各自设置。INT8 QDQ 和 spinning 仍由 `-C` 指定。
未接管的节点默认允许 ORT 回退 CPU；检查全图 EP 支持时，可在 `-C` 中增加
`session.disable_cpu_ep_fallback|1`。

## 参数与判定

| 参数 | 含义 |
| --- | --- |
| `-l PATH -e NAME` | 加载一个 plugin EP；默认 `-e cpu` |
| `-i "key\|value ..."` | Provider options；CPU 模式不接受此参数 |
| `-C "key\|value ..."` | ORT Session 配置 |
| `-R PATH` | 加载自定义算子 schema 库，可重复 |
| `-c N` | 同一 Session 中同时运行的数据集数量，默认 1 |
| `-r N` | 每组数据重复运行次数，每次都比较，默认 1 |
| `-n NAME` | 按模型目录名筛选，可重复；允许省略 `test_` 前缀 |
| `-m N` | 最少数据集总数，默认 1；空数据永远失败 |
| `-t RTOL -a ATOL` | 相对、绝对误差，分别默认为 `0.001` |
| `--cosine [THRESHOLD]` | 启用浮点 cosine 通过条件；省略阈值时为 `0.999`，也支持 `--cosine=0.9999` |
| `-o LEVEL` | 优化级别 `0/1/2/3/99`，默认 99 |
| `-A` / `-M` | 禁用 CPU arena / memory pattern |
| `-x` | 启用 ORT 并行图执行；默认串行，CPU intra/inter 线程均为 1 |
| `-I` | 仅推理，将最后一次结果写为用例里的 `actual_output_N.npy` |
| `--output_dir DIR` | 仅推理，将最后一次结果写为目标目录下的 `test_case_N/output_K.npy` |
| `-v` / `-h` | 详细日志 / 帮助 |

模型按顺序执行，`-j` 仅接受 `1`。`-c` 和 `-r` 可组合；例如 4 组数据、`-c 2 -r 3`，
全部通过时汇总 `Total test cases: 4`、`Succeeded: 4`、`Completed runs: 12`。
一个数据集失败后继续其余数据集和模型。若同时指定多个模型，`--output_dir` 会按
所选模型的共同父目录保留相对模型文件路径，再为各模型创建用例输出子目录。

```bash
onnx_test_runner "$MODEL_DATA_DIR" --output_dir "$OUTPUTS"
```


输出形状和类型必须完全一致。浮点元素按
`abs(actual - expected) <= ATOL + RTOL * abs(expected)` 比较，双方 NaN 或同号无穷视为相等；
整数、布尔和字符串精确比较。首次不匹配时报告输出名、元素位置和数值。

传入 `--cosine` 后，每个浮点输出按以下“或”关系判定：

```text
全部元素满足 rtol/atol  或  cosine(actual, expected) >= THRESHOLD
```

cosine 将当前输出展平计算，支持 float32/64、float16 和 bfloat16；每个输出、每次重复都必须通过。
不传此参数时仅使用原有比较规则。阈值必须是 `[-1, 1]` 内的有限数；
形状或类型不匹配不能通过 cosine 放行，整数、布尔和字符串仍要求精确一致。
零范数或 NaN/Inf 使 cosine 无定义时，只能依靠原有比较规则通过。
两种条件均未满足时，错误中保留逐元素差异，并追加 cosine 分数与阈值或无法计算的原因。

```bash
onnx_test_runner --cosine -- "$MODEL_DATA_DIR"        # Default threshold: 0.999.
onnx_test_runner --cosine 0.9999 "$MODEL_DATA_DIR"     # Explicit threshold.
```

`--` 可用于分隔参数和模型路径，避免数字开头的路径被当作可选阈值。

NPY 支持 C order、小端 float16/32/64、int/uint8/16/32/64、bool、标量和空张量。
旧 TensorProto 也支持 bfloat16 和 string，
含 raw 和 typed payload、标量与空张量。未实现 Sequence/Map/Optional/sparse 数据、
低位宽和复数类型、分段或外部存储的测试 TensorProto、打包的 `inputs.pb/outputs.pb`，
以及 `config.txt` 覆盖。模型自身的外部权重仍由 ORT 加载。

全部数据通过返回 `0`；测试失败或不支持的数据返回 `1`；参数、数据发现或 plugin 注册错误返回 `2`。
空选择、无测试数据、加载失败与 `Not implemented` 都不会视为成功。
`-I` 成功只说明推理和保存完成，不代表精度验证通过。
