# SpacemiT-EP 发布包

本包通过 ONNX Runtime 标准 plugin EP API 加载 SpacemiT EP。版本以包内 `VERSION_NUMBER` 为准；
当前源码匹配 ONNX Runtime 1.31.1，运行时和 EP 必须使用匹配的架构、系统及 API 版本。

## 目录

```text
.
├── VERSION_NUMBER
├── manifest.json
├── bin/          # onnxruntime_ep_demo、onnx_test_runner；可选 perf 工具
├── include/      # ORT 公共头文件、生成的 onnxruntime_ep_spacemit_env.h、spacemit_ep_plugin.h
├── lib/          # libonnxruntime.so、libonnxruntime_ep_spacemit.so 及版本链接
├── python/       # onnxruntime_ep_spacemit wheel
├── samples/      # C++ / Python 示例和双语指南
├── tools/        # NPY 测试用例生成工具
├── plugin/       # 自定义算子插件模板、demo 与测试模型
└── scripts/      # 示例构建与运行脚本
```

`onnxruntime_perf_test` 仅在打包使用的 ORT SDK 提供该工具时包含。
发布包包含 `libspacemit_core.so` 及其匹配的 SpeRT 运行时，需将包内 `lib/` 放入加载路径。

## 在目标板运行

以下命令从解压后的发布包根目录执行。将 `MODEL_PATH` 设为 ONNX 模型路径。
若使用独立部署的 SpeRT，将 `SPERT_LIB_DIR` 指向它的库目录。

```bash
export LD_LIBRARY_PATH="$PWD/lib${SPERT_LIB_DIR:+:$SPERT_LIB_DIR}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export SPACEMIT_EP_LIB="$PWD/lib/libonnxruntime_ep_spacemit.so"
./bin/onnxruntime_ep_demo --model "$MODEL_PATH" \
    --options 'SPACEMIT_EP_INTRA_THREAD_NUM|4' --runs 50
```

`--options` 使用空格分隔的 `KEY|VALUE` 形式传递 SpacemiT EP 选项。`-x` 设置 ORT intra-op
线程数，默认 1。`--runs` 设置预热后的计时运行次数。`--profile_prefix` 加上模型名后用于
ORT profile 和优化模型的输出路径。模型名默认取文件名去除扩展名，可用 `--name` 覆盖。

C++ 示例支持在同一会话内提交并发请求。使用 `-c 2` 或 `--concurrency 2` 时，EP inter 线程数默认为 2，
也可通过 `--options` 显式设置。

```bash
./bin/onnxruntime_ep_demo --model "$MODEL_PATH" \
    --options 'SPACEMIT_EP_INTRA_THREAD_NUM|4' --runs 50 --concurrency 2
```

C++ 示例还支持 `--image` 为单个 float32 NCHW 输入加载图像，使用逗号分隔的 `--mean`
和 `--std` 设置通道归一化。用 `--input_shapes "1,3,224,224;1,3,32,32"`
按模型输入顺序指定形状。

安装匹配的 ONNX Runtime 和 SpacemiT EP Python 包后，可运行使用相同参数风格的 Python 单路示例。

```bash
python3 samples/onnxruntime_ep_demo.py --model "$MODEL_PATH" \
    --options 'SPACEMIT_EP_INTRA_THREAD_NUM|4' --runs 50
```

## onnx_test_runner 精度测试

本包的 `onnx_test_runner` 来自 EP 项目的 `tools/onnx_test_runner`，使用 ORT 公共 SDK。
`MODEL_DATA_DIR` 内应包含一个 `.onnx` 或 `.ort` 模型，以及 `test_data_set_*` 或 `test_case_*`
子目录。输入使用从 `0` 连续编号的 `input_N.npy`，参考使用可选的 `output_N.npy`。
编号按模型 I/O 顺序。尚未迁移的 PB 用例仍可读取。

```bash
./bin/onnx_test_runner -e cpu "$MODEL_DATA_DIR"
./bin/onnx_test_runner \
    -l "$SPACEMIT_EP_LIB" -e SpacemiTExecutionProvider \
    -i "SPACEMIT_EP_INTRA_THREAD_NUM|4 SPACEMIT_EP_INTER_THREAD_NUM|2" \
    -C "session.qdqisint8allowed|1 session.inter_op.allow_spinning|0 session.intra_op.allow_spinning|0" \
    -c 2 -r 3 "$MODEL_DATA_DIR"
```

`-c` 控制同一 Session 并发执行的数据集数，`-r` 控制每组重复次数，每次都比较输出。
汇总按数据集计数，`Completed runs` 单独记录实际完成的推理次数。
浮点误差默认为 `atol=rtol=0.001`，可通过 `-a` / `-t` 设置；整数、布尔和字符串精确比较。
可加 `--cosine` 启用默认阈值 `0.999`，或用 `--cosine 0.9999` 指定阈值。
启用后，每个浮点输出只需满足“全部元素满足 rtol/atol”或“cosine ≥ 阈值”之一；
形状和类型仍须一致。cosine 按整个输出张量计算，零范数或非有限数不能靠 cosine 放行。
失败、不支持或空数据均返回非零。默认允许未接管节点回退 CPU，可通过
`-C "session.disable_cpu_ep_fallback|1"` 要求全图由 EP 执行。
仅支持稠密张量数据，不支持 `config.txt` 覆盖或打包的 `inputs.pb/outputs.pb`。
`-I` 仅推理并在用例内保存 `actual_output_N.npy`。也可以用 `--output_dir DIR`
把结果保存到指定目录。更多参数见 `-h`。

## ONNX Runtime 性能测试

工具通过标准 plugin 参数注册 EP，不使用旧的内置 provider 入口。先枚举设备：

```bash
./bin/onnxruntime_perf_test \
    --plugin_ep_libs "spacemit_ep|$SPACEMIT_EP_LIB" \
    --list_ep_devices
```

确认输出中有 `SpacemiTExecutionProvider`，metadata 中的 `version` 与包内版本一致，然后运行：

```bash
./bin/onnxruntime_perf_test \
    --plugin_ep_libs "spacemit_ep|$SPACEMIT_EP_LIB" \
    --plugin_eps SpacemiTExecutionProvider \
    --plugin_ep_options "SPACEMIT_EP_INTRA_THREAD_NUM|4 SPACEMIT_EP_INTER_THREAD_NUM|1" \
    -C "session.qdqisint8allowed|1 session.inter_op.allow_spinning|0 session.intra_op.allow_spinning|0" \
    -x 1 -y 1 -m times -r 50 -I "$MODEL_PATH"
```

| 参数 | 含义 |
| --- | --- |
| `--plugin_ep_libs` | `注册名\|共享库路径`，此处注册名为 `spacemit_ep` |
| `--plugin_eps` | factory 返回的准确 EP 名称：`SpacemiTExecutionProvider` |
| `--plugin_ep_options` | EP 配置，使用空格分隔的 `key\|value` |
| `-C` | ORT session 配置，不加 EP 前缀 |
| `-x` / `-y` | ORT 自身 intra / inter 线程数，与 EP 线程数独立 |
| `-m times -r 50` | 固定执行 50 次；也可使用 `-m duration -t 10` |
| `-I` | 生成测试输入，用于性能测试，不做精度比较 |
| `-f "batch:1"` | 按模型实际使用的动态维度名指定大小 |
| `-p profile_prefix` | 导出 ORT profile，用于检查节点分配与耗时 |

FP32、FP16、INT8 模型使用相同的调用方式，替换 `MODEL_PATH` 即可。
省略 `--plugin_ep_options` 时，EP inter 默认为 `1`，intra 默认为 SpeRT 默认 backend 的 `num_cores`。
用户显式传入的 provider options 优先。未被 EP 接管的节点允许回退到 CPU。

perf 工具不经过 `onnxruntime_ep_spacemit_env.h` 的 C++ 辅助函数，因此需要用 `-C` 显式设置上面的 session 参数。
若发布包没有 perf 工具，使用构建该包时匹配的 ORT SDK 中的 `bin/onnxruntime_perf_test`。

## C++ 接入

```cpp
#include "onnxruntime_ep_spacemit_env.h"

Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "demo");
spacemit::RegisterSpacemiTEpLibrary(env);  // Once per environment.
Ort::SessionOptions options;
std::unordered_map<std::string, std::string> provider_options{
    {"SPACEMIT_EP_INTRA_THREAD_NUM", "4"},
};
spacemit::AppendSpacemiTEpToSessionOptions(env, options, provider_options)
    .SetIntraOpNumThreads(1)
    .SetInterOpNumThreads(1);
Ort::Session session(env, "model.onnx", options);
```

辅助函数使用公共 ORT API，并返回原来的 `Ort::SessionOptions&`。
它只为缺失的 session 配置补默认值：int8 QDQ 为 `1`，inter/intra spinning 为 `0`。
用户通过 `AddConfigEntry` 设置的值优先，可在调用辅助函数之前或之后设置，但必须在创建 Session 之前完成。
EP 选项通过 `provider_options` 设置，不要把 ORT session 配置放入其中。

`onnxruntime_ep_spacemit_env.h` 由 `.h.in` 生成，公开版本宏 `SpaceMITPROVIDER_VERSION` 和
构建日期宏 `SpaceMITPROVIDER_BUILD_DATE`。加载路径默认取 `SPACEMIT_EP_LIB`，也可作为注册函数的第二个参数传入。

## Python 接入

Python 发行包名为 `onnxruntime-ep-spacemit`，导入名为 `onnxruntime_ep_spacemit`。

安装目标架构对应的 ONNX Runtime 和 SpacemiT wheel；ONNX Runtime wheel 需单独提供：

```bash
python3 -m venv .venv
.venv/bin/python -m pip install "$ORT_WHEEL" python/onnxruntime_ep_spacemit-*.whl
```

```python
import numpy as np
import onnxruntime as ort
import onnxruntime_ep_spacemit

ort.register_execution_provider_library("spacemit_ep", onnxruntime_ep_spacemit.get_library_path())
device = next(d for d in ort.get_ep_devices() if d.ep_name == onnxruntime_ep_spacemit.get_ep_name())
options = ort.SessionOptions()
options.add_session_config_entry("session.qdqisint8allowed", "1")
options.add_session_config_entry("session.inter_op.allow_spinning", "0")
options.add_session_config_entry("session.intra_op.allow_spinning", "0")
options.add_provider_for_devices([device], {"SPACEMIT_EP_INTRA_THREAD_NUM": "4"})
session = ort.InferenceSession("model.onnx", sess_options=options)

# Use the actual shapes and types required by the model.
input_data = np.ones((1, 3, 224, 224), dtype=np.float32)
outputs = session.run(None, {session.get_inputs()[0].name: input_data})
```

导入 `onnxruntime_ep_spacemit` 只提供库路径和 EP 名称查询，不自动注册或修改 ORT。
配置 `add_provider_for_devices` 后，不要再用 `providers=` 覆盖它。
Python 扩展无需独立的 `libonnxruntime.so`，EP 仍需匹配的 SpeRT 运行时。

## 编译发布包中的示例

各示例的构建和运行命令见 [samples 指南](samples/README_CN.md)。

宿主机交叉编译 RISC-V 示例：

```bash
export RISCV_ROOT_PATH="$TOOLCHAIN_ROOT"
bash scripts/build_samples_riscv64.sh
```

x86 发布包可用 `bash scripts/build_samples_local.sh`。
工具链默认来自包内对应平台的脚本，也可通过 `CMAKE_TOOLCHAIN_FILE` 指定。

QEMU 可用于功能调试，性能数据应在目标板上测量：

```bash
"$RISCV_QEMU_ROOT_PATH/bin/qemu-riscv64" \
    -L "$RISCV_ROOT_PATH/sysroot" \
    -cpu max,vlen=256,elen=64,vext_spec=v1.0 \
    ./bin/onnxruntime_ep_demo --model "$MODEL_PATH" \
    --options 'SPACEMIT_EP_INTRA_THREAD_NUM|4' --runs 1
```

## 自定义算子插件

EP 库与自定义算子插件是两层不同的库。先构建包内示例插件：

```bash
export RISCV_ROOT_PATH="$TOOLCHAIN_ROOT"
bash scripts/build_plugin.sh
```

默认产物为 `build_plugin/libcustom_plugin.so`。
在目标板运行 `bash scripts/run_plugin_demo.sh`；在宿主机通过 QEMU 运行时还需设置 `RISCV_QEMU_ROOT_PATH`。

接入自定义算子时，通过 `SPACEMIT_EP_PLUGIN_LIB` 让 EP 加载插件；模型包含新的自定义域算子时，
还需在创建 Session 前通过 `RegisterCustomOpsLibrary` 注册 ORT schema。
perf 工具对应参数为 `--plugin_ep_options "SPACEMIT_EP_PLUGIN_LIB|共享库路径"` 和 `-R 共享库路径`。
仅覆盖内置算子 dispatch 时不需要额外注册 schema。

更多说明见[插件快速上手](plugin/README.md)和[插件开发指南](plugin/PLUGIN.md)。
示例构建配置位于包内的 `plugin/CMakeLists.txt`。

### TileCompiler compiler kit

Release packages include the installed `ccpkg/` and `cc_env.sh`.
They also include the precompiled
`bin/epc_cli` for the package architecture. `scripts/build.sh`
enables tools in both developer and release builds. Packaging fails if an
EPC/CINN install lacks this CLI; build and install it with
`SPACEMIT_EP_BUILD_TOOLS=ON` before packaging.
Source `cc_env.sh` from the extracted package or pass its `ccpkg/` directory to
the EPC compiler with
`--options "SPACEMIT_EPC_DEVICE_CCPKG_DIR|$CCPKG"`. The x86_64 kit includes both x86_64 and
riscv64 core libraries; the riscv64 kit includes the riscv64 libraries. Their
SONAME links and `target.txt` capability records are preserved.
Both the SDK and kit include the pinned DLPack header and license in their
`include/dlpack/` directory. The EPC C/C++ SDK is `spacemit_epc.h`.
Regenerate bundles for schema version 1 and rebuild clients and plugins
with the headers from the matching release.

The C++ toolchain is a separate dependency. SpeRT is included in the packaged
core library. Configure the
external RISC-V toolchain with `RISCV_ROOT_PATH` and pass its compiler through
`--options "SPACEMIT_EPC_DEVICE_CXX|$RISCV_ROOT_PATH/bin/riscv64-unknown-linux-gnu-g++"`
when cross-compiling EPC bundles.
EPC validation tools `epc_test_runner` and `epc_imagenet_test` are installed
to `bin/` when EPC and tools are enabled. The release packaging script does not
currently copy these tools into release packages.

For example, on an x86_64 host, use the packaged CLI to compile for K3:

```bash
export HOST_PACKAGE="$PWD/spacemit-ort.x86_64.2.1.0-a2"
LD_LIBRARY_PATH="$HOST_PACKAGE/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  "$HOST_PACKAGE/bin/epc_cli" \
  --model model.onnx --output bundle-t4 --threads 4 --target spacemit-k3 \
  --options "SPACEMIT_EPC_DEVICE_CXX|$RISCV_ROOT_PATH/bin/riscv64-unknown-linux-gnu-g++ SPACEMIT_EPC_DEVICE_CCPKG_DIR|$HOST_PACKAGE/ccpkg"
```

Set `HOST_PACKAGE` to the extracted package directory for the release in use.
The CLI also accepts `--help` to list its options.


#### Standalone EPC Python inference

The optional `python/spacemit_epc-*.whl` provides `spacemit_epc.InferenceSession`
for already compiled EPC bundles. Install the wheel matching the device platform:

```sh
python3 -m pip install python/spacemit_epc-*.whl
```

```python
import numpy as np
import spacemit_epc

with spacemit_epc.InferenceSession("bundle") as session:
    descriptor = session.get_inputs()[0]
    outputs = session.run(None, {descriptor.name: np.load("input_0.npy")})
```

This package includes the standalone EPC runtime and core libraries and requires
NumPy; ONNX Runtime and onnxruntime-ep-spacemit are unnecessary. Inputs must match
the model's names, shapes and dtypes. Outputs remain valid after another run or session close.
The compiled bundle determines the worker count (`session.grid_size`). One session
rejects overlapping calls; use its context manager for deterministic cleanup.
Build the wheel with `SPACEMIT_EP_BUILD_EPC_PYTHON=ON` and CMake target
`spacemit_epc_python_wheel`. This is an inference interface, not an ONNX compiler.
