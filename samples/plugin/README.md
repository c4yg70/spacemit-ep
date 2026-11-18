# SpacemiT-EP 自定义算子插件

基于 SpacemiT-EP release 包开发、编译、运行自定义算子的最小工作流说明。

## 目录

```text
./
├── bin/
├── include/
├── lib/
├── plugin/
│   ├── CMakeLists.txt
│   ├── PLUGIN.md
│   ├── demo_customize_qgelu.py
│   ├── demo_built-in_qdq.py
│   ├── plugin_main.cc
│   ├── *_op.cc / *_op.h
│   └── test_files/
│       ├── ln_qgelu.onnx
│       ├── qdq_blk.onnx
│       └── plugin_test_model.py
└── scripts/
    ├── build_plugin.sh
    ├── run_plugin_demo.sh
    └── linux_riscv64.toolchain.cmake
```

## 最小依赖

| 依赖 | 编译期 | 运行期 |
|------|--------|--------|
| `include/spacemit_ep_plugin.h` | ✓ | - |
| `lib/libonnxruntime_ep_spacemit.so` | ✓ | ✓ |
| `lib/libonnxruntime.so` | - | ✓ |
| `plugin/CMakeLists.txt` | ✓ | - |
| `plugin/test_files/*.onnx` | - | 示例验证 |

## Quick Start

### 1. 编译 release 包内的示例 plugin

先准备交叉编译工具链：

```bash
export RISCV_ROOT_PATH=/path/to/spacemit-toolchain
bash scripts/build_plugin.sh
```

默认产物：

```text
build_plugin/libcustom_plugin.so
```

也可以显式指定 release 根目录和输出目录：

```bash
bash scripts/build_plugin.sh /path/to/spacemit-ort.riscv64.<version> /tmp/build_plugin
```

### 2. 用 perf_test 做最小验证

QEMU 环境示例：

```bash
export RISCV_QEMU_ROOT_PATH=/path/to/jdsk-qemu
bash scripts/run_plugin_demo.sh
```

该脚本会顺序执行：

- `plugin/test_files/qdq_blk.onnx`：EP内置算子 dispatch overlay 示例
- `plugin/test_files/ln_qgelu.onnx`：自定义算子 custom domain 示例

它等价于：

```bash
EP_LIB="$(pwd)/lib/libonnxruntime_ep_spacemit.so"
PLUGIN_SO="$(pwd)/build_plugin/libcustom_plugin.so"
bin/onnxruntime_perf_test \
  plugin/test_files/ln_qgelu.onnx -r 1 -x 1 -S 1 -s -c 1 \
  --plugin_ep_libs "spacemit_ep|$EP_LIB" \
  --plugin_eps SpacemiTExecutionProvider \
  --plugin_ep_options "SPACEMIT_EP_PLUGIN_LIB|$PLUGIN_SO" \
  --R "$PLUGIN_SO" -I
```

说明：

- `--R <plugin.so>`：让 ORT 调用 `RegisterCustomOps()`，接受自定义域节点。
- `SPACEMIT_EP_PLUGIN_LIB=<plugin.so>`：让 SpacemiT EP 加载插件并注册真正的计算实现。
- 内置算子 overlay 只需要 EP 侧加载；自定义算子 custom op 需要 ORT 和 EP 两侧同时加载同一个 `.so`。

## Python Demo

release 包中直接提供两份 Python demo：

### 自定义算子: `plugin/demo_customize_qgelu.py`

自定义域 `spacemit.custom::QuantizedGELU` 示例：

```bash
python3 plugin/demo_customize_qgelu.py \
  --model plugin/test_files/ln_qgelu.onnx \
  --plugin build_plugin/libcustom_plugin.so
```

运行逻辑：

1. `SessionOptions.register_custom_ops_library(plugin_so)` 注册 ORT schema。
2. 用 `ort.register_execution_provider_library()` 注册 `onnxruntime_ep_spacemit.get_library_path()`，再选取 `ep_name` 精确等于 `onnxruntime_ep_spacemit.get_ep_name()` 的设备。
3. 调用 `SessionOptions.add_provider_for_devices(devices[:1], {"SPACEMIT_EP_PLUGIN_LIB": plugin_so})`，建 session 时仅传入 `sess_options`。
4. 用随机输入跑一次推理，检查输出 shape/dtype 和有限值。

### 内置算子: `plugin/demo_built-in_qdq.py`

标准 ONNX op 上的 dispatch overlay 示例：

```bash
python3 plugin/demo_built-in_qdq.py \
  --model plugin/test_files/qdq_blk.onnx \
  --plugin build_plugin/libcustom_plugin.so
```

运行逻辑：

1. 只通过 `SPACEMIT_EP_PLUGIN_LIB` 加载插件。
2. 用同一输入分别跑 SpaceMIT EP 和 CPU EP。
3. 比较输出余弦相似度，默认阈值 `0.99`。

## C++ Quick Start

release 包内的 `plugin/CMakeLists.txt` 已经是最小可编译模板：

```bash
cmake -S plugin -B build_plugin \
  -DSPACEMIT_EP_INSTALL_DIR=$(pwd) \
  -DCMAKE_TOOLCHAIN_FILE=scripts/linux_riscv64.toolchain.cmake \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build_plugin -j$(nproc)
```

关键点：

- `SPACEMIT_EP_INSTALL_DIR` 指向 release 包根目录。
- 插件源码只依赖公开头 `include/spacemit_ep_plugin.h` 和 release 中的动态库。
- 默认生成 `libcustom_plugin.so`。

在 C++/ORT 集成里，插件加载方式如下：

```cpp
#include "onnxruntime_ep_spacemit_env.h"

Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "plugin-demo");
spacemit::RegisterSpacemiTEpLibrary(env);
Ort::SessionOptions so;
std::unordered_map<std::string, std::string> provider_options;
provider_options["SPACEMIT_EP_PLUGIN_LIB"] = plugin_path;
spacemit::AppendSpacemiTEpToSessionOptions(env, so, provider_options)
    .SetIntraOpNumThreads(1)
    .SetInterOpNumThreads(1);
```

`RegisterSpacemiTEpLibrary` 每个 `Ort::Env` 调用一次；每个 session 分别调用
`AppendSpacemiTEpToSessionOptions`，返回原来的 `Ort::SessionOptions&`，可继续链式配置。

会话辅助函数仅为未设置的 ORT session 配置补默认值：

| 配置 | 默认值 |
| --- | --- |
| `kOrtSessionOptionsQDQIsInt8Allowed` | `"1"` |
| `kOrtSessionOptionsConfigAllowInterOpSpinning` | `"0"` |
| `kOrtSessionOptionsConfigAllowIntraOpSpinning` | `"0"` |

用户通过 `so.AddConfigEntry(key, value)` 显式设置的值优先，可在调用辅助函数之前或之后设置，
但必须在创建 `Ort::Session` 之前完成。这些 session 配置不要放入 `provider_options`。
直接使用 ORT 的 `AppendExecutionProvider_V2` 时，需要由调用方设置这些 session 配置。

EP 线程配置通过 `provider_options` 覆盖设备默认值：`SPACEMIT_EP_INTER_THREAD_NUM` 默认为 `1`，
`SPACEMIT_EP_INTRA_THREAD_NUM` 默认为 SpeRT 默认 backend 的 `num_cores`。
示例中的 `SetIntraOpNumThreads` / `SetInterOpNumThreads` 配置 ORT 自身线程池，不替代 EP 线程选项。

如果模型里包含 `spacemit.custom` 这类自定义域节点，还需要在建 session 前额外注册：

```cpp
so.RegisterCustomOpsLibrary(plugin_path.c_str());
```

## 使用说明

### 自定义算子: AddOperator

```cpp
registrar->AddOperator<MyOp>("QuantizedGELU", "spacemit.custom");
```

适用场景：

- 新增自定义域算子。
- 插件负责完整 `Compile/ReCompile/KernelDispatch/Predict` 生命周期。
- 需要 `RegisterCustomOps()` 让 ORT 接受模型节点。

### 内置算子: AddDispatch

```cpp
registrar->AddDispatch<MyOp>("LayerNormalization");
```

适用场景：

- 替换 EP 已内建算子的计算实现。
- shape inference 和 output allocation 仍由 EP 内建 operator 处理。
- 不需要 ORT custom domain 注册。

### 关键文件

- `plugin/plugin_main.cc`：插件 metadata、注册入口、`RegisterCustomOps()` schema stub。
- `plugin/PLUGIN.md`：完整插件机制说明。
- `plugin/test_files/plugin_test_model.py`：生成测试模型脚本。

### 常见问题

1. 模型加载时报 `not a registered op`
   - 对 自定义算子 custom op，缺少 `--R <plugin.so>` 或 `register_custom_ops_library()`。

2. EP 没有接管节点
   - 检查是否设置 `SPACEMIT_EP_PLUGIN_LIB=<plugin.so>`。
   - 检查 plugin `.so` 与 release 包内 `libonnxruntime_ep_spacemit.so` 的 ABI 是否匹配。

3. `GetApi()` / plugin load 失败
   - 插件编译时使用的 ORT 头文件必须与 release 内运行时匹配，避免 `ORT_API_VERSION` 不一致。

更多接口细节见 `plugin/PLUGIN.md`。
