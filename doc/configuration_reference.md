# SpacemiT-EP 配置参数参考

## Provider Options

Provider Options 可通过两种方式设置：
1. **代码传入**: C++/Python 中通过 `provider_options` map 设置
2. **环境变量**: 支持环境配置的选项使用同名变量，代码传入优先；实现后端选择仅允许 Provider Option。

---

### Implementation backend

Select one implementation per EP instance with the provider option
`SPACEMIT_EP_IMPL_BACKEND`: `default` (the default), `default_legacy`,
`tile_compiler`, or `mlir`. The selection is immutable for the session and
applies to every fused graph and execution replica. ORT capability partitioning
uses the shared union whitelist, independently of the selected implementation.
After import, Compile checks the complete SpineGraph against that implementation
and reports unsupported nodes before constructing the selected executor. There is no internal backend partitioning or fallback to another
SpacemiT implementation. An unavailable MLIR backend is a configuration error.

This option is provider-only; there is no same-name environment override.
`SPERT_BACKEND` independently selects hardware. The removed
`SPACEMIT_EP_DEBUG_DEFAULT_V2` and `SPACEMIT_EP_DISABLE_TILE_COMPILER` options or
nonempty environment settings produce a migration error. EPC explicitly selects
`tile_compiler`; legacy execution plugins require `default_legacy`.

`default` is the PIR implementation in `src/backend/default/`, formerly named
DefaultV2. `default_legacy` is the original native `src/backend/default_legacy/` implementation.
Omitting the option now selects PIR; existing native-backend configurations must
select `default_legacy` explicitly. The old `default_v2` value is not an alias.

| Provider value | Enum | Numeric value | Executor |
| --- | --- | --- | --- |
| `default` | `kDefaultImpl` | `0` | `operator_impl::SpineDefaultGraphExecutor` |
| `tile_compiler` | `kTileCompiler` | `1` | `backend::SpineTileCompilerGraphExecutor` |
| `mlir` | `kSpineMLIRCompiler` | `2` | `backend::SpineMlirGraphExecutor` |
| `default_legacy` | `kDefaultLegacyImpl` | `100` | `operators::SpineDefaultLegacyGraphExecutor` |

### 线程与核心

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `SPACEMIT_EP_INTRA_THREAD_NUM` | int | session 线程数或 AI Core 数 | EP 内部工作线程数。设为 0 则自动检测 AI Core 数量。请求值大于当前 SpeRT CC 核数时钳到 CC 核数，使 launch grid 与签出的 worker 一致 |
| `SPACEMIT_EP_INTER_THREAD_NUM` | int | 1 | executor 数量，取值范围 1~4。每个 executor 使用 `SPACEMIT_EP_INTRA_THREAD_NUM` 个线程 |
| `SPACEMIT_EP_INTRA_THREAD_AFFINITY` | string | `""` | 指定EP内部工作AI Core id。（如`"10;11;12"`，意味着启用3个对应的AI Core，注意此时SPACEMIT_EP_INTRA_THREAD_NUM必须同步设置为3.
| `SPACEMIT_EP_USE_GLOBAL_INTRA_THREAD` | int (0/1) | 0 | 是否使用全局共享线程池。启用后多个 Session 共享同一线程池 |
| `SPERT_BACKEND ` | string | `""` | 指定首选核心架构（如 `"spacemit-k3"`、`"spacemit-k3-x100"`） |

> 当前当 `SPACEMIT_EP_INTER_THREAD_NUM > 1` 时，自动启用多 executor 模式。

### 精度控制

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `SPACEMIT_EP_DISABLE_FLOAT16_EPILOGUE` | int (0/1) | 0 | 禁用 float16 近似后处理。设为 1 可提高精度但可能降低性能 |
| `SPACEMIT_EP_DENSE_ACCURACY_LEVEL` | int64 | 0 | DefaultLegacy 动态量化 MatMul 精度等级。值越大精度越高，推荐 level=4 对应 W4A8 GroupWise 量化 |

### 硬件特性

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `SPACEMIT_EP_ENABLE_BLOCKLAYOUT` | int (0/1) | 0 | 启用 DefaultLegacy 块布局优化（仅 A100 架构可用） |
| `SPACEMIT_EP_DISABLE_TLS_RELEASE` | int (0/1) | A100=1，其他=0 | 禁用运行结束时的 TLS 缓存释放。少量模型运行时启用可加速 |

### 算子过滤

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `SPACEMIT_EP_DISABLE_OP_TYPE_FILTER` | string | `""` | 禁止 EP 推理指定类型的算子。多个用分号分隔，如 `"Conv;MatMul"` |
| `SPACEMIT_EP_DISABLE_PASSES_FILTER` | string | `""` | 禁用 DefaultLegacy 图优化 PASS。多个用分号分隔，如 `"ConvBinaryFusion"` |
| `SPACEMIT_EP_DISABLE_OP_NAME_FILTER` | string | `""` | 禁止 EP 推理指定名称的节点。多个用分号分隔 |

### 调试与 Profiling

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `SPACEMIT_EP_DUMP_SUBGRAPHS` | int (0/1) | 0 | 导出 EP 编译后的子图为 ONNX 文件（前缀 `SpaceMITExecutionProvider_SpineSubgraph_`） |
| `SPACEMIT_EP_DUMP_TENSORS` | string | `""` | 导出每层推理结果到指定目录。**仅 Debug 版本有效**。设置后同时启用 tile-compiler 的 group 级转储：每层 fusion group 的 DDR 输出会以 `tile_group_<id>_<tensor>.bin` 写入该目录 |
| `SPACEMIT_EP_DEBUG_PROFILE` | string | `""` | 导出性能 Profile 的 JSON 文件，以指定字符串为前缀。设置后同时启用 tile-compiler 的 group 级计时：每个 fusion group 的耗时以 `tile_group_<id>` 事件记录进同一份 Profile |

---

## ORT Session 配置

除 Provider Options 外，还可通过 ORT SessionOptions 配置以下选项：

```cpp
// 线程亲和性绑核（分号分隔，数量 = intra_op_num_thread - 1，不含主线程）
session_options.AddConfigEntry(
    kOrtSessionOptionsConfigIntraOpThreadAffinities, "1-4;1-4;1-4");

// 禁用 TLS 缓存清理（少量模型运行时可加速）
session_options.AddConfigEntry(
    kOrtSessionOptionsAllowTLSCacheCleanup, "0");
```

---

## 环境变量

实现后端选择仅从 Provider Options 读取；支持环境配置的其余选项可使用同名变量：

```bash
# 示例：设置 4 线程
export SPACEMIT_EP_INTRA_THREAD_NUM=4

# 示例：设置 2 个 executor，每个 executor 使用 2 个线程
export SPACEMIT_EP_INTER_THREAD_NUM=2

# 示例：QEMU 调试时指定核心架构
export SPERT_BACKEND="spacemit-k3"
```

> **优先级**: Provider Options（代码传入） > 环境变量

### 仅环境变量

| 环境变量 | 说明 |
|---------|------|
| `SPERT_BACKEND` | QEMU 仿真时指定目标核心架构 |

---

## CMake 构建选项

| 选项 | 默认值 | 说明 |
|------|--------|------|
| `SPACEMIT_EP_BUILD_SAMPLES` | `ON` | 构建示例程序 |
| `SPACEMIT_EP_BUILD_TESTS` | `OFF` | 构建单元测试（GTest） |
| `SPACEMIT_EP_BUILD_BENCHMARKS` | `OFF` | 构建性能测试（Google Benchmark） |
| `SPACEMIT_EP_BUILD_PYTHON` | `OFF` | 构建 Python 包 |
| `SPACEMIT_EP_BUILD_TOOLS` | `OFF` | 构建工具；目前是 `epc_cli`（EPC bundle 编译 CLI，见 `doc/tile_compiler/spine_epc_runtime.md`）。`scripts/build.sh` 在开发和 release 构建里均打开它；EPC/CINN 发布包要求包含已安装的 CLI |
| `SPACEMIT_EP_BUILD_DUMP_IO_TENSOR` | `ON` | 启用 IO 张量导出功能编译 |
| `SPACEMIT_EP_KERNEL_DEBUG_PROFILE` | `ON` | 启用内核调试 Profile 编译 |
| `SPACEMIT_EP_KERNEL_DEBUG_PROFILE_DETAIL` | `OFF` | 启用详细 Profile 编译 |
| `SPACEMIT_EP_BUILD_WITH_MEMORY_OPT` | `ON` | 启用内存复用优化 |
| `SPACEMIT_EP_BUILD_WITH_LLAMACPP` | `OFF` | 集成 llama.cpp LLM 引擎 |

### 必需变量

主项目固定构建 CINN、EP 与独立 EPC runtime，始终要求 ORT SDK。x86 产品的设备运行库包由内部
`cmake/spine_ccpkg_runtime` 子工程构建，独立于设备 ORT/ONNX/CINN；配置该子工程不改变主项目产品范围。
EP 和 EPC Python wheel 仍可分别选择；`SPACEMIT_EP_BUILD_EPC_PYTHON` 的初始默认值跟随 `SPACEMIT_EP_BUILD_PYTHON`。

| 变量 | 说明 |
|------|------|
| `ONNXRUNTIME_INSTALL_DIR` | ORT 安装目录路径 |

---

## 使用示例

### C++ 设置 Provider Options

```cpp
#include "onnxruntime_ep_spacemit_env.h"

Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "demo");
spacemit::RegisterSpacemiTEpLibrary(env);

Ort::SessionOptions session_options;
std::unordered_map<std::string, std::string> provider_options = {
    {"SPACEMIT_EP_INTRA_THREAD_NUM", "4"},
    {"SPACEMIT_EP_DISABLE_FLOAT16_EPILOGUE", "1"},
    {"SPACEMIT_EP_DEBUG_PROFILE", "my_model"},
};
spacemit::AppendSpacemiTEpToSessionOptions(env, session_options, provider_options);
Ort::Session session(env, "model.onnx", session_options);
```

### Python 设置 Provider Options

```python
import onnxruntime as ort
import onnxruntime_ep_spacemit

ort.register_execution_provider_library("spacemit_ep", onnxruntime_ep_spacemit.get_library_path())
devices = [device for device in ort.get_ep_devices() if device.ep_name == onnxruntime_ep_spacemit.get_ep_name()]
if not devices:
    raise RuntimeError("SpacemiT EP reported no usable device")

session_options = ort.SessionOptions()
session_options.add_provider_for_devices(devices[:1], {
    "SPACEMIT_EP_INTRA_THREAD_NUM": "4",
    "SPACEMIT_EP_DISABLE_FLOAT16_EPILOGUE": "1",
    "SPACEMIT_EP_DEBUG_PROFILE": "my_model",
})
session = ort.InferenceSession("model.onnx", sess_options=session_options)
```

每个环境只注册一次动态库，多个 session 复用该注册。
使用 `add_provider_for_devices` 后，向 `InferenceSession` 传入 `sess_options` 即可；
额外传入 `providers` 或 `provider_options` 会覆盖已配置的设备。

---

## 调试与 Profiling 指南

### 导出编译子图

设置 `SPACEMIT_EP_DUMP_SUBGRAPHS=1` 后，EP 会在运行目录下生成以 `SpaceMITExecutionProvider_SpineSubgraph_` 为前缀的 ONNX 文件，可用 Netron 等工具查看编译后的子图结构。

### 导出每层推理结果

设置 `SPACEMIT_EP_DUMP_TENSORS=output_dir` 后（**仅 Debug 版本**），EP 会将每层算子的输入输出张量保存为 NumPy 格式文件，便于与参考实现逐层对比精度。

### 性能 Profile

设置 `SPACEMIT_EP_DEBUG_PROFILE=prefix` 后，EP 会生成 `prefix_*.json` 格式的 Profile 文件。可导入 Chrome 的 `chrome://tracing` 或使用其他 trace viewer 查看各算子的执行耗时分布。

### 禁用特定算子回退 CPU

当某个算子在 EP 上精度或性能异常时，可先用过滤参数将其回退到 CPU EP 执行：

```cpp
provider_options["SPACEMIT_EP_DISABLE_OP_TYPE_FILTER"] = "Conv;MatMul";   // 按类型
provider_options["SPACEMIT_EP_DISABLE_PASSES_FILTER"] = "ConvBinaryFusion"; // 按 PASS
provider_options["SPACEMIT_EP_DISABLE_OP_NAME_FILTER"] = "/layer1/conv1"; // 按名称
```

### Default

Use provider option `SPACEMIT_EP_IMPL_BACKEND=default`. It bypasses
`SpineGraphTransformer` and consumes the shared frontend and target-specialized
PIR directly. See [supported operators](supported_operators.md#default-迁移范围).
