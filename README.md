# SpacemiT-EP

**SpacemiT RISC-V ONNX Runtime Execution Provider**

![Version](https://img.shields.io/badge/version-2.1.0--a0-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![C++17](https://img.shields.io/badge/C++-17-orange)
![ORT](https://img.shields.io/badge/ONNXRuntime-1.31.1-purple)

---

## 简介

SpacemiT-EP 是针对 **SpacemiT RISC-V 芯片**的 ONNX Runtime Execution Provider（硬件加速后端）。
通过 ONNX Runtime 标准 plugin EP API 加载，使用 `CreateEpFactories` / `ReleaseEpFactory` 入口，
计算执行由 SpeRT 和 SpacemiT 内核库完成。EP 与 ORT 分别构建，通过公开 SDK 接口集成。

### 关键特性

- **NHWC 优先布局** — 由 ORT 为布局敏感算子进行转换，EP 接收转换后的图
- **动态形状支持** — 通过 ReCompile 机制处理运行时形状变化，无需重新构建 Session
- **图优化 Pass** — 自动完成激活融合、Conv+Add 融合、Swish 融合、CSE 消除、量化合法化等
- **内存复用规划** — 基于 Interval-Gap 模型的缓冲区复用求解器，最大化内存利用率
- **TCM 加速** — 利用紧耦合存储器进行高速数据访问
- **SpeRT 执行运行时** — 根据 backend 的计算核心资源配置 EP 执行线程
- **FP32/FP16 混合精度** — 可配置 float16 epilogue 控制精度与性能的平衡
- **INT8 QDQ 量化** — 支持量化算子及 QDQ 图优化，具体能力见算子支持列表
- **Python 标准插件接口** — 显式注册库、枚举设备，并通过 SessionOptions 配置 EP
- **跨平台开发** — RISC-V 64（生产环境）+ x86（主机调试），支持 QEMU 模拟

---

## 快速开始

### 前提条件

- **ONNX Runtime**: `1.31.1`（需预编译并安装目标架构 SDK）
- **SpacemiT RV 工具链**: `spacemit-toolchain-linux-glibc-x86_64-v1.1.2`（RISC-V 交叉编译）
- **CMake**: >= 3.30
- **编译器**: GCC 或 Clang，支持 C++17

### 构建

EP 只消费已安装的 ONNX Runtime SDK，不再隐式构建 ORT。先设置
`ONNXRUNTIME_INSTALL_DIR` 指向匹配目标架构的 SDK（包含 `include` 和 `lib`）。
支持发行包的平铺头文件及 CMake install 的 `include/onnxruntime` 目录，无需 pkg-config。
以下源码构建命令均在仓库根目录执行。先初始化子模块：

```bash
git submodule update --init --recursive
```

#### 构建 ONNX Runtime SDK

当前 `thirdparty/onnxruntime` 的 `feat/spacemit-riscv64-1.31.1` 分支提供统一入口，
构建并安装 ORT SDK 和 `onnxruntime_perf_test`：

```bash
export RISCV_ROOT_PATH="$TOOLCHAIN_ROOT"
bash thirdparty/onnxruntime/tools/scripts/build_riscv64.spacemit.sh \
    thirdparty/onnxruntime rv64 Release Linux gcc
export ONNXRUNTIME_INSTALL_DIR="$PWD/thirdparty/onnxruntime/build/Linux/rv64/Release/installed"
```

脚本参数为 `<src> <x86|rv64> <config> [Linux|OHOS] [gcc|clang] [python_dir]`。
Linux Clang 使用 `Linux clang`，OpenHarmony 使用 `OHOS clang`；对应默认输出目录为
`build/Linux/rv64-clang`、`build/OHOS/rv64`。可用 `ORT_BUILD_ROOT` 指定输出目录，
SDK 安装到其 `<config>/installed`，并用 `CMAKE_BUILD_PARALLEL_LEVEL` 控制构建并行度。

Linux 交叉编译 Python wheel 时，第六个参数传入目标 Python 安装目录，需包含匹配宿主
Python 版本和 ABI 的 Python、NumPy 头文件。`PYTHON_EXECUTABLE` 可指定宿主 Python。
SDK 脚本保留 ORT 共享库供 C++ 使用；单独使用 `build.py --enable_pybind --build_wheel`
构建 Python 时，不要求 `--build_shared_lib`。

#### RISC-V 64 交叉编译

```bash
export RISCV_ROOT_PATH="$TOOLCHAIN_ROOT"
export ONNXRUNTIME_INSTALL_DIR="$ORT_SDK_ROOT"
bash scripts/build.sh riscv64 Release --release
```

#### 本地 x86 构建（调试用）

```bash
export ONNXRUNTIME_INSTALL_DIR="$X86_ORT_SDK_ROOT"
bash scripts/build.sh x86_64 Debug
```

#### RISC-V 64 Clang 交叉编译

```bash
export RISCV_ROOT_PATH="$TOOLCHAIN_ROOT"
export ONNXRUNTIME_INSTALL_DIR="$ORT_SDK_ROOT"
bash scripts/build.sh riscv64.clang Release --release
```

#### RISC-V 64 OpenHarmony 交叉编译

```bash
export RISCV_ROOT_PATH="$OHOS_TOOLCHAIN_ROOT"
export ONNXRUNTIME_INSTALL_DIR="$OHOS_ORT_SDK_ROOT"
bash scripts/build.sh riscv64.ohos Release --release
```

统一构建入口格式：

```text
bash scripts/build.sh <riscv64|x86_64|riscv64.clang|riscv64.ohos> <Release|Debug|RelWithDebInfo|MinSizeRel> [--release] [extra_cmake_args...]
```

`--release` 会关闭测试、benchmark 和内核调试 Profile，保留工具和示例。
`release-build-spacemit-ort.sh` 默认启用这些发布选项。GCC 与 Clang 分别使用 `build/rv64` 和 `build/rv64-clang`，可用 `SPACEMIT_EP_BUILD_ROOT` 指定构建根目录。额外 CMake 参数可直接追加，例如：

```bash
bash scripts/build.sh riscv64 Release -DSPACEMIT_EP_BUILD_WITH_LLAMACPP=ON
```

默认安装目录为 `build/<平台目录>/<config>/installed`，可用 `SPACEMIT_EP_INSTALL_DIR` 覆盖。
构建完成后，使用同一个 ORT SDK 打包：

```bash
bash scripts/release-package-spacemit-ort.sh riscv64 Release
```

发布包包含 SDK 头文件、EP/ORT 库、示例和 Python wheel；仅当输入 ORT SDK 带有 perf 工具时，
才会将它复制到发布包的 `bin/`。发布包同时携带 `libspacemit_core.so`，其中包含匹配的 SpeRT 运行时。

发布包的 `onnx_test_runner` 由本仓库的 [tools/onnx_test_runner](tools/onnx_test_runner/README.md) 构建，
只依赖 ORT 公共 SDK 和 ONNX/protobuf，支持 CPU 或标准 plugin EP 精度测试，不使用 ORT 内部测试源码。
`-c` 控制同一 Session 的数据集并发，`-r` 在串行和并发模式下均生效；任一数据集失败时返回非零退出码。

### 使用

以下运行示例在目标设备执行。确保动态加载器能够找到匹配架构的 ORT、EP 和 SpeRT 库；
若 SpeRT 不在系统库目录，可将其目录通过 `SPERT_LIB_DIR` 加入下文的 `LD_LIBRARY_PATH`。

#### C++

```cpp
#include <onnxruntime_ep_spacemit_env.h>

Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "demo");
spacemit::RegisterSpacemiTEpLibrary(env, "libonnxruntime_ep_spacemit.so");
Ort::SessionOptions session_options;
spacemit::AppendSpacemiTEpToSessionOptions(
    env, session_options, {{"SPACEMIT_EP_INTRA_THREAD_NUM", "4"}})
    .SetIntraOpNumThreads(1)
    .SetInterOpNumThreads(1);
Ort::Session session(env, "model.onnx", session_options);
```

`include/onnxruntime_ep_spacemit_env.h.in` 经 CMake 生成并安装为 `include/onnxruntime_ep_spacemit_env.h`，
包含版本宏 `SpaceMITPROVIDER_VERSION` 和构建日期宏 `SpaceMITPROVIDER_BUILD_DATE`。
同一 `Ort::Env` 注册一次，多个会话复用；重复注册和加载错误会原样返回。

会话辅助函数返回原来的 `Ort::SessionOptions&`，只为缺失的配置补默认值：

| 配置 | 默认值 | 设置位置 |
| --- | --- | --- |
| `session.qdqisint8allowed` | `1` | ORT session config |
| `session.inter_op.allow_spinning` | `0` | ORT session config |
| `session.intra_op.allow_spinning` | `0` | ORT session config |
| `SPACEMIT_EP_INTER_THREAD_NUM` | `1` | EP provider options，由设备提供默认值 |
| `SPACEMIT_EP_INTRA_THREAD_NUM` | SpeRT 默认 backend 的 `num_cores` | EP provider options，由设备提供默认值 |

用户在创建 Session 前通过 `AddConfigEntry` 设置的 session 配置优先；
追加 EP 时传入的 provider options 覆盖设备默认值。EP 线程数与 ORT 的
`SetIntraOpNumThreads` / `SetInterOpNumThreads` 分别控制两套执行资源。

#### Python

Python 发行包名为 `onnxruntime-ep-spacemit`，导入名为 `onnxruntime_ep_spacemit`。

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
# Adapt the input shape and dtype to the model.
input_data = np.ones((1, 3, 224, 224), dtype=np.float32)
outputs = session.run(None, {session.get_inputs()[0].name: input_data})
```

导入 `onnxruntime_ep_spacemit` 只提供库路径和 EP 名称查询。Python 和 perf 工具不调用 C++ 辅助函数，
所以示例显式设置了上述三个 session 配置。通过设备配置会话后，不要再传 `providers=` 覆盖它。
Python ORT 扩展无需单独的 `libonnxruntime.so`；EP 需要同目录或加载路径中的 `libspacemit_core.so`。

#### ONNX Runtime perf test + EP

先设置 `ORT_SDK_ROOT`、`EP_SDK_ROOT` 和 `MODEL_PATH` 为目标设备上的 SDK、EP 安装目录和模型路径。
使用合并发布包时，两个 SDK 目录都指向发布包根目录。

```bash
export ONNXRUNTIME_INSTALL_DIR="$ORT_SDK_ROOT"
export SPACEMIT_EP_INSTALL_DIR="$EP_SDK_ROOT"
export LD_LIBRARY_PATH="$ONNXRUNTIME_INSTALL_DIR/lib:$SPACEMIT_EP_INSTALL_DIR/lib${SPERT_LIB_DIR:+:$SPERT_LIB_DIR}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
PERF="$ONNXRUNTIME_INSTALL_DIR/bin/onnxruntime_perf_test"
EP_LIB="$SPACEMIT_EP_INSTALL_DIR/lib/libonnxruntime_ep_spacemit.so"
MODEL="$MODEL_PATH"

# List registered devices and EP metadata, including the EP version.
"$PERF" --plugin_ep_libs "spacemit_ep|$EP_LIB" --list_ep_devices

# Run 50 iterations with generated inputs.
"$PERF" \
    --plugin_ep_libs "spacemit_ep|$EP_LIB" \
    --plugin_eps SpacemiTExecutionProvider \
    --plugin_ep_options "SPACEMIT_EP_INTRA_THREAD_NUM|4 SPACEMIT_EP_INTER_THREAD_NUM|1" \
    -C "session.qdqisint8allowed|1 session.inter_op.allow_spinning|0 session.intra_op.allow_spinning|0" \
    -x 1 -y 1 -m times -r 50 -I "$MODEL"
```

- `spacemit_ep` 是库注册名；`SpacemiTExecutionProvider` 是 factory 返回的 EP 名称，需精确匹配。
- `--plugin_ep_options` 使用空格分隔的 `key|value`；省略它时采用设备的线程默认值。
- `-C` 配置 ORT session，不能放入 `--plugin_ep_options`；`-x/-y` 配置 ORT 自身线程池。
- `-I` 生成模型输入，适合性能测试，不进行精度校验。动态维度可用 `-f "batch:1"` 按实际维度名指定。
- 固定时长测试可将 `-m times -r 50` 改为 `-m duration -t 10`。
- 增加 `-p profile_prefix` 可生成 ORT profile，检查节点实际分配到哪个 EP；性能测试允许 CPU fallback。

上述命令对 FP32、FP16、INT8 模型使用相同的加载方式，替换模型路径即可。
自定义算子插件另见 [插件使用说明](samples/plugin/README.md)。
编译和运行示例见 [samples 指南](samples/README_CN.md)。

#### Python EPC inference

For OpenCV image input and annotated YOLO detections using a full EPC model with
YOLODecode, see [the YOLO EPC demo](samples/README.md#epc_yolo_testpy).

Install the platform-matching `spacemit_epc-*.whl` for standalone EPC inference.
It includes the runtime/core libraries and depends on NumPy, without requiring
ONNX Runtime, the EP, or a compiler toolchain on the inference device.

```python
import numpy as np
import spacemit_epc

with spacemit_epc.InferenceSession("bundle") as session:
    inputs = session.get_inputs()
    image = np.load("input_0.npy")  # Must match the model's dtype and shape.
    outputs = session.run(None, {inputs[0].name: image})
```

The session reuses its native execution context. Output arrays own their data;
input names, shapes and dtypes are checked. `session.grid_size` is fixed by the
compiled bundle. See [EPC Python inference](doc/tile_compiler/spine_epc_runtime.md#python-inference)
for packaging, concurrency and diagnostics.

---

## 目录结构

```
spacemit-ep/
├── CMakeLists.txt              # 顶层构建配置
├── VERSION_NUMBER              # 版本号
├── LICENSE                     # MIT 许可证
│
├── include/                    # 公共头文件（C/C++ API）
│   ├── onnxruntime_ep_spacemit_env.h.in  # C++ API 模板
│   ├── spacemit_ep_plugin.h         # Plugin SDK（spacemit::plugin）
│   ├── spacemit_ep_core.h           # 独立 core API（spacemit::core）
│   ├── spacemit_epc_runtime.h       # EPC C++ runtime API
│   └── spacemit_epc.h               # EPC C adapter API
│
├── src/                        # 核心源码
│   ├── CMakeLists.txt              # onnxruntime_ep_spacemit 共享库 target
│   ├── frontend/               # 公共节点能力判断与算子注册表（spine_frontend）
│   │   ├── spacemit_op_manager.*
│   │   ├── spacemit_node_capability.*
│   │   └── onnxruntime/        # ORT 图导入、EP factory 与配置解析
│   │       ├── onnxruntime_wraptypes.h  # 仅供 ORT 适配层使用
│   │       ├── ort_graph_importer.*
│   │       ├── spacemit_ep.*
│   │       ├── spacemit_ep_lib_entry.cc
│   │       └── spacemit_provider_factory_creator.*
│   ├── core/                   # 共享运行时基础设施（内存池、profiling、异常与类型）
│   ├── epc_runtime/            # Standalone EPC bundle runtime
│   ├── executor/               # 图执行引擎（编译、动态重编译、推理）
│   ├── graph/                  # 图表示与图分区（spine_graph_partitioning.*）
│   ├── backend/                # 后端选择、capability 与执行器工厂
│   │   ├── default/            # PIR、OperatorItem、计算 dispatch 与内存计划
│   │   ├── default_legacy/     # 原生 SpineOperator、计算 dispatch 与 packed tensor
│   │   ├── tile_compiler/      # TileCompiler 编译与执行
│   │   └── mlir/               # 可选 MLIR 编译与执行
│   ├── optimizer/              # 图优化 Pass（融合、消除、量化合法化）
│   ├── llm/                    # LLM 推理引擎（基于 llama.cpp）
│   └── utils/                  # 工具（环境检测、Profiling、属性辅助等）
│
├── samples/                    # 示例程序
│   ├── onnxruntime_ep_demo.cc/.py    # ONNX Runtime EP 推理示例
│   ├── epc_model_runner.cc           # EPC bundle runner
│   └── epc_yolo_test.py              # EPC YOLO image test
│
├── tools/                      # EPC compiler and model validation tools
│   ├── epc_cli/                     # Private compiler driver and CLI
│   ├── epc_test_runner/
│   ├── epc_imagenet_test/            # ImageNet test and dataset preparation
│   └── utils/
│
├── test/                       # Tests and benchmarks (see test/README.md)
│   ├── ci_test/                # Whole-model CI and reports
│   ├── common/                 # Shared graph/model fixtures
│   ├── framework/              # EP framework and frontend tests
│   ├── backend/                # default / tile_compiler / spine_mlir
│   ├── contrib_ops/            # Whole-operator correctness
│   ├── spine_kernel_ext/       # Extension-kernel correctness
│   ├── benchmark/              # contrib_ops / spine_kernel_ext benchmarks
│   ├── unit_test/              # Source-only legacy OpTester/plugin tests
│   └── plugin/                 # Source-only plugin compatibility tests
│
├── python/                     # Python 包（onnxruntime-ep-spacemit）
│   ├── setup.py
│   └── onnxruntime_ep_spacemit/__init__.py  # EP 库路径与名称查询
│
├── scripts/                    # 构建与部署脚本
├── cmake/                      # CMake 辅助（工具链、依赖管理）
├── doc/                        # 文档
│   ├── architecture.md                # 架构设计文档
│   ├── operator_development_guide.md  # 算子开发指南
│   ├── supported_operators.md         # 支持算子列表
│   ├── configuration_reference.md     # 配置参数参考
│   ├── graph_optimization_passes.md   # 图优化 Pass 文档
│   ├── ci_test.md                     # 整模型 CI 运行与报告指南
│   ├── modelzoo_management.md         # 模型、golden 和 case 管理指南
│   ├── Release_README.md              # 发布包使用说明
│   └── Release_README_GENAI.md        # LLM/GenAI 使用说明
└── docker/                     # Docker 配置
```

公共 frontend、graph、operator、executor 和 plugin 不依赖 ORT SDK 或适配层头文件；
ONNX/protobuf 仅用于描述模型格式。`src/frontend/onnxruntime/` 内可直接使用 ORT
公开头文件，相关 target 显式声明 SDK 依赖，公共 CMake 配置不再注入 ORT 路径。
可选的 `spine_llm` 中 vision 会话作为 ORT 使用方显式声明 SDK 依赖。

---

## CMake 构建选项

| 选项 | 默认值 | 说明 |
|------|--------|------|
| `SPACEMIT_EP_BUILD_SAMPLES` | `ON` | 构建示例程序 |
| `SPACEMIT_EP_BUILD_TESTS` | `OFF` | 构建单元测试 |
| `SPACEMIT_EP_BUILD_BENCHMARKS` | `OFF` | 构建性能测试 |
| `SPACEMIT_EP_BUILD_PYTHON` | `OFF` | 构建 Python 包 |
| `SPACEMIT_EP_BUILD_TOOLS` | `OFF` | 构建工具 |
| `SPACEMIT_EP_BUILD_DUMP_IO_TENSOR` | `ON` | 启用 IO 张量导出功能 |
| `SPACEMIT_EP_KERNEL_DEBUG_PROFILE` | `ON` | 启用内核调试 Profile |
| `SPACEMIT_EP_KERNEL_DEBUG_PROFILE_DETAIL` | `OFF` | 启用详细 Profile |
| `SPACEMIT_EP_BUILD_WITH_MEMORY_OPT` | `ON` | 启用内存复用优化 |
| `SPACEMIT_EP_BUILD_WITH_LLAMACPP` | `OFF` | 集成 llama.cpp LLM 引擎 |

主项目固定构建 CINN 编译器、ONNX Runtime EP 和独立 EPC runtime，配置时需要 ORT SDK。
x86 构建还需要 RISC-V 工具链，用于编译器运行库包；设备库由内部 `cmake/spine_ccpkg_runtime` 子工程构建，不引入设备 ORT/ONNX/CINN。
Python wheel 仍由 `SPACEMIT_EP_BUILD_PYTHON` 和 `SPACEMIT_EP_BUILD_EPC_PYTHON` 分别控制。
共享库 target 定义位于 `src/CMakeLists.txt`，产物为 `libonnxruntime_ep_spacemit.so`。

---

## 外部依赖

SpacemiT 内部依赖通过 `git submodule`（位于 `thirdparty/`）管理；其余第三方库通过 `cmake/deps.txt` + FetchContent 管理。

首次克隆后需初始化子模块：

```bash
git submodule update --init --recursive
```

### 更新子模块版本

将某个子模块切换到新的 commit / tag / branch。先将 `SUBMODULE_REVISION` 设置为目标版本，
以下以 `spine-runtime` 为例：

```bash
SUBMODULE_PATH=thirdparty/spine-runtime
git -C "$SUBMODULE_PATH" fetch
git -C "$SUBMODULE_PATH" checkout "$SUBMODULE_REVISION"
git add "$SUBMODULE_PATH"
git commit -m "Update $SUBMODULE_PATH to $SUBMODULE_REVISION"
```

`spine-arch-info` 和 `spine-tcm` 由 `spine-runtime` 递归管理。更新这两个依赖时，
应先在 `spine-runtime` 仓库中提交对应的嵌套 gitlink，再在本仓库更新并提交
`thirdparty/spine-runtime` gitlink。

同时需更新 `cmake/spacemit_extern.cmake` 中对应的注释（如有）。

关键依赖：

| 依赖 | 版本 | 来源 | 说明 |
|------|------|------|------|
| **onnxruntime** | feat/spacemit-riscv64-1.31.1 | submodule | ONNX Runtime（`thirdparty/onnxruntime`） |
| **spine-kernel** | 内部 | submodule | SpacemiT 高性能 RVV 内核库 |
| **spine-runtime** | 内部 | submodule | 执行运行时（递归包含 spine-arch-info 与 spine-tcm） |
| fmt | 11.2.0 | FetchContent | 格式化库 |
| abseil-cpp | 20250512.0 | FetchContent | Google 基础库 |
| mimalloc | 2.1.1 | FetchContent | 高性能内存分配器 |
| googletest | 1.17.0 | FetchContent | 单元测试框架 |
| google_benchmark | 1.8.5 | FetchContent | 性能测试框架 |
| Microsoft GSL | 4.0.0 | FetchContent | C++ 指导支持库 |
| safeint | 3.0.28 | FetchContent | 安全整数运算 |
| protobuf | 21.12 | FetchContent | 序列化库 |
| ONNX | 1.20.1 | FetchContent | ONNX 模型格式 |

---

## 测试

```bash
# 默认构建会启用测试；追加 --release 时会关闭测试
bash scripts/build.sh riscv64 Release

# 从本次构建目录部署测试到目标板；分类与筛选见 test/README.md
build/riscv64/Release/test/framework/spacemit_ep_test_framework --gtest_filter='CoreTypesTest.*'
build/riscv64/Release/test/backend/default/spacemit_ep_test_backend_default --gtest_filter='*OperatorCast*'
build/riscv64/Release/test/backend/tile_compiler/spacemit_ep_test_backend_tile_compiler --gtest_filter='*OptimizerResize*'

# 性能测试（需 SPACEMIT_EP_BUILD_BENCHMARKS=ON；在目标板运行部署后的程序）
build/riscv64/Release/test/benchmark/contrib_ops/spacemit_contrib_perf_test --benchmark_list_tests

# CI 整模型测试（配置、SSH/NFS 参数见 doc/ci_test.md）
python3 test/ci_test/ci_accuracy_test.py --help
python3 test/ci_test/ci_perf_test.py --help
```

整模型测试流程见 [CI 测试指南](doc/ci_test.md)，模型目录、golden 数据及配置分片维护见
[modelzoo 管理指南](doc/modelzoo_management.md)。

---

## 代码规范检查

开始贡献前请阅读 [贡献指南](CONTRIBUTING.md)，其中规定了开发分支命名、MR 标题枚举、
模块边界、验证和提交要求。编辑器基础设置由 [.editorconfig](.editorconfig) 提供。

本仓库使用 `pre-commit` 统一执行基础文件检查、clang-format、cmake-format、cmake-lint 和 ShellCheck，
具体版本及作用范围见 [.pre-commit-config.yaml](.pre-commit-config.yaml)。格式化 hook 可能修改文件，
需检查并重新暂存后再次运行。

```bash
# 安装 pre-commit
python3 -m venv .venv
.venv/bin/python -m pip install pre-commit

# 安装本地 Git hook
.venv/bin/python -m pre_commit install

# 检查当前提交涉及的文件
.venv/bin/python -m pre_commit run

# 手动检查全仓文件
.venv/bin/python -m pre_commit run --all-files
```

GitLab CI 的检查范围由流水线配置决定；本地提交前应运行暂存改动对应的 hooks。

---

## 文档索引

| 文档 | 说明 |
|------|------|
| [贡献指南](CONTRIBUTING.md) | 分支和 MR 命名、代码风格、验证与提交要求 |
| [架构设计文档](doc/architecture.md) | EP 整体架构、子系统设计、执行流程 |
| [算子开发指南](doc/operator_development_guide.md) | 新算子开发四步流程完整教程 |
| [支持算子列表](doc/supported_operators.md) | 算子的数据类型与能力矩阵 |
| [配置参数参考](doc/configuration_reference.md) | Provider Options、环境变量、CMake 选项全量参考 |
| [图优化 Pass 文档](doc/graph_optimization_passes.md) | 图优化 Pass 的说明与执行顺序 |
| [CI 测试指南](doc/ci_test.md) | K1/K3 整模型测试、NFS/SSH、报告与 CI 配置 |
| [Modelzoo 管理指南](doc/modelzoo_management.md) | 模型与 golden 布局、case 分片、skip 和维护流程 |
| [发布包使用说明](doc/Release_README.md) | 发布包结构、快速上手、Demo 参数 |
| [LLM/GenAI 使用说明](doc/Release_README_GENAI.md) | LLM 模型支持、构建与推理 |

---

## 许可证

[MIT License](LICENSE) — Copyright (c) 2025 SpacemiT

### Implementation backend selection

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

```python
options.add_provider_for_devices(devices[:1], {
    "SPACEMIT_EP_IMPL_BACKEND": "default",
})
```

The default now selects `src/backend/default/`; use `default_legacy` for the original
`src/backend/default_legacy/` implementation. Default owns its shared PIR pipeline, init/forward items and memory plans.
Its migration scope is listed in [supported operators](doc/supported_operators.md#default-迁移范围).
