# SpacemiT-EP 开发指南

新贡献者从[贡献指南](CONTRIBUTING.md)了解分支、MR、代码风格和提交要求。
[架构文档](architecture.md)说明源码模块、公共接口和依赖边界。
从发布包运行模型或接入应用，见[产品首页](../README.md)和[发布包使用说明](Release_README.md)。

## 源码构建

### 前提条件

- **ONNX Runtime**: `1.31.1`（需预编译并安装目标架构 SDK）
- **SpacemiT RV 工具链**: `spacemit-toolchain-linux-glibc-x86_64-v1.1.2`（RISC-V 交叉编译）
- **CMake**: >= 3.30
- **编译器**: GCC 或 Clang，支持 C++17

### 构建

EP 只消费已安装的 ONNX Runtime SDK，不再隐式构建 ORT。先设置
`ONNXRUNTIME_INSTALL_DIR` 指向匹配目标架构的 SDK（包含 `include` 和 `lib`）。
支持发行包的平铺头文件及 CMake install 的 `include/onnxruntime` 目录，无需 pkg-config。
以下命令均从仓库根目录执行。将 `TOOLCHAIN_ROOT` 设为 RISC-V 工具链根目录，
`ORT_SDK_ROOT` 设为目标架构的 ORT SDK 安装目录，然后初始化子模块。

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

将 `X86_ORT_SDK_ROOT` 设为 x86_64 的 ORT SDK 安装目录。
RISC-V 工具链用于构建 EPC 交叉编译所需的运行库。

```bash
export RISCV_ROOT_PATH="$TOOLCHAIN_ROOT"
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

将 `OHOS_TOOLCHAIN_ROOT` 和 `OHOS_ORT_SDK_ROOT` 分别设为 OpenHarmony 工具链与 ORT SDK 的根目录。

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
`release-build-spacemit-ort.sh` 默认启用这些发布选项。
构建目录为 `build/<平台目录>/<config>`，平台目录依次为 `rv64`、`x86_64`、
`rv64-clang` 或 `rv64-ohos`，可用 `SPACEMIT_EP_BUILD_ROOT` 指定构建根目录。
额外 CMake 参数可直接追加。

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

发布包包含本仓库构建的 [onnx_test_runner](tools/onnx_test_runner/README.md)，
只依赖 ORT 公共 SDK 和 ONNX/protobuf，支持 CPU 或标准 plugin EP 精度测试，不使用 ORT 内部测试源码。
`-c` 控制同一 Session 的数据集并发，`-r` 在串行和并发模式下均生效；任一数据集失败时返回非零退出码。

## CMake 构建选项

| 选项 | 默认值 | 说明 |
|------|--------|------|
| `SPACEMIT_EP_BUILD_SAMPLES` | `ON` | 构建示例程序 |
| `SPACEMIT_EP_BUILD_TESTS` | `OFF` | 构建单元测试 |
| `SPACEMIT_EP_BUILD_BENCHMARKS` | `OFF` | 构建性能测试 |
| `SPACEMIT_EP_BUILD_PYTHON` | `OFF` | 构建 Python 包 |
| `SPACEMIT_EP_BUILD_EPC_PYTHON` | 跟随 `SPACEMIT_EP_BUILD_PYTHON` | 构建独立 EPC Python wheel |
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

## 测试

```bash
# 默认构建会启用测试；追加 --release 时会关闭测试
bash scripts/build.sh riscv64 Release

# 从本次构建目录部署测试到目标板；分类与筛选见 doc/testing/README.md
build/rv64/Release/test/framework/spacemit_ep_test_framework --gtest_filter='CoreTypesTest.*'
build/rv64/Release/test/backend/default/spacemit_ep_test_backend_default --gtest_filter='*OperatorCast*'
build/rv64/Release/test/backend/tile_compiler/spacemit_ep_test_backend_tile_compiler --gtest_filter='*OptimizerResize*'

# 性能测试（需 SPACEMIT_EP_BUILD_BENCHMARKS=ON；在目标板运行部署后的程序）
build/rv64/Release/test/benchmark/contrib_ops/spacemit_contrib_perf_test --benchmark_list_tests

# CI 整模型测试（配置、SSH/NFS 参数见 doc/ci_test.md）
python3 test/ci_test/ci_accuracy_test.py --help
python3 test/ci_test/ci_perf_test.py --help
```

整模型测试流程见 [CI 测试指南](ci_test.md)，模型目录、golden 数据及配置分片维护见
[modelzoo 管理指南](modelzoo_management.md)。

更多定向用例、CTest 名称和架构约束见[测试目录与目标](testing/README.md)。

## 提交前检查

编辑器配置由 [.editorconfig](../.editorconfig) 提供。
按[贡献指南](CONTRIBUTING.md#提交与-mr-检查)安装 pre-commit 和 Git hook。
提交前对暂存改动执行 `pre-commit run`，检查工具和作用范围见
[.pre-commit-config.yaml](../.pre-commit-config.yaml)。GitLab 检查范围见[流水线配置](../.gitlab-ci.yml)。
