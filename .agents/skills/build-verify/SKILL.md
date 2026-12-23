---
name: build-verify
description: 构建 SpacemiT-EP、运行定向单元测试，或在目标设备上验证整模型 AOT EPC bundle 时使用。
---

# 构建和验证

本 skill 定义「如何验证一次代码改动」的标准流程，供 operator-developer、qa-inspector 等代理在提交前使用。

**JIT 仅用于单元测试。整模型的编译、运行、数值和性能验证统一使用 AOT EPC。**
ONNX 执行可用于生成参考、数据诊断或 Default 原生基线，分别记录这些结果与 EPC 验收。

## 1. x86 快速验证（改动后首选）
```bash
# 未设置 ONNXRUNTIME_INSTALL_DIR 时，CMake 自动从 cmake/deps.txt 下载匹配的预编译 ORT SDK
bash scripts/build.sh x86_64 Debug          # 产物在 build/x86_64/Debug/
```
`scripts/build.sh <platform> <build_type>` 默认开启 `SPACEMIT_EP_BUILD_TESTS` /
`SPACEMIT_EP_BUILD_BENCHMARKS`，CINN、EP 和 EPC runtime 固定构建，安装前缀 `installed/`；只有加
`--release` 才关闭测试与 benchmark。如需使用本地 ORT SDK，可额外设置 `ONNXRUNTIME_INSTALL_DIR`。先确认构建成功，再跑测试。

## 2. 单元测试
测试二进制在 `build/<arch>/<build_type>/test/`（例如 `build/x86_64/Release/test/`）。主要目标：

| 二进制 | 覆盖 |
|---|---|
| `spacemit_ep_test_framework` | `test/framework/` + `test/plugin/`：核心类型、EP 分区、ORT 导入与公共头文件隔离检查 |
| `spacemit_ep_test_optimizer` | `test/optimizer/`：共享 PIR 前端优化器、QDQ/模式融合、规范化与符号形状 |
| `spacemit_ep_test_backend_default` | `test/backend/default/`：运行时内存规划、形状缓存、行距契约与算子族纯 C++ 独立参考数值测试 |
| `spacemit_ep_test_contrib_ops` | `test/contrib_ops/`：Attention/Rotary/GridSample 工作区规划、准备与数值计算 |
| `spacemit_ep_test_spine_kernel_ext` | `test/spine_kernel_ext/`：统一单二进制覆盖标量、RVV 与 IME2 正确性（运行时检测 IME2/VLEN） |
| `test/e2e_models/run_e2e_tests.py` | `test/e2e_models/`：策展真实 ONNX 模型的 AOT EPC + 独立 runner + Default EP 端到端验证 |
| `spacemit_contrib*_perf_test` | `test/benchmark/contrib_ops/`：整算子正确性门禁与时延，命令见该目录 README |
| `spacemit_spekernel_ext*_perf_test` | `test/benchmark/spine_kernel_ext/`：RVV/IME2 kernel 时延 |

- 二进制在 build 根下对应的源码相对路径，例如 `test/backend/default/spacemit_ep_test_backend_default`。
- CTest 按分层组织：`ctest -L fast` 跑快速集（`--gtest_filter='-Full/*:*_Full'`），`ctest -L full` 跑完整集（含 `Full/*:*_Full`）；开启 `-DSPACEMIT_EP_ENABLE_E2E_TESTS=ON` 后可用 `ctest -L e2e` 运行整模型端到端集。
- 用 `--gtest_filter='<selection>'` 只运行相关用例；分类、CTest 名称和构建示例见 `doc/testing/README.md`。
- 汇总结果：`--gtest_output=json:<dir>/<name>.json`，再运行
  `python3 scripts/check_gtest_results.py <dir>`（退出码 0 = 全通过，可发现 crash 造成的缺失 JSON）。
- 测试和 benchmark 分别由 `SPACEMIT_EP_BUILD_TESTS` / `SPACEMIT_EP_BUILD_BENCHMARKS` 控制，
  入口统一在 `test/CMakeLists.txt`，生产库目录不再注册测试。

## 3. riscv64 交叉构建（影响目标端实现或产物时，提交前必须）
交叉构建沿用原有 `linux_riscv64.toolchain.cmake`，先设置 `RISCV_ROOT_PATH`
（根目录含配套 gcc/g++ 与 sysroot）：
```bash
export RISCV_ROOT_PATH="${RISCV_ROOT_PATH:?请设置 RISC-V 工具链根目录}"
bash scripts/build.sh riscv64 Release
```
交叉构建失败（工具链头文件/ABI 问题）与 x86 语义无关，但要与 x86 结果分别报告。

## 4. 编译工具链和单元测试 JIT

`ccpkg` 提供 AOT 编译和 JIT 单测所需的头文件及运行库。整模型 EPC bundle
在编译阶段使用工具链，部署时使用相应架构的运行库。

普通构建始终准备 `build/<arch>/<type>/ccpkg/`，
安装时复制到 `installed/ccpkg/`，两者布局一致：

- `ccpkg/include` 包含 SPE 类型头、`spacemit_ep_core.h`、
  `spacemit_epc_core.h`、`dlpack/dlpack.h` 和 `dlpack/LICENSE`。kernel 声明由代码生成按需内联。
- `ccpkg/lib/x86_64` / `ccpkg/lib/riscv64` — 对应架构的 `libspacemit_core.so*`、完整 SONAME 链与 `target.txt`。
  x86 CINN 产品同时携带两套 core，普通 `installed/lib` 仍为 x86 core；riscv64 产品只携带 riscv64 kit。
- `installed/cc_env.sh` — 只导出 `SPACEMIT_EPC_DEVICE_CCPKG_DIR`，不覆盖 CXX/MARCH。

SpeRT 由外部提供。运行时需能加载 `libspert.so.1`，JIT 和 AOT 的各编译器需能找到对应平台的 SpeRT 头文件和 `-lspert`，见 [Kit 使用说明](../../../doc/Release_README.md#编译工具与-kit)。

x86 CINN 构建要求 `RISCV_ROOT_PATH` 可用。设备 core 由内部 `cmake/spine_ccpkg_runtime` 入口的 `ccpkg-riscv64/runtime-build` 子构建生成，
沿用项目现有 RISC-V toolchain，不接收运行时 DEVICE 编译选项。
不需要 riscv64 ORT、ONNX 或 CINN；`ccpkg-riscv64/staging` 只接收 `SpineCcpkg` 安装组件，
不会把第三方库的全量安装混入父安装目录。单独验证这个依赖边界可运行：

```bash
cmake -S cmake/spine_ccpkg_runtime -B build/core-riscv64 \
  -DCMAKE_TOOLCHAIN_FILE="$PWD/cmake/linux_riscv64.toolchain.cmake"
cmake --build build/core-riscv64 --target spine_ccpkg -j
cmake --install build/core-riscv64 --prefix installed/core-riscv64 --component SpineCcpkg
```

`target.txt` 只记录机器架构和实际编入的 kernel capabilities，例如：

```text
machine riscv64
kernel_caps scalar,rvv,ime1,ime2
```

DEVICE 默认 march 在 EmitC 工具链解析处固定为
`-march=rv64gcv_zfh_zvfh_zba_zicbop_zihintpause`，可用运行时 DEVICE_MARCH 覆盖，
不从构建 toolchain 或元数据派生。x86 JIT 默认不传 RISC-V march。

安装后按需设置 kit 根：

```bash
source installed/cc_env.sh
```

emitc 生成一个 region 的**三份文件**（一个头 + 两份源，见 `doc/tile_compiler/bufferization.md`），
x86 的 HOST_CXX 自动使用系统 PATH 的 g++/clang++；rv64 的 HOST_CXX 等于解析后的
DEVICE_CXX（包括外部覆盖）。HOST_MARCH 按当前机器架构确定。
DEVICE_CXX / DEVICE_MARCH 可用 `SPACEMIT_EP_TILE_COMPILER_DEVICE_CXX` /
`SPACEMIT_EP_TILE_COMPILER_DEVICE_MARCH` 覆盖；旧 CXX/MARCH 为兼容别名，同层冲突报错。

在板端跑 JIT 单测时，将 `ccpkg/` 和 `cc_env.sh` 随测试二进制部署，加载
`cc_env.sh`，并把 `TMPDIR` 指向 §6 中本次任务的可写临时目录。

## 5. AOT EPC 模式（整模型验证）

整模型先用 `epc_cli` 导出 bundle，再将 bundle、runner 和匹配的 EPC/core 运行库部署到
目标环境。用真实数据与参考做数值验收，通过后按预定口径测性能；日常策展回归可直接复用 `test/e2e_models/run_e2e_tests.py`。整模型 JIT 或既有原生 ONNX CI 的结果不能替代 EPC bundle 验收。

主项目始终产出独立运行时 `libspacemit_epc_runtime.so`、`onnxruntime_ep_spacemit` 共享库和 CINN 编译器。
EP 与 EPC wheel 保留各自 Python 构建选项。
`SPACEMIT_EP_BUILD_TOOLS` 再额外出一个编译 CLI，`scripts/build.sh` 在开发和 release 构建里均打开工具构建。
EPC/CINN 发布包包含 `bin/epc_cli`；安装目录缺少该 CLI 时打包失败。

分别在编译机和运行机的 shell 中执行下面两步。`COMPILER_BUILD_DIR` 和
`RUNNER_BUILD_DIR` 指向各自可访问的对应构建树。`MODEL_PATH` 是编译机上的静态 ONNX，
`BUNDLE_DIR` 在编译时为输出目录，在运行时指向部署后的同一 bundle。

```bash
# 1）在编译机生成 bundle。
"$COMPILER_BUILD_DIR/tools/epc_cli/epc_cli" \
    --model "$MODEL_PATH" --output "$BUNDLE_DIR" --threads 4

# 2）在目标设备冒烟检查已部署的 bundle。
"$RUNNER_BUILD_DIR/samples/epc_model_runner" \
    --model "$BUNDLE_DIR" --runs 5 --warmup 1 --concurrency 2
```

- **x86 EPC 默认交叉编译 K3**：CreateSession 阶段读取真实初始化器。默认 CINN 后端在 x86 Init 打包权重，
  MLIR 后端按 `bind_const` 槽位导出初始化器。两者都在 x86 编译、链接并导出 rv64 产物。x86 JIT 单测仍生成并运行 x86 代码。
  rv64 EPC 同样在创建 Session 时导出。两种宿主均不执行 Forward，设备执行和数值需单独验证。
  设备运行可用 K3 或 qemu-user，qemu 必须带
  `-cpu max,vlen=1024,elen=64,vext_spec=v1.0`。
- **只接受整图全静态模型**：`epc_cli --backend tile_compiler`（默认）选择 TileCompiler，启用 MLIR 构建时可用 `--backend spine_mlir`；
  ORT fused graph 整体导入并校验 I/O，不再检查或构造 CINN synthetic region。任何不支持的节点或动态 I/O 都明确失败，不切回 Default。
- 运行面的 `NEEDED` 只有 `libspacemit_epc_runtime.so` + `libspacemit_core.so` + `libspert.so.1` + 系统库——该 runner
  **不链 onnxruntime，也不链 EP**，所以它跑通本身就是「产物不依赖 ORT/EP」的证据。
- 裸输入 runner 证明的是**可编译、可加载、可执行、可复现**；**不证明数值正确**。
  真实输入数值验证使用 `epc_test_runner --epc_model <bundle> --dataset <case-dir>`：
  每个 `test_case_*` 子目录包含 `input_N.npy` 和可选的 `output_N.npy` 参考输出。
  同时传入 `--onnx_model <model>` 时以 ONNX 的运行结果为参考；加 `--spacemit`
  才启用 SpaceMIT EP，`--options 'KEY|VALUE ...'` 传入 provider options。
  `epc_imagenet_test` 使用 `img_list.txt` / `img_label.txt` 和预处理 f32 NPY，
  每次选择 EPC 或 ONNX 一个模型，报告 Top-1/Top-5；归一化由 `--mean` / `--scale` 指定。
  两个工具均支持 `--context N`，以独立会话均分样本。
  源码位于 `tools/`，需开启 `SPACEMIT_EP_BUILD_TOOLS`，
  不依赖 `SPACEMIT_EP_BUILD_TESTS`；从 `build/<arch>/<type>/tools/` 部署。
  工具链接 EPC runtime、ORT 和 EP；`--spacemit` 需要部署 EP 动态库。
  无 JSON/NPY 第三方工具库依赖；安装到 `${CMAKE_INSTALL_BINDIR}`
  （默认 `bin/`），当前 release 打包脚本不复制这两个工具。
  数据协议、退出码与 CLI 见 `doc/tools/README.md`。
  FP32、FP16、INT8 的比较口径和工具限制见 [EPC checker](../epc_model_checker/SKILL.md)。
  无参考输出只表示推理成功，不能声称数值验证通过。
- qemu 下的耗时与峰值内存是模拟器的数（单次推理秒级，比板端高三个数量级），只能同配置两次运行之间
  比较，不能当板端性能。板端数字按 `.agents/skills/tile-compiler-perf/SKILL.md` 的口径测。

bundle 格式与运行契约见 `doc/tile_compiler/spine_epc_runtime.md`；manifest 是文本，
可以直接读、可以 diff。

## 6. 模型与部署目录

- 模型、NPY 用例和 EPC bundle 的布局、发布及证据记录见
  [modelzoo-maintenance](../modelzoo-maintenance/SKILL.md)。
- 开发机模型根：`/share/nfs_share/modelzoo/classification`、 `/share/nfs_share/modelzoo`
- K3 模型根：`/mnt_ai_ws3/modelzoo/classification`、`/mnt_ai_ws3/modelzoo`
- 板端工作目录：`/mnt_ai_ws3/<username>/tile_compiler`（`<username>` 代入当前用户名，禁止把开发者名写死进脚本/产物）

这个工作目录下有两类内容并存：

- **共享内容**：已发布的运行树、bundle 和公共测试数据集。
- **本任务的 feature 目录**：用改动的简短英文标识命名（与 `.agents/workspace/<run-dir>` 的 slug 对应），
  本次任务自己的产物都放进去。

```
/mnt_ai_ws3/<username>/tile_compiler/<feature>/
    bin/     # 本次全新构建、要部署的二进制与 .so
    bundles/ # 本次导出的 AOT EPC 产物
    ccpkg/   # JIT 单测需要时部署
    tmp/     # JIT 单测的 TMPDIR
    logs/    # 运行日志与 profile
```

**规则 5 要求测试前二进制与执行产物全新构建**，所以只要本次改动了二进制（EP / tile_compiler / kernel），就把
新构建的产物放进本任务的 feature 目录并从它运行，**不要覆盖共享运行树**——覆盖会与并发任务互相干扰，
也会让后续任务无法判断基线是什么。只有确认与共享基线一致时才直接复用根目录的运行树。

**不要使用系统目录**（`/tmp`、`/root`、`/var/tmp` 等）：板端 `/tmp` 空间小，写满会让 JIT 编译失败；散落在系统目录
里的产物会被后续任务当成无关负载，结果也无法追溯。JIT 从 NFS 编译比本地盘慢，但编译耗时不是优化目标，
不构成换回系统目录的理由。
NFS root_squash：板端 root 写不进非 other-writable 的 NFS 目录，无法从开发端拷贝时先 `chmod -R 777` 该 feature 目录。

以上为共享基础设施路径（NFS 共享 / 板端挂载），非个人 home/检出/构建目录，与规则 5 的 K3 地址同属硬件测试环境信息；使用时代入实际用户名，禁止把具体开发者名写进仓库文件。

## 7. K3 硬件验证（规则 5，仅当需要时）
1. SSH 到 `root@10.3.91.178` 或 `root@10.3.91.179`，密码 `bianbu`，更多的板子可以从http://10.3.92.13:10086/ 去获得IP，所有板子的 root 密码都是 bianbu
2. 部署前确认所有二进制与执行产物为**全新构建**。核对源版本、子模块、工具链、架构开关，
   比较构建和部署两端的 runner、插件及核心库摘要。EPC 还需核对 bundle、目标平台和线程数。
   对每套候选分别核对依赖解析和实际进程映射或装载记录，覆盖运行时加载的插件。
   仅检查部署目录或 `ldd` 不能证明进程实际选择了哪一份库。误载时保留原因，纠正后重跑整组配对。
3. 确认设备无无关负载（`top`/`ps`）干扰结果，有显著负载需要更换板子进行测试
4. 运行目标用例，记录可复现命令与输出
5. 无 K3 条件时显式声明「未做硬件验证」，不得声称已通过

## 8. 验证与交付

按[证据协议](../../shared/evidence.md)记录实际执行的命令、退出码、用例命中、失败和跳过项。
文档、工作流和独立工具按实际影响做链接、配置、负例或工具回归检查。
提交范围、钩子和重跑要求以 [AGENTS.md](../../../AGENTS.md) 的 Rule 10 为准。
