---
name: build-verify
description: SpacemiT-EP 的构建、单元测试与 K3 硬件验证流程：x86 调试构建、riscv64 交叉构建、GTest 与硬件回归
---

# Build & Verify

本 skill 定义「如何验证一次代码改动」的标准流程，供 operator-developer、qa-inspector 等代理在提交前使用。

## 1. x86 快速验证（改动后首选）
```bash
export ONNXRUNTIME_INSTALL_DIR="$X86_ORT_SDK_ROOT"  # Installed ONNX Runtime 1.31.1 SDK
bash scripts/build.sh x86_64 Debug          # 产物在 build/x86_64/Debug/
```
`scripts/build.sh <platform> <build_type>` 默认开启 `SPACEMIT_EP_BUILD_TESTS` /
`SPACEMIT_EP_BUILD_BENCHMARKS`，CINN、EP 和 EPC runtime 固定构建，安装前缀 `installed/`；只有加
`--release` 才关闭测试与 benchmark。先确认构建成功，再跑测试。

## 2. 单元测试
测试二进制在 `build/<arch>/<build_type>/test/`（例如 `build/x86_64/Debug/test/`）。主要目标：

| 二进制 | 覆盖 |
|---|---|
| `spacemit_ep_test_framework` | `test/framework/`：core types、图构造、EP 分区、ORT importer 与 executor factory |
| `spacemit_ep_test_backend_default` | `test/backend/default/`：capability、runtime、按类型分组的 operator 数值测试 |
| `spacemit_ep_test_backend_tile_compiler` | `test/backend/tile_compiler/`：compiler、operator lowering、optimizer |
| `spacemit_ep_test_contrib_ops` | `test/contrib_ops/`：Attention/Rotary workspace 与直接调用正确性 |
| `spacemit_spekernel_ext_*_unit_test` | `test/spine_kernel_ext/`：scalar 与 RVV/IME 正确性，保留原架构开关 |
| `spacemit_ep_micro_bench_test` | `test/benchmark/`：不依赖旧 OpTester 的 micro benchmark |
| `spacemit_contrib*_perf_test` | `test/benchmark/contrib_ops/`：whole operator 正确性门禁与时延，命令见该目录 README |
| `spacemit_spekernel_ext*_perf_test` | `test/benchmark/spine_kernel_ext/`：RVV/IME kernel 时延 |

- 二进制在 build 根下对应的源码相对路径，例如 `test/backend/default/spacemit_ep_test_backend_default`。
- 用 `--gtest_filter='<selection>'` 只运行相关用例；分类、CTest 名称和构建示例见 `test/README.md`。
- CTest 的 TileCompiler 组只跑原先启用的 compiler / optimizer 覆盖；operator lowering 用 `--gtest_filter` 单独选。
- 汇总结果：`--gtest_output=json:<dir>/<name>.json`，再运行
  `python3 scripts/check_gtest_results.py <dir>`（退出码 0 = 全通过，可发现 crash 造成的缺失 JSON）。
- `test/unit_test/`、`test/plugin/`、`test/backend/default_legacy/` 不接入编译。
  旧 mixed-executor TileCompiler/MLIR e2e 与 latency harness 也仅保留源码。
  源码保留或构建成功均不表示这些旧测试、整模型数值或硬件通过。
- 测试和 benchmark 分别由 `SPACEMIT_EP_BUILD_TESTS` / `SPACEMIT_EP_BUILD_BENCHMARKS` 控制，
  入口统一在 `test/CMakeLists.txt`，生产库目录不再注册测试。

## 3. riscv64 交叉构建（提交前必须）
交叉构建沿用原有 `linux_riscv64.toolchain.cmake`，先设置 `RISCV_ROOT_PATH`
（根目录含配套 gcc/g++ 与 sysroot）：
```bash
export RISCV_ROOT_PATH=<toolchain-root>
export ONNXRUNTIME_INSTALL_DIR="$RISCV_ORT_SDK_ROOT"  # Installed target SDK
bash scripts/build.sh riscv64 Release
```
交叉构建失败（工具链头文件/ABI 问题）与 x86 语义无关，但要与 x86 结果分别报告。

## 4. TileCompiler (CINN) JIT 环境

普通构建始终准备 `build/<arch>/<type>/ccpkg/`，
安装时复制到 `installed/ccpkg/`，两者布局一致：

- `ccpkg/include` — 六个公共头：`spe_kernel_data_types.h`、`spe_kernel_op_types.h`、
  `spert.hpp`、`spert_engine.hpp`、`spacemit_ep_core.h`、`spine_compiler_runtime_context.h`。kernel 声明由 codegen 按需内联。
- `ccpkg/lib/x86_64` / `ccpkg/lib/riscv64` — 对应架构的 `libspacemit_core.so*`、完整 SONAME 链与 `target.txt`。
  x86 CINN 产品同时携带两套 core，普通 `installed/lib` 仍为 x86 core；riscv64 产品只携带 riscv64 kit。
- `installed/cc_env.sh` — 只导出 `SPACEMIT_EP_TILE_COMPILER_DEVICE_CCPKG_DIR`，不覆盖 CXX/MARCH。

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
不从构建 toolchain 或 metadata 派生。x86 JIT 默认不传 RISC-V march。

安装后按需设置 kit 根：

```bash
source installed/cc_env.sh
```

emitc 生成一个 region 的**三份文件**（一个头 + 两份源，见 `doc/tile_compiler/bufferization.md`），
x86 的 HOST_CXX 自动使用系统 PATH 的 g++/clang++；rv64 的 HOST_CXX 等于解析后的
DEVICE_CXX（包括外部覆盖）。HOST_MARCH 按当前机器架构确定。
DEVICE_CXX / DEVICE_MARCH 可用 `SPACEMIT_EP_TILE_COMPILER_DEVICE_CXX` /
`SPACEMIT_EP_TILE_COMPILER_DEVICE_MARCH` 覆盖；旧 CXX/MARCH 为兼容别名，同层冲突报错。

板端部署时把 `ccpkg/` 与 `cc_env.sh` 随二进制一起拷贝，`source` 后即可 JIT。板端 JIT 还需要可写且空间
足够的临时目录：`export TMPDIR=/mnt_ai_ws3/<username>/tile_compiler/<feature>/tmp && mkdir -p $TMPDIR`
（按 §6 放本任务的 feature 目录，不要用 `/tmp`、`/root` 等系统目录；JIT 产物较大，系统目录写满会让编译失败）。

## 5. EPC 模式（整模型编译与运行）

**整模型的编译验证走这条路。** 同时验证模型能否编译，以及产物能否离开编译进程运行。旧 mixed-executor e2e harness 当前不参与编译。

主项目始终产出独立运行时 `libspacemit_epc_runtime.so`、`onnxruntime_ep_spacemit` 共享库和 CINN 编译器。
EP 与 EPC wheel 保留各自 Python 构建选项。
`SPACEMIT_EP_BUILD_TOOLS` 再额外出一个编译 CLI，`scripts/build.sh` 在开发和 release 构建里均打开工具构建。
EPC/CINN 发布包包含 `bin/epc_cli`；安装目录缺少该 CLI 时打包失败。

```bash
# 1) 编译成 bundle（缺省的 --output-dir 会失败，必须给）
build/<arch>/<build_type>/tools/epc_cli/epc_cli \
    --model /share/nfs_share/modelzoo/detection/yolov8n/yolov8n.q.onnx \
    --output <feature-dir>/bundle --threads 4

# 2) 运行。不传 --output-dir 就不落盘，只打 checksum、耗时与峰值内存。
build/<arch>/<build_type>/samples/epc_model_runner \
    --model <feature-dir>/bundle --runs 5 --warmup 1 --contexts 2
```

- **x86 EPC 默认交叉编译 K3**：CreateSession 阶段读取真实初始化器，x86 Init 打包权重，
  rv64 Forward 只编译/链接并导出，不在 x86 加载或执行。x86 JIT 仍生成并运行 x86 代码。
  rv64 EPC 保留原生 warmup。设备运行可用 K3 或 qemu-user；qemu 必须带
  `-cpu max,vlen=1024,elen=64,vext_spec=v1.0`。
- **只接受整图全静态模型**：编译工具显式选择 `SPACEMIT_EP_IMPL_BACKEND=tile_compiler`；
  ORT fused graph 整体导入并校验 I/O，不再检查或构造 CINN synthetic region。任何不支持的节点或动态 I/O 都明确失败，不切回 Default。
- 运行面的 `NEEDED` 只有 `libspacemit_epc_runtime.so` + `libspacemit_core.so` + 系统库——该 runner
  **不链 onnxruntime，也不链 EP**，所以它跑通本身就是「产物不依赖 ORT/EP」的证据。
- 裸输入 runner 证明的是**可编译、可加载、可执行、可复现**；**不证明数值正确**。
  真实输入数值验证使用 `epc_test_runner --epc_model <bundle> --dataset <case-dir>`：
  每个 `test_case_*` 子目录包含 `input_N.npy` 和可选的 `output_N.npy` 参考输出。
  同时传入 `--onnx_model <model>` 时以 ONNX 的运行结果为参考；加 `--spacemit`
  才启用 SpaceMIT EP，`--attr 'KEY|VALUE ...'` 传入 provider options。
  `epc_imagenet_test` 使用 `img_list.txt` / `img_label.txt` 和预处理 f32 NPY，
  每次选择 EPC 或 ONNX 一个模型，报告 Top-1/Top-5；归一化由 `--mean` / `--scale` 指定。
  两个工具均支持 `--context N`，以独立会话均分样本。
  源码位于 `tools/`，需开启 `SPACEMIT_EP_BUILD_TOOLS`，
  不依赖 `SPACEMIT_EP_BUILD_TESTS`；从 `build/<arch>/<type>/tools/` 部署。
  工具链接 EPC runtime、ORT 和 EP；`--spacemit` 需要部署 EP 动态库。
  无 JSON/NPY 第三方工具库依赖；安装到 `${CMAKE_INSTALL_BINDIR}`
  （默认 `bin/`），当前 release 打包脚本不复制这两个工具。
  数据协议、退出码与 CLI 见 `tools/README.md`。
  无参考输出只表示推理成功，不能声称数值验证通过。
- qemu 下的耗时与峰值内存是模拟器的数（单次推理秒级，比板端高三个数量级），只能同配置两次运行之间
  比较，不能当板端性能。板端数字按 `.agents/skills/tile-compiler-perf/SKILL.md` 的口径测。

bundle 格式、运行契约与并发准入见 `doc/tile_compiler/spine_epc_runtime.md`；manifest 是文本，
可以直接读、可以 diff。

## 6. 模型与部署目录

- Published EPC bundles and NPY cases share `/share/nfs_share/modelzoo/{model_type}/{model_name}/{dtype}`.
  Current bundles use `epc_model_<target>_t<threads>/`; cases use `test_case_N/`.
  The historical EPC catalog remains under `modelzoo/epc_models/`.
  On K3 replace `/share/nfs_share` with `/mnt_ai_ws3`.
  Record hashes, correctness status and performance in `doc/tile_compiler/model_benchmark.md`.
  Build and validate in the task feature directory before publishing; retain matching
  runtime artifacts and raw evidence under the catalog's `_benchmarks/` directory.
- 开发机模型根：`/share/nfs_share/modelzoo/classification`、 `/share/nfs_share/modelzoo`
- K3 模型根：`/mnt_ai_ws3/modelzoo/classification`、`/mnt_ai_ws3/modelzoo`
- 板端工作目录：`/mnt_ai_ws3/<username>/tile_compiler`（`<username>` 代入当前用户名，禁止把开发者名写死进脚本/产物）

这个工作目录下有两类内容并存：

- **共享内容**：板端 riscv ORT 运行树（`onnx_test_runner`、`libonnxruntime/spacemit_ep/spekernel/spert` 的 `.so`、
  `ccpkg/`、`cc_env.sh`）与公共测试数据集，布局见 `.agents/skills/onnx-test-runner/SKILL.md` §2/§6。它们是基线，
  不随任务重建。
- **本任务的 feature 目录**：用改动的简短英文标识命名（与 `.agents/workspace/<run-dir>` 的 slug 对应），
  本次任务自己的产物都放进去。

```
/mnt_ai_ws3/<username>/tile_compiler/<feature>/
    bin/     # 本次全新构建、要部署的二进制与 .so
    ccpkg/   # 本次构建的 JIT kit（含 cc_env.sh）
    tmp/     # export TMPDIR 指向这里
    logs/    # 运行日志与 profile
```

**Rule 5 要求测试前二进制与执行产物全新构建**，所以只要本次改动了二进制（EP / tile_compiler / kernel），就把
新构建的产物放进本任务的 feature 目录并从它运行，**不要覆盖共享运行树**——覆盖会与并发任务互相干扰，
也会让后续任务无法判断基线是什么。只有确认与共享基线一致时才直接复用根目录的运行树。

**不要使用系统目录**（`/tmp`、`/root`、`/var/tmp` 等）：板端 `/tmp` 空间小，写满会让 JIT 编译失败；散落在系统目录
里的产物会被后续任务当成无关负载，结果也无法追溯。JIT 从 NFS 编译比本地盘慢，但编译耗时不是优化目标，
不构成换回系统目录的理由。
NFS root_squash：板端 root 写不进非 other-writable 的 NFS 目录，无法从开发端拷贝时先 `chmod -R 777` 该 feature 目录。

以上为共享基础设施路径（NFS 共享 / 板端挂载），非个人 home/检出/构建目录，与 Rule 5 的 K3 地址同属硬件测试环境信息；使用时代入实际用户名，禁止把具体开发者名写进仓库文件。

## 7. K3 硬件验证（Rule 5，仅当需要时）
1. SSH 到 `root@10.3.91.178` 或 `root@10.3.91.179`，密码 `bianbu`，更多的板子可以从http://10.3.92.13:10086/ 去获得IP，所有板子的 root 密码都是 bianbu
2. 部署前确认所有二进制与执行产物为**全新构建**
3. 确认设备无无关负载（`top`/`ps`）干扰结果，有显著负载需要更换板子进行测试
4. 运行目标用例，记录可复现命令与输出
5. 无 K3 条件时显式声明「未做硬件验证」，不得声称已通过

## 8. 提交前检查（Rule 10）
1. 只暂存预期文件：`git add <files>`
2. 对暂存改动运行 `pre-commit run`
3. 若 hook 改动了文件，检查改动、重新暂存、重跑 `pre-commit run`
4. 全部 hook 通过后再 commit

## 原则
- 证据优先：每次「通过」必须附带命令输出/退出码
- 跳过任何一步都要显式说明，不允许静默跳过
