---
name: onnx-test-runner
description: onnx_test_runner（spacemit riscv64 构建）模型正确性回归流程：测试集布局、新增 test case 与 golden 生成、运行参数与容差口径、DefaultImpl/TileCompiler 后端选择、K3 运行环境
---

# Onnx Test Runner

`onnx_test_runner` 由本仓库 `tools/onnx_test_runner/` 构建，仅使用 ONNX Runtime 1.31.1 公共 SDK，支持 CPU 与标准 plugin EP。它对整模型执行加载、推理与 可选 NPY 参考比较。以下数据布局同时适用于 x86 和 K3；板端构建、部署纪律遵循 `.agents/skills/build-verify/SKILL.md`。新 runner 的参数以 `tools/onnx_test_runner/README.md` 和 `--help` 为准，不能混用旧 ORT 内部 runner 的 `-e spacemit`、`-X` 或 NaN 容差。

## 1. 测试集布局

数据根（data_root）下每个子目录是一个 case，按**目录名**（不是 onnx 文件名）选择：

```
<data_root>/<case_name>/
    <任意名>.onnx            # 一个 case 目录只放一个 .onnx（如 resnet50.fp16.onnx）
    test_case_0/
        input_0.npy
        output_0.npy         # optional reference; numbered by model output order
    test_case_1/ ...
```

## 2. 测试集与模型位置

| 位置（开发端） | 内容 |
|---|---|
| `/share/nfs_share/spacemit-ai-testcases/onnx_test_q8/imagenet` | 官方 q8 集（含 mobilenet_v1/v2、resnet 系列、inception 等，golden 由官方维护） |
| `/share/nfs_share/spacemit-ai-testcases/onnx_test_fp16/imagenet` | 官方 fp16 集（含 resnet50/18、mobilenet_v3、efficientnet 等；**无** mobilenet_v1/v2） |
| `/share/nfs_share/<username>/tile_compiler/onnx_runner_testcases_fp16` | 个人 fp16 集，与官方 fp16 集同布局，golden 自行生成（代入实际用户名，勿把开发者名写进产物） |
| `/share/nfs_share/modelzoo/classification/<model>/` | 模型源（fp16 命名有 `.fp16.onnx` 与 `.f16.onnx` 两种，保持原名拷贝） |

K3 板端 `/mnt_ai_ws3` = 开发端 `/share/nfs_share`（NFS 同一份数据，无需 sftp）。

## 3. 新增 test case

1. 在 modelzoo 的精度目录或开发任务目录下建 `test_case_N/`。模型与用例目录同级。
2. 用 `numpy.save` 按模型 I/O 顺序写出 `input_N.npy`。迁移旧 PB 时根据
   TensorProto 中的张量名确认模型位置，再保留原数组数据、dtype 和 shape。
3. 参考输出可选，优先使用可信的独立参考执行器。可使用 CPU 路径
   `onnx_test_runner --output_dir "$OUTPUTS" "$MODEL_DATA_DIR"` 写出候选参考，
   记录参考后端及版本后再发布。旧 PB 用例在无 NPY 输入时仍可读取。
4. 运行后检查摘要中的 `Unchecked outputs`。CI 精度用例必须提供完整参考。

## 4. 运行参数

| 参数 | 含义 |
|---|---|
| `<data_root>` | 测试集根目录，目录结构见 §1 |
| `-e <ep>` | `cpu` 或 factory 名 `SpacemiTExecutionProvider` |
| `-l <library>` | plugin EP 动态库路径，需配合 `-e` |
| `-n <case>` | 按 case 目录名选择，可重复 |
| `-j 1` | 模型串行运行，只保留值 1 |
| `-c <n>` / `-r <n>` | 同一 Session 数据集并发数 / 每数据集重复次数 |
| `-t` / `-a` | rtol / atol，默认均 1e-3，必须有限且非负 |
| `--cosine [threshold]` | 可选 cosine 门禁，默认阈值 0.999 |
| `-I` | 仅推理，保存用例内的 `actual_output_N.npy` |
| `--output_dir DIR` | 仅推理，写出目标目录下的 `test_case_N/output_K.npy` |
| `-i "KEY\|VALUE ..."` | EP provider options，包括 EP intra/inter 线程数 |
| `-C "KEY\|VALUE ..."` | ORT session 配置，包括禁止 CPU fallback |
| `-R <library>` | 自定义算子 schema 库，可重复 |
| `-v` / `-x` | verbose / ORT parallel executor |
| `-M` / `-A` | 关闭 memory pattern / CPU arena |

ORT 自身线程池固定为 1；EP worker 数使用
`-i "SPACEMIT_EP_INTRA_THREAD_NUM|4 SPACEMIT_EP_INTER_THREAD_NUM|1"`。
逐元素容差为 `atol + rtol * abs(expected)`；数据为空也会失败。

## 5. 容差口径（fp16 集必读）

fp16 模型的 golden 与任意单一后端之间天然存在 **0.3%~1% 相对漂移**（fp16 累加顺序/平台差异）：
- 在旧 runner 的 1e-5 容差下，官方 fp16 集（含维护者 golden 的 resnet50、mobilenet_v3）在 default impl 下也是 5/5 挂，属预期而非回归。
- 数值正确性检查按 logit 量级放宽，如 `-t 0.01 -a 0.01`；只关心「能不能跑」用 `-I`，该结果不构成精度验证。
- **triage**：diff 远超容差、符号翻转、量级错乱 → 先用 default impl 复跑同 case。default 也错 → golden/输入问题；default 对而 tile compiler 错 → 编译器问题，转 `.agents/skills/tile-compiler-perf/SKILL.md` 流程。

## 6. 后端选择与标准命令

板端 riscv 运行树在板端工作目录 `/mnt_ai_ws3/<username>/tile_compiler/` 下（含 `onnx_test_runner`、
`libonnxruntime.so*`、`libonnxruntime_ep_spacemit.so*`、`libspacemit_core.so*`、`ccpkg/`、`cc_env.sh`）。
运行树与公共测试数据集（§2）一样是共享内容，不随任务重建，也不放进 feature 目录；本任务自己的产物
（新增 testcases、`TMPDIR`、日志）才进 feature 目录（`build-verify` §6）。若本次改动了二进制
（EP / tile_compiler / kernel），按 `build-verify` §6 把全新构建的产物放进 feature 目录并从它运行，
不要覆盖这里的共享运行树。

```bash
WS=/mnt_ai_ws3/<username>/tile_compiler      # 板端工作目录（运行树 + 公共测试数据集都在这）

# DefaultLegacy（无 JIT 依赖，正确性 triage 首选）
cd "$WS" && export LD_LIBRARY_PATH=.
./onnx_test_runner \
    ./onnx_runner_testcases_fp16 \
    -j 1 -e SpacemiTExecutionProvider -l ./libonnxruntime_ep_spacemit.so \
    -i "SPACEMIT_EP_IMPL_BACKEND|default_legacy SPACEMIT_EP_INTRA_THREAD_NUM|1" -n <case> -t 0.01 -a 0.01

# TileCompilerBackend（板端 g++ JIT，须 source cc_env.sh 并给足 TMPDIR）
# CINN 始终编入；实现后端仅由 provider option 固定选择
cd "$WS" && export LD_LIBRARY_PATH=.
source ./cc_env.sh && mkdir -p "$WS/<feature>/tmp"
export TMPDIR="$WS/<feature>/tmp"
./onnx_test_runner <同上模型及容差参数> \
    -i "SPACEMIT_EP_IMPL_BACKEND|tile_compiler SPACEMIT_EP_INTRA_THREAD_NUM|1"
```

其他常用环境变量（`src/core/env.h`）：`SPACEMIT_EP_INTRA_THREAD_NUM`（EP worker 线程，推荐用 `-i` 传以便回显确认）、`SPACEMIT_EP_INTER_THREAD_NUM`（并发 session 间）、`SPACEMIT_EP_DUMP_PREFIX`/`SPACEMIT_EP_DUMP_TENSORS`（dump JIT 产物/张量）、`SPACEMIT_EP_ENABLE_BLOCKLAYOUT`。

## 原则

- 「通过」必须附 runner 的 result 统计与命令；`Result differs` 要给出 expected/got/diff/tol 证据。
- 改动 golden 前先确认漂移来源（golden 侧还是后端侧），不许靠放容差掩盖真实发散。
- 板端 NFS root_squash：一切往 NFS 写 golden 的操作从开发端做，或在 777 目录/板端本地目录进行。
- 本任务自己新增的一切产物（testcases 与 golden、JIT `TMPDIR`、日志、profile）放
  `/mnt_ai_ws3/<username>/tile_compiler/<feature>/` 这个 feature 目录下（见 `build-verify` §6），
  不要用 `/tmp`、`/root` 等系统目录；运行树与公共测试数据集是共享内容，不随任务重建。
