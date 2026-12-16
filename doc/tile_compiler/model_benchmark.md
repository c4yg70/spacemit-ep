# 模型基准测试规范

本文规定整模型 AOT 基准的测量、验证与发布方式。
测量结果、模型清单和部署包标识保存在 Modelzoo 的实测记录目录（`modelzoo/epc_models/_benchmarks/<run>/`）中。

当前通过提供程序选项 `SPACEMIT_EP_IMPL_BACKEND` 选择后端。每项结果须记录所选后端。
新的对比使用 `default` 和 `tile_compiler`。复现历史 DefaultImpl 测量时，需使用原始源码版本与构建配置。

编译、运行、数值验证和性能分别记录。发布部署包不代表数值验证通过。旧格式部署包须用当前格式版本为 1 的编译器重新编译后，才能由当前运行时加载。

## 范围与产物布局

开发端根目录为 `/share/nfs_share/modelzoo/epc_models`，K3 端根目录为 `/mnt_ai_ws3/modelzoo/epc_models`。

```text
{model_name}/
  {fp16|fp32|q8}/
    1/                       # model.json, model.so, weights.safetensors 及源码
    4/
    8/
    checker/
      case_0/input_0.npy
      case_0/output_0.npy     # 独立生成的 CPU 参考结果
      official_reference/    # 保留的原测试集输出
      provenance.json
      SHA256SUMS
_benchmarks/
  <run-id>/                   # 配套运行时、命令、日志与原始样本
```

每个部署包还包含 `SHA256SUMS`。目录标识为其 `SHA256SUMS` 文件字节内容的 SHA256。
该文件按相对路径的字典序排列，每行格式为 `<sha256><two spaces><relative path><LF>`，不包含 `SHA256SUMS` 自身。
在对应目录内执行 `sha256sum -c SHA256SUMS` 验证内容。`checker/` 不存放模型，校验输出也写到其他目录。
ONNX 源文件保留在原模型目录。

## 数值验收标准

以下标准固定，不得为通过测试而放宽。

- FP32 采用 `atol=rtol=1e-4`。
- FP16 采用 `atol=rtol=0.01`。
- 量化模型的浮点输出要求余弦相似度 `>=0.999`（`--atol nan --rtol nan`），整数输出须完全相等。
- 所有输出必须为有限值。保留失败记录并与计时结果一起报告，不得为使测试通过而改动参考值或容差。

官方测试集充足时，每个模型的每种精度使用五份不同输入。在 x86 上为每个确切的 ONNX 文件独立生成 CPU 参考值。原测试集输出另行保留，不作为首要判据。
张量级回归用例无法证明 ImageNet Top-1/Top-5 精度。

## 性能测量规范

- 使用单个上下文，预分配输入输出，使用字节完全相同的 `checker/case_0` 输入。每个进程预热 10 次，计时 100 次。每个后端和配置使用三个独立进程，逐轮交替后端顺序，保留全部计时样本。
- `default` 使用 ORT `Session::Run`。
  EP 工作线程数取 1/4/8，ORT 算子内和算子间线程数均为 1，进程环境和提供程序选项中均设置 `SPACEMIT_EP_DISABLE_TILE_COMPILER=1`。
- EPC 使用独立的 `RunContext::Run`。计时排除模型加载、编译、输入准备和输出序列化，包含各自 API 的执行开销。
- 合并 300 次调用后报告延迟中位数（毫秒）和延迟比 `Default / EPC`。
  将均值、线性插值得到的 p90、每轮中位数及原始样本保存在 `summary.json` 和进程日志中。数值验证失败时，延迟比仅供诊断。
- 启动程序将进程绑定到 GP 核（`taskset -c 0-7`），SpeRT 运行时将计算线程安排到 AI 核。随测试记录保存逐秒负载、时钟日志及采样得到的活跃线程亲和性。

### 板端测量有效性

每轮比较前确认板卡空闲且频率匹配，运行期间监视其他负载。同一配置的各后端在同一块板上串行运行。跨模型比较绝对延迟时须记录 GP/AI 频率差异。若某个分片与其他负载重叠，整片排除并保留记录，再重新测量。

### 编译部署包

在主机上使用记录的版本分别编译 1/4/8 线程部署包，输出目录须位于校验数据集之外。

```bash
: "${HOST_BUILD:?Set the host build directory}"
: "${MODEL:?Set the host ONNX model path}"
: "${NEW_BUNDLE:?Set a new output directory}"
"$HOST_BUILD/tools/epc_cli/epc_cli" --model "$MODEL" \
  --output "$NEW_BUNDLE" --threads 4 --target spacemit-k3 \
  --options "SPACEMIT_EPC_DEVICE_CCPKG_DIR|$HOST_BUILD/ccpkg SPACEMIT_EP_EPC_KEEP_SOURCE|1"
```

## 记录测试

按 [AOT 指南](spine_epc_runtime.md) 和 build-verify 技能构建并部署匹配的工具和库。运行前核对目录清单中的哈希。
以下示例在 K3 上用四个工作线程测试 ResNet50 FP32。

```bash
CATALOG=/mnt_ai_ws3/modelzoo/epc_models
MODEL=/mnt_ai_ws3/modelzoo/classification/resnet50/resnet50.onnx
BUNDLE="$CATALOG/resnet50/fp32/4"
CASES="$CATALOG/resnet50/fp32/checker"
export SPACEMIT_EP_DISABLE_TILE_COMPILER=1
export SPERT_STACK_BYTES=131072 OMP_NUM_THREADS=1

(cd "$BUNDLE" && sha256sum -c SHA256SUMS)
(cd "$CASES" && sha256sum -c SHA256SUMS)
epc_model_checker --epc_model "$BUNDLE" \
  --dataset "$CASES" --context 1 --atol 0.0001 --rtol 0.0001
epc_model_checker --onnx_model "$MODEL" --spacemit \
  --dataset "$CASES" --context 1 -x 1 --atol 0.0001 --rtol 0.0001 \
  --options 'SPACEMIT_EP_INTRA_THREAD_NUM|4 SPACEMIT_EP_DISABLE_TILE_COMPILER|1'
```

计时前将 `case_0/input_0.npy` 转成连续原始字节，保持数据类型不变。将 `INPUT_DIR` 和 `RESULT_DIR` 设为可写的任务目录。
每条命令分别在三个独立进程中运行，交替后端顺序。

```bash
: "${INPUT_DIR:?Set the directory containing input_0.bin}"
: "${RESULT_DIR:?Set a writable result directory outside the dataset}"
mkdir -p "$RESULT_DIR/default" "$RESULT_DIR/epc"
taskset -c 0-7 ort_perf "$MODEL" default 4 \
  "$INPUT_DIR" "$RESULT_DIR/default/output" 100 10 0
taskset -c 0-7 epc_perf --model "$BUNDLE" \
  --concurrency 1 --runs 100 --warmup 10 \
  --input "input_0=$INPUT_DIR/input_0.bin" --output-dir "$RESULT_DIR/epc"
```

## 发布结果

在 `modelzoo/epc_models/_benchmarks/<run-id>/` 下记录确切的源模型路径及哈希、输入输出约定、编译器与运行时标识、板卡及频率、命令、原始样本和所有失败。
核对传输后的文件哈希后，才能发布完整部署包和校验目录。计时结果旁须列出验证失败项。
替换部署包或校验数据时，先归档旧测量记录并更新目录标识，禁止混用不同产物哈希的测量结果。

日常更新基准、部署包和校验用例时，请参照项目的 [modelzoo-maintenance 技能](../../.agents/skills/modelzoo-maintenance/SKILL.md)。
它规定范围、产物标识、测量有效性和发布流程。命令行与数值语义以校验工具技能为准。
