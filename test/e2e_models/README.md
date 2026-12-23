# ONNX E2E Model Test Framework (`test/e2e_models/`)

本目录提供零第三方依赖（仅 Python 3.12+ 标准库，合成模型脚本除外）的 ONNX 端到端模型测试框架，覆盖：

- **TileCompiler AOT EPC**：`epc_cli` 编译部署包 → `epc_test_runner` 数值精度校验 → `epc_model_runner` 独立无 ORT 并发执行校验。
- **Default EP**：`epc_test_runner --onnx_model ... --spacemit` 执行并校验精度。

所有外部模型目录遵循标准 Modelzoo 布局（`<task>/<model_family>/<precision>/`，含单个 `.onnx` 与 `test_case_N/{input_*.npy,output_*.npy}`），与 `spacemit-com/spacemit-ep-test-assets`（及 Nexus 镜像）无缝衔接。

## 目录结构

```text
test/e2e_models/
├── manifest.json                 # schema_version=1 资产与用例清单（fast / full 分层）
├── fetch_models.py               # 资产拉取、SHA-256 校验、安全解包、本地缓存与打包工具
├── run_e2e_tests.py              # 端到端测试运行器（支持 compile / run / all 模式）
├── epc_quantized_bias_model.py   # 合成 QDQ Conv bias 回归生成器（零外部模型资产）
├── tests/
│   └── test_e2e_models.py        # 标准库 unittest 自测（无网络/构建依赖）
└── README.md
```

## 清单分级与精度约定（`manifest.json`）

- **`tier: "fast"`**：轻量核心回归，包含合成用例 `epc_quantized_bias` 及 `mobilenet_v2_fp16`、`resnet50_int8`、`yolov8n_int8`。
- **`tier: "full"`**：在 `fast` 基础上扩展 `resnet50_fp16`、`efficientnet_v1_b0_fp16` 与 `vit_b_16_int8`。传入 `--tier full` 或 `--tier all` 时自动包含 `fast` + `full`（全部 6 个真实模型均覆盖 TileCompiler AOT EPC + 独立 runner + Default EP）。
- **数值判定**：遵循 [统一数值验收口径](../../doc/modelzoo_management.md#数值验收口径)——精确分析回归使用 `atol=rtol=0.0`，FP16 使用 `cosine >= 0.999`，INT8 使用 `cosine >= 0.99`（传 `--atol nan --rtol nan` 给 `epc_test_runner`，并由运行器逐输出核验 `nonfinite == 0` 且 `cosine >= manifest.cosine`）。
- **并发与线程约定**：单线程配置（`threads=1`）默认执行多上下文并发（`--context 2` / `--concurrency 2`）以覆盖上下文隔离；多线程配置（`threads>1`，如 `t=4`）自动收敛为单上下文（`--context 1` / `--concurrency 1`）。

## 本地运行

### 1. 离线直连本地 Modelzoo（零网络）

通过 `--assets-dir` 或环境变量 `SPACEMIT_EP_TEST_ASSETS_DIR` 指向本地/共享的 Modelzoo 根目录（如 `$MODELZOO_ROOT`）：

```bash
export SPACEMIT_EP_TEST_ASSETS_DIR="$MODELZOO_ROOT"

# 预览执行计划与完整命令（不实际运行、不触发下载）
python3 test/e2e_models/run_e2e_tests.py \
  --tier fast \
  --build-dir "$BUILD_DIR" \
  --dry-run

# 本机执行 fast 档（TileCompiler + Default）
python3 test/e2e_models/run_e2e_tests.py \
  --tier fast \
  --build-dir "$BUILD_DIR" \
  --assets-dir "$MODELZOO_ROOT"
```

### 2. 仅运行零外部资产的合成回归用例

无需模型资产（仅需 Python 环境提供 `onnx` 与 `numpy`）：

```bash
python3 test/e2e_models/run_e2e_tests.py \
  --case-filter epc_quantized_bias \
  --build-dir "$BUILD_DIR"
```

若希望在资产尚未就绪时跳过外部模型用例、仅执行合成用例，可显式传入 `--skip-missing-assets`（默认关闭，缺失资产默认以退出码 2 报错）。

### 3. 从 `spacemit-ep-test-assets` 缓存拉取

当 `manifest.json` 中对应资产的 `sha256` 已发布后，不设置 `SPACEMIT_EP_TEST_ASSETS_DIR` 时会自动按 `--source`（或 `SPACEMIT_EP_DEPS_SOURCE`：`auto` / `nexus` / `upstream`）下载校验并缓存到 `~/.cache/spacemit-ep/test-assets`（可用 `--cache-dir` 或 `SPACEMIT_EP_TEST_ASSETS_CACHE` 覆盖）：

```bash
# auto：优先 Nexus 镜像，失败回退 GitHub Releases
python3 test/e2e_models/fetch_models.py --asset ep_e2e_v1 --source auto

# 强制走 GitHub 上游
SPACEMIT_EP_DEPS_SOURCE=UPSTREAM \
  python3 test/e2e_models/run_e2e_tests.py --tier fast --build-dir "$BUILD_DIR"
```

## 交叉编译 CI 分段执行（x86_64 编译 → K3 运行）

### 阶段 1：x86_64 主机交叉编译 EPC 部署包（`--mode compile`）

```bash
python3 test/e2e_models/run_e2e_tests.py \
  --mode compile \
  --tier full \
  --target spacemit-k3 \
  --build-dir "$HOST_BUILD_DIR" \
  --ccpkg-dir "$CCPKG_DIR" \
  --assets-dir "$MODELZOO_ROOT" \
  --bundle-dir "$BUNDLE_DIR"
```

该阶段会在 `$BUNDLE_DIR` 中产出：

- 各模型按目标与线程数组织的 EPC 部署包：`$BUNDLE_DIR/<case_id>/spacemit-k3_t<N>/`
- 合成用例模型与参考数据：`$BUNDLE_DIR/_generated/<case_id>/{model.onnx,dataset/}`（便于目标板无 `onnx`/`numpy` 依赖直接执行）

### 阶段 2：K3 目标板执行验证（`--mode run`）

将 `$BUNDLE_DIR` 与目标板工具/运行库同步到 K3 后执行：

```bash
python3 test/e2e_models/run_e2e_tests.py \
  --mode run \
  --tier full \
  --target spacemit-k3 \
  --build-dir "$TARGET_SDK_DIR" \
  --assets-dir "$MODELZOO_ROOT" \
  --bundle-dir "$BUNDLE_DIR"
```

说明：

- 退出码 `0` 表示全部通过，`1` 表示数值或模型执行失败，`2` 表示配置、资产缺失或运行环境错误。
- 可通过 `--epc-cli`、`--epc-test-runner`、`--epc-model-runner`、`--ld-library-path` 覆盖自动发现路径。

## 打包并发布新版本资产到 `spacemit-com/spacemit-ep-test-assets`

1. 使用 `--pack-from` 按 `manifest.json` 精确打包所需 `.onnx` 与 `test_case_*/{input,output}_*.npy`（自动排除 `.pb` 与预编译 `epc_model_*`）：

   ```bash
   python3 test/e2e_models/fetch_models.py \
     --pack-from "$MODELZOO_ROOT" \
     --asset ep_e2e_v1 \
     --max-test-cases 2 \
     --output ep-e2e-models-v1.tar.gz
   ```

   命令会输出确定性压缩包的 `sha256`、`size_bytes` 与文件数量。

2. 将 `ep-e2e-models-v1.tar.gz` 上传至：
   - GitHub Releases：`https://github.com/spacemit-com/spacemit-ep-test-assets/releases/tag/ep-e2e-v1`
   - Nexus 镜像：`https://nexus.bianbu.xyz/repository/ai/spacemit-ep-test-assets/ep-e2e-models-v1.tar.gz`
3. 将输出的 `sha256` 填入 `test/e2e_models/manifest.json`，并将对应资产的 `status` 更新为 `"published"`。

## 运行框架自测

```bash
python3 -m unittest discover -s test/e2e_models/tests -v
```
