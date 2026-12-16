# EPC Tools

本指南介绍 `tools/` 下的 EPC 编译器和模型验证工具，说明命令行选项、数据集和退出状态约定。
模型测量记录见[基准测试规范](../tile_compiler/model_benchmark.md)。

## Compiler

`epc_cli` 将静态 ONNX 模型编译为格式版本 1 的 EPC 部署包。
构建目标为 `epc_cli`，构建目录中的可执行文件为 `<build-dir>/tools/epc_cli/epc_cli`，安装后位于 `<install-prefix>/tools/epc_aot/epc_cli`。
需启用 `SPACEMIT_EP_BUILD_TOOLS`。CINN、EP 和 EPC 运行时始终参与构建。

```bash
epc_cli --model "$MODEL" --output "$BUNDLE" --threads 4 --target spacemit-k3 \
  --options "SPACEMIT_EPC_DEVICE_CCPKG_DIR|$CCPKG"
```

可直接传入 EP 提供程序选项，也可从文本文件读取。

```bash
epc_cli --model "$MODEL" --output "$BUNDLE" --options 'SPACEMIT_EP_INTRA_THREAD_NUM|4 SPERT_BACKEND|spacemit-k3'
epc_cli --model "$MODEL" --output "$BUNDLE" --options options.txt
```

同一配置对应的 `options.txt` 内容如下。

```text
SPACEMIT_EP_INTRA_THREAD_NUM|4
SPERT_BACKEND|spacemit-k3
```

文件中每行写一对 `KEY|VALUE`，在 shell 中则用引号包住整组选项。所有 `--options` 参数中每个键只能出现一次。
提供程序选项优先于对应命令行参数，与参数顺序无关。
`SPACEMIT_EP_INTRA_THREAD_NUM` 是例外，线程数会固化在部署包中，若与 `--threads` 的值不同则报错。
导出目录（`SPACEMIT_EP_EPC_DIR`）由 `--output` 指定。

默认采用 `--backend tile_compiler`。
选择 `--backend spine_mlir` 需启用 `SPACEMIT_EP_BUILD_WITH_SPINE_MLIR=ON`。
MLIR 文本工具在构建主机上运行，RISC-V 编译器负责汇编并链接目标部署包。工具配置见 [MLIR 后端文档](../mlir_backend.md)。

RISC-V 本机构建和 x86 交叉构建均在创建 ORT 会话期间完成导出。会话创建成功、恰好导出一次且通过校验后，命令行工具才发布暂存的部署包。
设备端加载和数值结果需另用 `epc_test_runner` 测试。

编译器选项、部署包归属、部署和并发约定见[运行时说明](../tile_compiler/spine_epc_runtime.md)。编译器接口仅供本程序使用。各工具的当前选项列表见 `--help`。

## 验证工具

`epc_test_runner` 比较 EPC 或 ONNX 输出与 NPY 参考值，`epc_imagenet_test` 测量分类精度。
两者都链接 EPC 运行时、ORT 和 `onnxruntime_ep_spacemit`。
CPU、EPC 模式可独立于插件运行，使用 `--spacemit` 需要部署 EP 库。执行成功和计时结果均不能单独证明数值正确。

## 构建

启用 `SPACEMIT_EP_BUILD_TOOLS` 即可，工具构建独立于 `SPACEMIT_EP_BUILD_TESTS` 和 `SPACEMIT_EP_BUILD_SAMPLES`。

```bash
cmake --build <build-dir> --target epc_test_runner epc_imagenet_test -j8
```

可执行文件位于 `<build-dir>/tools/`。
执行 `cmake --install <build-dir>` 会将两个工具安装到 `${CMAKE_INSTALL_BINDIR}`（通常为 `<install-prefix>/bin`），发布打包脚本暂未包含它们。
请部署匹配的 EPC 运行时、核心库、ORT 和 EP 共享库并设置 `LD_LIBRARY_PATH`。
K3 验证需使用新构建的产物和空闲板卡，详见 build-verify 技能。
MLIR 文本工具（`spine-graph-opt`、`mlir-translate`、`llc`、`opt`）安装在 `<install-prefix>/tools/spine_mlir/bin` 下，EP 会自动查找。
仍可通过 `PATH` 或 `SPACEMIT_EP_MLIR_*` 环境变量覆盖。

## 通用选项与执行方式

| 选项 | 含义 | 默认值 |
| --- | --- | --- |
| `--epc_model DIR` | EPC 模型部署包 | 空 |
| `--onnx_model FILE` | 原始 ONNX 模型 | 空 |
| `--dataset DIR` | 必填，数据集目录不能为空 | 无 |
| `--context N` | 独立会话数，须为正整数 | 1 |
| `--spacemit` | 对 ONNX 模型启用 SpacemiT EP | 关闭（ORT CPU） |
| `--options 'KEY\|VALUE KEY\|VALUE'` | 提供程序选项以空格分隔，每对键值使用一个 `\|` | 空 |
| `-x N` | ORT SessionOptions 算子内线程数，须为正整数 | 1 |
| `--help` | 打印用法 | |

不用的模型参数可以省略或传入带引号的空字符串。`--options` 依赖 `--spacemit`，选项原样传给 EP。
`-x` 控制 ORT，`--options` 中的 `SPACEMIT_EP_INTRA_THREAD_NUM` 控制 EP。
两者都不改变 EPC 部署包编译时确定的网格或线程数。`--spacemit` 要求提供 ONNX 模型。

执行前先加载所选数据。每个上下文持有独立会话，由单独的线程处理一段连续样本，各段长度最多相差一个样本。上下文多于样本时，多余会话空闲。每个会话只有一个调用方。
校验器等待所有工作线程结束后才报告执行失败，退出码为 2。每个模型都处理完整的所选数据，两个模型分阶段执行。
`mean_run_ms` 包含会话封装层的输入输出复制及内存分配，不含创建会话和数据集磁盘读写，仅用于诊断，不能作为内核基准。

NPY 文件使用 v1/v2 文件头和 C 顺序，支持小端 float16/32/64、有符号或无符号的 8/16/32/64 位整数及 bool。
ONNX 支持标量和空张量。EPC 要求数据类型与形状符合部署包声明。Fortran 顺序、不支持的数据类型或字节序、文件头损坏、数据截断和多余尾部字节都会显式报错。
输入按模型输入输出序号绑定，不按名称绑定。ONNX 根据 NPY 实际形状检查动态输入维度，EPC 要求形状与部署包完全匹配。保存输出时保留数据类型和形状。

<a id="epc-test-runner"></a>

## EPC 测试工具

两个工具共用 [Modelzoo 目录布局](../modelzoo_management.md)。`epc_test_runner` 分别接收模型路径和用例目录。
使用 Modelzoo 的数据类型目录时，将该目录传给 `--dataset`，将其中的 ONNX 文件传给 `--onnx_model`，将同级的 `epc_model_k3_t1` 或 `epc_model_k3_t4` 传给 `--epc_model`。
独立数据集可以只包含 `test_case_N` 目录，也兼容旧名称 `case_N`。

程序按字典序加载第一级用例。输入序号从零开始连续编号，顺序与模型输入一致。参考输出文件可选，按模型输出序号编号。数据集为空或用例缺少输入均报错。
用例来源见 [EPC 校验指南](../../.agents/skills/epc_model_checker/SKILL.md)，部署包和数据集标识见[基准测试规范](../tile_compiler/model_benchmark.md)。

```bash
epc_test_runner --epc_model "$BUNDLE" --dataset "$CASES" --context 4 \
  --atol 0.01 --rtol 0.01

epc_test_runner --onnx_model "$MODEL" --dataset "$CASES" --context 4 -x 1

epc_test_runner --epc_model "$BUNDLE" --onnx_model "$MODEL" \
  --dataset "$CASES" --context 4 --atol 0.01 --rtol 0.01 \
  --output_dir "$OUTPUTS" --spacemit \
  --options 'SPACEMIT_EP_INTRA_THREAD_NUM|4 SPACEMIT_EP_IMPL_BACKEND|default'

epc_test_runner --epc_model "$BUNDLE" --dataset "$CASES" -I --output_dir "$OUTPUTS"
```

| 提供的模型 | 参考值 |
| --- | --- |
| 仅 EPC | 数据集中已有的 `output_N.npy` 文件 |
| 仅 ONNX | 数据集中已有的 `output_N.npy` 文件 |
| EPC 和 ONNX | 使用 ONNX 执行结果，忽略数据集参考值 |

比较要求数据类型和形状相同。`--atol` 和 `--rtol` 均默认为 `1e-5`。
容差为有限非负数时，浮点张量按 `abs(actual-reference) <= atol + rtol*abs(reference)` 判断，整数张量须完全相等，余弦相似度仅用于诊断。

传入 `--atol nan --rtol nan` 可改用余弦相似度。每个参与比较的张量须满足 `cosine >= 0.999`，等于阈值也通过。
只将一个容差设为 NaN 会报错。此模式同时适用于数据集参考值比较和 EPC 与 ONNX 之间的比较。

工具为每个参与比较的张量打印余弦相似度、最大绝对误差和相对误差、不匹配数及非有限值数。余弦模式下，不匹配数按元素精确比较统计，仅供诊断。余弦相似度采用缩放累加。
向量范数为零或含非有限值时打印 NaN（未定义），余弦模式判为失败。两种模式下张量含 NaN/Inf 均失败。参考值为零且误差非零时，相对误差为无穷大。
应按模型和精度选择比较模式及容差。

`--output_dir` 按输入用例的实际目录名将结果写入 `epc_model/test_case_*/output_N.npy` 或 `onnx_model/test_case_*/output_N.npy`，也可同时写入两者。
添加 `-I` 后只写结果，跳过参考值读取和比较。目标位置的已有输出文件会被覆盖。

退出码 0 表示执行成功且所有可进行的比较都通过，1 表示数值不匹配，2 表示输入、配置或运行时错误。
汇总列出 `compared`、`failed` 和 `unchecked`。未经比较的输出**不能**证明数值正确。

## ImageNet

```text
pt_224/                # 也可用 tf_224，名称表示离线预处理方式
  img_list.txt
  img_label.txt
  image_000.npy
  image_001.npy
```

`img_list.txt` 每行记录一个 NPY 相对文件名，`img_label.txt` 每行记录对应的从零开始的整数类别索引。
两个列表都须非空、等长且没有空行。标签范围为 `[0,999]`。NPY 文件保存已缩放和裁剪、尚未按均值和缩放系数归一化的 float32 模型输入。
工具不会根据目录名自动选择归一化方式。

```bash
epc_imagenet_test --epc_model "$BUNDLE" --dataset "$PROFILE" --context 4 \
  --mean '128,128,128' --scale '0.0078125' --num 100

epc_imagenet_test --onnx_model "$MODEL" --dataset "$PROFILE" --context 4 \
  --spacemit --options 'SPACEMIT_EP_INTRA_THREAD_NUM|4' -x 1
```

必须且只能提供一个非空模型。`--num N` 选择前 N 项，N 超过列表长度时使用全部条目。省略此项使用所有图像，显式指定的 N 须为正数。工具先校验完整列表再截取前缀，只加载选中的 NPY 文件。

归一化公式为 `(input - mean) * scale`，默认 mean=0、scale=1。两项都接受标量或逗号分隔的逐通道值。
逐通道归一化支持 CHW/NCHW 和 HWC/NHWC，必须能依据数值个数唯一确定通道轴，否则报错。
NPY 形状须已匹配模型输入，运行时不转置、不插入批维，也不做图像解码、缩放或裁剪。模型须只有一个输入。

分类使用 `output_0`，它是形状为 `[C]` 或 `[1,C]` 的浮点张量。
1001 类时，第一个类别为背景，按现有示例约定将从零开始的 ImageNet 标签加一。其他类别数直接使用原标签。分数相同取较小索引，分数非有限则失败。
工具报告所选图像的 Top-1 和 Top-5 百分比，C < 5 时 Top-5 包含所有类别。退出码 0 仅表示评估完成，不保证精度达到阈值。
退出码 2 表示数据无效或执行出错。

## 准备 ImageNet 测试数据

`tools/epc_imagenet_test/create_imagenet_test_list.py` 安装在 `<install-prefix>/tools/epc_imagenet_test/` 下。
数据准备主机需安装 NumPy 和 Pillow，使用 `--tf_preprocess` 还需 OpenCV。无需 Torch 或 TorchVision。
C++ 验证程序不依赖这些 Python 包。

源数据按类别分目录（例如以 ImageNet 同义词集命名）。类别目录和图像路径均排序，按该顺序从零分配类别索引。请核对顺序与模型类别一致。

```bash
python3 tools/epc_imagenet_test/create_imagenet_test_list.py \
  --dataset_dir "$IMAGENET_ROOT" --output_dir "$DATA_ROOT/pt_224" \
  --size 224 --subset 1000 --color_format rgb
```

省略 `--subset` 时选择全部图像。传入正数时，从排序后的源数据中等间距选取指定数量的条目，数量上限为可用图像数。
默认 PT 配置用 PIL 双线性缩放（短边为 `int(size/0.875)`），中心裁剪位置四舍五入。
`--tf_preprocess` 沿用旧脚本的 OpenCV 区域缩放和向下取整的中心裁剪策略，无需调用 TensorFlow。
两种配置都写出连续的 `[1,3,size,size]` float32 NPY 数据，取值范围为 `[0,255]`，不应用均值和缩放系数，并写出配套的 `img_list.txt` 和 `img_label.txt`。
`--color_format` 可选 `rgb` 或 `bgr`。不生成原始 `.bin` 文件或合并文件名和标签的 CSV。
输出目录必须位于源数据集外且尚不存在，程序不会删除已有输出。图像转换失败时可能留下部分 NPY 文件，只有全部所选张量准备完毕后才写列表。
