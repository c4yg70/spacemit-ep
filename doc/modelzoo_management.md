# Modelzoo 与 CI 用例管理指南

本文定义模型、golden 数据和 CI case 的维护方式。运行命令、报告和 GitLab CI 配置见
[整模型 CI 测试指南](ci_test.md)。模型根目录、共享映射和 case 入口均由环境变量传入，
本文中的目录树相对 `MODELZOO_ROOT`。

整模型验收使用 AOT EPC，按目标和线程数编译 bundle，再用匹配的设备运行时验证。
ONNX 执行用于独立参考、Default 对照或既有原生 CI。原生 CI 结果和 JIT 单元测试结果各自记录。

## 模型与 golden 统一存放

标准模型按任务、模型族、精度组织，ONNX 文件与对应的 `test_case_N` 目录放在同一精度目录：

```text
modelzoo/
├── classification/
│   └── resnet50/
│       ├── fp32/
│       │   ├── resnet50.onnx
│       │   ├── test_case_0/
│       │   │   ├── input_0.npy
│       │   │   └── output_0.npy
│       │   ├── test_case_1/
│       │   │   └── input_0.npy
│       │   ├── epc_model_k3_t1/
│       │   └── epc_model_k3_t4/
│       ├── fp16/
│       │   ├── resnet50.fp16.onnx
│       │   └── test_case_0/
│       │       ├── input_0.npy
│       │       └── output_0.npy
│       ├── int8/
│       │   ├── resnet50.q.onnx
│       │   └── test_case_0/
│       │       ├── input_0.npy
│       │       └── output_0.npy
│       ├── resnet50.b2.q.onnx
│       └── resnet50.b4.q.onnx
├── detection/
│   └── yolov8n/
│       └── int8/
│           ├── yolov8n.q.onnx
│           └── test_case_0/
├── pose/
│   └── yolov8n/
│       └── int8/
└── segmentation/
    └── yolov8n/
        └── int8/
```

`output_N.npy` 可选。两个运行器都可执行只有输入的用例，CI 精度配置仍要求有完整参考输出。
EPC bundle 与 ONNX、用例共享精度目录，`epc_model_<target>_t<threads>` 标明设备和固定线程数。
`onnx_test_runner` 从模型所在精度目录发现用例，`epc_test_runner` 的 `--dataset`
和模型参数可以分别指向任意路径。工具用法见 [ONNX runner](tools/onnx_test_runner/README.md)
和 [EPC runner](tools/README.md#epc-test-runner)。

只维护实际存在的精度版本。缺少 FP16/INT8 时不要创建虚假的模型路径。`.b2`、`.b4` 等特殊批大小文件
保留在模型族根目录，不移入标准精度目录，也不会自动注册成 CI 用例。

当前 classification 维护分类模型，detection、pose、segmentation 维护以 `yolo`
开头的模型族。新增其他模型族应先明确维护范围，再加入目录和 case。

不再另建一套与 modelzoo 平行的旧 runner 数据目录。统一布局运行时，
只需通过 `--modelzoo-root` 指定主控的 `MODELZOO_ROOT`，精度与性能共用它；
case 的 `model_path`、`data_path` 都相对这一根目录。独立 golden 根目录的旧布局
仍可在手动运行时用 `--test-data-root` 显式覆盖，CI 不再维护单独的数据根目录变量。

## 数据一致性要求

每个精度测试的 `data_path` 目录必须含恰好一个 `.onnx` 文件。其 SHA-256 必须与
`model_path` 对应的模型一致；文件名相同不能证明模型一致。

新数据集使用 `test_case_N`，在其中按模型 I/O 位置存放 `input_*.npy` 和可选的
`output_*.npy`。输入从零连续编号。迁移 TensorProto 时先用张量名称对应模型位置，
再保留原 dtype、shape 和数据。ONNX runner 和 CI 在无 NPY 输入的用例中仍接受旧 PB，
也兼容旧的 `test_data_set_N` 目录名。有 NPY 输入时使用同一用例的 NPY 参考。
运行器预检模型摘要及输入/输出文件是否存在，实际张量加载和比较由 `onnx_test_runner` 执行。

数据集数量至少为配置的 concurrency，并应让 runner 摘要覆盖全部目录。
精度目录不允许 `config.txt`，包括同名符号链接，避免工具覆盖 case 中声明的容差或后处理。
`ort_default` 的 performance 配置可通过 `input_shapes` 为动态形状模型显式指定 `--data_shape`。
对依赖输入值的模型，设置 `use_dataset_inputs: true`，使 `onnxruntime_perf_test` 读取 ONNX 同目录下的
`test_case_N/input_*.pb`。TensorProto 的名称、dtype、形状和值应与对应的 NPY 一致。
`input_shapes` 此时用于选择形状匹配的数据集。accuracy 仍使用各 `test_case_N` 中的 NPY 输入与参考输出，
一组数据的两种输入格式应放在同一个用例目录。AOT EPC 仅支持静态形状模型，配置非空 `input_shapes`
会在运行阶段报 ERROR。

同名模型若 SHA-256 不同，保留独立变体及其数据。例如 `yolo12n` 与
`yolo12n_runner` 使用不同目录和模型 ID，不把后者的 golden 直接挂到前者。
摘要相同的旧模型可归并到同一标准文件；归并数据集时逐项核对内容并重新编号，
不能仅按原目录名覆盖 `test_case_0`。

## 数值验收口径

在执行前记录模型精度、输出用途和各输出适用的判据。shape 和 dtype 必须一致，
每个样本的每个应校验输出都须有参考和独立结果。输入推理成功或仅导出输出的结果单独记录。

| 精度 | 通过条件 |
| --- | --- |
| FP32 | 全部元素满足绝对和相对容差，`atol = rtol = 1e-4` |
| FP16 | 全部元素满足 `atol = rtol = 1e-3`，或该输出的 `cosine >= 0.999` |
| INT8 | 量化输出的全部元素绝对误差 `<= 1`（±1），或该输出的 `cosine >= 0.99` |

浮点逐元素公式为 `abs(actual - expected) <= atol + rtol * abs(expected)`。
INT8 逐元素差值先扩宽再相减，避免溢出。模型精度标签不决定张量 dtype。
INT8 模型的反量化浮点输出可按预先声明的浮点容差或 INT8 cosine 判定，
整数 ±1 只适用于量化值。索引、标签和布尔输出按精确值比较。
Cosine 逐输出展平计算。浮点数值验收检查输出和参考的有限性，零范数可按逐元素条件判定。
两个 runner 的容差选项都对整次调用生效。输出需要不同判据时，导出张量并逐输出比较。
CLI 能力与验收口径的对应见 [ONNX 测试工具使用指南](../.agents/skills/onnx-test-runner/SKILL.md)
和 [EPC 数值校验指南](../.agents/skills/epc_model_checker/SKILL.md)。

## Case 文件组织

入口文件统一命名为 `ci_test_spacemit_ort_cases.json`。可将其置于共享目录内的
`spacemit-ai-testcases/`，以 `MODEL_CASES` 指向该文件，目录关系例如：

```text
shared-root/
├── modelzoo/
└── spacemit-ai-testcases/
    ├── ci_test_spacemit_ort_cases.json
    ├── ci_test_spacemit_ort_cases.0.json
    ├── ci_test_spacemit_ort_cases.1.json
    └── ci_test_spacemit_ort_cases.2.json
```

传入入口文件后，同目录中的完整数字后缀分片自动合并。顺序为入口、按编号数值排序的
分片；编号可以不连续，相同数值编号按文件名排序。不递归扫描子目录，
`ci_test_spacemit_ort_cases.backup.json` 不会作为分片读取。

所有文件都使用 `schema_version: 1` 和 `models` 对象。入口必须存在，可以为空：

```json
{
  "schema_version": 1,
  "models": {}
}
```

将一个模型 ID 的完整定义放在一个文件中；不跨文件拆分该模型的 accuracy/performance。
模型 ID 在全部文件中必须唯一，分片不能用于覆盖已有定义。移动定义时，应从原文件移除，
再确认合并结果不存在重复。JSON 损坏、重复键或重复 ID 会阻止正常建立计划；
身份可确定的单配置错误则作为独立 ERROR 进入报告。

模型 ID 约定为分类模型 `<family>_<dtype>`，其他任务加任务前缀，例如
`resnet50_int8`、`detection_yolov8n_int8`、`pose_yolov8n_int8`。
保留已有 ID，避免仅因目录调整而改变历史用例键。ID 仅使用字母、数字、点、下划线、
连字符，首字符须为字母或数字，并且不能包含作为分隔符的 `__`。

## 注册一个模型版本

`model_path` 相对 `MODELZOO_ROOT`；统一布局下 accuracy 的 `data_path` 也相对同一根目录，
指向包含模型和 golden 的精度目录。每个配置列表项固定一个 target 和线程数，
基础矩阵按下例显式列出，配置不会自动组合展开。
配置 `id` 在同一模型、同一 suite 内须唯一，可以在 accuracy 和 performance 之间复用。

下面是可以作为入口或分片使用的完整 INT8 分类配置。性能默认 C=1、E=1，
该既有 CI 示例显式设 `cosine: 0.999`、`rtol: 0`、`atol: 0`，非完全一致的浮点输出按指定
cosine 判断，整数输出仍精确比较。精度与性能使用同一个模型 ID。
不要再用 paired `"nan"` 声明比较方式。

```json
{
  "schema_version": 1,
  "models": {
    "resnet50_int8": {
      "model_path": "classification/resnet50/int8/resnet50.q.onnx",
      "data_type": "int8",
      "skip": false,
      "accuracy": [
        {
          "id": "k1_t4", "target": "k1", "threads": 4,
          "timeout_seconds": 300, "repeat": 2,
          "data_path": "classification/resnet50/int8", "rtol": 0, "atol": 0, "cosine": 0.999
        },
        {
          "id": "k3_t8", "target": "k3", "threads": 8,
          "timeout_seconds": 300, "repeat": 2,
          "data_path": "classification/resnet50/int8", "rtol": 0, "atol": 0, "cosine": 0.999
        }
      ],
      "performance": [
        {
          "id": "k1_t1", "target": "k1", "threads": 1,
          "timeout_seconds": 300, "mode": "times", "iterations": 10, "samples": 3
        },
        {
          "id": "k1_t4", "target": "k1", "threads": 4,
          "timeout_seconds": 300, "mode": "times", "iterations": 10, "samples": 3
        },
        {
          "id": "k3_t1", "target": "k3", "threads": 1,
          "timeout_seconds": 300, "mode": "times", "iterations": 10, "samples": 3
        },
        {
          "id": "k3_t4", "target": "k3", "threads": 4,
          "timeout_seconds": 300, "mode": "times", "iterations": 10, "samples": 3
        },
        {
          "id": "k3_t8", "target": "k3", "threads": 8,
          "timeout_seconds": 300, "mode": "times", "iterations": 10, "samples": 3
        }
      ]
    }
  }
}
```

既有 CI 用例按各自配置比较，INT8 浮点 cosine 的 WARN 汇总规则由 CI 决定。
新增验收按[数值验收口径](#数值验收口径)选择相应参数或独立比较流程。
两项数值容差均须为有限非负数；JSON 不接受裸 `NaN`、Infinity 或未知字段。

需要并发测试时，新增显式配置项，设置 `concurrency`、`executors`、线程数和独立 `id`，
并保证数据集数量及设备核心数足够。可选的 `tags` 是字符串列表，用于 CLI 的 `--tag` 选择。
同一模型下可通过配置项的 `backend`（默认 `ort_default`，可选 `epc_tile`、`epc_mlir`）和
`bundle_path`（仅 EPC 后端使用，相对 `MODELZOO_ROOT` 指向 `epc_model_<target>_t<threads>`）
统一维护 ORT 与 AOT EPC 用例。`epc_tile` 默认用主控的 `--epc-cli` 重新编译，不覆盖入库的 bundle。
传入 `--no-rebuild-epc-tile` 后，Tile 与 `epc_mlir` 一样优先使用完整的预编译产物，缺失时现场编译。
暂不可测的配置可显式标记 `skip: true`。详见 [EPC bundle 选择规则](testing/ci_runner.md#epc-bundle-选择规则)。

## Skip 的维护

模型存在但 golden 缺失时，在 accuracy 列表项设置 `skip: true` 和说明性的
`skip_reason`，保留可执行的 performance 配置。单个平台或某个并发配置暂不可测时，
只跳过对应配置。整个模型的全部配置都应暂停时，才在模型对象设置 `skip: true`。

模型级 skip 优先于配置级 false。skip 不是命令行过滤，也不能绕过字段校验。
补齐输入和参考输出、核对模型摘要并验证通过后，再删除或清除相应 skip；
不要把缺失数据包装成空数据集，也不要通过删除失败用例来消除报告中的 FAIL。

## 新增、更新与迁移流程

1. 确认任务、模型族、精度和批大小，先核对目标版本是否已存在。
2. 对比模型 SHA-256；相同内容归并管理，不同内容保留独立 ID 和配套 golden。
3. 准备与该模型对应的输入及参考输出，检查预处理、张量名称、dtype 和 shape。
4. 放入标准目录，注册完整配置；缺 golden 的精度项先显式 skip，并记录原因。
5. 校验 CI 入口及分片。对本次变更的模型在目标设备执行 AOT EPC 验收，
   需要验证原生 CI 配置时再按对应 case-filter 单独运行。
6. 检查报告中的配置来源 SHA-256、模型/数据路径和实际结果，再移除已核对无用的旧目录。

参考输出应来自已确认可信的执行器，维护记录应说明生成工具、依赖版本、输入来源与
预处理设置。不要直接把受测 EP 的输出覆盖 golden 后作为同一 EP 的通过依据。

仓库的 [create_onnx_test_runner_cases.py](../tools/onnx_test_runner/create_onnx_test_runner_cases.py) 可作为
生成流程参考；该脚本会先删除指定输出目录。应先在 `.agents/` 下的独立临时目录准备，
核对模型类型、输入生成参数和参考执行器后再迁入模型库，不能把已有精度目录直接作为输出。

更新 ONNX 内容后，旧 golden 不能仅凭同名继续沿用。迁移或删除旧 runner 目录前，
核对模型和每份输入/输出摘要、归并后的数据集数量及全部配置引用，避免遗漏独立变体。
本规范不要求修改现有特殊批大小文件；将它们注册为精度用例时，仍须满足一个 data_path
中恰好一个模型及配套输入/输出的运行约束。

## 校验与小范围验证

在仓库根目录执行以下只读校验，使用与 CI 相同的加载器检查所有分片、配置字段和 skip。
`MODEL_CASES` 须指向准备验证的入口文件。

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=test/ci_test python3 - "${MODEL_CASES}" <<'PY'
from collections import Counter
import sys
from common.config import load_cases

failed = False
for suite in ("accuracy", "performance"):
    plan = load_cases(sys.argv[1], suite)
    print(suite, len(plan["cases"]), dict(Counter(case["status"] for case in plan["cases"])))
    for case in plan["cases"]:
        if case["status"] == "ERROR":
            failed = True
            print(case["case_key"], case["message"])
raise SystemExit(1 if failed else 0)
PY
```

这里的 PENDING 只表示配置校验通过；此命令不验证实际模型、NPY 内容或设备推理。
小范围运行时，在 CI 指南的 NFS 命令中使用例如
`--case-filter 'resnet50_int8__accuracy__k3_t8'` 或
`--case-filter 'resnet50_int8__performance__*'`，并为每次运行选择空输出目录。

`run.case_files` 记录入口及所有分片的 SHA-256；`run.cases_sha256` 在单文件时是该文件摘要，
多文件时是按读取顺序记录文件名及各文件摘要的清单摘要。复现历史结果时保留完整配置文件集、
模型与 golden，以及报告中记录的包版本/摘要，不仅保留入口文件。
