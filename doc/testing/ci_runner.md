# 整模型 CI 测试

运行与报告流程见 [CI 测试指南](../ci_test.md)，模型目录、golden 和 case 维护见
[modelzoo 管理指南](../modelzoo_management.md)。本文保留配置字段和运行器开发说明。

覆盖 K1/K3 的模型输出正确性与性能，支持 EP 内部多线程和同一 Session
并发请求。运行器使用 Python 3.12+ 标准库及 OpenSSH `ssh/scp`，不依赖 Titan。
配置文件和模型数据通过命令行提供；可以在 `.agents/` 中准备本地试跑配置。

## 配置格式

每个模型 ID 下分别列出 `accuracy`、`performance`。每个列表项只定义一个用例，
不会组合 target、线程或其他参数。模型路径和精度数据路径均相对主控的 `--modelzoo-root`；
手动运行需要独立 golden 根目录时，仍可用 `--test-data-root` 显式覆盖精度数据根目录。

```json
{
  "schema_version": 1,
  "models": {
    "classifier_fp32": {
      "model_path": "classification/classifier/fp32/classifier.onnx",
      "data_type": "fp32",
      "skip": false,
      "accuracy": [
        {
          "id": "k1_t1",
          "target": "k1",
          "threads": 1,
          "data_path": "classification/classifier/fp32",
          "rtol": 0,
          "atol": 0,
          "cosine": 0.999,
          "repeat": 2,
          "timeout_seconds": 120
        },
        {
          "id": "k3_c2_t2",
          "target": "k3",
          "threads": 2,
          "concurrency": 2,
          "executors": 2,
          "data_path": "classification/classifier/fp32",
          "rtol": 0,
          "atol": 0,
          "cosine": 0.999,
          "repeat": 2,
          "timeout_seconds": 120,
          "skip": true,
          "skip_reason": "Reference outputs require validation"
        }
      ],
      "performance": [
        {
          "id": "k3_t4",
          "target": "k3",
          "threads": 4,
          "mode": "times",
          "iterations": 50,
          "samples": 3,
          "timeout_seconds": 120
        }
      ]
    }
  }
}
```

精度测试使用 ONNX Runtime 标准的逐元素比较，`rtol` 和 `atol` 必须为有限非负数。
`accuracy` 可增加数值字段 `cosine`，范围为 `[-1, 1]`，通过 `--cosine <阈值>` 传给 runner。
每个浮点输出满足逐元素容差或 cosine 达标即通过，形状和类型仍须一致。
分类用例显式配置 `"cosine": 0.999, "rtol": 0, "atol": 0`，非完全一致的输出按 cosine 判断。
省略 `cosine` 时只用数值容差；不会根据模型名称自动添加参数。此字段不适用于性能用例。
旧版 paired `"nan"` 配置应迁移为上述显式字段；`-t nan -a nan` 不再支持。
性能测试使用 `--plugin_ep_libs` / `--plugin_eps` / `--plugin_ep_options`。
精度测试使用本仓库 `tools/onnx_test_runner` 构建的
`onnx_test_runner -l <EP库> -e <EP名称> -i <参数>`，只依赖 ORT 公共 SDK 和 ONNX/protobuf。
两类测试均通过 `-C` 显式设置 int8 QDQ 和 spinning 配置。

- `threads` 是 EP 内部线程数，`concurrency` 是同时执行的请求数，
  `executors` 是 EP 执行器数。后两者默认分别为 1 和 concurrency；执行器最多 4 个。
- `backend` 为可选字段，默认为 `ort_default`，支持 `ort_default`、`epc_tile`、`epc_mlir`。
  运行器通过 `--backend` 选择后端（省略时默认仅执行 `ort_default`，保证既有 ORT CI 行为不变）。
- `bundle_path` 仅允许用于 `epc_tile` / `epc_mlir` 用例，相对 `--modelzoo-root` 指向预编译 EPC
  bundle 目录（如 `classification/resnet50/fp16/epc_model_k3_t4`）。是否读取该目录由
  [EPC bundle 选择规则](#epc-bundle-选择规则)决定。
- 性能支持 `mode=times` 配合 `iterations`，或 `mode=duration` 配合
  `duration_seconds`；`samples` 指完整采样次数。times 模式完成请求数必须等于
  iterations；两种模式均拒绝工具记录的推理异常，即使进程退出码为 0。
- 精度测试在同一进程、同一 Session 中执行；`-c` 控制并发数据集数，
  `-r` 指定每个数据集的重复次数。最终摘要按数据集计数，另列实际完成的推理次数。
- 精度目录必须含一个 `.onnx` 模型和 `test_case_*` 用例。标准用例使用
  `input_*.npy`、`output_*.npy`，精度 CI 必须有参考。无 NPY 输入时兼容旧 PB 用例，
  也接受旧目录名 `test_data_set_*`。模型摘要必须与配置对应，
  数据集数量必须足够覆盖并发请求，最终摘要必须覆盖全部数据集。
  golden 根目录不允许 `config.txt`，避免 ORT 覆盖本例声明的容差或后处理设置。
- `input_shapes` 可参与配置校验；本次实现要求事先准备固定形状模型及 golden 数据，
  不会把动态维度自动替换成 1，也不会忽略该字段来宣称测试通过。
- 模型级 `skip: true` 跳过其全部配置；配置级 skip 只跳过该项。
  模型级 true 优先，`skip_reason` 可选。选中的跳过项进入报告，不检查实际文件或连接设备。
- `--case-filter` 使用大小写敏感 glob，匹配完整
  `model_id__accuracy|performance__config_id`。重复传入时取并集，与 target、tag 取交集。
  例如 `--case-filter 'classifier_fp32__*'`。过滤排除项不计作 SKIP。

## EPC bundle 选择规则

精度和性能入口共用全局命令行开关 `--rebuild-epc-tile`，默认开启，无需修改用例 JSON。

| 后端与选项 | `bundle_path` 指向完整产物 | 未配置路径或产物不完整 |
| --- | --- | --- |
| `epc_tile`（默认或显式 `--rebuild-epc-tile`） | 重新编译 | 重新编译 |
| `epc_tile --no-rebuild-epc-tile` | 复用预编译 bundle | 现场编译 |
| `epc_mlir`（不受开关影响） | 复用预编译 bundle | 现场编译 |

运行器检查的完整产物包括 `model.json`、`model.so` 和 `weights.safetensors`。
现场编译使用主控的 `--epc-cli` 和 `--modelzoo-root` 下的 ONNX 模型，可通过 `--epc-options` 传入编译选项。
新 bundle 写入本次运行目录的 `epc_bundles/`，NFS 模式下写入本次共享工作目录，不覆盖预编译目录。
缺少编译器、源模型或编译失败时，相关用例标记为 `ERROR`，不会回退到旧 bundle。

同一次运行共用编译器和编译选项。模型路径、后端、目标平台和线程数相同的用例可以共享本次编译的 bundle。
重新启动运行器后缓存失效。编译在性能采样前完成，推理延迟不包含编译耗时。
结果中的 `bundle_source` 为 `compiled`（本次编译，含缓存命中）或 `prebuilt`（预编译产物）。

## 配置分片

传入 `--cases ci_test_spacemit_ort_cases.json` 时，自动合并同目录中名称匹配的
`ci_test_spacemit_ort_cases.0.json`、`ci_test_spacemit_ort_cases.1.json` 等数字分片。
先读取入口文件，再按编号的数值顺序读取分片，编号可不连续；相同数值编号按文件名排序。
仅匹配完整数字后缀，扫描限于同一目录。

每个文件都使用上述 `schema_version: 1`、`models` 格式。入口文件必须存在，
可以只保留空模型字典，将模型全部放入分片：

```json
{
  "schema_version": 1,
  "models": {}
}
```

每个模型的完整定义放在一个文件中，模型 ID 在所有文件中必须唯一；重复会报配置错误。
分片的读取、JSON 或全局结构错误会标明文件并生成错误报告；可确定身份的单配置错误
继续单独记为 ERROR。合并后统一应用 target、case-filter、tags 和 skip。
模型和精度数据路径继续相对命令行指定的数据根目录。

报告的 `run.case_files` 记录全部来源文件及 SHA-256，`run.cases_sha256` 在多文件时
为按读取顺序包含文件名和各文件摘要的清单摘要；单文件时保持该文件本身的 SHA-256。

## 通过 NFS 运行

`--nfs-map` 指定主控与板端的共享根目录映射。模型、golden 数据和运行工作目录直接
使用 NFS；模型不上传。包在主控展开到本次共享运行目录，SSH 仅启动及管理板端进程。

```bash
python3 test/ci_test/ci_accuracy_test.py \
  --cases "${MODEL_CASES}" \
  --target k3 \
  --device "k3=${K3_SSH_HOST}" \
  --nfs-map "${SERVER_NFS_ROOT}=${BOARD_NFS_ROOT}" \
  --remote-work-root "${BOARD_WORK_ROOT}" \
  --modelzoo-root "${MODELZOO_ROOT}" \
  --execute-pkg "${ORT_PACKAGE}" \
  --runtime-pkg "${SPINE_RUNTIME_PACKAGE}" \
  --case-filter 'classifier_fp32__accuracy__*' \
  --output-dir "${REPORT_DIR}/accuracy-k3"
```

性能入口为 `ci_perf_test.py`，使用同样的连接、模型与包参数及相应的 performance
过滤规则。省略 target 并提供两个 `--device` 绑定，可按配置先后执行两个平台。

`--remote-work-root` 必须位于映射的板端共享根目录内。运行器验证两端能读到同一
标记文件，并只为该次唯一 run 目录开启写权限，兼容 NFS 的 root-squash。
不改变模型库或其他运行目录的权限。手动运行默认保留工作目录用于诊断；
添加 `--cleanup-work-dir` 后清理本次运行目录，主控报告及原始日志保留。

省略 `--nfs-map` 时，通过 scp 部署包与本例输入到指定工作目录。
也可显式使用已有的 `--remote-modelzoo-root`、`--remote-test-data-root`；
远端精度数据仍需验证模型摘要和数据完整性，须同时提供主控模型根目录。

`--runtime-pkg` 可选，用于为本次命令提供独立的 spine-runtime 库，优先于 ORT 包的库；
不安装或覆盖板卡系统库。ORT 和 runtime 包均要求一个顶层目录。

SSH 默认使用密钥或 agent，可用 `--ssh-config` 指定配置。
密码模式从 `SPACEMIT_CI_SSH_PASSWORD` 环境变量读取，通过 SSH_ASKPASS 传递，
也可用 `--password-env` 指定变量名；密码不进入命令参数、配置或报告。

## 结果与恢复

每次执行使用新的或空的 `--output-dir`；非空目录会在写入前被拒绝，保留已有结果。
已有运行使用下方恢复命令，避免混入上次运行的终态。

每例立即写入 `cases/*.json`，独立保存输出日志。模型不匹配为 FAIL，崩溃、超时、
结果不完整等为 ERROR；失败后继续其他可执行用例。设备失联或进程无法清理时，
该板后续项为 ERROR，其他板继续。失败采样不通过补采洗成成功。

INT8 cosine 精度用例在报告阶段可由 FAIL 调整为 WARN：全部失败相似度必须为有限数、
严格大于 0.99 且低于配置阈值，并有完整的 runner 摘要及对应日志证明。
含其他错误、未实现项、日志缺失或相似度小于等于 0.99 时仍为 FAIL；其他数据类型不适用。
不修改 `onnx_test_runner`、执行命令或 `cases/*.json` 的原始结果。
新 runner 的失败日志必须与配置中的 cosine 阈值一致，每个失败数据集恰好一条诊断；
数据集在首次不匹配时停止，`repeat` 不会增加该失败的诊断数量。旧格式仅用于恢复历史报告。
汇总报告中的 WARN 保留 `raw_status=FAIL`、原始信息、计数、退出码和日志，
`warning` 记录阈值、最低失败相似度及诊断数量。WARN 单独计数，不记为 PASS。

输出 `report.html`、`results.json`、`summary.md`、`metrics.csv`、`junit.xml` 和日志。
`report.html` 可直接用浏览器打开，样式与筛选脚本内嵌，不依赖网络或额外 Python 包。
顶部展示完整运行的结论和五种状态数量，下方按正确性、性能分别展示每个用例，
支持按模型/用例/原因搜索，以及按结果、平台筛选；筛选不改变顶部总数。
展开用例可查看配置、各轮采样指标及原始日志；FAIL/WARN/ERROR 详情直接内嵌完整 stderr/stdout，
同一日志不重复展示，内容按纯文本转义并保留下载链接。日志缺失或无法读取时显示提示，
不阻止其他结果出报告。精度表会标明 `Cosine ≥ 阈值 或 rtol/atol`，未启用时只显示数值容差；
错误或跳过项无可用指标时显示 `—`。
分享日志或下载 CI artifacts 时应保留整个输出目录，以便报告中的相对链接正常访问。
性能延迟单位为 ms、吞吐量为 requests/s、内存为 MiB；汇总取各采样中位数，内存取峰值。
CSV 保留失败和跳过行。当前采集性能指标，不自动判定性能回退。
JUnit 没有原生 WARN 状态；对 WARN 记录 `report_status`/`raw_status` 属性及警告文本，
不产生 failure 节点，警告数量以汇总报告为准。

退出码：0 为全部 PASS/WARN/SKIP（存在 WARN 时摘要为 WARN，全 SKIP 为 SKIPPED），1 为模型比较失败，
2 为执行/配置/报告错误或零匹配，130 为用户中断。

```bash
python3 test/ci_test/common/report.py --output-dir "${REPORT_DIR}" --recover
```

恢复不连接设备、不重跑测试，重新生成 HTML 等报告，保留已有 SKIP，未完成项标记 ERROR。
报告导出错误会持久化，后续恢复不会将其改成通过。

## GitLab CI

模型精度和性能任务分别使用 K1/K3 matrix，同一 target 的两个任务互斥。
每个 target 配置一台固定板卡；若设备池布局改变，应同步调整 resource_group。
任务保留 schedule/web 的显式开关，并在失败后恢复和上传 JUnit/artifacts。
固定设备和共享路径的默认值集中在 CI 模板中，可覆盖以下变量：

- `SPACEMIT_CI_CASES`：运行器可见的 JSON 配置路径。
- `SPACEMIT_CI_K1_DEVICE`、`SPACEMIT_CI_K3_DEVICE`：SSH 目的地址或主机别名。
- `SPACEMIT_CI_SSH_USER`：裸地址的默认用户名为 `root`；已有 `user@` 时不再添加，留空使用 SSH 配置的用户。
- `SPACEMIT_CI_MODEL_ROOT`：主控的统一模型、golden 根目录，两种测试都从 case 的相对路径读取输入。
- `SPACEMIT_CI_REMOTE_WORK_ROOT`：板端工作根目录，默认包含流水线 ID 和 target。
- `SPACEMIT_CI_NFS_MAP`：默认的主控共享根目录到板端挂载点映射，留空则通过 scp 部署。
- `SPACEMIT_CI_RUNTIME_PKG`、`SPACEMIT_CI_SSH_CONFIG`：可选运行库包和 SSH 配置。
- `SPACEMIT_CI_CASE_FILTER`：可选 glob，默认 `*`。
- `ENABLE_UNIT_TEST`：启用 `test-riscv64` 算子单元测试。
- `ENABLE_ACC_TEST`：启用 `test-accuracy-riscv64` 整模型精度测试。
- `ENABLE_PERF_TEST`：启用 `test-performance-riscv64` 整模型性能测试。

三个开关默认关闭，设置为 `1` 或 `true` 时才在 schedule/web pipeline 中启用对应任务。
`0`、`false`、空值和未设置均不启用；发布流水线排除这三个测试任务。
构建任务保持原有触发规则，独立于测试开关。

ORT 包来自同次构建产物；本地试跑可以传入预编译发布包。
CI 默认开启 `--cleanup-work-dir`，在正常结束及失败路径清理唯一 run 子目录，
工作根目录为空时也删除它。`after_script` 运行 `common/cleanup.py`，根据持久化的
`run.json` 兜底清理并恢复报告。清理先停止未结束的进程，NFS 模式分别由板端和主控
删除各自创建的文件，以适配 root-squash；主控输出目录保留，清理错误进入报告。
完整的运行条件和中断清理限制见 [CI 测试指南](../ci_test.md)。

## 运行器自身测试

```bash
PYTHONPYCACHEPREFIX=.agents/ci-test/pycache \
  python3 -m pytest test/ci_test/tests \
  --basetemp .agents/ci-test/pytest -p no:cacheprovider
```

测试只需要 pytest，使用假设备及可控本地进程覆盖配置、报告、超时、故障隔离和恢复。
