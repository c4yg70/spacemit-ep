# OpenCodeReview 与 EP 评审

OpenCodeReview（OCR）提供文件级意见。主 Agent 遵循 [AGENTS.md](../AGENTS.md)、[代码评审与复审](../.agents/prompts/code-review.md)、[风险协议](../.agents/shared/risk.md) 和[证据协议](../.agents/shared/evidence.md) 完成版本、跨文件和交付判断。审查保持 L0 只读。查看 [安全报告指南](../SECURITY.md) 决定哪些材料可以共享。

## 在一次评审中使用

1. 锁定实际目标与源提交，记录 base、merge-base、head，写明意图和必须保持的行为。MR 看共同祖先到 head 的提交差异，指定合并前后则按给定范围另行核对。暂存、未暂存和未跟踪文件另列。
2. 先在本地用 `ocr delegate preview` 查清纳入文件和排除原因，逐项对照 Git 范围。删除项核对原实现和剩余消费者。过滤、过大、读取失败或权限受限的项由主 Agent 补查或记录验证缺口。
3. 用 `ocr delegate rule` 获取命中文本。具备仓库访问能力时，按领域读取必要的约定、源码和相关测试。仅在需要时查[经验索引](experience/index.md)。一个文件的意见不能证明已复核整个调用链、独立审批、CI 或目标机。
4. 依 [委派协议](../.agents/shared/delegation.md) 安排独立 QA 和必要的 TileCompiler 架构复核。OCR 提示不代替独立批准。材料未提供时不要推断某个检查从未执行。确认受审实现和被验证产物一致。
5. 中文输出，按影响排序，合并同根因意见。沿用主流程的明确问题、验证缺口、设计建议三类，阻断依据另列。行号缺失时先核对实际文件。复审按旧 ID 逐条核销，结束前复查 base、head。没有明确问题时说明未验证范围。

## 文件选择和匹配

`include` 使指定文件通过默认扩展名和测试路径过滤。`rules[].path` 决定被选中文件收到的指令。每个文件只有首条项目规则生效。`merge_system_rule: true` 只追加该文件类型的内置规则。内置的风格建议仍应按本仓库约定和实际影响判断。参见 [OCR v1.14.14 的规则说明](https://github.com/alibaba/open-code-review/blob/v1.14.14/pages/src/content/docs/zh/review-rules.md)。

项目显式纳入文档扩展名、常见无扩展名或 `.txt` 的说明文件、测试源码、CMake、工作流配置和 CI。未命中 include 的文件仍可能按 OCR 默认行为纳入。文档目录的匹配不意味着所有目录内的数据集或二进制都会被送审。

| 顺序 | 路径范围 | 重点 |
|---|---|---|
| 1 | 根入口、`.agents/`、`.opencodereview/`、检查器、对应的测试和维护指南 | 任务路由、权限、独立复核、引用和运行边界 |
| 2 | `doc/experience/` | Open Knowledge Format v0.2 的来源、适用边界、复核与去重 |
| 3 | 其他文档及各层 doc、docs | 脱敏、可迁移、说明与实现一致。内核文档另查 OpenKernelFormat |
| 4 | `src/spine_kernel_ext/` 及其单测和基准 | scalar 语义、注册、构建、内存、RVV/IME、量化与数值 |
| 5 | Paddle、优化器、TileCompiler 及相关测试和基准 | 上游约定、共享消费者、融合、调度、ABI 和分层授权 |
| 6 | 前端、Default、framework 和对应测试 | ONNX 准入、真实分区、重绑与 fallback |
| 7 | 其他基准、CI、测试工具和 tools | 参考与产物身份、指标、错误和跳过项 |
| 8 | 其余 C/C++ 文件 | 真实执行链、原路径、注释和定向验证 |
| 9 | 其余文件 | 与变更相关的通用检查 |

默认排除本地工作区、历史、CI 临时数据、`.claude/`、`.dump/` 和设备接入说明。`.agents/skills/build-verify/SKILL.md` 含受限环境资料，维护者在本地核查它的变更。路径匹配仍可能显示规则，实际选择以 preview 为准。`exclude` 控制文件清单，无法代替内容脱敏。仅在明确获授权且已核实输入和服务范围时使用模型评审。不要把设备接入材料拼入背景或输出。

## 离线复核

以下命令在仓库根目录运行，使用 Git、Python 3.9+ 和支持 delegate 的 OCR CLI（本次验证使用 v1.14.14）。命令只检查本地配置和文件选择。先用 `ocr --version` 确认当前可执行文件。

```bash
ocr rules check .agents/prompts/code-review.md
ocr rules check doc/experience/kernel/rvv-fp16-widening.md
ocr rules check SECURITY.md
ocr rules check src/spine_kernel_ext/src/rvv/spe_reduce.cc
ocr rules check src/paddle/cinn/hlir/spe/eltwise.cc
ocr rules check src/frontend/spacemit_op_manager.cc
ocr rules check test/ci_test/tests/test_runner.py
ocr rules check src/utils/utils.h
ocr rules check CMakeLists.txt
ocr delegate preview --format json
ocr delegate rule --format json AGENTS.md test/backend/default/operator/convolution/conv_test.cc
```

审查 MR 时，将 `BASE` 和 `HEAD_SHA` 设为已核实的目标、源提交完整 SHA。请先确认本地有对应对象。使用相同版本参数获取范围和规则，核对输出中的实际规则来源。

```bash
git diff --stat "$BASE...$HEAD_SHA"
ocr delegate preview --format json --from "$BASE" --to "$HEAD_SHA"
ocr delegate rule --format json --from "$BASE" --to "$HEAD_SHA" src/frontend/spacemit_op_manager.cc
```

上例末行的路径可替换为预览中的实际文件。测试当前工作区规则对历史差异的影响时，显式增加 `--rule "$PWD/.opencodereview/rule.json"`，并注明这是规则回放。默认项目配置、命令行覆盖和真实模型运行的结果需要分别说明。

## 维护规则

[领域要点](../.opencodereview/criteria.md) 存放文件审查约束，[同步脚本](../scripts/sync_ocr_rules.py) 管理路径、优先级和片段组合。三种意见格式从评审 Prompt 提取。OCR 直接读取已提交的 [rule.json](../.opencodereview/rule.json)，运行时无需生成器。不要逐条手改 JSON。

```bash
python3 scripts/sync_ocr_rules.py --write
python3 scripts/sync_ocr_rules.py
python3 -m unittest discover -s test/agent_workflow -p 'test_ocr_rules.py' -v
```

将来源和重新生成的 JSON 一起暂存后按[贡献指南](CONTRIBUTING.md)运行 `pre-commit run`。同步检查不依赖 OCR。缺少 CLI 时实际匹配与预览测试会明确跳过，不能据此宣称已验证 OCR 路由。
