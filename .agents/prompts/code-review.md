---
description: SpacemiT-EP 代码评审：交叉核对 capability/dispatch/注册一致性、布局与 dtype、内存安全、文档同步，输出证据化 PASS/FAIL。适用「review」「评审」「检查改动」「看看这段改动」
argument-hint: "<改动范围或 diff>"
---

对「$@」执行 SpacemiT-EP 代码评审。
委派机制见 `.agents/shared/delegation.md`；run 目录、产物命名与收尾见 `.agents/shared/run.md`。
本次 run 目录：`.agents/workspace/review-<slug>-<yyyymmdd>/`（`<slug>` 为改动的简短英文标识）。

## 流程
single 委派 `qa-inspector` 做证据化评审，task 包含改动范围（文件列表或 `git diff`）与以下核对清单：
1. capability ↔ dispatch ↔ kernel 注册三者一致
2. 布局（NHWC）、dtype、stride 单位（字节/元素）、对齐/alias/pad/epilogue 内存安全
3. 是否遵循 SpineOperator 三步法 / Pass 固定顺序 / 现有命名与命名空间约定
4. 按 Rule 3 核对文档。TileCompiler 更新 `doc/tile_compiler/`，内核更新 `doc/okf-helper/`，ONNX 支持更新 `doc/supported_operators.md`，PIR schema 更新 `doc/pir_op_def.md`
5. 测试意图（Rule 9）：用例是否编码了「为什么」，而非只测行为

## 输出
`qa-inspector` 产出 `<run-dir>/review.md`：逐条 issue（`文件:行号` + 复现/证据）+ 总体 PASS/FAIL。
你汇总为评审报告，突出会阻断合入的问题与可后续跟进的问题。

## 错误处理
- 无 diff 信息时先取 `git diff --stat` 与 `git status` 确定范围，再委派。
- 评审只读：不修代码，除非用户明确要求「按评审修复」。
