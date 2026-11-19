---
description: SpacemiT-EP 算子开发工作流：从需求到实现、注册、测试。适用「开发/新增算子」「实现 XX 算子」「支持 XX op」及后续「修改/完善该算子」「算子没跑对」「补充测试」
argument-hint: "<算子或需求>"
---

对「$@」执行 SpacemiT-EP 算子开发。
委派机制见 `.agents/shared/delegation.md`；run 目录、产物命名与收尾见 `.agents/shared/run.md`。
本次 run 目录：`.agents/workspace/opdev-<slug>-<yyyymmdd>/`（`<slug>` 为改动的简短英文标识）。

## Phase 0: 复杂度分级（先做）
把请求分为 conversational / small / standard / substantial：
- conversational（问用法、讲原理）：不派活，直接回答并引用 `doc/`。
- small（单文件小改）：跳过 Phase 1，single 委派 `operator-developer`；由其自跑该改动的定向测试，把命令与原始结果写进 `<run-dir>/impl.md`，不另派 `qa-inspector`。改动一旦触及注册点、接口或内存布局，升为 standard。
- standard（新增/改造一个算子）：执行 Phase 1–3。
- substantial（多算子、新内存布局、涉及内核 ABI）：执行 Phase 1 → Phase 1.5 → Phase 2–3。

## Phase 1: 侦察（standard 起）
single 委派 `codebase-scout`：定位同族算子、capability 模式、dispatch 模式、注册点、可用 kernel（读 `doc/okf-helper`）。产物 `<run-dir>/scout.md`。

## Phase 1.5: 设计（仅 substantial，HITL 检查点）
single 委派 `operator-developer` 产出 `<run-dir>/design.md`：改动点、接口/ABI 影响、stride 单位、文档同步项、风险。
**把设计摘要展示给用户并等待确认后再实现**（涉及内核 ABI 与内存布局，回退成本高）。

## Phase 2: 实现
single 委派 `operator-developer`，task 附带 scout 结论、`design.md`（substantial）与产物路径。按 `doc/operator_development_guide.md` 实现 Default 算子，按变更同步 `doc/supported_operators.md`、`doc/pir_op_def.md` 与 Rule 3 文档。产物 `<run-dir>/impl.md`。

## Phase 3: 验证
single 委派 `qa-inspector`：按 `.agents/skills/build-verify/SKILL.md` 构建 + 跑测试，交叉核对 capability/dispatch/注册一致性，判定 PASS/FAIL。产物 `<run-dir>/review.md`。FAIL 时把 issue 作为 task 回交 `operator-developer` 修复（最多 2 轮，范围不扩大）。

## 收尾
按 `.agents/shared/run.md` 写 `handoff.md`：改动文件、注册点、验证结果（PASS/FAIL + 证据）、未决项。
standard 路径验证 PASS 后按 Rule 10 在当前分支自动提交；substantial 路径以设计确认为检查点，以 HANDOFF 结束，
是否提交由用户决定；FAIL 或未验证的状态保持未提交并显式说明。
