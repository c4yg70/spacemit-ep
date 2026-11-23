---
description: SpacemiT-EP 算子开发工作流：从需求到实现、注册、测试。适用「开发/新增算子」「实现 XX 算子」「支持 XX op」及后续「修改/完善该算子」「算子没跑对」「补充测试」
argument-hint: "<算子或需求>"
---

对「$@」执行 SpacemiT-EP 算子开发。
委派机制见 `.agents/shared/delegation.md`；运行目录、产物命名与收尾见 `.agents/shared/run.md`。
本次运行目录：`.agents/workspace/opdev-<slug>-<yyyymmdd>/`（`<slug>` 为改动的简短英文标识）。

## 阶段 0：复杂度分级（先做）
把请求分为咨询、小改、常规和复杂：

- 咨询（问用法、讲原理）：直接回答并引用 `doc/`。
- 小改（单文件小改）：跳过阶段 1，委派 `operator-developer`。由其运行定向测试并将命令和
  原始结果写进 `<run-dir>/impl.md`，不另派 `qa-inspector`。触及注册点、接口或内存布局时升为常规。
- 常规（新增或改造一个算子）：执行阶段 1–3。
- 复杂（多算子、新内存布局或涉及 kernel ABI）：依次执行阶段 1、1.5、2 和 3。

Default 实现与定向验证均使用 `.agents/skills/default-operator-dev/SKILL.md`，包括小改路径。

## 阶段 1：侦察（常规与复杂任务）
委派 `codebase-scout` 定位同族算子、capability 和 dispatch 方式、注册点及可用 kernel。
kernel 接口见 `doc/okf-helper`。产物为 `<run-dir>/scout.md`。

## 阶段 1.5：设计（仅复杂任务，人工检查点）
委派 `operator-developer` 产出 `<run-dir>/design.md`：改动点、接口/ABI 影响、stride 单位、文档同步项、风险。
**把设计摘要展示给用户并等待确认后再实现**（涉及 kernel ABI 与内存布局，回退成本高）。

## 阶段 2：实现
委派 `operator-developer`，附上侦察结论、复杂任务的 `design.md` 和产物路径。
按 Default 算子开发技能实现，并按变更同步 `doc/supported_operators.md`、
`doc/pir_op_def.md` 以及规则 3 所要求的文档。产物为 `<run-dir>/impl.md`。

## 阶段 3：验证
委派 `qa-inspector` 按 `.agents/skills/build-verify/SKILL.md` 构建并执行测试。
交叉核对capability、dispatch 和注册的一致性，给出 PASS/FAIL。产物为 `<run-dir>/review.md`。
失败时将问题交回 `operator-developer` 修复，最多两轮，保持原范围。

## 收尾
按 `.agents/shared/run.md` 写 `handoff.md`：改动文件、注册点、验证结果（PASS/FAIL + 证据）、未决项。
常规任务验证通过后按规则 10 在当前分支自动提交。复杂任务先确认设计，验证后交接，由用户决定是否提交。
验证失败或尚未验证时保留未提交状态并说明。
