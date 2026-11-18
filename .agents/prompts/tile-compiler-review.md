---
description: tile_compiler 架构级代码审查：以系统级设计、模块解耦、规则 vs 特化、ir::Call 契约与权威依据交叉核对审视改动，输出证据化 PASS/FAIL。适用「审查 tile_compiler 改动」「架构评审」「tile_compiler 改得对不对」「review tile_compiler」
argument-hint: "<tile_compiler 改动范围或 diff>"
---

对「$@」执行 tile_compiler 架构级评审。
委派机制见 `.agents/shared/delegation.md`；run 目录、产物命名与收尾见 `.agents/shared/run.md`。
本次 run 目录：`.agents/workspace/tc-review-<slug>-<yyyymmdd>/`（`<slug>` 为改动的简短英文标识）。

## 流程
single 委派 `tile-compiler-architect` 做架构审查，task 包含改动范围（文件列表或 `git diff`）与以下核对清单：
1. 系统级模块设计：改动是否落在既有分层内，模块解耦，无跨层长距耦合/magic number（Rule 4）
2. 规则 vs 特化：是修规则本身还是 per-case 补丁；有无「某 shape/模型 → 特殊分支」
3. 契约一致性：`MakeSpeCall` 的 `reads` 完整且按 ABI 排列；EmitC 只查注册表渲染
4. schedule 声明式规格、融合、SPMD halo、TCM 预算的一致性
5. stride 单位 / epilogue 不可变链 / `MakeSpeArray` 顺序与 `spe_kernel.md` 一致
6. 权威依据交叉核对：codegen 发射 ↔ lowering 装配 ↔ kernel-ext ↔ scalar
7. 文档同步（Rule 3）：`doc/tile_compiler/` 是否滞后
8. 测试意图（Rule 9）：用例是否编码「为什么」，有无为测试通过而特化

## 输出
`tile-compiler-architect` 产出 `<run-dir>/arch-review.md`：issue 分级（架构阻断 / 可后续跟进 / 通过），
每个 issue 附 `文件:行号` + 证据 + 总体 PASS/FAIL。
你汇总为评审报告，突出会阻断合入的架构问题。

## 与其他角色的分工
- 通用边界核对（capability/dispatch/注册一致、布局/dtype、内存安全、构建测试）用 `/code-review` 的 `qa-inspector`。
- 本 prompt 只做架构级审查；两者可并行，但每次 run 必须各用独立 run 目录，且并发 run 不得共用工作树 /
  git index（各自 `git worktree` 或串行执行，Rule 14）；结果合并给出合入结论。

## 错误处理
- 无 diff 信息时先取 `git diff --stat` 与 `git status` 确定范围，再委派。
- 审查只读：不修代码，除非用户明确要求「按评审修复」。
