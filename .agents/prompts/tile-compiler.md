---
description: tile_compiler 子系统改动工作流：设计与实现 loop schedule、融合策略、SPMD、TCM 预算、CodeGenCSpine 发射，并强制同步 doc/tile_compiler。适用「改 tile_compiler」「实现/调整 tile 融合」「SPMD/halo」「CodeGenCSpine 发射」及后续「继续/修改/完善」
argument-hint: "<tile_compiler 改动需求>"
---

对「$@」执行 tile_compiler 改动。
委派机制见 `.agents/shared/delegation.md`；运行目录、产物命名与收尾见 `.agents/shared/run.md`。
本次运行目录：`.agents/workspace/tile-<slug>-<yyyymmdd>/`（`<slug>` 为改动的简短英文标识）。

## 设计准则（贯穿全程，最高优先级）
tile_compiler 是图编译器：系统级模块设计、模块间解耦、以系统规则解决问题、不以具体用例掩盖问题、禁止为测试通过而特化代码、深挖底层原因。任何阶段违反即回退重做。

## 阶段 0：分级
- 咨询（问 tile_compiler 原理）：直接回答，引用 `doc/tile_compiler/README.md` 及其引用的维护文档。
- 小改：跳过阶段 1/2，委派 `tile-compiler-engineer` 直接改；由其自跑 `test/backend/tile_compiler` 的定向用例，把命令与原始结果写进 `<run-dir>/impl.md`，不另派 `qa-inspector`。改动一旦触及阶段 2 门禁内的架构敏感面，升为常规。
- 常规或复杂任务：以下完整流程。

## 阶段 1：侦察
委派 `codebase-scout`：定位前端（`src/paddle/frontend/`：SpineGraph→PIR 导入、前端图优化流程）、
lowering 与调度（`src/paddle/cinn/hlir/spe/`）、代码生成（`src/paddle/cinn/backends/codegen_c_spine_ir.cc`）、
kernel 权威依据（`src/spine_kernel_ext/`、`thirdparty/spine-kernel/`），并读 `doc/tile_compiler/README.md` 及其引用的维护文档。
产物 `<run-dir>/scout.md`。

## 阶段 2：设计（人工检查点）
委派 `tile-compiler-engineer` 产出设计：改动点、接口影响、`ir::Call` 契约、stride 单位、文档同步项、风险。产物 `<run-dir>/design.md`。
**把设计摘要展示给用户并等待确认后再实现**（涉及 kernel ABI / 编译契约，回退成本高）。
**架构评审门禁**：改动触及 kernel ABI / `ir::Call` 契约、loop schedule 或融合规格、TCM 预算、CodeGenCSpine
发射，或新增、删除、重排优化 pass，或改变分区、capability 与 dispatch 策略时，实现前必须先按
`.agents/prompts/tile-compiler-review.md` 委派 `tile-compiler-architect` 取得 `PASS`（`FAIL` 回设计）；实现偏离
已批准设计时停下重审。该评审只读，不代替实现后的验证。

## 阶段 3：实现
委派 `tile-compiler-engineer` 按确认的设计实现，并同步 `doc/tile_compiler/` 对应文档（规则 3，强制）。产物 `<run-dir>/impl.md`。

## 阶段 4：验证
委派 `qa-inspector` 按 `.agents/skills/build-verify/SKILL.md` 构建并运行
`spacemit_ep_test_backend_tile_compiler` 中受影响的用例。涉及整模型时用 AOT EPC。
核对文档同步，给出 PASS/FAIL。
触及阶段 2 门禁内的架构敏感面时，另按 `.agents/prompts/tile-compiler-review.md` 做架构评审（独立运行目录，规则 14），
两者结论合并给合入判断。
FAIL 时：先定位根因（哪个规则/接口/契约有缺口），把根因链回交 `tile-compiler-engineer` 修规则本身（最多 2 轮）；禁止以特化代码「让测试变绿」来结束。

## 收尾
按 `.agents/shared/run.md` 写 `handoff.md`：设计决策、改动文件、文档同步项、验证结果、未决项。
**本工作流不自动提交**：设计确认是人工检查点，按规则 10 以交接结束，是否提交由用户决定。
