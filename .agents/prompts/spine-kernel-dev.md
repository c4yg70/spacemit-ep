---
description: spine-kernel-ext 扩展内核开发工作流：scalar 参考 + rvv/ime1/ime2 特化、artifacts 注册、CMake 条件编译、单元测试与 okf-helper 文档同步。适用「新增/修改扩展内核」「实现 XX kernel」「扩展内核没跑对」「补充内核测试」及后续「继续/完善」
argument-hint: "<扩展内核需求>"
---

对「$@」执行 spine-kernel-ext 扩展内核开发。
委派机制见 `.agents/shared/delegation.md`；run 目录、产物命名与收尾见 `.agents/shared/run.md`。
本次 run 目录：`.agents/workspace/spk-<slug>-<yyyymmdd>/`（`<slug>` 为改动的简短英文标识）。

## Phase 0: 分级
- conversational（问内核接口/语义）：直接回答，引用 `doc/okf-helper/`（先读 `references/INDEX.md`）。
- small（单文件小改 / 修注册或 CMake）：跳过 Phase 1，single 委派 `spine-kernel-dev` 直接改；由其自跑受影响的 `spekernel_ext` 单测，把命令与原始结果写进 `<run-dir>/impl.md`，不另派 `qa-inspector`。
- standard（新增一个扩展内核）：执行 Phase 1–3。
- substantial（新几何 / 新 ABI 形状 / 多 arch 特化）：先侦察→设计待确认，再实现。

## Phase 1: 侦察
single 委派 `codebase-scout`：读 `doc/okf-helper/SKILL.md` + `references/INDEX.md` 定位同类条目；
定位 `src/spine_kernel_ext/` 落点（scalar ref、artifacts 注册、CMake 条件、`test/spine_kernel_ext/` 结构）。
产物 `<run-dir>/scout.md`。

## Phase 2: 实现
single 委派 `spine-kernel-dev`，task 附带 scout 结论与产物路径：按 `kernel-ext-dev` skill
（`.agents/skills/kernel-ext-dev/SKILL.md`）的落点与流程实现（scalar ref → arch 特化 → artifacts 注册 →
CMake → 单测），同步 `doc/okf-helper/` 与 `src/<arch>/README.md`（Rule 3）。产物 `<run-dir>/impl.md`。
substantial：先 single 委派 `spine-kernel-dev` 出设计（几何/ABI/stride 单位/contiguity/注册方式），产物 `<run-dir>/design.md`，
展示给用户确认后再实现。

## Phase 3: 验证
single 委派 `qa-inspector`：按 `.agents/skills/build-verify/SKILL.md` 构建 + 跑
`spacemit_spekernel_ext_*_unit_test`（`ctest --test-dir build/x86_64/Debug -R spekernel_ext`）；交叉核对
scalar↔arch 语义一致、artifacts 注册命中、CMake 条件同步、okf-helper 文档同步，判定 PASS/FAIL。
产物 `<run-dir>/review.md`。FAIL 时回交 `spine-kernel-dev` 修根因（最多 2 轮），禁止特化绕过。

## 收尾
按 `.agents/shared/run.md` 写 `handoff.md`：改动文件、注册点、测试改动、文档同步项、验证结果、未决项。
standard 路径验证 PASS 后按 Rule 10 在分支上自动提交；substantial 路径以设计确认为检查点，
以 HANDOFF 结束，是否提交由用户决定。
