---
description: spine-kernel-ext 扩展 kernel 开发工作流：scalar 参考 + rvv/ime1/ime2 特化、artifact 注册、CMake 条件编译、单元测试与 okf-helper 文档同步。适用「新增/修改扩展 kernel」「实现 XX kernel」「扩展 kernel 没跑对」「补充 kernel 测试」及后续「继续/完善」
argument-hint: "<扩展内核需求>"
---

对「$@」执行 spine-kernel-ext 扩展 kernel 开发。
委派机制见 `.agents/shared/delegation.md`；运行目录、产物命名与收尾见 `.agents/shared/run.md`。
本次运行目录：`.agents/workspace/spk-<slug>-<yyyymmdd>/`（`<slug>` 为改动的简短英文标识）。

## 阶段 0：分级
- 咨询（问 kernel 接口/语义）：直接回答，引用 `doc/okf-helper/`（先读 `references/INDEX.md`）。
- 小改（单文件小改 / 修注册或 CMake）：跳过阶段 1，委派 `spine-kernel-dev` 直接改；由其自跑受影响的 `spekernel_ext` 单测，把命令与原始结果写进 `<run-dir>/impl.md`，不另派 `qa-inspector`。
- 常规（新增一个扩展 kernel）：执行阶段 1–3。
- 复杂（新几何 / 新 ABI 形状 / 多架构特化）：先侦察→设计待确认，再实现。

## 阶段 1：侦察
委派 `codebase-scout`：读 `doc/okf-helper/SKILL.md` + `references/INDEX.md` 定位同类条目；
定位 `src/spine_kernel_ext/` 落点（scalar 参考实现、artifact 注册、CMake 条件、`test/spine_kernel_ext/` 结构）。
产物 `<run-dir>/scout.md`。

## 阶段 2：实现
委派 `spine-kernel-dev`，任务附带侦察结论与产物路径：按 `kernel-ext-dev` 技能
（`.agents/skills/kernel-ext-dev/SKILL.md`）的落点与流程实现（scalar 参考实现 → 架构特化 → artifact 注册 →
CMake → 单测），同步 `doc/okf-helper/` 与 `doc/spine_kernel_ext/<arch>.md`（规则 3）。产物 `<run-dir>/impl.md`。
复杂：先委派 `spine-kernel-dev` 出设计（几何/ABI/stride 单位/连续性/注册方式），产物 `<run-dir>/design.md`，
展示给用户确认后再实现。

## 阶段 3：验证
委派 `qa-inspector`：按 `.agents/skills/build-verify/SKILL.md` 构建 + 跑
`spacemit_spekernel_ext_*_unit_test`（`ctest --test-dir build/x86_64/Debug -R spekernel_ext`）；交叉核对
scalar 参考实现与架构特化的语义一致、artifact 注册命中、CMake 条件同步、okf-helper 文档同步，判定 PASS/FAIL。
产物 `<run-dir>/review.md`。FAIL 时回交 `spine-kernel-dev` 修根因（最多 2 轮），禁止特化绕过。

## 收尾
按 `.agents/shared/run.md` 写 `handoff.md`：改动文件、注册点、测试改动、文档同步项、验证结果、未决项。
常规路径验证 PASS 后按规则 10 在分支上自动提交；复杂路径以设计确认为检查点，
以交接结束，是否提交由用户决定。
