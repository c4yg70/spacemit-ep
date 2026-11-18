---
name: kernel-ext-dev
description: spine-kernel-ext 扩展内核的开发流程：scalar 参考 + arch 特化、artifacts 注册、CMake 条件编译、单元测试与 okf-helper 文档同步
---

# Kernel-Ext Development

本 skill 定义「在 `src/spine_kernel_ext/` 新增/修改扩展内核」的标准流程，供 `spine-kernel-dev` 实现、
`qa-inspector` 验证时使用。接口语义以 `doc/okf-helper/SKILL.md`（先读 `references/INDEX.md`）为准；
本 skill 只覆盖仓库内的落点与流程，不重复其内容。

## 1. 落点与分层
- `inc/spe_kernel_ext.h`: public kernel declarations and required ABI types
  (e.g. `spe_resize2d_nearest_mode`); CodeGenCSpine emits used declarations directly.
- `src/*.h`: shared implementation helpers such as quantization and resize
  arithmetic; use private include paths for the library and implementation tests.
  Only `spe_kernel_ext.h` and `spine_kernel_artifacts.h` belong in `inc/`.
- `inc/spine_kernel_artifacts.h` + `src/spine_kernel_artifacts.cc`：artifact 注册
  （`SpeKernelScope`/`SpeKernelArch`/`SpeKernelNs`/选择器）
- `src/scalar/`：通用 ref 实现（语义参考）
- `src/rvv/`：RVV 模板特化；`src/ime1/`、`src/ime2/`：IM 加速特化（各自有 `README.md` 说明范围）
- `test/spine_kernel_ext/`：单元测试；`test/benchmark/spine_kernel_ext/`：性能基准；
  `src/spine_kernel_ext/doc/benchmark.md`：性能记录（测试路径相对仓库根目录）

## 2. 新增内核流程
1. 查 `doc/okf-helper/references/INDEX.md` 确认是否已有同类条目；读 `TEMPLATE.md` 掌握条目字段
   （Status/Scope/Arch/Template/API/stride 单位/contiguity/对齐/scratch/pad/epilogue 等）
2. 在 `src/scalar/` 写通用 ref（命名空间 `mlir::speir::spekernel_ext::scalar`）
3. 按需在 `src/rvv/`（或 `ime1/ime2`）写模板特化（命名空间 `...::rvv` 等），语义与 scalar 一致，
   边界/分派由几何算术推导
4. 在 `src/spine_kernel_artifacts.cc` 注册选择器，按 `(arch, dtype, geometry)` 命中；同步
   `inc/spine_kernel_artifacts.h` 声明
5. 维护 `src/spine_kernel_ext/CMakeLists.txt`：确认 `file(GLOB ... CONFIGURE_DEPENDS src/<arch>/*.cc)`
   覆盖新文件；RVV/IME2 源码仅在 enablement 变量成立时编译，且与编译宏
   `SPINE_KERNEL_ARTIFACTS_HAS_RVV/IME1/IME2` 同步
6. 在 `test/spine_kernel_ext/` 加用例：显式列源文件；scalar 用例全平台 + 与朴素参考交叉核对；rvv/ime2 用例仅在
   对应 enablement 条件成立时构建

## 3. 关键约束
- stride 单位：公共 `spekernel` memref = 字节；扩展内核几何 stride = 元素（以 okf-helper 条目为准）
- contiguity：`contiguous`/`strided`/`restricted`，新内核在条目中声明
- scope：`spekernel`（公共 ABI）vs `spekernel_ext`（扩展）；arch：`scalar`/`rvv`/`ime1`/`ime2`
- 状态规则：stable/experimental/deprecated/unverified；`unverified` 必须标注需重新核对当前构建

## 4. 文档同步（Rule 3，强制）
- 接口/语义变化 → 更新 `doc/okf-helper/`（按 `references/TEMPLATE.md`），状态在 `references/INDEX.md` 维护
- 新增内核 → 更新对应 `src/<arch>/README.md`
- 不得让 okf-helper 文档滞后于实现

## 5. 验证
- 复用 `build-verify`（`.agents/skills/build-verify/SKILL.md`）的 x86/riscv64 构建与单测流程
- rvv/ime2 需 K3/仿真硬件验证（Rule 5）时，确认产物全新构建、设备无干扰负载

## 原则
- 证据优先：每次「语义一致 / 注册命中 / 构建通过」必须附带命令输出或 `文件:行号`
- 跳过任何一步都要显式说明，不允许静默跳过
