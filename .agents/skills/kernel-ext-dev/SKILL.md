---
name: kernel-ext-dev
description: spine-kernel-ext 扩展 kernel 的开发流程：scalar 参考 + 架构特化、artifact 注册、CMake 条件编译、单元测试与 okf-helper 文档同步
---

# 扩展 kernel 开发

本 skill 定义「在 `src/spine_kernel_ext/` 新增/修改扩展 kernel」的标准流程，供 `spine-kernel-dev` 实现、
`qa-inspector` 验证时使用。接口语义以 `doc/okf-helper/SKILL.md`（先读 `references/INDEX.md`）为准；
本 skill 只覆盖仓库内的落点与流程，不重复其内容。

## 1. 落点与分层
- `inc/spe_kernel_ext.h`：公共 kernel 声明及必要的 ABI 类型，例如 `spe_resize2d_nearest_mode`。
  CodeGenCSpine 直接生成用到的声明。
- 扩展内核与 Default 后端通过 `inc/spe_kernel_ext_utils.h` 共用量化辅助函数和策略。
- `src/spe_kernel_ext_common_inner.h`：直接定义扩展实现与白盒测试共用的辅助函数、模板和实例化列表。
  架构专用辅助头与调用方同目录。
- `inc/spe_kernel_artifacts.h` + `src/spe_kernel_artifacts.cc`：artifact 注册
  （`SpeKernelScope`/`SpeKernelArch`/`SpeKernelNs`/选择器）
- `src/scalar/`：通用 ref 实现（语义参考）
- `src/rvv/`：RVV 模板特化；`src/ime1/`、`src/ime2/`：IM 加速特化（各架构范围见 `doc/spine_kernel_ext/<arch>.md`）
- `test/spine_kernel_ext/`：单元测试；`test/benchmark/spine_kernel_ext/`：性能基准；
  `doc/spine_kernel_ext/benchmark.md`：性能记录（测试路径相对仓库根目录）

## 2. 新增 kernel 流程
1. 查 `doc/okf-helper/references/INDEX.md` 确认是否已有同类条目；读 `TEMPLATE.md` 掌握条目字段
   （Status/Scope/Arch/Template/API/stride 单位/连续性/对齐/scratch/pad/epilogue 等）
2. 在 `src/scalar/` 写通用 ref（命名空间 `mlir::speir::spekernel_ext::scalar`）
3. 按需在 `src/rvv/`（或 `ime1/ime2`）写模板特化（命名空间 `...::rvv` 等），语义与 scalar 参考实现一致，
   边界/分派由几何算术推导
4. 在 `src/spe_kernel_artifacts.cc` 注册选择器，按 `(arch, dtype, geometry)` 命中；同步
   `inc/spe_kernel_artifacts.h` 声明
5. 维护 `src/spine_kernel_ext/CMakeLists.txt`：确认 `file(GLOB ... CONFIGURE_DEPENDS src/<arch>/*.cc)`
   覆盖新文件；RVV/IME2 源码仅在启用变量成立时编译，且与编译宏
   `SPINE_KERNEL_ARTIFACTS_HAS_RVV/IME1/IME2` 同步
6. 在 `test/spine_kernel_ext/` 加用例：显式列源文件；scalar 用例全平台 + 与朴素参考交叉核对；rvv/ime2 用例仅在
   对应启用条件成立时构建

## 3. 关键约束
- stride 单位：公共 `spekernel` memref = 字节；扩展 kernel 几何 stride = 元素（以 okf-helper 条目为准）
- 连续性：`contiguous`/`strided`/`restricted`，新 kernel 在条目中声明
- 作用域：`spekernel`（公共 ABI）和 `spekernel_ext`（扩展）；架构：`scalar`/`rvv`/`ime1`/`ime2`
- 状态规则：stable/experimental/deprecated/unverified；`unverified` 必须标注需重新核对当前构建

## 4. 文档同步（规则 3，强制）
- 接口/语义变化 → 更新 `doc/okf-helper/`（按 `references/TEMPLATE.md`），状态在 `references/INDEX.md` 维护
- 新增 kernel → 更新对应 `doc/spine_kernel_ext/<arch>.md`
- 不得让 okf-helper 文档滞后于实现

## 5. 验证
- 复用 `build-verify`（`.agents/skills/build-verify/SKILL.md`）的 x86/riscv64 构建与单测流程
- 按受影响的架构选择 K1 或 K3 实机和定向测试。核对实际选中的架构实现及未命中时的原路径。仿真结果单列，不能作实机通过依据。

新增特化前核对[选择条件和回退](../../principles/specialization.md)。按[证据协议](../../shared/evidence.md)给出实际覆盖和限制。
