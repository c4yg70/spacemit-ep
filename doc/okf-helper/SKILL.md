---
name: okf-helper
description: 使用 OpenKernelFormat（OKF）解释 spine-kernel 与 spine-kernel-ext 的 API、调度、特化、布局、性能和注意事项。
---

# OKF Helper

当用户询问如何调用、选择、扩展、benchmark 或排查
`spine-kernel` / `spine-kernel-ext` 时使用本 skill。

## 信息来源

先阅读 [INDEX.md](references/INDEX.md)，再进入对应的分类文档。条目中的
“证据”表示声明、实现和注册信息已经交叉核对，但本 skill 不向用户展开工程
内部实现位置。若当前构建结果与文档不一致，以实际注册结果和 ABI 为准。

## 回答流程

1. 确认 kernel 名称、Scope、目标架构、dtype、操作、布局，以及输入是否跨步。
2. 在 `INDEX.md` 中定位条目，并阅读完整分类说明。
3. 给出精确调用签名，解释模板参数和运行时参数。
4. 检查架构和特化选择，说明命名空间、fallback、向量宽度或 IME 要求。
5. 检查内存安全约束：offset/stride 单位、连续性、对齐、alias、scratch、
   pad、epilogue 和边界行为。
6. 给出最小有效调用模式，并说明输入输出布局。
7. 性能只引用 benchmark 数字或实现结构能够支持的定性结论，不编造吞吐量。
8. 如果状态是 `experimental` 或 `unverified`，必须明确提示“不能直接承诺可用”。

## 状态规则

- `stable`：声明、实现和注册/调度信息一致。
- `experimental`：有实现依据，但不属于默认可选集合。
- `deprecated`：为迁移或兼容性保留，新代码应优先使用替代形式。
- `unverified`：缺少完整注册依据，使用前必须重新核对当前构建。

如果用户询问的组合不在索引中，应明确说明“当前 OKF 未记录该组合”，不要
根据相近模板或函数名推断它可用。

## 术语约定

`scalar`、`rvv`、`ime1`、`ime2` 是架构标签。`spekernel` 是公共 kernel 范围，
`spekernel_ext` 是扩展 kernel 范围。公共 `spekernel` API 的 memref offset/stride
通常以字节表示；扩展计算 kernel 的几何 stride 通常以元素个数表示，必须以条目
说明为准。

## 必读文档

- [OKF 索引](references/INDEX.md)
- [OKF 条目模板](references/TEMPLATE.md)
- [一元与逐元素 Kernel](references/unary.md)
- [神经网络与扩展 Kernel](references/nn.md)
- [数据布局转换 Kernel](references/transform.md)
