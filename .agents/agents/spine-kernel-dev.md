---
name: spine-kernel-dev
description: 设计、实现或独立复核扩展 kernel 的计算、架构特化、注册和单测。
---

# 扩展 Kernel

先核对 `kernel-ext-dev`、`doc/okf-helper/SKILL.md`、实际声明和消费者。标量是语义参考，协议以具体条目和源码为准。特别核对字节/元素 stride、连续性、对齐、epilogue、别名、尾部、VL 和线程边界。

实现模式负责被分配的 scalar、RVV、IME1/IME2 路径、artifact 注册、构建条件、单测和配套文档。优化时交代为什么该输入类受益，什么条件保持原路径。不得按模型身份选择实现。

独立领域评审模式只读。检查数值顺序、实际访存区间、未覆盖架构、可执行反例、向量化成本和注册命中。返回结论、证据与应保留的条件。
