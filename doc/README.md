# SpacemiT-EP 文档

[产品首页](../README.md)

## 使用与部署

| 文档 | 内容 |
| --- | --- |
| [发布包使用说明](Release_README.md) | 安装、C++ / Python 接入、精度及性能测试、EPC 部署 |
| [算子支持表](supported_operators.md) | Default 和 TileCompiler 的算子、精度和形状约束 |
| [配置参数参考](configuration_reference.md) | 后端选择、运行线程、编译和调试选项 |
| [示例指南](samples/README_CN.md) · [English](samples/README.md) | ONNX 推理、EPC 推理、YOLO 图像检测 |
| [插件 SDK 快速上手](plugin/README.md) | 自定义算子及内置算子的 dispatch 覆盖 |
| [ONNX 测试工具](tools/onnx_test_runner/README.md) · [EPC 工具](tools/README.md) | 模型编译、精度对比和数据集格式 |

## 开发与贡献

| 文档 | 内容 |
| --- | --- |
| [开发指南](development.md) · [贡献指南](CONTRIBUTING.md) | 源码构建、依赖、分支命名、MR 与提交要求 |
| [项目架构](architecture.md) | 模块职责、依赖边界和执行流程 |
| [Default 算子开发指南](operator_development_guide.md) · [PIR 算子定义](pir_op_def.md) | 算子导入、实现、注册与验证 |
| [TileCompiler](tile_compiler/README.md) · [MLIR 后端](mlir_backend.md) | 编译器、运行时及后端设计 |
| [插件开发指南](plugin/PLUGIN.md) · [插件机制设计](plugin_dual_track_design.md) · [派发覆盖](plugin_dispatch_overlap.md) | Plugin SDK API、注册与派发 |
| [内核接口参考](okf-helper/references/INDEX.md) | 内核 ABI、布局、精度与支持范围 |
| 扩展内核 | [Scalar](spine_kernel_ext/scalar.md)、[RVV](spine_kernel_ext/rvv.md)、[IME1](spine_kernel_ext/ime1.md)、[IME2](spine_kernel_ext/ime2.md) 和[基准记录](spine_kernel_ext/benchmark.md) |
| [测试目录与目标](testing/README.md) | 定向单测、[优化器测试约定](testing/tile_compiler_optimizer.md)和[算子基准](testing/contrib_benchmarks.md) |
| [整模型 CI](ci_test.md) · [CI 运行器配置](testing/ci_runner.md) · [Modelzoo 管理](modelzoo_management.md) | 用例分片、golden 数据、测试与报告 |
| [OCR 审查规则](ocr_review.md) | 项目审查范围和规则验证 |
