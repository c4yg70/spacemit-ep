<h1 align="center">SpacemiT-ExecutionProvider</h1>

<p align="center">
  <strong>面向 SpacemiT RISC-V AI 芯片的推理加速插件集成</strong>
</p>

<p align="center">
  <a href="VERSION_NUMBER"><img src="https://img.shields.io/badge/version-2.1.0--a2-blue" alt="Version 2.1.0-a2"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green" alt="License: MIT"></a>
  <a href="doc/Release_README.md"><img src="https://img.shields.io/badge/ONNX%20Runtime-1.31.1-purple" alt="ONNX Runtime 1.31.1"></a>
  <a href="doc/configuration_reference.md#常用-provider-options"><img src="https://img.shields.io/badge/RISC--V-K1%20%2F%20K3-orange?logo=riscv&amp;logoColor=white" alt="RISC-V K1 / K3"></a>
</p>

<p align="center">
  <a href="#架构">架构</a> ·
  <a href="#支持的模型">模型支持</a> ·
  <a href="#快速开始">快速开始</a> ·
  <a href="#文档列表">文档</a> ·
  <a href="#参与贡献">参与贡献</a>
</p>

---

## 简介

SpacemiT-ExecutionProvider 为 SpacemiT K1、K3 设备提供模型推理加速。当前接入 ONNX Runtime，
支持通过 SpacemiT EP 直接运行 ONNX 模型，也支持将模型编译成 EPC bundle 后独立部署。

前端适配层负责将模型图导入共享图表示。执行后端和底层运行时独立于前端框架接口，
后续可通过新增适配层接入其他推理框架。

## 架构

<p align="center">
  <a href="doc/assets/architecture.svg">
    <img src="doc/assets/architecture.svg" width="760" alt="前端适配层接入 SpineGraph 和 PIR。Default Eager 派发算子，EPC AOT 通过 TileCompiler 生成 bundle 并部署到独立 EPC 运行时。两条路径在 K1 和 K3 上共享 Core、SpeRT 与优化内核。虚线标出前端扩展方向。">
  </a>
</p>

[架构设计](doc/architecture.md) · [架构图源文件（TikZ）](doc/assets/architecture.tex)

## 部署方式

| 模式 | 部署产物 | 设备端运行方式 |
| --- | --- | --- |
| **Default Eager** | ONNX 模型 | 通过 ONNX Runtime 插件接口加载 SpacemiT EP，使用 Default 后端执行已接管的子图。未接管的节点可由 ORT 分配给 CPU。 |
| **EPC AOT** | 为目标设备编译的 EPC bundle | 使用独立 EPC 运行时及配套 core，通过 C/C++ 或 Python 接入。设备端无需安装 ONNX Runtime。 |

## 支持的模型

- **精度**包括 FP32、FP16 和符合算子约束的 INT8 QDQ。算子、类型和形状的适用条件见 [ONNX 算子支持表](doc/supported_operators.md)。
- **形状**方面，Default Eager 支持静态模型和符合算子条件的动态形状。EPC AOT 要求模型的输入和输出形状在编译时确定，且 TileCompiler 能编译整图。
- **模型示例**包括图像分类的 [ResNet-18](doc/tile_compiler/model_benchmark.md#classification-case-comparisons-2026-11-18) 和[使用 EPC bundle 的 YOLO 检测示例](doc/samples/README_CN.md#epc_yolo_testpy)。具体模型变体和验证状态见[模型目录](doc/tile_compiler/model_benchmark.md)。

## 快速开始

### Default Eager

在目标设备上解压匹配架构和操作系统的 Linux 发布包，从包根目录执行。
将 `MODEL_PATH` 设为待运行的 ONNX 模型路径。

```bash
export LD_LIBRARY_PATH="$PWD/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export SPACEMIT_EP_LIB="$PWD/lib/libonnxruntime_ep_spacemit.so"
./bin/onnxruntime_ep_demo --onnx_model "$MODEL_PATH" \
    --attr 'SPACEMIT_EP_IMPL_BACKEND|default' --runs 5
```

示例默认使用全零输入。应用接入见 [C++](doc/Release_README.md#c-接入) 和
[Python](doc/Release_README.md#python-接入) 示例。使用真实输入进行精度对比或性能测量见
[`onnx_test_runner`](doc/Release_README.md#onnx_test_runner-精度测试) 和
[ONNX Runtime 性能测试](doc/Release_README.md#onnx-runtime-性能测试)。

### EPC AOT

**在主机编译。** 以下示例从 x86_64 Linux 主机为 K3 编译。将 `HOST_PACKAGE` 设为解压后的
x86_64 发布包目录，`RISCV_ROOT_PATH` 设为 RISC-V GCC 工具链根目录，`MODEL_PATH` 设为静态 ONNX 模型路径。

```bash
LD_LIBRARY_PATH="$HOST_PACKAGE/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
    "$HOST_PACKAGE/bin/epc_cli" \
    --model "$MODEL_PATH" --output bundle-k3 --threads 4 --core-arch spacemit-k3 \
    --device-cxx "$RISCV_ROOT_PATH/bin/riscv64-unknown-linux-gnu-g++" \
    --ccpkg-dir "$HOST_PACKAGE/ccpkg"
```

**在 K3 上运行。** 解压与编译工具同版本的设备发布包，将 `bundle-k3/` 和 `input_0.npy` 放在包根目录。
此示例使用单输入模型，NPY 文件的形状和类型须与 bundle 的输入签名一致。安装与设备及 Python ABI 匹配的 EPC wheel。

```bash
python3 -m venv .venv
.venv/bin/python -m pip install python/spacemit_epc-*.whl
```

从包根目录用 `.venv/bin/python` 运行以下代码。

```python
import numpy as np
import spacemit_epc

with spacemit_epc.InferenceSession("bundle-k3") as session:
    input_name = session.get_inputs()[0].name
    outputs = session.run(None, {input_name: np.load("input_0.npy")})
```

编译工具链、C++ 部署和 Python 运行约束见
[EPC 编译器工具包](doc/Release_README.md#tilecompiler-compiler-kit)、
[C++ 运行示例](doc/samples/README_CN.md#epc_model_runner)和
[EPC Python API](doc/Release_README.md#standalone-epc-python-inference)。

## 文档列表

| 需求 | 文档 |
| --- | --- |
| 安装发布包、接入应用、运行测试工具 | [发布包使用说明](doc/Release_README.md) |
| 配置后端、线程和调试参数 | [配置参数参考](doc/configuration_reference.md) |
| 运行 C++、Python 和 YOLO 示例 | [示例指南](doc/samples/README_CN.md) |
| 扩展自定义算子或覆盖内置算子实现 | [插件 SDK 快速上手](doc/plugin/README.md) |
| 从源码构建、了解架构 | [文档索引](doc/README.md) · [开发指南](doc/development.md) |

## 参与贡献

欢迎通过 Issue 反馈问题，或通过 Merge Request 改进代码、算子支持和文档。
反馈模型兼容性问题时，请附上目标设备、模型精度、复现命令和错误信息。
分支、提交和验证要求见[贡献指南](doc/CONTRIBUTING.md)。

## 许可证

项目主要采用 [MIT License](LICENSE)。PaddlePaddle、CINN 等第三方代码的归属与许可见
[THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md) 和 [LICENSES/](LICENSES/)。
