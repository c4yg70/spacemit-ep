# SpacemiT EP 和 EPC 示例

[English](README.md)

## 编译 C++ 示例

在源码仓库中，配置已安装的 ONNX Runtime SDK 并启用 `SPACEMIT_EP_BUILD_SAMPLES=ON`。
构建和发布包环境配置见[文档首页](../README.md)。将 `BUILD_DIR` 设为配置好的构建目录。

```bash
cmake --build "$BUILD_DIR" --parallel --target \
  onnxruntime_ep_demo onnxruntime_custom_op_demo epc_model_runner
```

可执行文件和 `libonnxruntime_custom_op_demo.so` 位于 `$BUILD_DIR/samples/`。
运行前，将对应程序需要的 ORT、SpeRT 和项目动态库加入加载器的搜索路径。

在解压后的发布包根目录执行 `bash scripts/build_samples_local.sh`，即可本机编译 ORT
可执行文件和自定义算子库。使用 RISC-V 发布包交叉编译时，将 `RISCV_ROOT_PATH` 设为
工具链根目录，再执行 `bash scripts/build_samples_riscv64.sh`。这两个脚本分别输出到
`build/local/` 和 `build/riscv64/`。请在源码仓库中编译 `epc_model_runner`。

## onnxruntime_ep_demo

将 `SPACEMIT_EP_LIB` 设为 `libonnxruntime_ep_spacemit.so` 的路径。
C++ 示例加载 EP 并运行 ONNX 模型，默认使用全零输入。发布包中可直接使用
`./bin/onnxruntime_ep_demo`，也可运行重新编译的程序。

```bash
"$BUILD_DIR/samples/onnxruntime_ep_demo" --model "$MODEL" \
  --options 'SPACEMIT_EP_INTRA_THREAD_NUM|4' -x 1 --runs 5 --concurrency 2
```

`-c` / `--concurrency` 向同一个 Session 提交多个并发请求。动态输入可用
`--input_shapes '1,3,224,224;1,3,32,32'` 按模型输入顺序指定形状。对于单个 float32 NCHW
输入，`--image` 可读取按通道排列的原始图像字节，通过 `--mean` 和 `--std` 指定逐通道
归一化参数。如果模型只有一个 float32 输出，且包含 1000 或 1001 个分数，示例可打印
ImageNet 类别名。
完整参数见 `--help`。

运行 Python 示例前安装 NumPy 和匹配的 ONNX Runtime、SpacemiT EP Python 包。
示例从已安装的 Python 包加载 EP，逐次发起推理请求。

```bash
python3 samples/onnxruntime_ep_demo.py --model "$MODEL" \
  --options 'SPACEMIT_EP_INTRA_THREAD_NUM|4' -x 1 --runs 5
```

## onnxruntime_custom_op_demo

共享库在 `funasr.customop` 域注册 CPU 算子 `Cif` 和 `CifWoHidden`。打开包含相应
算子的 ONNX 模型前，先向 ORT 注册此库。以下示例用 [ONNX 测试工具](../tools/onnx_test_runner/README.md)
运行 `MODEL_DATA_DIR` 中的模型和 NPY 用例。发布包中的测试工具位于 `bin/`。

```bash
"$BUILD_DIR/tools/onnx_test_runner/onnx_test_runner" -e cpu \
  -R "$BUILD_DIR/samples/libonnxruntime_custom_op_demo.so" "$MODEL_DATA_DIR"
```

Python 应用可以通过 `SessionOptions.register_custom_ops_library()` 加载同一个库。
SpacemiT EP 算子插件见 [插件 SDK 示例](../plugin/README.md)。

## epc_model_runner

使用为部署目标编译的 EPC bundle。示例通过独立 EPC 运行时加载模型，`--info` 可查看
编译后的输入输出签名。按签名中的张量名称和大小准备小端原始输入文件，省略的输入由
示例填零。

```bash
"$BUILD_DIR/samples/epc_model_runner" --model "$EPC_BUNDLE" --info
"$BUILD_DIR/samples/epc_model_runner" --model "$EPC_BUNDLE" \
  --input "$INPUT_NAME=$INPUT_RAW" --runs 5 --output-dir "$OUTPUT_DIR"
```

在构建主机上可用 `epc_cli` 和目标平台的编译器包，将 ONNX 模型编译成 EPC bundle。

```bash
"$BUILD_DIR/tools/epc_cli/epc_cli" --model "$MODEL" --output "$EPC_BUNDLE" \
  --threads 4 --ccpkg-dir "$BUILD_DIR/ccpkg"
```

## epc_yolo_test.py

在 K3 上安装匹配的 `spacemit_epc-*.whl`、NumPy 和 OpenCV。使用含 YOLODecode 的完整
EPC bundle，例如 COCO YOLOv8 或 YOLOv5u。模型须有一个静态的 FP16 或 FP32 输入
`[1, 3, H, W]`，以及一个 `[1, 84, N]` 输出。输出依次是以输入像素为单位的四个
中心格式框坐标和 80 个 COCO 类别概率，要求已解码且无独立的目标置信度。

```bash
python3 samples/epc_yolo_test.py --model "$EPC_BUNDLE" --image "$IMAGE" \
  --output "$OUTPUT_IMAGE" --conf 0.25 --iou 0.45 --max-det 300
```

脚本对输入图像做等比缩放和填充，将 RGB 归一化到 `[0, 1]`，随后按置信度筛选并对每类
执行 NMS，最终在原图上标出检测框。脚本打印 bundle 的编译线程数、加载耗时和包含
Python 与原生代码之间输入输出拷贝的单次推理耗时。
