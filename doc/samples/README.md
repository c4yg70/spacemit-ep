# SpacemiT EP and EPC samples

[简体中文](README_CN.md)

## Build the C++ samples

In the source tree, configure the project with `SPACEMIT_EP_BUILD_SAMPLES=ON`
and an installed ONNX Runtime SDK. See the [documentation](../README.md) for EP build and release setup.
Set `BUILD_DIR` to the configured build directory, then build the sample targets.

```bash
cmake --build "$BUILD_DIR" --parallel --target \
  onnxruntime_ep_demo onnxruntime_custom_op_demo epc_model_runner
```

The build puts the programs and `libonnxruntime_custom_op_demo.so` under
`$BUILD_DIR/samples/`. When running them, put the ORT, SpeRT and project libraries
required by the selected program on the dynamic loader's search path.

From an unpacked release package, run `bash scripts/build_samples_local.sh` to
build the ORT executable and custom-op library for the host. To cross-compile
with a RISC-V package, set `RISCV_ROOT_PATH` to the toolchain root and run
`bash scripts/build_samples_riscv64.sh`. The results are under `build/local/`
or `build/riscv64/`, respectively. Build `epc_model_runner` from the source tree.

## onnxruntime_ep_demo

Set `SPACEMIT_EP_LIB` to the path to `libonnxruntime_ep_spacemit.so`.
The C++ demo loads the EP and runs an ONNX model, with zero-filled inputs by
default. For a release package, use `./bin/onnxruntime_ep_demo` or the rebuilt binary.

```bash
"$BUILD_DIR/samples/onnxruntime_ep_demo" --model "$MODEL" \
  --options 'SPACEMIT_EP_INTRA_THREAD_NUM|4' -x 1 --runs 5 --concurrency 2
```

`-c` / `--concurrency` submits multiple requests to the same session. For dynamic
inputs, use `--input_shapes '1,3,224,224;1,3,32,32'` with dimensions in model
input order. For one float32 NCHW input, `--image` accepts raw planar image bytes
and applies the per-channel `--mean` and `--std` normalization. The demo can print
the ImageNet label for one float32 output with 1000 or 1001 scores.
Use `--help` for the full list of options.

Install NumPy and the matching ONNX Runtime and SpacemiT EP Python packages to
run the Python demo. It loads the EP from the installed Python package and
makes one request at a time.

```bash
python3 samples/onnxruntime_ep_demo.py --model "$MODEL" \
  --options 'SPACEMIT_EP_INTRA_THREAD_NUM|4' -x 1 --runs 5
```

## onnxruntime_custom_op_demo

The shared library registers the CPU implementations of `Cif` and `CifWoHidden`
in the `funasr.customop` domain. Load it in ORT before opening a model that uses
these operators. For example, with an ONNX model and its NPY cases in
`MODEL_DATA_DIR`, use the [ONNX test runner](../tools/onnx_test_runner/README.md).
In a release package the runner is under `bin/`.

```bash
"$BUILD_DIR/tools/onnx_test_runner/onnx_test_runner" -e cpu \
  -R "$BUILD_DIR/samples/libonnxruntime_custom_op_demo.so" "$MODEL_DATA_DIR"
```

Python applications can load the same library using
`SessionOptions.register_custom_ops_library()`. For SpacemiT EP kernel plugins,
see the [plugin SDK sample](../plugin/README.md).

## epc_model_runner

Use an EPC bundle compiled for the deployed target. The runner loads the bundle
through the standalone EPC runtime and can print the compiled input and output
signatures. Supply input files in raw little-endian format using the names and
tensor sizes from `--info`. The runner uses zero-filled buffers for omitted inputs.

```bash
"$BUILD_DIR/samples/epc_model_runner" --model "$EPC_BUNDLE" --info
"$BUILD_DIR/samples/epc_model_runner" --model "$EPC_BUNDLE" \
  --input "$INPUT_NAME=$INPUT_RAW" --runs 5 --output-dir "$OUTPUT_DIR"
```

To compile an ONNX model into an EPC bundle on the build host, run
`epc_cli` with the compiler package for the target.

```bash
"$BUILD_DIR/tools/epc_cli/epc_cli" --model "$MODEL" --output "$EPC_BUNDLE" \
  --threads 4 --ccpkg-dir "$BUILD_DIR/ccpkg"
```

## epc_yolo_test.py

Install the target-matching `spacemit_epc-*.whl`, NumPy and OpenCV on K3. Use a
complete YOLO EPC bundle with YOLODecode, such as a COCO YOLOv8 or YOLOv5u bundle.
The bundle needs one static FP16 or FP32 input `[1, 3, H, W]` and one output
`[1, 84, N]` with four center-format box coordinates in input-image pixels
followed by 80 COCO class probabilities. The script expects decoded outputs
with no separate objectness score.

```bash
python3 samples/epc_yolo_test.py --model "$EPC_BUNDLE" --image "$IMAGE" \
  --output "$OUTPUT_IMAGE" --conf 0.25 --iou 0.45 --max-det 300
```

The script letterboxes the input, normalizes RGB values to `[0, 1]`, applies
confidence filtering and per-class NMS, and saves the original image with any
detected boxes. It reports load and single-inference times, including
Python/native IO copies, and prints the worker count compiled into the bundle.
