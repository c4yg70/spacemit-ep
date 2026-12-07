# EPC tools

This guide covers the EPC compiler and model validation tools under `tools/`, including their
CLI, dataset and exit-status contracts. Model measurements are recorded in
[the benchmark protocol](../tile_compiler/model_benchmark.md).

## Compiler

`epc_cli` compiles a static ONNX model into a schema-version-1 EPC bundle. Build target: `epc_cli`;
build-tree executable: `<build-dir>/tools/epc_cli/epc_cli`; installed executable:
`<install-prefix>/tools/epc_aot/epc_cli`. Enable `SPACEMIT_EP_BUILD_TOOLS`; CINN, EP and EPC runtime are always built.

```bash
epc_cli --model "$MODEL" --output "$BUNDLE" --threads 4 --target spacemit-k3 \
  --options "SPACEMIT_EPC_DEVICE_CCPKG_DIR|$CCPKG"
```

Pass EP provider options inline or read them from a text file:

```bash
epc_cli --model "$MODEL" --output "$BUNDLE" --options 'SPACEMIT_EP_INTRA_THREAD_NUM|4 SPERT_BACKEND|spacemit-k3'
epc_cli --model "$MODEL" --output "$BUNDLE" --options options.txt
```

For the same configuration, `options.txt` contains:

```text
SPACEMIT_EP_INTRA_THREAD_NUM|4
SPERT_BACKEND|spacemit-k3
```

Use one `KEY|VALUE` per line in a file and quote the list in a shell.
Each key may appear once across all `--options` arguments. Provider options
take precedence over the corresponding CLI flags regardless of argument order,
except `SPACEMIT_EP_INTRA_THREAD_NUM`: the thread count is burned into the
bundle, so passing it together with a different `--threads` value is an error.
`--output` owns the export directory (`SPACEMIT_EP_EPC_DIR`).

`--backend tile_compiler` is the default. `--backend spine_mlir` requires
`SPACEMIT_EP_BUILD_WITH_SPINE_MLIR=ON`. The MLIR text tools run on the build host and
the RISC-V compiler assembles and links the target bundle. See the
[MLIR backend documentation](../mlir_backend.md) for tool setup.

See [the runtime contract](../tile_compiler/spine_epc_runtime.md) for compiler
options, bundle ownership, deployment and concurrency. The compiler interface is
private to this executable. Use each tool's `--help` for the current option list.

## Validation tools

`epc_test_runner` compares EPC/ONNX output against NPY references;
`epc_imagenet_test` measures classification accuracy. They link EPC runtime,
ORT and `onnxruntime_ep_spacemit`. CPU/EPC execution modes remain independent of
using the plugin; `--spacemit` requires a deployed EP library.
Neither successful execution nor timing alone certifies correctness.

## Build

Enable `SPACEMIT_EP_BUILD_TOOLS`; tools are independent
of `SPACEMIT_EP_BUILD_TESTS` and `SPACEMIT_EP_BUILD_SAMPLES`.

```bash
cmake --build <build-dir> --target epc_test_runner epc_imagenet_test -j8
```

Executables are in `<build-dir>/tools/`. `cmake --install <build-dir>` installs
both tools into `${CMAKE_INSTALL_BINDIR}` (normally `<install-prefix>/bin`).
The release packaging script does not currently include them. Deploy matching
EPC runtime/core, ORT and EP shared libraries, and set `LD_LIBRARY_PATH` accordingly. K3 verification
requires fresh builds and an idle board; see the build-verify skill.
The MLIR text tools (`spine-graph-opt`, `mlir-translate`, `llc`, `opt`) install
under `<install-prefix>/tools/spine_mlir/bin`; the EP finds them there
automatically, and `PATH` or the `SPACEMIT_EP_MLIR_*` variables remain
available as overrides.

## Shared options and execution

| Option | Meaning | Default |
| --- | --- | --- |
| `--epc_model DIR` | EPC model bundle | Empty |
| `--onnx_model FILE` | Original ONNX model | Empty |
| `--dataset DIR` | Required, nonempty dataset directory | None |
| `--context N` | Positive number of independent sessions | 1 |
| `--spacemit` | Enable SpaceMIT EP for the ONNX model | Disabled (ORT CPU) |
| `--options 'KEY\|VALUE KEY\|VALUE'` | Space-separated provider options; each pair uses one `\|` | Empty |
| `-x N` | Positive ORT SessionOptions intra-op thread count | 1 |
| `--help` | Print usage | |

An absent model can be omitted or supplied as an empty quoted string. `--options`
requires `--spacemit`; options are passed unchanged to the EP. `-x` controls ORT,
while `SPACEMIT_EP_INTRA_THREAD_NUM` in `--options` controls the EP. Neither changes
the compiled grid/thread count of an EPC bundle. `--spacemit` requires ONNX.

Load selected data before execution. Each context owns its session and runs one
contiguous range of samples in a separate thread. Ranges differ by at most one
sample. Extra sessions are idle when contexts exceed the number of samples.
Each session has a single caller. The checker joins all workers before reporting
execution failures with exit code 2. Each model processes the complete selected
dataset. Paired checker models run in separate phases. `mean_run_ms` includes
session wrapper IO copies and allocation,
excludes session creation and dataset disk IO, and is diagnostic rather than a
kernel benchmark.

NPY files use v1/v2 headers, C order, little-endian float16/32/64, signed and
unsigned 8/16/32/64-bit integers, or bool. The ONNX path accepts scalar and empty
tensors. The EPC path must match the dtypes and shapes declared in the bundle. Fortran order,
unsupported dtypes/byte order, malformed headers, truncated data and trailing
bytes fail explicitly. Inputs are bound by numeric model IO position, not names.
ONNX dynamic input dimensions are checked against the actual NPY shapes; EPC
shapes must match the bundle exactly. Saved outputs preserve dtype and shape.

## EPC test runner

The [modelzoo layout](../modelzoo_management.md) is shared by both runners.
`epc_test_runner` takes model paths and the case directory independently.
For a modelzoo dtype directory, use it as `--dataset`, pass its ONNX file
as `--onnx_model`, and pass a sibling `epc_model_k3_t1` or
`epc_model_k3_t4` as `--epc_model`. A separate dataset can contain just
the `test_case_N` directories. Historical `case_N` names are also accepted.

The runner loads first-level cases in lexicographic order. Input indices are
contiguous from zero and follow model input order. Reference output files are
optional and numbered by model output index. Empty datasets and cases without
inputs are errors. See the [EPC runner skill](../../.agents/skills/epc_model_checker/SKILL.md)
for case provenance and the [benchmark protocol](../tile_compiler/model_benchmark.md)
for bundle and dataset identities.

```bash
epc_test_runner --epc_model "$BUNDLE" --dataset "$CASES" --context 4 \
  --atol 0.01 --rtol 0.01

epc_test_runner --onnx_model "$MODEL" --dataset "$CASES" --context 4 -x 1

epc_test_runner --epc_model "$BUNDLE" --onnx_model "$MODEL" \
  --dataset "$CASES" --context 4 --atol 0.01 --rtol 0.01 \
  --output_dir "$OUTPUTS" --spacemit \
  --options 'SPACEMIT_EP_INTRA_THREAD_NUM|4 SPACEMIT_EP_IMPL_BACKEND|default_legacy'

epc_test_runner --epc_model "$BUNDLE" --dataset "$CASES" -I --output_dir "$OUTPUTS"
```

| Models provided | Reference |
| --- | --- |
| EPC only | Available dataset `output_N.npy` files |
| ONNX only | Available dataset `output_N.npy` files |
| EPC and ONNX | ONNX execution outputs; dataset references are ignored |

Comparisons require identical dtype/shape. `--atol` and `--rtol` default to
`1e-5`. With finite nonnegative tolerances, floating tensors use
`abs(actual-reference) <= atol + rtol*abs(reference)` and integer tensors use
exact equality; cosine is diagnostic only.

Pass `--atol nan --rtol nan` to use cosine similarity instead: each compared
tensor passes when `cosine >= 0.999`, including the threshold itself. Supplying
only one NaN tolerance is an error. This mode applies to dataset references and
EPC-versus-ONNX comparisons alike.

Each compared tensor prints cosine similarity, maximum absolute/relative errors
and mismatch/nonfinite counts. In cosine mode, mismatches count exact element
differences for diagnostics and do not determine pass/fail. Cosine uses scaled
accumulation; for zero-norm or nonfinite vectors it prints NaN (undefined), which
fails cosine mode. Tensor NaN/Inf values fail in either mode. Zero reference with
nonzero error yields infinite relative error. Select the comparison mode and
tolerances for the particular model and precision.

`--output_dir` saves `epc_model/test_case_*/output_N.npy` and/or
`onnx_model/test_case_*/output_N.npy`, using each input case's directory name.
Add `-I` to run in write-only mode, which skips reading and comparing references.
Existing output files at the destination are replaced.

Exit 0 means execution succeeded and all available comparisons passed; exit 1
means numerical mismatch; exit 2 means input/configuration/runtime error. The
summary reports `compared`, `failed` and `unchecked`. An unchecked output is
**not** evidence of numerical correctness.

## ImageNet

```text
pt_224/                # or tf_224; names describe offline preprocessing
  img_list.txt
  img_label.txt
  image_000.npy
  image_001.npy
```

`img_list.txt` has one relative NPY filename per line; `img_label.txt` has the
corresponding zero-based integer class index per line. Lists must be nonempty,
have equal length, and contain no blank lines. Labels are in `[0,999]`. NPY files
contain resized/cropped float32 model inputs, before mean/scale normalization.
Directory names do not select normalization automatically.

```bash
epc_imagenet_test --epc_model "$BUNDLE" --dataset "$PROFILE" --context 4 \
  --mean '128,128,128' --scale '0.0078125' --num 100

epc_imagenet_test --onnx_model "$MODEL" --dataset "$PROFILE" --context 4 \
  --spacemit --options 'SPACEMIT_EP_INTRA_THREAD_NUM|4' -x 1
```

Exactly one model must be nonempty. `--num N` selects the first N list entries
(or all available entries when N exceeds the list length); omit it to use all
images. Explicit N must be positive. Lists are validated before taking the
prefix, and only selected NPY files are loaded.

Normalization is `(input - mean) * scale`, with defaults mean=0 and scale=1.
Both options accept comma-separated values: a scalar or one value per channel.
Per-channel normalization accepts CHW/NCHW or HWC/NHWC tensors when the channel
axis can be inferred unambiguously from the number of values; ambiguous shapes
fail. NPY shape must already match the model input; no transpose, batch insertion,
image decode, resize or crop occurs at runtime. Models must have one input.

Classification uses `output_0`, a floating tensor shaped `[C]` or `[1,C]`.
For 1001 classes, zero-based ImageNet labels are shifted by one for the leading
background class, matching the existing sample convention. Other class counts
use labels directly. Ties prefer the smaller class index; nonfinite scores fail.
The tool reports Top-1/Top-5 percentages over selected images (Top-5 uses all
classes when C < 5). Exit 0 means evaluation completed, not that an accuracy
threshold was met; exit 2 means invalid data or execution error.

## Prepare an ImageNet profile

`tools/epc_imagenet_test/create_imagenet_test_list.py` is installed under `<install-prefix>/tools/epc_imagenet_test/`.
It requires NumPy and Pillow on the preparation host; `--tf_preprocess` additionally
requires OpenCV. Torch/TorchVision are not needed. These Python dependencies are
not dependencies of the C++ validation executables.

The source uses one directory per class (for example ImageNet synset names).
Class directories and their image paths are sorted; labels are zero-based class
indices in that order. Verify that this order matches the model's classes.

```bash
python3 tools/epc_imagenet_test/create_imagenet_test_list.py \
  --dataset_dir "$IMAGENET_ROOT" --output_dir "$DATA_ROOT/pt_224" \
  --size 224 --subset 1000 --color_format rgb
```

Omit `--subset` for all images. A positive subset selects exactly that many evenly
spaced entries from the sorted source, capped at the available image count.
The default PT profile uses PIL bilinear resize (short edge `int(size/0.875)`)
and rounded center crop. `--tf_preprocess` preserves the old script's OpenCV area
resize and floor center crop policy; it is not an invocation of TensorFlow.
Both profiles write contiguous `[1,3,size,size]` float32 NPY values in `[0,255]`,
without mean/scale, and matching `img_list.txt` / `img_label.txt`. `--color_format`
can be `rgb` or `bgr`. No raw `.bin` files or combined filename/label CSV are written.
The output directory must be new and outside the source dataset; existing output
is never deleted. A failed image conversion may leave partial NPY files, but the
lists are written only after all selected tensors are ready.
