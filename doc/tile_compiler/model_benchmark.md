# Model benchmark protocol

This document defines how whole-model AOT benchmarks are measured, validated
and published. It records the protocol only — measurements, model inventories
and bundle identities live in the modelzoo evidence directories
(`modelzoo/epc_models/_benchmarks/<run>/`), not here.

Current backend selection uses provider option `SPACEMIT_EP_IMPL_BACKEND`.
Record the selected backend with each result. Historical DefaultImpl
measureures refer to the implementation now selected by `default_legacy`; use
that value or `tile_compiler` explicitly when reproducing those comparisons.
New comparisons use `default` and `tile_compiler`.

Compilation, execution, numerical validation and performance are separate
statuses. Publishing a bundle does not certify its numerical accuracy. Bundles
recorded for earlier formats require recompilation with the current
schema-version-1 compiler before loading them in the current runtime.

## Scope and artifact layout

Development-side root: `/share/nfs_share/modelzoo/epc_models`.
K3 root: `/mnt_ai_ws3/modelzoo/epc_models`.

```text
{model_name}/
  {fp16|fp32|q8}/
    1/                       # model.json, model.so, weights.safetensors, sources
    4/
    8/
    checker/
      case_0/input_0.npy
      case_0/output_0.npy     # independent CPU reference
      official_reference/    # preserved original suite outputs
      provenance.json
      SHA256SUMS
_benchmarks/
  <run-id>/                   # matching runtime, commands, logs, raw samples
```

Each bundle also contains `SHA256SUMS`. A directory's identity is the SHA256
of its `SHA256SUMS` bytes: lexicographically sorted relative file paths, lines
formatted as `<sha256><two spaces><relative path><LF>`, excluding `SHA256SUMS`
itself. Run `sha256sum -c SHA256SUMS` inside that directory to verify its
contents. Keep model files out of `checker/` and write checker outputs
elsewhere. Source ONNX files remain in their original model directories.

## Numerical validation criteria

Fixed criteria, never relaxed to obtain a pass:

- FP32: `atol=rtol=1e-4`
- FP16: `atol=rtol=0.01`
- Quantized floating outputs: cosine `>=0.999` (`--atol nan --rtol nan`);
  integer outputs require exact equality.
- Outputs must be finite. Failures are preserved and reported next to the
  timing results; references and tolerances are not changed to obtain a pass.

Use five distinct official-suite inputs per model/precision where available.
CPU references are generated independently from each exact ONNX on x86.
Original suite outputs are retained separately and are not the primary oracle.
Tensor-level regression cases do not establish ImageNet Top-1/Top-5 accuracy.

## Performance measurement protocol

- One context, preallocated IO, identical `checker/case_0` input bytes; 10
  warmups and 100 timed calls per process, three independent processes per
  backend and configuration. Backend order alternates by round. No timing
  samples discarded.
- `default` uses ORT `Session::Run`, EP workers 1/4/8, ORT intra/inter-op
  threads 1, and `SPACEMIT_EP_DISABLE_TILE_COMPILER=1` in both the process
  environment and provider options.
- EPC uses standalone `RunContext::Run`; model loading, compilation, input
  preparation and output serialization are outside the timing boundary. Each
  API's execution overhead is included.
- Report pooled median milliseconds over 300 calls and the latency ratio
  `Default / EPC`. Keep mean, linearly interpolated p90, per-round medians and
  raw samples in `summary.json` / the process logs. A ratio is diagnostic when
  numerical validation fails.
- The launcher pins the process to the GP cores (`taskset -c 0-7`); the SPERT
  runtime places compute workers on the AI cores. Record per-second
  load/clock logs and sampled live-thread affinity with the evidence.

### Board validity

Verify an idle board and matching clocks before each comparison and monitor
for foreign workload during the run. Backends for a configuration run
serially on the same board; cross-model absolute latency comparisons must
record the GP/AI clock difference. A shard that overlapped a foreign workload
is excluded in full and preserved as evidence, then rerun.

### Bundle compilation

Compile separate 1/4/8 bundles with the recorded revision, on the host, into
an output directory outside the checker dataset:

```bash
: "${HOST_BUILD:?Set the host build directory}"
: "${MODEL:?Set the host ONNX model path}"
: "${NEW_BUNDLE:?Set a new output directory}"
"$HOST_BUILD/tools/epc_cli/epc_cli" --model "$MODEL" \
  --output "$NEW_BUNDLE" --threads 4 --target spacemit-k3 \
  --options "SPACEMIT_EPC_DEVICE_CCPKG_DIR|$HOST_BUILD/ccpkg SPACEMIT_EP_EPC_KEEP_SOURCE|1"
```

## Recording a run

Build/deploy matching tools and libraries according to
[the AOT guide](spine_epc_runtime.md) and the build-verify skill. Verify the
catalog hashes before running. Example on K3 for ResNet50 FP32 / four workers:

```bash
CATALOG=/mnt_ai_ws3/modelzoo/epc_models
MODEL=/mnt_ai_ws3/modelzoo/classification/resnet50/resnet50.onnx
BUNDLE="$CATALOG/resnet50/fp32/4"
CASES="$CATALOG/resnet50/fp32/checker"
export SPACEMIT_EP_DISABLE_TILE_COMPILER=1
export SPERT_STACK_BYTES=131072 OMP_NUM_THREADS=1

(cd "$BUNDLE" && sha256sum -c SHA256SUMS)
(cd "$CASES" && sha256sum -c SHA256SUMS)
epc_model_checker --epc_model "$BUNDLE" \
  --dataset "$CASES" --context 1 --atol 0.0001 --rtol 0.0001
epc_model_checker --onnx_model "$MODEL" --spacemit \
  --dataset "$CASES" --context 1 -x 1 --atol 0.0001 --rtol 0.0001 \
  --options 'SPACEMIT_EP_INTRA_THREAD_NUM|4 SPACEMIT_EP_DISABLE_TILE_COMPILER|1'
```

For timing, convert `case_0/input_0.npy` to contiguous raw bytes without
casting. Set `INPUT_DIR` and `RESULT_DIR` to writable task directories, and
repeat each command in three independent processes with alternating backend
order:

```bash
: "${INPUT_DIR:?Set the directory containing input_0.bin}"
: "${RESULT_DIR:?Set a writable result directory outside the dataset}"
mkdir -p "$RESULT_DIR/default" "$RESULT_DIR/epc"
taskset -c 0-7 ort_perf "$MODEL" default 4 \
  "$INPUT_DIR" "$RESULT_DIR/default/output" 100 10 0
taskset -c 0-7 epc_perf --model "$BUNDLE" \
  --concurrency 1 --runs 100 --warmup 10 \
  --input "input_0=$INPUT_DIR/input_0.bin" --output-dir "$RESULT_DIR/epc"
```

## Publishing a run

Record exact source model paths/hashes, IO contracts, compiler and runtime
identities, board/clocks, commands, raw samples and all failures under
`modelzoo/epc_models/_benchmarks/<run-id>/`. Publish complete bundle and
checker directories only after verifying transferred file hashes. Keep
validation failures visible beside timing results. Archive the previous
measurement and update its directory identities when replacing a bundle or
checker; never mix measurements from different artifact hashes.

Use the project [modelzoo-maintenance skill](../../.agents/skills/modelzoo-maintenance/SKILL.md)
for recurring benchmark, bundle and checker-case updates. It defines scope,
artifact identity, measurement validity and publication handling; the checker
skill remains authoritative for CLI and numerical semantics.
