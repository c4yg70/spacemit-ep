# Contrib operator benchmarks

Build the Attention benchmark with `SPACEMIT_EP_BUILD_BENCHMARKS=ON`:

```bash
cmake --build build/x86_64/Release --target spacemit_contrib_attention_perf_test -j
build/x86_64/Release/test/benchmark/contrib_ops/spacemit_contrib_attention_perf_test \
  --benchmark_filter='^attention/' --benchmark_min_time=0.2s \
  --benchmark_out=attention.json --benchmark_out_format=json
```

For K3, cross-build and deploy the executable with the matching fresh
`libspacemit_core.so.2`. Set `LD_LIBRARY_PATH` to that library directory. Follow
[build-verify](../../../.agents/skills/build-verify/SKILL.md) for deployment and
device-idle checks. Host results only establish functionality; report hardware
performance from K3. Use an optimized Release build for timing.

| Input Q/K/V and output layout | Heads | Head dimension | Dtypes |
| --- | ---: | ---: | --- |
| `[1,197,768]` BSH | 12 | 64 | FP32, FP16 |
| `[2,512,256]` BSH | 4 | 64 | FP32, FP16 |
| `[64,49,96]` BSH | 3 | 32 | FP32, FP16 |

Each case sets `q_scale=1/sqrt(head_dimension)`, converted to the tensor dtype,
and omits `k_scale`, `v_scale`, `qk_scale` to use their defaults of `1.0`. Worker grids are 1, 2, 4 and 8, capped by backend core count and
deduplicated. Names include all dimensions, head count, dtype and worker count,
for example `attention/B1_S197_H768_heads12/f16/cores4/manual_time`.
Select one configuration with `--benchmark_filter='heads12/f16/cores4/'`;
`--benchmark_list_tests=true` lists registrations without constructing fixtures.

Every selected configuration first compares **all output elements** against an
independent staged reference, including the dtype rounding of scaled Q, QK,
probabilities and PV. Inputs are deterministic and nonuniform across the tensor.
The absolute limits are FP32 `2e-4` (existing RVV Softmax
approximation), FP16 `0.002`. Nonfinite results and unwritten outputs fail the
gate. A failure reports a benchmark error and makes the executable exit nonzero.
Fixtures and references are created lazily and reused across worker counts and
calibration; unselected cases do not execute their gates. Prepare receives the
largest registered worker grid as its positive capacity. Its one raw site block
includes aligned independent external scratch slices; smaller grids reuse it.
Complete legal TCM plans are preferred, with a kernel-`mb` query block and full
packed K/V reserved externally when TCM cannot hold them. Forward allocates and
frees nothing.

These cases have no attention masks. Compare their timings before and after
changes to detect unnecessary score traversal between QK scaling and Softmax.
The packed implementation must skip the mask loops entirely when the prepared
mask count is zero.

The stream and prepared operator context are reused. Prepare, tensor allocation,
input generation and correctness checks are excluded from timing. Each timed
iteration launches one complete `AttentionForward` grid and waits for completion:

- `Time` and `kernel_us`: maximum elapsed worker time, including that worker's
  internal planning, packing, scale, two GEMMs and Softmax (or its selected scalar
  fallback). There is no forced kernel path or altered scratch budget.
- `launch_us`: wall time around `stream.launch` through `future.sync`, including
  worker scheduling and timing instrumentation.
- `GEMM_GFLOP/s`: `4*B*S*S*H / kernel_seconds / 1e9`, counting multiply and add
  separately for QK and PV. It excludes scale/Softmax/packing operations and is
  an algorithmic throughput indicator, not a hardware instruction count.
- `cores`: worker grid size; it is not Google Benchmark host thread count.

The existing `spacemit_contrib_perf_test` executable continues to contain the
YOLO decode benchmarks. Attention has a separate entry point so its filters do
not trigger YOLO's registration-time correctness checks.

## RotaryEmbedding: LightGlue

`spacemit_contrib_rotary_embedding_perf_test` benchmarks the contrib whole
operator used by `lightglue_for_superpoint_512_depth9_qkvsplit.fp16.onnx`.
The model contains 18 RotaryEmbedding nodes with the same signature:

| Operand / attribute | Value |
| --- | --- |
| X / output | FP16 `[2,512,256]`, contiguous BSH |
| cos_cache / sin_cache | FP16 `[2,512,32]`, contiguous |
| `num_heads` | 4 (head dimension 64) |
| `interleaved` | 1 |
| `rotary_embedding_dim` | Omitted; full head dimension 64 |

The fixture constructs deterministic nonuniform inputs with these shapes and
attributes; it does not need the ONNX file or model weights at runtime. Each
iteration measures one node, not the sum of the model's 18 nodes. Worker grids
are 1, 2, 4 and 8, capped by both backend capacity and the stream's actual core
grant, with duplicates removed.

Enable `SPACEMIT_EP_BUILD_BENCHMARKS=ON` in the chosen build directory, then:

```bash
cmake --build "$BUILD_DIR" --target spacemit_contrib_rotary_embedding_perf_test -j
"$BUILD_DIR/test/benchmark/contrib_ops/spacemit_contrib_rotary_embedding_perf_test" \
  --benchmark_filter='^rotary_embedding/LightGlue/' \
  --benchmark_min_time=0.2s --benchmark_repetitions=5 \
  --benchmark_out=rotary_lightglue.json --benchmark_out_format=json
```

Set `BUILD_DIR` to the existing configured build directory. For K3, deploy the
cross-built executable and matching core library following the deployment rules
above, then run the executable on the board. Select the model's four-worker
configuration with `--benchmark_filter='^rotary_embedding/LightGlue/.*/cores4/'`.
Names include shape, head count, interleaving, dtype and worker count, such as
`rotary_embedding/LightGlue/B2_S512_H256_heads4_interleaved1/f16/cores4/manual_time`.

Each selected configuration first poisons the output and checks every element
against an independent scalar reference with FP16 products rounded before the
final add/subtract. Comparison is exact and rejects nonfinite/unwritten output.
A correctness or launch error marks the benchmark failed and exits nonzero.
The gate also warms up the prepared context. Fixture allocation, Prepare, input
and reference generation, and correctness checks are outside the timed loop;
fixtures are lazy, and listing registrations does not run correctness gates.
Prepare receives the largest registered grid as positive worker capacity and
reserves one single-block site with aligned external slices. The shared exact
five/seven-plane planner bounds row chunks by sequence/head and worker range;
actual TCM is preferred when it holds a complete row, otherwise execution uses
that worker's external slice. Forward allocates and frees nothing.

`Time` and `kernel_us` report maximum worker elapsed time for the complete
`RotaryEmbeddingForward` call, including descriptor checks, packing, arithmetic
and unpacking. `launch_us` reports wall time from launch through sync, including
scheduling and the timing instrumentation. `cores` reports the worker grid, not
Google Benchmark host threads. The stream, buffers and prepared context are
reused; no artificial scratch limit or forced kernel path is applied. These are
single-node measurements, not whole-model speedup claims.
