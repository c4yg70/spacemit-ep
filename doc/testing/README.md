# Test layout

All EP tests and benchmarks are owned by `test/CMakeLists.txt`. Production
library directories do not register tests. Correctness targets require
`SPACEMIT_EP_BUILD_TESTS=ON`; benchmarks independently require
`SPACEMIT_EP_BUILD_BENCHMARKS=ON`.

```text
test/
  ci_test/                       Whole-model CI and reporting
  common/                        Shared graph/model builders and fixtures
  framework/                     EP framework, ORT frontend and executor factory
  backend/
    default/
      capability/                Default model admission and tensor semantics
      runtime/                   Scheduling, layout, memory plan and workspace
      operator/                  Numerical tests grouped by operator family
        attention/ convolution/ matmul/ normalization/ pointwise/
        pooling/ quantization/ reduction/ tensor/
    tile_compiler/
      compiler/                  Target and symbolic shape contracts
      operator/                  Lowering, ABI and code generation contracts
      optimizer/                 Shared PIR frontend and target specialization
      e2e/                       Source-only old executor tests
    spine_mlir/                  Source-only old MLIR executor tests
    default_legacy/              Source-only removed executor contracts
  contrib_ops/                   Direct whole-operator correctness contracts
  spine_kernel_ext/              Scalar and RVV/IME correctness contracts
  benchmark/
    contrib_ops/                 Whole-operator latency
    spine_kernel_ext/            Kernel latency (RVV builds)
    default_legacy/              Source-only OpTester benchmarks
    tile_compiler/               Source-only old executor latency tests
  unit_test/                     Source-only legacy OpTester/plugin tests
  plugin/                        Source-only plugin SDK/compatibility tests
  test_files/                    Model fixtures
```

## Targets and build

| Target | Sources under `test/` | Contract |
|---|---|---|
| `spacemit_ep_test_framework` | `framework/` | Core types, graph/model builders, EP partitioning, ORT import, executor factory |
| `spacemit_ep_test_backend_default` | `backend/default/` | Default capabilities, runtime and operator correctness |
| `spacemit_ep_test_backend_tile_compiler` | `backend/tile_compiler/` | Compiler, optimizer and operator lowering contracts |
| `spacemit_ep_test_contrib_ops` | `contrib_ops/` | Attention/Rotary workspace planning, preparation and numerical execution |
| `spacemit_spekernel_ext_*_unit_test` | `spine_kernel_ext/` | Existing kernel targets and architecture gates are retained |
| `spacemit_contrib*_perf_test` | `benchmark/contrib_ops/` | Whole-operator reference gate followed by timing |
| `spacemit_spekernel_ext*_perf_test` | `benchmark/spine_kernel_ext/` | Existing RVV/IME benchmark targets |
| `spacemit_ep_micro_bench_test` | `benchmark/` | Micro benchmarks independent of the old OpTester |

The old framework, operator, optimizer, tile compiler and tile compiler op
executable names are replaced by the three `spacemit_ep_test_*` executables above.
Shared compiler frontend optimizer coverage belongs to the tile compiler target;
Default executor numerical coverage stays in the Default target.

```sh
cmake --build build/x86_64/Debug --target spacemit_ep_test_framework spacemit_ep_test_backend_default spacemit_ep_test_backend_tile_compiler -j
build/x86_64/Debug/test/framework/spacemit_ep_test_framework --gtest_filter='CoreTypesTest.*'
build/x86_64/Debug/test/backend/default/spacemit_ep_test_backend_default --gtest_filter='*OperatorCast*'
build/x86_64/Debug/test/backend/tile_compiler/spacemit_ep_test_backend_tile_compiler --gtest_filter='*OptimizerResize*'
build/x86_64/Debug/test/backend/tile_compiler/spacemit_ep_test_backend_tile_compiler --gtest_filter='TileCompilerConvTransposeTest.*'
ctest --test-dir build/x86_64/Debug -R '^framework[.]spacemit_ep$' --output-on-failure
```

CTest registers `framework.spacemit_ep`, `backend.default.spacemit_ep`,
`backend.tile_compiler.spacemit_ep`, `contrib_ops.spacemit_ep`, and the existing
kernel test names. Tile compiler CTest keeps the previously enabled compiler and
optimizer selections; operator lowering contracts remain opt-in using
`--gtest_filter`. Use `--gtest_list_tests` to enumerate cases and
`--gtest_output=json:<output-path>` to save results. Binary paths follow their
source directory under the build root; no installed test binaries are required.

Build and deploy fresh RISC-V artifacts before running on K1/K3. See
[build-verify](../../.agents/skills/build-verify/SKILL.md) for deployment and
[contrib benchmarks](contrib_benchmarks.md) for latency commands.

## Coverage

Optimizer cases have one file per category: convolution specialization,
activation fusion, pointwise fusion, static and real-output INT8 QDQ fusion,
pool canonicalization, and constant preparation.
Pool import checks the four concrete local/global average/max types before any
optimization, including dynamic spatial extents and fixed preparation/encoding
slots; only Stage2 supplies scheduling attributes.
They construct source graphs and immutable initializer bytes, retain observable
graph outputs, and inspect the result of the complete shared pipeline. They do
not construct or rewrite specialized PIR to force an expected result.

Operator cases have one file per family. Each parameter combination is an
independently named GTest:

- Conv: 540 cases cover 1D/2D/3D, `f32`/`f16`/`static_int8` and the five windows
  `k3s1p1`, `k3s2p1`, `k1s1p0`, `k5s1p2`, `k5s2p2`. Each rank uses 12 profiles
  covering batch `{1,2,4}`, every spatial axis `{7,13,32,64}`, and all 12 legal
  `(IC,OC,group)` tuples for channels `{16,64,128}` and `group=16` or `group=IC`.
  Duplicate tuples are removed. Depthwise multipliers greater than one remain
  covered. These are bounded coverage profiles, not the Cartesian product of
  every spatial dimension. Dilation is an explicit parameter, one in this base matrix.
  Activations are channel-last, weights are ONNX `[OC,IC/group,spatial...]`, and
  bias uses a constant INT32 DQ in quantized graphs.
- Another 60 Conv cases use `Precision::DynamicInt8` with FP32/FP16 output
  (`dynamic_int8_f32/f16`): source DQ(feature), DQ(weight)
  and Conv with no output Q. They cover each rank, grouped/depthwise geometry and
  all five windows, with independent real-domain references.
- Direct regressions cover width tails 1/15/16/17, KW3/5/7/11, K3 dilation
  residues 1/3/5, channel tails and a physical guard larger than 16 KiB. They
  compare with an independent numerical reference. Separate cases exercise
  the legacy 2D 5x5/7x7 geometries and idle workers at an outloop barrier.
- ConvExpand has an independent `conv_expand_test.cc`: six INT8 cases cross
  logical NHWC shapes `[1,224,224,3]` and `[1,640,640,3]` with 3x3/6x6/7x7
  stride-two windows. Their source graphs expose NCHW storage followed by a real
  NCHW-to-NHWC transpose. They assert the expand dispatch and compare every
  output against an independent NCHW reference, including width padding and
  output-channel tails.
- Constant MatMul crosses batch `{1,4,12}` and M/N/K `{32,67,128}`
  with FP32/FP16/static INT8: 243 cases, covering aligned dimensions and tails.
  Each case checks its dedicated dispatch and an independent numerical reference.
- Runtime MatMul covers matrix/batched no-broadcast, either operand broadcast,
  unequal ranks and cross-singleton batch broadcast for FP32/FP16/static INT8.
  Aligned32 and tail67 dimensions exercise full blocks and both output tails.
  Every case changes both A/B addresses and values on the same executor;
  INT8 uses nonzero zero points of opposite signs and exact integer reference.
  Floating transpose variants and a shape-changing executor case additionally
  verify packing orientation and redispatch without rebuilding kernels.

- Attention builds primitive MatMul/Softmax graphs through the normal executor
  and requires the fused dispatch. FP32/FP16 cases cover headed layout with
  independent Dv, packed split/merge with four nonunity scales, broadcast additive
  masks and two changed input frames. A closed external INT8 QDQ graph retains
  the shared FP16 Attention policy. Independent references round each documented
  same-dtype stage; a normalized symbolic Attention graph changes B/S/Dq/Dv on
  the same executor to verify metadata redispatch and output bindings.

- LayerNorm uses independent centered-variance references for FP32/FP16 suffix
  normalization, optional beta and shared per-tensor INT8 QDQ. A decomposed
  normalization chain preserves both trailing and non-trailing single-axis
  reductions through the common suffix semantics. Rank-one/axis-zero cases and
  two independent symbolic prefix extents exercise one executor across shapes.
  Active optimizer `FrontendLayerNorm*` covers import rank, symbolic suffixes and
  closed QDQ geometry; Tile op tests cover complete-suffix ownership, byte ABI,
  physical-stride admission and materialization.
- Gather verifies opaque storage bits for 1/2/4/8-byte data with both signed
  index widths, negative ND indices and the scalar versus unit-vector rank
  distinction. Scalar INT64 data also checks the canonical Slice/Reshape path.
- Unary: 180 cases cover the existing 28 families plus both Gelu approximation
  modes, across three precisions. RSqrt uses its dedicated source spelling.
  Gelu domain metadata uses this same parameter matrix and reference for standard
  and Microsoft sources, including FP32/FP16 and static INT8 QDQ;
  Microsoft cases use the erf form. All cases use the same TEST_P.
- Binary: 138 cases cover Add/Sub/Mul/Div/Pow/PRelu, three precisions and valid
  broadcasts preserving operand order and PRelu's directional contract.
- Pool: 240 cases cover global average/max in 1D/2D/3D and local average/max in
  2D, three precisions, batch/spatial/channel profiles and the five local
  windows. Average cases explicitly cover included and excluded padding. The shared
  optimizer eliminates identity windows while retaining changed INT8 encodings
  as explicit requantization.
- Cast: 32 operator cases cover 16 nonidentity pairs among U8/I32/I64/F32/F16
  and exercise storage rounding and safe integer narrowing. The pointwise 2D
  artifact test also checks the extension symbols and selectors for U8-to-F16
  and I32-to-F16.
- QuantizeLinear and DequantizeLinear: 12 cases each cover F32/F16 to I8 and
  I8 to F32/F16, scalar/last-axis/interior-axis encoding, ties, saturation,
  nonzero zero points and both F32/F16 scale storage where valid.

Unary, Binary, Cast and Q/DQ run each parameter combination with both
`[2,32,67]` (4288 elements) and `[4,27,31]` (3348 elements). Binary broadcast
shapes and Q/DQ per-axis encodings are derived from the selected base shape;
scalar and vector operands retain their respective broadcast semantics.

`static_int8` means a real source Q/DQ graph with constant scale and zero-point
tensors. The shared optimizer determines whether an integer kernel can be fused;
unfused operations retain their explicit floating Q/DQ path. Pointwise baseline
encodings use a zero output zero-point, matching currently supported fused
schemas. This does not assert that every unary/binary family has a fused INT8
kernel or that every possible encoding is admitted.
`Precision::DynamicInt8` uses INT8 input/weight storage with DQ operands and
an unencoded floating output, without output Q. It does not introduce a runtime
scale estimator. `OutputType` defaults to FP32 and accepts an explicit FP16
output for the existing Conv matrix. `StaticInt8` keeps INT8 output. Conv uses
these common precision helpers instead of representing floating-output INT8
as `StaticInt8` plus a private output mode.

Conv1D and Conv3D share the validated Conv QDQ binder for integer-output and
no-output-Q graphs. Unsupported encodings retain their explicit boundaries.
K1 FP16 DEQUANT uses the IME1 m8n16k8 matrix kernel; scalar provides the same
tuple for reference execution. Existing real-output Conv cases exercise normal
correctness rather than expecting a missing-artifact rejection. Optimizer specialization expectations query capabilities
through `MakeSpacemiTTarget(spert::default_backend())`. Numerical operator tests
use the executor's default backend; Conv Direct regressions do not prescribe a
rank-one algorithm based on channel count or architecture. Test oracles do not
call the production specialization selector to derive expected results.

The common operator helper attaches owned ONNX initializer payloads, creates
`kDefaultImpl` through the provider's single-backend executor factory, binds
current graph inputs and compiles normally. Caller-owned output storage has
boundary guards and retains its address through Predict. Multiple frames reuse
the executor and stable internal memrefs; no debug environment variable,
synthetic region or partitioner is used.
Numeric references and tolerances belong to the individual operator files;
they do not call SPE kernels, `ComputeDispatch`, or production packing helpers.

Floating comparisons use `abs(actual - expected) <= atol + rtol * abs(expected)`:
Conv uses `1e-5/1e-4` for FP32, pointwise uses `2e-5/2e-5`, and both use
`2e-3/2e-3` for FP16. References decode the stored input precision before
evaluating the formula. Quantized Conv keeps the ONNX reference (ties-to-even
before adding the output zero point) and permits one code because the existing
[HP epilogue contract](../tile_compiler/qdq_representation.md) folds the output
zero point before rounding. Quantized pointwise also permits one code for
fixed-point rounding. A failing kernel remains visible;
these tests do not skip unsupported combinations or substitute another operator
graph to conceal a numerical discrepancy.

The archived `RealOutput/TileCompilerDynamicConvTest.*` cases describe grouped
Conv with distinct integer input and floating output byte widths. Their old
executor harness is source-only; these cases are not current execution evidence.

## Executor migration build scope

No new tests accompany the single-backend executor migration. Existing sources
that construct the deleted mixed-backend interfaces remain in the tree but are
excluded explicitly in CMake: `spacemit_ep_test`,
legacy `spacemit_ep_bench_test`, TileCompiler end-to-end/latency targets and the
MLIR end-to-end target. Framework execution-plan, backend-partitioner and legacy
conv-add files, plus the old TileCompiler frontend partitioning file, are also
excluded. Compiler-only lowering, symbolic-shape, optimizer, runtime-memory-plan,
ORT import targets remain configured. Plugin tests are source-only. Building production
with tests disabled is not numerical, model-performance or hardware validation.

The excluded TileCompiler E2E/benchmark EfficientNet integer oracle describes
the unfused SE baseline. It must be migrated to the promoted FP16-interior SE
contract before those targets are reenabled; it does not validate current
quantized composite fusion. Active `OptimizerSEModule`, `OperatorSEModuleInt8`
and the Default runtime pitched-SE case cover the shared fusion/preparation, independent
half-interior arithmetic and redispatch layout contracts respectively.
