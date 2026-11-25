# Optimizer test contracts

The tests in `test/backend/tile_compiler/optimizer/` belong to
`spacemit_ep_test_backend_tile_compiler`. Select these suites with:

```sh
build/x86_64/Debug/test/backend/tile_compiler/spacemit_ep_test_backend_tile_compiler \
  --gtest_filter='*Optimizer*:*FrontendLayerNorm*'
```

Each case must establish the condition that makes a transformation legal or
illegal, then check the resulting data dependencies and observable outputs.
Use source graphs for import and complete-pipeline coverage. Check that the
expected operation exists before inspecting its attributes: an empty search
must not turn a rejection test into a pass.

Order-sensitive alias tests isolate the real pass after source import and
QDQ/algorithm specialization. They establish a legal PIR schedule explicitly
and assert the relevant ordering and shared input before running destructive
fusion. `AddNode` insertion order does not constrain independent operations
through `SpineGraph::TopoSort`.

| Contract | Evidence required |
|---|---|
| Frontend pass options | `pass_options_test.cc` checks shared/default/dynamic QDQ controls, disabled post-transport binding, and deferred inference using live SSA values and caller outputs. |
| Target specialization options | ConvAdd tests hold the frontend fixed while toggling destructive fusion, and retain the existing consumer/HP boundary cases. |
| ConvAdd feature-read motion | The original Conv reads before the residual overwrite; fusion cannot move that read past the write. Named outputs identify which Add remains separate. |
| ConvAdd residual views | A real consumer reads the old view after Add; an early view alone is insufficient to prohibit overwriting. |
| CSE and writable residuals | The fused residual and an equal-valued observer retain distinct storage roots derived from the same source. Insertion-order variants of the same DAG add no coverage. |
| CSE and rewritten outputs | A protected canonical result absorbs a duplicate; a later protected duplicate stays live. Check operation counts and output/consumer identities for both schedules. |
| CSE and attribute maps | Equal maps with different insertion/rehash histories merge and reconnect each result by index; same-shape operations with different attribute values remain distinct. |
| SE idempotence | Confirm the first pass produced quantized SE and folded half weights before comparing the second run's IR, constants, initializers and outputs. |
| Quantized reductions | Check axis, keepdim, output shape/dtype and explicit QDQ/requantization boundaries after the real pipeline. The separate encoded-builder smoke case is redundant with these checks. |
| Runtime MatMul extents | Import and specialize source MatMul graphs with zero and symbolic broadcast dimensions; inspect the actual algorithm output and its input bindings. |

Keep distinct admission, observable-output, quantization and preparation
contracts even when they share a fixture. Merge or remove a case only when its
retained replacement proves the same condition; a lower case count is not a
correctness criterion. Builder/schema tests remain useful when they cover a
contract not exercised by the pipeline cases.
