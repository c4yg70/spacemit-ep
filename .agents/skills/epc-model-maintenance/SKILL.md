---
name: epc-model-maintenance
description: Use when adding or refreshing EPC model catalog entries, DefaultLegacy/EPC performance measurements, published EPC bundles, or model test cases in the modelzoo checker datasets.
---

# EPC Model Maintenance

Maintain `doc/tile_compiler/model_benchmark.md` and its published artifacts.
Keep compilation, execution, numerical validation and performance as separate
statuses. A successful timing process does not certify model correctness.

## Scope and references

Start from the requested models, precisions and operation: add a model, refresh
performance, or maintain checker cases. Do not turn catalog maintenance into
compiler/kernel optimization. For requested regression diagnosis or optimization,
use `.agents/skills/tile-compiler-perf/SKILL.md`.

- Read `doc/tile_compiler/model_benchmark.md` for the current catalog protocol,
  paths, hash convention, previous evidence and known failures.
- Use `.agents/skills/build-verify/SKILL.md` for fresh builds, board discovery,
  deployment and commit checks; do not duplicate board credentials here.
- Use `.agents/skills/epc_model_checker/SKILL.md` for NPY preparation, reference
  precedence, CLI arguments and numerical criteria.
- Keep scratch work in `.agents/workspace/perf-<slug>-<yyyymmdd>` following
  `.agents/shared/run.md`; give concurrent runs distinct directories and serialize
  the Git index. Read `.agents/shared/delegation.md` before delegating.

## Identity and checker cases

Record exact source paths and SHA256 (including external weights), actual IO
names/dtypes/shapes, source revision, bundle grid, compiler/runtime/library
hashes, checker identity and reference-engine version. Precision names describe
model variants, not necessarily IO types; never infer input dtype from `q8`.

Reuse unchanged, verified cases. For additions, preserve original inputs and
references; document preprocessing, source hashes and the independent reference
backend/version per case. Do not overwrite goldens with tested outputs or loosen
tolerances after a failure. Version/architecture differences are diagnostic
findings, not grounds to relabel a failed comparison.

For a checker-only change, validate the updated set against the selected existing
bundles and refresh its provenance/hash/status. No rebuild or performance rerun
is needed solely because cases were added. Preserve old timing evidence and its
original dataset/input identity when the timed input is unchanged; do not relabel
old measurements with the new dataset hash. A reference-engine change applies
only to newly generated references unless regeneration is explicitly in scope.

## Performance refresh

Freeze the requested matrix, artifact identities, inputs, numerical criteria,
timing boundary, warmups, samples, repetitions, statistic/interval method and
retry/timeout budget before measuring. The catalog baseline is 1/4/8 workers,
one context, 10 warmups and 100 calls in each of three independent processes per
backend; user-specified changes take precedence and must be recorded.

Build each requested static EPC grid independently. Use identical input bytes
and matching fresh dependencies. Select the native baseline with provider option
`SPACEMIT_EP_IMPL_BACKEND=default_legacy` and EPC with `tile_compiler`.
Retain separate backend profiles and report ORT CPU fallback. Keep model loading, compilation and file IO
outside the declared timing boundaries. A compile failure is a recorded result,
not permission to remove unsupported nodes or alter the model.

Run paired backends serially on the same idle K3 at unchanged clocks, alternating
order by round. Retain raw samples, exit codes, saved outputs, commands, board
identity, frequency and live affinity evidence. Audit raw process logs throughout
measurement: a clean guard summary is insufficient. Detect sustained unrelated
compute regardless of executable path; identify owned processes by PID/start
identity and prior command evidence, including exit-time command changes.
Never stop another user's workload. Preserve and exclude contaminated cohorts,
then repeat the complete affected comparison within the declared retry budget.
If no clean run is possible, mark that configuration unverified and continue
unaffected work; do not select only faster or successful retries.

Aggregate only compatible identities/protocols. Do not mix runtime hashes or
borrow an older-release DefaultLegacy result to fill a missing current comparison.
Keep every planned configuration visible, including compile/runtime failures,
missing samples and unchecked outputs. Valid timing from a numerically failing
configuration may be recorded as diagnostic, with its failure beside the value;
an invalid measurement has no current latency/ratio. Reference values from
other protocols belong in explicitly separate historical entries.

## Publish and update

Use the modelzoo layout from build-verify. Place new bundles in
`{model_type}/{model_name}/{dtype}/epc_model_<target>_t<threads>/` and datasets
in sibling `test_case_N/` directories. Retain historical artifacts under
`epc_models/` and use `epc_models/_benchmarks/{run-id}/` for durable evidence
and matching runtime artifacts. Use a unique run ID.

Stage complete requested variants and verify their contents. Before replacing a
nonidentical public directory, archive the old payloads, hashes and catalog entry
so historical results still resolve to their original bytes. Publish complete
directories, verify transferred hashes, and update the catalog last. Failed or
unvalidated bundles must remain explicitly identified as such.

Apply the catalog's sorted `SHA256SUMS` convention to bundles and checker data;
record source-model hashes and directory identities in the table. Preserve
build/deployment commands, raw samples, checker logs/outputs, profiles, load logs,
accepted/excluded run IDs, failure reasons and aggregation inputs under the
evidence directory. Archived evidence must survive cleanup of agent scratch.

Before completion, cross-check matrix coverage, hashes, table statistics, checker
`failed`/`unchecked` counts, exit codes and evidence links. Keep historical support
separate from current validation. Report limitations, follow scoped pre-commit
and commit rules, and never claim K3 verification without an actual hardware run.
