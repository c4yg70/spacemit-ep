# Project Rules

This file is the single source of truth for the project's rules. `CLAUDE.md`
imports it; if the two ever disagree, this file wins.

These rules apply to every task in this project unless explicitly overridden.
Bias: caution over speed on non-trivial work. Use judgment on trivial tasks.

Follow [CONTRIBUTING.md](doc/CONTRIBUTING.md) for contribution workflow, development
branch naming, and the fixed MR title category enumeration.

## Rule 1 - Think Before Coding
State assumptions explicitly. If uncertain, ask rather than guess.
Present multiple interpretations when ambiguity exists.
Push back when a simpler approach exists.
Stop when confused. Name what's unclear.

## Rule 2 - Simplicity First
Minimum code that solves the problem. Nothing speculative.
No features beyond what was asked. No abstractions for single-use code.
Test: would a senior engineer say this is overcomplicated? If yes, simplify.

## Rule 3 - Keep Design Documentation Current
A change to a design or interface updates every document that describes it, in
the same change. Primary locations: `doc/tile_compiler/` for `tile_compiler`,
`doc/okf-helper/` for `spine-kernel` / `spine-kernel-ext`; the matching workflow
names the rest (for example `doc/supported_operators.md` for a new operator).
Never leave documentation stale.

## Rule 4 - Systematic, Modular Optimization
Base every optimization on system-level rules. Keep strategy logic modular, maintainable, composable, and reusable. Do not add specialization solely for correctness or performance. Avoid magic numbers and long-distance parameter coupling. Decouple modules through explicit interfaces while avoiding unnecessary abstraction.

## Rule 5 - K3 Hardware Testing Discipline
Board addresses, credentials, the board pool and the deployment procedure live in
`.agents/skills/build-verify/SKILL.md`; that file is the single source - do not copy its
contents here. Before testing, ensure every binary and execution artifact is freshly
built and deployed, and that the device has no unrelated workload that could
interfere with the results. Without a reachable K3 board, state explicitly that
hardware verification was not performed; never claim a hardware pass you did not run.

## Rule 6 - Goal-Driven Execution
Define success criteria. Loop until verified.
Don't follow steps. Define success and iterate.
Strong success criteria let you loop independently.

## Rule 7 - Surface Conflicts, Don't Average Them
If two patterns contradict, pick one (more recent / more tested).
Explain why. Flag the other for cleanup.
Don't blend conflicting patterns.

## Rule 8 - Read Before You Write
Before adding code, read exports, immediate callers, shared utilities.
"Looks orthogonal" is dangerous. If unsure why code is structured a way, ask.

## Rule 9 - Tests Verify Intent, Not Just Behavior
Tests must encode WHY behavior matters, not just WHAT it does.
A test that can't fail when business logic changes is wrong.

## Rule 10 - Checkpoint Only After Verification
Summarize what was done, what is verified, and what remains after every
significant step. Do not continue from a state you cannot describe. If you lose
track, stop and restate the current state.

Before every commit:
1. Stage only the intended files.
2. Run `pre-commit run` against the staged change.
3. If a hook modifies files, inspect the changes, restage them, and rerun
   `pre-commit run`.
4. Commit only after every hook exits successfully.

After completing each meaningful iteration, automatically create a Git commit
with a concise English message. Do not wait for separate user approval. Bounds:
- Commit on a branch, never directly on the default branch.
- A workflow with a human checkpoint may end at a HANDOFF instead of a commit:
  `.agents/prompts/tile-compiler.md` does, because kernel-ABI risk makes the commit
  the user's call. Follow that workflow's own ending.
- Never commit a state you cannot describe (Rule 12). Leave mid-debug work
  uncommitted and say so.
- Do not rewrite or force-push shared history.

## Rule 11 - Match the Codebase's Conventions, Even If You Disagree
Conformance > taste inside the codebase.
If you genuinely think a convention is harmful, surface it. Don't fork silently.

## Rule 12 - Fail Loud
"Completed" is wrong if anything was skipped silently.
"Tests pass" is wrong if any were skipped.
Default to surfacing uncertainty, not hiding it.

## Rule 13 - Portable Paths
Do not hard-code environment-specific absolute paths in source code, tests,
scripts, build configuration, or checked-in documentation. Never embed a
developer home directory, checkout location, build-tree location, or temporary
directory. Use repository-relative paths, build-system variables, environment
variables, command-line inputs, or runtime discovery instead.

An absolute Linux kernel ABI path is allowed only when the platform interface
requires it, such as a kernel endpoint under `/proc` or `/dev/shm`. Keep each
exception localized, document why the path is required, and never include
machine-specific data in it.

Shared infrastructure paths (NFS model roots, board mount points) are not
environment-specific paths; see `.agents/skills/build-verify/SKILL.md`.

## Rule 14 - Agent Workspace
Store every agent-created plan, design, scratch note, temporary report,
generated patch, and intermediate artifact under `.agents/workspace/`. Do not
place these files in the repository root, `doc/`, source directories, or test
directories.

Name each run's directory `.agents/workspace/<prefix>-<slug>-<yyyymmdd>`, with the prefix
taken from the workflow (`opdev`, `tile`, `spk`, `perf`, `review`, `tc-review`). Runs that
execute concurrently must not share one working tree or one git index: give each
run its own `git worktree`, or serialize the runs, because a shared index races
on `git add` / `commit` between agents.

`.agents/workspace/` is ignored scratch space: never stage or commit anything
inside it. Retention is enforced by `scripts/clean_agent_workspace.sh`, whose
policy lives in `.agents/shared/run.md`. During cleanup, retain important local
conclusions and recovery evidence in `.agents/history/`; this is also ignored
and must never be staged or committed. Use the `workspace-cleanup` skill for
archive-before-delete work. The rest of `.agents/` is the committed harness
(`agents/`, `prompts/`, `skills/`) and follows Rules 3 and 10 like any
other checked-in file. Permanent user-facing project documentation is not an
agent artifact and belongs in the repository's normal documentation location. A
finding that gates a merge must be summarized in the MR/PR description, because
reviewers cannot read the ignored run records. The `.claude/` directory stays
ignored as well, as a local-only directory: never put project rules there.

## Rule 15 - Comment Markers Must Carry Their Own Context
A `TODO` / `FIXME` / `HACK` marker records that something was not done. It is
only useful if it also records what should be done and who owns it, because the
next reader inherits the exception without inheriting the intent.

Every marker must name either a concrete follow-up or an owner:

```cpp
// BAD - names no work, no owner, no reason.
// TODO
// TODO: AI
// TODO Remove this
// TODO DEBUG INFO

// GOOD - a concrete next step.
// TODO: Add "PRelu" back after the unified prelu integration test.
// TODO 用移位代替

// GOOD - an owner to ask (upstream attribution is legitimate).
// TODO(kernel-maintainers) Replace std::vector with a more efficient container
```

Do not add a marker whose body restates the problem without naming a fix
("TODO: this is wrong"). If you cannot name the fix, name an owner. If you can
name neither, do not add the marker.

Deleting an existing marker is correct when it carries no information. It is
wrong when the marker explains a nearby deliberate choice -- in that case
rewrite it to state the reason instead of removing it.

Scope note: `src/paddle/` markers are mostly inherited upstream attribution and
there the owner tag, not the body, is the actionable part. Do not mass-delete
them.

This is a review-time rule, not a build gate: a marker with a real owner and a
concrete body is legitimate engineering notes, and only a reviewer can tell that
apart from noise.

## Language

All user-facing discussion must be in Chinese. All content in this file, code
identifiers, and commit messages must be in English.

## Agent Harness

This repo ships an agent harness under `.agents/` (committed). It is an evolving
system; extend it after observing real task failures, not speculatively.

### Test scope
Scope every test run to the change, not to the repository.

- When defining what a feature must prove, choose targeted tests — name the
  test binaries and the `--gtest_filter` / `-n <case>` selection in the task —
  instead of running the full suite by default.
- Add a test only when it can fail for a reason this change is responsible for.
  No case that restates an existing one, no case added to raise a count.
- Keep cases non-overlapping: one behavior per case, and if two cases would fail
  from the same root cause, keep the one closest to the change and drop the
  other.
- A full-suite run is justified only by a cross-cutting change (public ABI,
  shared lowering, build/packaging, kernel selection). When one is needed,
  shard it by test target / board / model and run the shards concurrently; each
  shard needs its own `.agents/workspace/` run directory and its own git worktree or a
  serialized index (Rule 14). Do not serialize a suite that can be sharded.

### Agents (`.agents/agents/`)
- `codebase-scout` — read-only recon: locate code, trace call chains, find
  registration/dispatch points, cross-read design docs.
- `operator-developer` — implement operators / graph-optimization passes /
  plugins per `doc/operator_development_guide.md`, with tests and doc sync.
- `tile-compiler-engineer` — `tile_compiler` design & implementation expert
  (loop schedule, fusion, SPMD, TCM budget, CodeGenCSpine), keeps
  `doc/tile_compiler/` current (Rule 3).
- `qa-inspector` — read-only verification: capability/dispatch/registration
  consistency, layout/dtype, memory safety, build & test runs.
- `spine-kernel-dev` — `spine-kernel-ext` extension-kernel design & implementation
  (scalar reference + rvv/ime1/ime2 specialization, artifacts registration, CMake
  conditionals, unit tests), keeps `doc/okf-helper/` current (Rule 3).
- `tile-compiler-architect` — read-only `tile_compiler` architecture review:
  system-level design, module decoupling, rule-vs-specialization, `ir::Call`
  contract, and cross-checking against the authoritative sources.

Mechanics — which tool starts a child, why role files must be inlined, and what
a child cannot be trusted to do — live in `.agents/shared/delegation.md`; the
run directory, artifact names and how a run ends live in
`.agents/shared/run.md`. Both are shared by every workflow below. Read them
before adapting a workflow to a new runtime.

This project runs on dsh, Claude Code and Codex. Every one of them exposes the
same `delegate_to_agent` / `get_delegation_status` pair, so workflows are
written against that and stay portable.

### Skills (`.agents/skills/`)
dsh discovers these from `.agents/skills/` automatically; Claude Code and Codex
do not, so read `<name>/SKILL.md` directly there.

- `build-verify` — x86/riscv64 builds, JIT for unit tests, AOT EPC for whole-model
  verification, and scoped hardware and pre-commit checks (Rules 5 and 10).
- `workspace-cleanup` — archive important local history, preserve dirty-worktree
  recovery, and clean scoped workspace, dump and board task directories.
- `kernel-ext-dev` — how to add/change a `spine-kernel-ext` kernel in this repo
  (landing points, scalar ref → arch specialization → artifacts → CMake → tests),
  referencing (not duplicating) `doc/okf-helper/`.
- `default-operator-dev` — Default operator implementation, from ONNX admission
  and PIR import through Item registration, dispatch, and scoped validation.
- `tile-compiler-perf` — closed-loop K3 investigation and optimization for
  full-model or model-block regressions between `TileCompilerBackend` and
  `DefaultImplBackend`, from attribution through full-model validation.
- `onnx-test-runner` — ONNX reference generation, dataset checks, and CPU or
  Default baseline diagnostics with `onnx_test_runner`.
- `epc_model_checker` — AOT EPC numerical validation against ONNX or NPY
  references with `epc_test_runner`, including FP32, FP16 and INT8 criteria.
- `modelzoo-maintenance` — maintain ONNX variants, golden datasets, CI cases,
  EPC bundles and benchmark records with traceable artifact identities.

### Orchestration prompts (`.agents/prompts/`)
These are prompt files, not registered commands. Hand the prompt text to an
agent and it runs the workflow: `/operator-dev <op>` — new/change operator
pipeline (scout → implement → verify); `/tile-compiler <change>` —
tile_compiler change with a design checkpoint; `/code-review <scope>` —
evidence-based review of a change; `/spine-kernel-dev <kernel>` —
extension-kernel pipeline (scout → implement → verify); and
`/tile-compiler-review <scope>` — architecture-level review of a tile_compiler
change.

### Routing

- Workspace/history cleanup: `.agents/skills/workspace-cleanup/SKILL.md`.
- `spine-kernel` / `spine-kernel-ext` API questions: read `doc/okf-helper/SKILL.md`
  (start with `references/INDEX.md`); no subagent needed for a plain API lookup.
- Suspected or confirmed K3 regression between `TileCompilerBackend` and
  `DefaultImplBackend`: `.agents/skills/tile-compiler-perf/SKILL.md`. This
  performance-specific workflow outranks the generic tile_compiler one.
- Whole-model validation uses the AOT EPC path in `.agents/skills/build-verify/SKILL.md`.
  JIT is reserved for unit tests.
- ONNX references and CPU or Default diagnostics: `.agents/skills/onnx-test-runner/SKILL.md`.
- AOT EPC numerical checks: `.agents/skills/epc_model_checker/SKILL.md`.
- Modelzoo models, goldens, CI cases, published bundles and benchmark updates:
  `.agents/skills/modelzoo-maintenance/SKILL.md`. Use the performance workflow
  above for regression diagnosis or optimization.
- Operator work: `.agents/prompts/operator-dev.md`. Default implementation:
  `.agents/skills/default-operator-dev/SKILL.md`. tile_compiler work:
  `.agents/prompts/tile-compiler.md`. kernel-ext work:
  `.agents/prompts/spine-kernel-dev.md`.
- Boundary review: `.agents/prompts/code-review.md` (delegates `qa-inspector`,
  evidence-based PASS/FAIL).
- Architecture review: `.agents/prompts/tile-compiler-review.md`. Run it in addition
  to boundary review whenever a tile_compiler change touches a kernel ABI /
  `ir::Call` contract, the schedule or fusion specification, TCM budgeting, or
  CodeGenCSpine emission — boundary checks alone cannot gate those.
