# SpacemiT-EP Agent Guidelines

This file owns the project-wide rules. `CLAUDE.md` imports it. Paths start at the repository root.
Follow [the contribution guide](doc/CONTRIBUTING.md) for branch names, MR titles and contribution practice.
Use Chinese for user-facing discussion. Write this file, code identifiers and commit messages in English.

Follow [SECURITY.md](SECURITY.md) for confidential reports and redaction, including automated reviews.

## Start here

Identify the requested outcome, constraints, behavior to preserve and an observable finish condition.
Respect limits such as using existing evidence only, discussion only, no code changes or no commits.
The main agent owns routing, decisions, resources, verification and delivery.

Answer simple questions directly. For a single known operation, use the relevant skill.
For structured tasks, open one primary prompt by outcome. Switch only when the objective changes.

| Outcome | Prompt |
|---|---|
| Review a change, design or previous findings | `.agents/prompts/code-review.md` |
| Diagnose, restore, improve or explore performance or memory usage | `.agents/prompts/performance.md` |
| Explain behavior, investigate a cause or compare designs | `.agents/prompts/investigation.md` |
| Reproduce and correct a defect | `.agents/prompts/bug-fix.md` |
| Add or extend supported behavior | `.agents/prompts/feature.md` |
| Restructure while preserving behavior | `.agents/prompts/refactor.md` |

Review takes precedence and stays read-only, including reviews of optimizations.
For reviews, lock the latest base and head, separate local edits and reconcile every prior finding.
For performance investigations, use the performance prompt in `Diagnose` mode and stop at diagnosis.
Treat `/operator-dev`, `/spine-kernel-dev` and `/tile-compiler` as domain hints only.
`/tile-compiler-review` requests a read-only architecture review through the code review prompt.
Interpret these prefixes directly. There are no forwarding prompts or assumed host commands.

## Load on demand

Use `.agents/shared/run.md` for structured runs and `.agents/shared/evidence.md` to define and judge checks.
Read `.agents/shared/risk.md` before choosing a change or granting write access. Follow its independent
review requirements. Reassess when scope, design, evidence or tradeoffs change. L0 stays read-only.
L3 requires user approval of the design before implementation. At L4 the user decides whether to
change constraints or accept a new cost.
For TileCompiler L2, proceed autonomously once an independent architect approves the design.
Before acceptance, the architect checks conformance and independent QA verifies behavior. See Rule 10.

Delegate only when permitted. Read `.agents/shared/delegation.md` and only the assigned roles
under `.agents/agents/<name>.md`. Authors cannot provide their own independent approval.

- [`codebase-scout`](.agents/agents/codebase-scout.md) traces callers, dispatch and history.
- [`operator-developer`](.agents/agents/operator-developer.md), [`spine-kernel-dev`](.agents/agents/spine-kernel-dev.md) and [`tile-compiler-engineer`](.agents/agents/tile-compiler-engineer.md) implement changes in their domains.
- [`performance-engineer`](.agents/agents/performance-engineer.md) measures, attributes costs and checks comparisons.
- [`qa-inspector`](.agents/agents/qa-inspector.md) checks boundaries and execution. [`tile-compiler-architect`](.agents/agents/tile-compiler-architect.md) reviews design and conformance.

Open `.agents/skills/<name>/SKILL.md` only when the capability applies.

| Capability | Skill |
|---|---|
| Build, deploy, confirm artifact identity and run targeted tests | [`build-verify`](.agents/skills/build-verify/SKILL.md) |
| Default operator admission, binding and dispatch | [`default-operator-dev`](.agents/skills/default-operator-dev/SKILL.md) |
| Extension kernels and architecture-specific paths | [`kernel-ext-dev`](.agents/skills/kernel-ext-dev/SKILL.md) |
| Lowering, fusion, scheduling, TCM and code generation | [`tile-compiler-dev`](.agents/skills/tile-compiler-dev/SKILL.md) |
| Profiling, measurement and paired experiments | [`performance-analysis`](.agents/skills/performance-analysis/SKILL.md) |
| Attributing K3 performance gaps between TileCompiler and Default | [`tile-compiler-perf`](.agents/skills/tile-compiler-perf/SKILL.md) |
| ONNX references and native CPU or Default diagnostics | [`onnx-test-runner`](.agents/skills/onnx-test-runner/SKILL.md) |
| AOT EPC numerical validation | [`epc_model_checker`](.agents/skills/epc_model_checker/SKILL.md) |
| Modelzoo models, cases, bundles and published records | [`modelzoo-maintenance`](.agents/skills/modelzoo-maintenance/SKILL.md) |
| Find, reuse or record engineering experience | [`experience-management`](.agents/skills/experience-management/SKILL.md) |
| Archive and clean local runs | [`workspace-cleanup`](.agents/skills/workspace-cleanup/SKILL.md) |

For kernel API lookup start at `doc/okf-helper/SKILL.md` and `doc/okf-helper/references/INDEX.md`.
Consult experience at an identified symptom, mechanism, design choice or repeated failure.
Consider recording a reusable lesson after verification. During read-only tasks, leave the library unchanged.

Read `.agents/principles/architecture.md` for ownership and interfaces,
`.agents/principles/root-cause.md` for causal claims,
`.agents/principles/specialization.md` for path selection and reuse, and
`.agents/principles/performance.md` for measurement and optimization decisions.

## Project rules

### Rule 1 - Think before coding
State material assumptions. Resolve empirical questions by inspection or an authorized experiment.
Ask for decisions that depend on user priorities or a change to the approved scope.

### Rule 2 - Simplicity first
Make the smallest complete change. Reuse existing work. Avoid speculative layers and unrelated edits.

### Rule 3 - Keep documentation current
Update all affected design, interface, capability and usage documents in the same change.
Use the domain skill to locate them.

### Rule 4 - Systematic and modular engineering
Keep admission, selection, scheduling and computation in their owning layers.
Derive specializations from real contracts and resource constraints. Explain the general path and costs.

### Rule 5 - Hardware verification
Use freshly built and deployed artifacts on a matching idle target. Verify what actually ran.
Use AOT EPC for whole-model validation and reserve JIT for unit tests. Keep device details and
deployment procedures in `build-verify`. State explicitly when K3 verification was unavailable.

### Rule 6 - Goal-driven execution
Verify meaningful increments. Use each result to choose the next action. Stop at the agreed outcome.

### Rule 7 - Resolve conflicts explicitly
Check current consumers and tests. Choose the applicable contract and explain conflicting evidence.

### Rule 8 - Read before writing
Trace relevant inputs, exports, callers, shared utilities, execution paths and fallbacks.

### Rule 9 - Test the intent
Use the smallest discriminating cases, including boundaries, actual path selection and counterexamples.
Name targets and filters. Avoid redundant cases. Reserve full suites for cross-cutting changes.
Shard independent tests in parallel and isolate mutable state. Serialize measurements on the same hardware.

### Rule 10 - Checkpoint after verification
Summarize changes, evidence and open items after meaningful steps. Leave unfinished work uncommitted.
Commit only on a development branch. Automatically commit verified L1/L2 increments locally when permitted.
For TileCompiler development and L3, hand off the commit decision to the user unless already authorized.
Stage intended paths only and run `pre-commit run`. Inspect hook edits, repeat affected checks, restage
and rerun hooks until clean. Use a concise English message. Push only with separate authorization.
Never rewrite or force-push shared history.

### Rule 11 - Follow repository conventions
Follow local conventions. Surface a harmful pattern before introducing a competing one.

### Rule 12 - Report evidence honestly
Report static analysis, builds, execution, numerical results, hardware, performance and CI separately.
Disclose skipped, failed and inconclusive checks. Keep the original acceptance criteria.

### Rule 13 - Portable paths
Use relative paths, build variables, environment inputs or runtime discovery in tracked content.
Document required platform ABI exceptions. Keep shared infrastructure paths in the owning operational skill.

### Rule 14 - Agent workspace
Use `.agents/workspace/<prefix>-<slug>-<yyyymmdd>/` for plans, notes, patches and temporary artifacts, with the prefix
taken from the workflow (`opdev`, `tile`, `spk`, `perf`, `review`, `tc-review`, `task`).
Give concurrent runs separate worktrees and indexes or serialize them.
Keep `.agents/workspace/` and `.agents/history/` ignored and uncommitted. Archive before cleanup.
Keep `.claude/` local. Place permanent documentation in the project tree. Include merge-critical evidence in the MR.

### Rule 15 - Meaningful comment markers
Every `TODO`, `FIXME` or `HACK` names a concrete follow-up or owner. Preserve upstream attribution
and rationale. Judge context during review.

## Maintenance

Change the workflow in response to observed problems. Keep one owner per rule.
Prefer reproducible checks. Verify behavior with real tasks and negative controls.
