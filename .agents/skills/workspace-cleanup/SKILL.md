---
name: workspace-cleanup
description: Archive important local work history and clean historical agent workspaces, generated dumps, and scoped K3 task directories. Use when the user requests workspace cleanup or historical-run consolidation.
---

# Workspace Cleanup

Complete the user's requested cleanup while preserving useful conclusions and
recoverable unfinished work. Keep `.agents/history/` local and Git-ignored;
the skill and project rules are versioned, historical records are not.

## Establish the deletion scope

Read [run lifecycle](../../shared/run.md) and the repository's `AGENTS.md`.
Use `.agents/workspace/tile-<slug>-<yyyymmdd>/` for this cleanup's temporary
inventory and scripts. Resolve repository roots at runtime; never bake a username,
checkout path, board address, or credential into reusable artifacts.

Inspect Git status, registered worktrees, direct workspace entries, sizes, and
running jobs before selecting directories. Prune copied source/build trees when
searching for reports; recursively listing every checkout obscures actual history.
Check symlinks and mount boundaries without traversing targets outside the scope.

Use the user's scope and exclusions. Ordinary retention follows the existing
`scripts/clean_agent_workspace.sh` dry-run policy. An explicit request to clear all
historical work may override its age/count limits; it does not authorize unrelated
worktrees, production builds, original models, other users' files, or active jobs.
Unrecognized run names require inspection, not automatic deletion. Exclude the
current cleanup run until its final receipts are saved.

The retention script does not archive information or detect active work. Do not
run its `--apply` mode until the selected set is archived and checked. Its force
removal must not discard unrecorded changes.

## Archive before deleting

Create a unique dated directory under `.agents/history/`; preserve earlier
archives. Check both ignore rules and `git ls-files`: adding an ignore pattern
does not untrack existing files. Never use `git add -f` on history. If history is
tracked, remove only its index entries while retaining local files. Follow the
user's instruction about existing commits; do not rewrite shared history.

Write a concise summary and run index covering:

- What changed, source commits, decisions and superseded approaches.
- Observed build/test results, commands or case filters, and verification limits.
- Performance baselines, entrypoint boundaries, worker settings, measurement
  protocols and failed gates; distinguish microbenchmarks from full models.
- Unresolved failures, pending designs and evidence needed to resume them.

Retain primary reports. Preserve useful experiment sources, raw result tables,
selected logs and recovery material when they cannot be reconstructed from Git.
Avoid preserving reproducible binaries, copied model weights, build trees and
bulk generated IR by default. A top-level directory named `src` or `kernel` inside
a scratch experiment may contain its only implementation; do not drop it merely
because copied repository source trees are excluded elsewhere.

For each dirty worktree, record its base commit/status and capture tracked binary
patches against HEAD, staged changes separately, untracked files, and symlink
metadata. Preserve any required unreferenced base commit before unregistering its
worktree. Record ignored files deliberately omitted; not every ignored file is a
reproducible build product. Recheck status and patches before deletion to detect
concurrent changes. If unique work cannot be recovered, retain that directory and
report it while cleaning independent candidates.

Use compressed local archives for bulky evidence. Record member/archive hashes
and reread members to verify them before deleting their sources. Keep credentials
out of summaries; protect raw local recovery data when needed. State clearly that
historical reports are records, not current instructions or fresh test results.

## Clean board tasks only when in scope

Read [build-verify](../build-verify/SKILL.md) for board access, credentials,
shared deployment layout and NFS mapping; do not duplicate those details here.
Identify feature directories from actual run records and directory contents.
Preserve shared runtimes, public test datasets and model roots.

Multiple boards can expose the same NFS tree. Identify the backing mount and
count/delete shared storage once. Check each relevant reachable board for process
references to candidate directories: executable, cwd, open files and mapped
libraries. Do not kill unrelated processes. If occupancy cannot be established,
retain the affected shared directories and report the verification gap; local
cleanup can continue.

Archive board-only results before deleting deployments. On mixed NFS ownership,
use existing owner permissions; limit any permission adjustments to already
archived, inactive task directories selected for deletion. Do not chmod the
shared root or datasets. If deletion remains blocked, stop that candidate and
report exact leftovers rather than broadening permissions or scope.

## Execute and verify

Delete only the inventoried, archived, inactive candidates. Unregister selected
worktrees with Git; do not prune or remove unrelated registered worktrees. Preserve
symlink targets. Restrict dump cleanup to the requested generated dump roots and
confirm no tracked or unique input files are included.

Check archive readability, remaining entries, retained shared data and worktree
registration. Save cleanup receipts in history, then remove the cleanup run if
an empty workspace was requested. Report deleted sizes without double-counting
NFS mounts, archive size, intentional exclusions and incomplete actions.

Before any versioned rule/skill change is committed, run the project harness
check and staged pre-commit checks. Confirm neither workspace nor history files
are tracked or staged. Cleanup alone needs no compiler rebuild or hardware
benchmark; do not describe directory checks as model verification.
