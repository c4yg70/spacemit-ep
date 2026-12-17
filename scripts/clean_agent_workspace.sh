#!/usr/bin/env bash
# Retention sweep for the agent run directories under .agents/workspace/.
#
# Policy (see .agents/shared/run.md): a run directory is scratch. It is deleted
# once it is older than --days and is not among the --keep most recent runs of
# its prefix. Only directories named <prefix>-<slug>-<yyyymmdd> (Rule 14) with a
# prefix AGENTS.md declares are ever touched; anything else is reported and
# skipped. A directory that is still a registered git worktree is removed with
# `git worktree remove` first.
#
# Usage:
#   scripts/clean_agent_workspace.sh [--days N] [--keep K] [--root DIR] [--apply]
#
# Without --apply the sweep only prints what it would delete (dry run).

set -euo pipefail

usage() {
  cat <<'EOF'
Retention sweep for .agents/workspace/ run directories (dry run by default).

Usage: scripts/clean_agent_workspace.sh [options]

  --days N     delete run directories older than N days (default 14)
  --keep K     always keep the K most recent runs of each prefix (default 3)
  --root DIR   workspace directory to sweep (default <repo>/.agents/workspace)
  --apply      actually delete; without it the sweep only reports
  -h, --help   print this help

Only directories named <prefix>-<slug>-<yyyymmdd> with a prefix AGENTS.md Rule 14
declares are considered; the age comes from that date, not from the file system
timestamp. The generic task prefix also requires a task.md file.
EOF
}

days=14
keep=3
apply=0
repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
root="${repo_root}/.agents/workspace"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --days) days="${2:?--days needs a value}"; shift 2 ;;
    --keep) keep="${2:?--keep needs a value}"; shift 2 ;;
    --root) root="${2:?--root needs a value}"; shift 2 ;;
    --apply) apply=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "clean_agent_workspace: unknown argument: $1" >&2; exit 2 ;;
  esac
done

if [[ ! "${days}" =~ ^[0-9]+$ ]]; then
  echo "clean_agent_workspace: --days must be a non-negative integer" >&2
  exit 2
fi
if [[ ! "${keep}" =~ ^[0-9]+$ ]]; then
  echo "clean_agent_workspace: --keep must be a non-negative integer" >&2
  exit 2
fi
if [[ ! -d "${root}" ]]; then
  echo "clean_agent_workspace: workspace root not found: ${root}" >&2
  exit 2
fi
if [[ "$(basename -- "${root}")" != "workspace" ]]; then
  echo "clean_agent_workspace: refusing to sweep '${root}': the root must be a directory named 'workspace'" >&2
  exit 2
fi

cutoff=$(date -d "-${days} days" +%Y%m%d)

# The declared prefix list lives in AGENTS.md Rule 14; parsing it here keeps one
# source of truth. A sweep without it would have to guess what a run directory
# looks like, so fail instead of guessing. \x60 is the backtick: the prefixes are
# the backticked tokens of that sentence, i.e. every even line after splitting on
# it.
rule14=$(grep -oE 'taken from the workflow \([^)]*\)' "${repo_root}/AGENTS.md" || true)
mapfile -t prefixes < <(printf '%s' "${rule14}" | tr $'\x60' '\n' | sed -n '2~2p')
if (( ${#prefixes[@]} == 0 )); then
  echo "clean_agent_workspace: cannot read the prefix list from AGENTS.md Rule 14" >&2
  exit 2
fi
# Longest first, so 'tc-review' wins over 'review' for a shared name.
mapfile -t prefixes < <(printf '%s\n' "${prefixes[@]}" | awk '{ print length, $0 }' \
  | sort -rn | cut -d' ' -f2-)

shopt -s nullglob
unmanaged=()
candidates=()
for path in "${root}"/*; do
  name=$(basename -- "${path}")
  run_prefix=""
  if [[ -d "${path}" && ! -L "${path}" ]]; then
    for candidate in "${prefixes[@]}"; do
      if [[ "${name}" =~ ^"${candidate}"-[a-z0-9-]+-[0-9]{8}$ ]]; then
        # Avoid claiming pre-existing task-* directories by name alone.
        if [[ "${candidate}" == task && ! -f "${path}/task.md" ]]; then
          break
        fi
        run_prefix="${candidate}"
        break
      fi
    done
  fi
  if [[ -z "${run_prefix}" ]]; then
    unmanaged+=("${path}")
    continue
  fi
  date_part="${name##*-}"
  if [[ "$(date -d "${date_part}" +%Y%m%d 2>/dev/null || true)" != "${date_part}" ]]; then
    unmanaged+=("${path}")
    continue
  fi
  if (( 10#${date_part} < 10#${cutoff} )); then
    candidates+=("${run_prefix}|${date_part}|${path}")
  fi
done

# Newest first within each prefix, so the first --keep entries of a prefix are
# the ones that stay.
delete_list=()
declare -A kept_count=()
if (( ${#candidates[@]} > 0 )); then
  while IFS='|' read -r prefix date_part path; do
    count=${kept_count["${prefix}"]:-0}
    if (( count < keep )); then
      kept_count["${prefix}"]=$((count + 1))
      continue
    fi
    delete_list+=("${path}")
  done < <(printf '%s\n' "${candidates[@]}" | sort -t'|' -k1,1 -k2,2r)
fi

if (( ${#unmanaged[@]} > 0 )); then
  echo "skipped (not an AGENTS.md Rule 14 run directory):"
  for path in "${unmanaged[@]}"; do
    echo "  ${path}"
  done
fi

if (( ${#delete_list[@]} == 0 )); then
  echo "nothing to delete in ${root} (cutoff ${cutoff}, keep ${keep} per prefix)"
  exit 0
fi

if (( apply == 0 )); then
  echo "would delete (cutoff ${cutoff}, keep ${keep} per prefix):"
else
  echo "deleting (cutoff ${cutoff}, keep ${keep} per prefix):"
fi

for path in "${delete_list[@]}"; do
  size=$(du -sh -- "${path}" 2>/dev/null | cut -f1)
  if [[ -e "${path}/.git" ]]; then
    echo "  ${size:-?}	${path} (git worktree)"
    if (( apply == 1 )); then
      git -C "${repo_root}" worktree remove --force -- "${path}" \
        || echo "    git worktree remove failed; removing the directory"
    fi
  else
    echo "  ${size:-?}	${path}"
  fi
  if (( apply == 1 )); then
    rm -rf -- "${path}"
  fi
done

if (( apply == 1 )); then
  git -C "${repo_root}" worktree prune
  echo "deleted ${#delete_list[@]} run director(ies) from ${root}"
else
  echo "dry run: ${#delete_list[@]} run director(ies) would be deleted; pass --apply to delete"
fi
