#!/usr/bin/env python3
"""Check the committed agent harness under .agents/ for internal consistency.

Usage:
    python3 scripts/check_agent_harness.py

Exit code:
    0 - the harness is consistent
    1 - at least one violation; every violation is printed

Run by pre-commit (hook id `agent-harness`). Each check encodes a drift this
harness already produced, or that a reader would silently follow:

    H1 AGENTS.md exists and CLAUDE.md imports it.
    H2 every workflow prompt wires in the shared docs and names its run dir.
    H3 the run-dir prefixes in use are exactly the ones Rule 14 declares.
    H4 every artifact written to a run dir is named in the artifact table.
    H5 every `.agents/...` reference resolves; no role or skill file is dead.
    H6 .gitignore keeps the harness tracked and local workspace/history untracked.
"""

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
AGENTS = ROOT / "AGENTS.md"
CLAUDE = ROOT / "CLAUDE.md"
SHARED_RUN = ROOT / ".agents" / "shared" / "run.md"
SHARED_DELEGATION = ROOT / ".agents" / "shared" / "delegation.md"
PROMPTS = sorted((ROOT / ".agents" / "prompts").glob("*.md"))
ROLE_FILES = sorted((ROOT / ".agents" / "agents").glob("*.md"))
SKILL_DIRS = sorted(d for d in (ROOT / ".agents" / "skills").iterdir() if d.is_dir())
SKILL_FILES = sorted(p for d in SKILL_DIRS for p in d.rglob("*.md"))

RUN_DIR_PREFIX_RE = re.compile(r"\.agents/workspace/([a-z][a-z-]*)-<slug>-<yyyymmdd>")
RUN_DIR_DECL_RE = re.compile(r"\.agents/workspace/[a-z-]+-<slug>-<yyyymmdd>")
ARTIFACT_SLOT_RE = re.compile(r"<run-dir>/([A-Za-z0-9_.-]+\.md)")
BACKTICK_RE = re.compile(r"`([^`]+)`")
PREFIX_LIST_RE = re.compile(r"taken from the workflow \(([^)]*)\)")
TABLE_ROW_RE = re.compile(r"\|\s*`([^`]+)`\s*\|")

violations = []


def fail(where, message):
    violations.append(f"{where}: {message}")


def read(path):
    return path.read_text(encoding="utf-8")


def rel(path):
    return path.relative_to(ROOT).as_posix()


def harness_docs():
    return [AGENTS, CLAUDE, SHARED_RUN, SHARED_DELEGATION] + PROMPTS + ROLE_FILES + SKILL_FILES


def check_agents_imported():
    if not AGENTS.is_file():
        fail("AGENTS.md", "missing: it is the single source of truth for the rules")
        return
    if not CLAUDE.is_file():
        fail("CLAUDE.md", "missing: it imports AGENTS.md for Claude Code")
        return
    if "@AGENTS.md" not in read(CLAUDE):
        fail("CLAUDE.md", "does not import AGENTS.md (expected an '@AGENTS.md' line)")


def check_prompts():
    for prompt in PROMPTS:
        text = read(prompt)
        for shared in (SHARED_DELEGATION, SHARED_RUN):
            if rel(shared) not in text:
                fail(rel(prompt), f"does not reference {rel(shared)}")
        if not RUN_DIR_DECL_RE.search(text):
            fail(rel(prompt), "does not name its run directory "
                              "(.agents/workspace/<prefix>-<slug>-<yyyymmdd>)")


def check_prefixes():
    declared_match = PREFIX_LIST_RE.search(read(AGENTS))
    if not declared_match:
        fail("AGENTS.md", "cannot locate the Rule 14 prefix list "
                         "('taken from the workflow (...)' with backticked prefixes)")
        return
    declared = set(BACKTICK_RE.findall(declared_match.group(1)))
    if not declared:
        fail("AGENTS.md", "the Rule 14 prefix list names no prefix")
        return
    used = {}
    for doc in harness_docs():
        if not doc.is_file():
            continue
        for prefix in RUN_DIR_PREFIX_RE.findall(read(doc)):
            used.setdefault(prefix, set()).add(rel(doc))
    for prefix in sorted(set(used) - declared):
        fail(", ".join(sorted(used[prefix])),
             f"uses run-dir prefix '{prefix}', which AGENTS.md Rule 14 does not declare")
    for prefix in sorted(declared - set(used)):
        fail("AGENTS.md", f"Rule 14 declares run-dir prefix '{prefix}', "
                          "but no workflow uses it")


def check_artifacts():
    if not SHARED_RUN.is_file():
        fail(rel(SHARED_RUN), "missing: it owns the artifact table")
        return
    table = set(TABLE_ROW_RE.findall(read(SHARED_RUN)))
    if not table:
        fail(rel(SHARED_RUN), "cannot locate the artifact table")
        return
    for doc in harness_docs():
        if not doc.is_file():
            continue
        for name in ARTIFACT_SLOT_RE.findall(read(doc)):
            if name not in table:
                fail(rel(doc), f"writes '<run-dir>/{name}', which the artifact table "
                               f"does not define (defined: {', '.join(sorted(table))})")


def check_references():
    for doc in harness_docs():
        if not doc.is_file():
            continue
        for token in BACKTICK_RE.findall(read(doc)):
            if not token.startswith(".agents/"):
                continue
            # Skip prose placeholders: `<name>`, `*.md`, `.agents/...`.
            if any(marker in token for marker in "<>*.."):
                continue
            if "/" in token.rstrip("/") and not (ROOT / token.rstrip("/")).exists():
                fail(rel(doc), f"references '{token}', which does not exist")

    pool = {doc: read(doc) for doc in harness_docs() if doc.is_file()}
    entries = [(p.stem, "role", p) for p in ROLE_FILES] + \
              [(d.name, "skill", d) for d in SKILL_DIRS]
    for name, kind, definition in entries:
        pattern = re.compile(rf"(?<![\w-]){re.escape(name)}(?![\w-])")
        if not any(pattern.search(text) for doc, text in pool.items() if doc != definition):
            fail(rel(definition), f"{kind} file is not referenced by any other harness doc")


def git_ignores(path):
    # --no-index: ask about the ignore *rules*, not about whether the path is
    # already tracked (a tracked path is never reported as ignored).
    proc = subprocess.run(["git", "check-ignore", "--no-index", "-q", path], cwd=ROOT,
                          stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    if proc.returncode == 0:
        return True
    if proc.returncode == 1:
        return False
    raise RuntimeError(f"git check-ignore {path} failed: {proc.stderr.strip()}")


def check_gitignore():
    for path in ("AGENTS.md", ".agents/shared/run.md", ".agents/prompts/operator-dev.md"):
        if git_ignores(path):
            fail(".gitignore", f"harness file '{path}' is ignored; it must stay committed")
    for path in (".agents/workspace/example-20260101/handoff.md",
                 ".agents/history/20260101/summary.md"):
        if not git_ignores(path):
            fail(".gitignore", f"'{path}' is not ignored; workspace and history must stay local")

    tracked = subprocess.run(
        ["git", "ls-files", "--", ".agents/workspace/", ".agents/history/"],
        cwd=ROOT, check=True, capture_output=True, text=True,
    ).stdout.splitlines()
    if tracked:
        fail(".gitignore", "local workspace/history files are tracked: " + ", ".join(tracked))


def main():
    checks = [
        ("H1 AGENTS.md/CLAUDE.md", check_agents_imported),
        ("H2 workflow prompts", check_prompts),
        ("H3 run-dir prefixes", check_prefixes),
        ("H4 artifact names", check_artifacts),
        ("H5 references", check_references),
        ("H6 .gitignore", check_gitignore),
    ]
    for name, check in checks:
        try:
            check()
        except (OSError, RuntimeError) as error:
            fail(name, f"check could not run: {error}")

    if violations:
        print("agent harness check failed:", file=sys.stderr)
        for violation in violations:
            print(f"  {violation}", file=sys.stderr)
        return 1

    print(f"agent harness consistent: {len(checks)} checks over "
          f"{len(PROMPTS)} prompts, {len(ROLE_FILES)} roles, {len(SKILL_DIRS)} skills")
    return 0


if __name__ == "__main__":
    sys.exit(main())
