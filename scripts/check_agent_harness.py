#!/usr/bin/env python3
"""Validate EP workflow entry points, references and workspace boundaries."""

import re
import subprocess
import sys
from graphlib import CycleError, TopologicalSorter
from pathlib import Path
from urllib.parse import unquote, urlsplit

import yaml
from markdown_it import MarkdownIt

ROOT = Path(__file__).resolve().parents[1]
HARNESS = ROOT / ".agents"
RULES = ROOT / "AGENTS.md"
IMPORT = ROOT / "CLAUDE.md"
RUN = HARNESS / "shared/run.md"
DELEGATION = HARNESS / "shared/delegation.md"
ROLES = HARNESS / "agents"
PROMPTS = HARNESS / "prompts"
SKILLS = HARNESS / "skills"
MARKDOWN = MarkdownIt().enable("table")
RUN_DIR = re.compile(r"\.agents/workspace/([a-z][a-z-]*)-<slug>-<yyyymmdd>/?")
PREFIXES = re.compile(r"taken from the workflow \(([^)\n]*)\)")
ARTIFACT = re.compile(r"<run-dir>/([a-zA-Z0-9_./-]+)")


def relative(path):
    return path.relative_to(ROOT).as_posix()


def references(body):
    """Only inspect inline Markdown. Fenced examples are not declarations."""
    for token in MARKDOWN.parse(body):
        if token.type == "inline":
            for child in token.children:
                if child.type == "code_inline":
                    yield "code", child.content
                elif child.type == "link_open":
                    yield "link", child.attrGet("href")


def read_entry(path, errors):
    text = path.read_text(encoding="utf-8")
    if path.parent not in (PROMPTS, ROLES) and path.name != "SKILL.md":
        return text
    lines = text.splitlines()
    try:
        if not lines or lines[0] != "---":
            raise ValueError("missing frontmatter")
        end = lines.index("---", 1)
        fields = yaml.safe_load("\n".join(lines[1:end]))
        if not isinstance(fields, dict) or not str(fields.get("description") or "").strip():
            raise ValueError("missing description")
        if path.parent != PROMPTS:
            name = path.stem if path.parent == ROLES else path.parent.name
            if fields.get("name") != name:
                raise ValueError(f"expected name {name!r}")
        return "\n".join(lines[end + 1:])
    except (ValueError, yaml.YAMLError) as error:
        errors.append(f"{relative(path)}: invalid frontmatter: {error}")
        return ""


def check_links(path, refs, errors, *, external=False):
    """Project paths in code spans start at the repo, links at the document."""
    for kind, value in refs:
        if kind == "code":
            if not value.startswith(".agents/") or any(m in value for m in ("<", ">", "*", "...")):
                continue
            if value in (".agents/workspace/", ".agents/history/"):
                continue
            dest = ROOT / value
        else:
            if not value:
                errors.append(f"{relative(path)}: empty link destination")
                continue
            link = urlsplit(value)
            if link.scheme or link.netloc or not link.path:
                continue
            dest = path.parent / unquote(link.path)
        dest = dest.resolve()
        if external and HARNESS not in dest.parents:
            continue
        if ROOT not in dest.parents or not dest.exists():
            errors.append(f"{relative(path)}: unresolved reference {value!r}")
        else:
            yield dest


def check_workflows(docs, refs, errors):
    # Read the same single-line declaration as clean_agent_workspace.sh.
    declarations = PREFIXES.findall(docs[RULES])
    declared = set(re.findall(r"`([a-z][a-z-]*)`", declarations[0])) if len(declarations) == 1 else set()
    if not declared:
        errors.append("AGENTS.md: expected one Rule 14 workflow prefix list")
    artifacts = set()
    first_cell = False
    for token in MARKDOWN.parse(docs[RUN]):
        if token.type == "tr_open":
            first_cell = True
        elif token.type == "inline" and first_cell:
            if len(token.children) == 1 and token.children[0].type == "code_inline":
                artifacts.add(token.children[0].content)
            first_cell = False
    for required in ("evidence/index.tsv", "experiments.tsv"):
        if required not in artifacts:
            errors.append(f"{relative(RUN)}: missing artifact {required}")
    for path, entries in refs.items():
        tokens = [value for kind, value in entries if kind == "code"]
        prefixes = {match[1] for token in tokens if (match := RUN_DIR.fullmatch(token))}
        if path.parent == PROMPTS:
            for shared in (RUN, DELEGATION):
                if relative(shared) not in tokens:
                    errors.append(f"{relative(path)}: missing {relative(shared)}")
            if not prefixes:
                errors.append(f"{relative(path)}: missing run directory declaration")
        for prefix in sorted(prefixes - declared):
            errors.append(f"{relative(path)}: undeclared run prefix {prefix}")
        if path == RUN:
            for prefix in sorted(declared - prefixes):
                errors.append(f"{relative(RUN)}: missing directory for prefix {prefix}")
        for token in tokens:
            match = ARTIFACT.fullmatch(token)
            if match and match[1] not in artifacts:
                errors.append(f"{relative(path)}: {token!r} missing from {relative(RUN)}")


def check_reachability(refs, errors):
    # A self-reference or an isolated group of mutually linked skills is not a route.
    names = {p.stem: p for p in refs if p.parent == ROLES}
    for directory in SKILLS.iterdir():
        if directory.is_dir() and not directory.name.startswith("."):
            entry = directory / "SKILL.md"
            if entry not in refs:
                errors.append(f"{relative(entry)}: missing skill entry")
            names[directory.name] = entry

    edges = {}
    for path, entries in refs.items():
        targets = set(check_links(path, entries, errors))
        targets.update(names[t] for kind, t in entries if kind == "code" and t in names)
        if path.is_relative_to(SKILLS):
            for prompt in sorted(t for t in targets if t.parent == PROMPTS):
                errors.append(f"{relative(path)}: move routing to AGENTS.md instead of calling {relative(prompt)}")
        edges[path] = targets
    # Only prompt-to-prompt transitions can recursively start a playbook.
    prompts = {p: [t for t in targets if t.parent == PROMPTS]
               for p, targets in edges.items() if p.parent == PROMPTS}
    try:
        TopologicalSorter(prompts).prepare()
    except CycleError as error:
        errors.append("circular prompts: " + " -> ".join(relative(p) for p in error.args[1]))

    pending = [RULES]
    reached = set()
    while pending:
        page = pending.pop()
        if page not in reached:
            reached.add(page)
            pending.extend(edges.get(page, ()))
    for path in sorted(refs):
        is_entry = path.parent in (ROLES, PROMPTS, HARNESS / "principles") or path.name == "SKILL.md"
        if is_entry and path not in reached:
            errors.append(f"{relative(path)}: no route from AGENTS.md")

    # A project guide may refer to a prompt, but cannot make an orphan role reachable.
    for path in sorted((ROOT / "doc").rglob("*.md")):
        body = path.read_text(encoding="utf-8")
        if ".agents/" in body:
            list(check_links(path, references(body), errors, external=True))


def check_gitignore(paths, errors):
    scratch = [".agents/workspace/example-20260101/handoff.md", ".agents/history/example/summary.md"]
    tracked = [relative(path) for path in paths]
    proc = subprocess.run(["git", "check-ignore", "--no-index", "--stdin"], cwd=ROOT,
                          input="\n".join(tracked + scratch) + "\n", text=True, capture_output=True)
    if proc.returncode not in (0, 1):
        raise RuntimeError(proc.stderr.strip())
    ignored = set(proc.stdout.splitlines())
    for name in sorted(ignored.intersection(tracked)):
        errors.append(f"{name}: harness files must not be ignored")
    for name in sorted(set(scratch) - ignored):
        errors.append(f"{name}: must be ignored")
    local = subprocess.check_output(["git", "ls-files", "--", ".agents/workspace/", ".agents/history/"],
                                    cwd=ROOT, text=True)
    for name in local.splitlines():
        errors.append(f"{name}: local agent data must not be tracked")


def main():
    paths = {RULES, IMPORT, RUN, DELEGATION}
    for directory in ("prompts", "agents", "shared", "principles", "skills"):
        paths.update((HARNESS / directory).rglob("*.md"))
    errors = []
    try:
        docs = {p: read_entry(p, errors) for p in sorted(paths)}
        if "@AGENTS.md" not in docs[IMPORT].splitlines():
            errors.append("CLAUDE.md: missing @AGENTS.md import")
        refs = {path: list(references(text)) for path, text in docs.items()}
        check_workflows(docs, refs, errors)
        check_reachability(refs, errors)
        check_gitignore(paths.union((ROOT / "doc/experience").rglob("*.md")), errors)
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as error:
        errors.append(str(error))
    if errors:
        for message in errors:
            print(f"agent harness: {message}", file=sys.stderr)
        return 1
    print(f"Agent harness consistent: {len(paths)} documents checked")
    return 0


if __name__ == "__main__":
    sys.exit(main())
