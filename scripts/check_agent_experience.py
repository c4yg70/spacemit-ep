#!/usr/bin/env python3
"""Check OKF v0.2 structure and EP's managed experience bundle.

--format-only skips local link, index coverage and editorial metadata checks.
This read-only check cannot establish whether a claim is true or still applies.
"""

import argparse
import re
import sys
from datetime import date, datetime
from pathlib import Path
from urllib.parse import unquote, urlsplit

import yaml
from markdown_it import MarkdownIt

DEFAULT = Path(__file__).resolve().parents[1] / "doc/experience"
MARKDOWN = MarkdownIt().enable("table")
RESERVED = ("index.md", "log.md")
VERSION = {"okf_version": "0.2"}
FOOTNOTE = re.compile(r"\[\^([^\s\]]+)\]")


def nonempty(value):
    return isinstance(value, str) and bool(value.strip())


def read_page(root, path):
    lines = path.read_text(encoding="utf-8").splitlines()
    fields = {}
    if lines[:1] == ["---"]:
        try:
            end = lines.index("---", 1)
            fields = yaml.safe_load("\n".join(lines[1:end]))
        except (ValueError, yaml.YAMLError) as error:
            raise ValueError(f"invalid YAML frontmatter: {error}") from error
        lines = lines[end + 1:]
        if path.name in RESERVED:
            if path != root / "index.md" or fields != VERSION:
                raise ValueError('only root index.md may carry okf_version: "0.2"')
        elif not isinstance(fields, dict) or not nonempty(fields.get("type")):
            raise ValueError("frontmatter needs a non-empty string type")
    elif path.name not in RESERVED:
        raise ValueError("missing YAML frontmatter")

    # Keep single-word footnotes out of CommonMark's link reference table.
    body = re.sub(r"(?m)^([ \t]*\[\^[^\s\]]+\]):", r"\1\\:", "\n".join(lines))
    return fields, MARKDOWN.parse(body)


def listing(path, tokens):
    """Read grouped index links or check a log's dated groups."""
    entries = []
    log = path.name == "log.md"
    previous = None
    heading = False
    has_item = False
    for i, token in enumerate(tokens):
        if token.type == "heading_open" and token.level == 0:
            if heading and not has_item:
                raise ValueError("empty section")
            if log and token.tag == "h1" and not previous:
                continue
            if log:
                label = tokens[i + 1].content
                if token.markup != "##" or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", label):
                    raise ValueError("expected ## YYYY-MM-DD")
                current = date.fromisoformat(label)
                if previous and current >= previous:
                    raise ValueError("log dates must be newest first")
                previous = current
            heading, has_item = True, False
        elif token.type == "list_item_open":
            if not heading or token.level != 1:
                raise ValueError("expected a flat list under a heading")
            has_item = True
            if not log:
                row = tokens[i + 2]
                match = re.fullmatch(r"\[(.+?)\]\(.+?\)(?:\s+-\s+(.+))?", row.content)
                if not match or not row.children or row.children[0].type != "link_open":
                    raise ValueError("expected * [Title](path) - description")
                entries.append((row.children[0].attrGet("href"), *match.groups()))
    if not has_item:
        raise ValueError("missing section or list items")
    return entries


def check_metadata(root, path, fields, tokens):
    sources = fields.get("sources", [])
    if not isinstance(sources, list):
        raise ValueError("sources must be a list")
    ids = set()
    for source in sources:
        if not isinstance(source, dict) or not nonempty(source.get("resource")):
            raise ValueError("each source needs a resource")
        # A resource may also be a descriptive scope, not a path.
        resource = source["resource"]
        if resource.startswith(("/", "./", "../", "references/")) or re.fullmatch(r"\S+\.md(?:#\S*)?", resource):
            target = destination(root, path, resource)
            if target and not target.exists():
                raise ValueError(f"missing source {resource!r}")
        if "id" in source:
            label = source["id"]
            if not nonempty(label) or label in ids:
                raise ValueError(f"empty or duplicate source id {label!r}")
            ids.add(label)

    claims, definitions = set(), set()
    for token in tokens:
        for child in token.children or []:
            if child.type != "text":
                continue
            for match in FOOTNOTE.finditer(child.content):
                label = match[1]
                if match.start() == 0 and child.content[match.end():].startswith(":"):
                    if label in definitions:
                        raise ValueError(f"duplicate footnote definition {label!r}")
                    definitions.add(label)
                else:
                    claims.add(label)
    for labels, problem in ((claims - ids, "missing source id"),
                            (claims - definitions, "missing definition"),
                            (definitions - claims, "unused definition")):
        if labels:
            raise ValueError(f"{problem}: {', '.join(sorted(labels))}")

    if "generated" in fields:
        check_event("generated", fields["generated"])
    events = fields.get("verified", [])
    if isinstance(events, dict):
        events = [events]
    if not isinstance(events, list):
        raise ValueError("verified must be an event or list")
    for event in events:
        check_event("verified", event)
    if "stale_after" in fields:
        check_time("stale_after", fields["stale_after"])


def check_event(name, event):
    if not isinstance(event, dict) or not nonempty(event.get("by")):
        raise ValueError(f"{name}.by must identify an actor")
    actor = event["by"].strip()
    if not re.fullmatch(r"(?:human:|process:)\S+|[^/\s]+/\S+", actor):
        raise ValueError(f"{name}.by requires human:<id>, process:<id> or producer/version")
    check_time(f"{name}.at", event.get("at"))


def check_time(name, stamp):
    try:
        parsed = datetime.fromisoformat(str(stamp).replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            raise ValueError
    except ValueError as error:
        raise ValueError(f"{name} needs an ISO 8601 time with UTC offset") from error


def destination(root, path, href):
    url = urlsplit(href)
    if url.scheme or url.netloc or not url.path:
        return None
    base = root if url.path.startswith("/") else path.parent
    return (base / unquote(url.path).lstrip("/")).resolve()


def check_ep(root, pages, indexes, errors):
    """Each managed index lists its immediate subdirectories and concepts once."""
    folders = {root}
    concepts = set()
    for path, (fields, tokens) in pages.items():
        folders.update(p for p in path.parents if p.is_relative_to(root))
        if path.name not in RESERVED:
            concepts.add(path)
            try:
                check_metadata(root, path, fields, tokens)
            except ValueError as error:
                errors.append(f"[EP] {path.relative_to(root)}: {error}")
        for token in tokens:
            for child in token.children or []:
                if child.type == "link_open":
                    href = child.attrGet("href")
                    target = destination(root, path, href)
                    if target and not target.exists():
                        errors.append(f"[EP] {path.relative_to(root)}: broken link {href!r}")

    if root / "log.md" not in pages:
        errors.append("[EP] missing log.md")
    for folder in sorted(folders):
        index = folder / "index.md"
        prefix = f"[EP] {index.relative_to(root)}"
        if index not in indexes:
            errors.append(f"{prefix}: missing managed index")
            continue
        if folder == root and pages[index][0] != VERSION:
            errors.append(f'{prefix}: expected okf_version: "0.2"')
        expected = {p for p in concepts | folders if p.parent == folder}
        seen = set()
        for href, title, description in indexes[index]:
            target = destination(root, index, href)
            if target and target.name == "index.md":
                target = target.parent
            if target not in expected:
                errors.append(f"{prefix}: unexpected entry {href!r}")
            elif target in seen:
                errors.append(f"{prefix}: duplicate entry {href!r}")
            elif target in concepts:
                fields = pages[target][0]
                for key, value in (("title", title), ("description", description)):
                    if key in fields and fields[key] != value:
                        errors.append(f"{prefix}: {href!r} differs from {key} {fields[key]!r}")
            seen.add(target)
        for omitted in sorted(expected - seen):
            errors.append(f"{prefix}: missing entry {omitted.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", nargs="?", type=Path, default=DEFAULT)
    parser.add_argument("--format-only", action="store_true", help="skip EP maintenance checks")
    args = parser.parse_args()
    root = args.bundle.resolve()
    if not root.is_dir():
        parser.error(f"missing bundle {root}")
    errors, pages, indexes = [], {}, {}
    for path in sorted(root.rglob("*.md")):
        try:
            fields, tokens = read_page(root, path)
            if path.name in RESERVED:
                entries = listing(path, tokens)
                if path.name == "index.md":
                    indexes[path] = entries
            pages[path] = fields, tokens
        except (OSError, ValueError) as error:
            errors.append(f"[OKF] {path.relative_to(root)}: {error}")
    if not args.format_only and not errors:
        check_ep(root, pages, indexes, errors)
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    print(f"Experience structure checked ({len(pages)} documents).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
