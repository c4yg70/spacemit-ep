#!/usr/bin/env python3
"""Report TODO/FIXME/HACK markers in first-party C++ sources.

Purpose: an untracked TODO is an escape hatch. It records "the right thing was
not done" without recording what the right thing is, who owns it, or when it
expires -- and the next agent reading the file inherits the exception without
inheriting the intent. This script finds them so a human can decide.

It does NOT fail the build. A marker that names a concrete follow-up ("add PRelu
back after the unified prelu integration test") is legitimate engineering notes;
only the reviewer can tell those apart from noise. Failing on all 175 would
force a mass delete that destroys the 156 that carry real information.

Usage:
  python3 scripts/check_comments.py             # summary table
  python3 scripts/check_comments.py --list      # every marker, file:line
  python3 scripts/check_comments.py --vague     # only markers with no content
  python3 scripts/check_comments.py --fail-vague  # exit 1 if any vague marker

Scope: src/, include/, tools/. Excludes thirdparty/ and the paddle-derived tree
by default (see --include-paddle), because most markers there are inherited
upstream attribution that this project cannot unilaterally delete.
"""

from __future__ import annotations

import argparse
import collections
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOURCE_ROOTS = ("src", "include", "tools")
SOURCE_SUFFIXES = (".h", ".cc", ".hpp", ".cpp")
MARKER_RE = re.compile(r"\b(TODO|FIXME|HACK|XXX)\b", re.IGNORECASE)

# A marker body is "vague" when it names no work at all -- "TODO: AI",
# "TODO Remove this", "TODO ：". Length alone cannot decide this: five Chinese
# characters ("用移位代替" = "use a shift instead") are fully actionable, while
# sixteen Latin characters ("TODO DEBUG INFO") are not. So the test is whether
# the body contains a verb-ish token or a concrete noun, counted per script.
MIN_WORDS = 2

# Latin bodies: words of 3+ characters that are not filler.
LATIN_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9_]{2,}")
CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")

# Only words that carry no referent at all belong here. Verbs like "use", "add",
# "fix" must NOT be filtered: "Use classof" is a complete instruction, and
# dropping its verb leaves one noun that then trips the threshold. An earlier
# revision filtered them and reported "TODO(zhangbopd): Use classof" as vague.
FILLER = {
    "the", "this", "that", "these", "those", "here", "there", "with", "from",
    "into", "onto", "when", "what", "why", "how", "some", "any", "all", "and",
    "but", "not", "todo", "fixme", "hack", "xxx", "etc", "info", "debug",
}

# Owner tags: TODO(name), TODO(@handle), TODO(component-name).
OWNER_RE = re.compile(r"^\s*(TODO|FIXME|HACK|XXX)\s*\(([^)]{1,40})\)\s*[:：]?\s*", re.IGNORECASE)
PLAIN_RE = re.compile(r"^\s*(TODO|FIXME|HACK|XXX)\s*[:：]?\s*", re.IGNORECASE)
COMMENT_PREFIX_RE = re.compile(r"^\s*(//+|\*+|/\*+)\s*")


def iter_sources(include_paddle: bool):
    for root in SOURCE_ROOTS:
        for dirpath, _dirnames, filenames in os.walk(os.path.join(ROOT, root)):
            rel_dir = os.path.relpath(dirpath, ROOT).replace(os.sep, "/")
            if "/thirdparty/" in f"/{rel_dir}/":
                continue
            if not include_paddle and rel_dir.startswith("src/paddle"):
                continue
            for name in filenames:
                if name.endswith(SOURCE_SUFFIXES):
                    yield os.path.join(dirpath, name)


def split_marker(line: str):
    """Return (owner, body) for a comment line, or None if it holds no marker."""
    text = COMMENT_PREFIX_RE.sub("", line).strip()
    if not MARKER_RE.search(text):
        return None
    match = OWNER_RE.match(text)
    if match:
        return match.group(2).strip(), text[match.end():].strip()
    match = PLAIN_RE.match(text)
    if match:
        return "", text[match.end():].strip()
    return "", text


def is_vague(body: str) -> bool:
    """True when the body names no work: no concrete noun or action survives.

    Script-aware on purpose. A Chinese body of four characters can be a complete
    instruction, so counting characters would delete real notes. Count words for
    Latin text, and CJK characters (which are roughly one morpheme each) for CJK.
    """
    text = re.sub(r"[\s\W_]+", " ", body).strip()
    if not text:
        return True

    cjk = len(CJK_CHAR_RE.findall(text))
    latin_words = [w for w in LATIN_WORD_RE.findall(text.lower()) if w not in FILLER]

    # One CJK morpheme carries about as much as one Latin word here.
    return (cjk + len(latin_words)) < MIN_WORDS


def collect(include_paddle: bool):
    markers = []
    for path in iter_sources(include_paddle):
        rel = os.path.relpath(path, ROOT).replace(os.sep, "/")
        try:
            with open(path, encoding="utf-8", errors="ignore") as handle:
                lines = handle.readlines()
        except OSError:
            continue
        for number, line in enumerate(lines, 1):
            parsed = split_marker(line)
            if parsed is None:
                continue
            owner, body = parsed
            markers.append(
                {
                    "file": rel,
                    "line": number,
                    "text": line.strip(),
                    "owner": owner,
                    "body": body,
                    # An owner tag is itself actionable: it names a person or
                    # component to ask. "TODO(zhangbopd): Use classof" is not
                    # vague even though its body is three words, so ownership
                    # overrides the body test.
                    "vague": is_vague(body) and not owner,
                }
            )
    return markers


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--list", action="store_true", help="print every marker as file:line")
    parser.add_argument("--vague", action="store_true", help="print only markers with no actionable body")
    parser.add_argument("--include-paddle", action="store_true",
                        help="also scan src/paddle (mostly inherited upstream markers)")
    parser.add_argument("--fail-vague", action="store_true",
                        help="exit 1 when a vague marker exists (for a ratchet, not a gate)")
    args = parser.parse_args()

    markers = collect(args.include_paddle)
    if not markers:
        print("no TODO/FIXME/HACK markers found")
        return 0

    vague = [m for m in markers if m["vague"]]
    owned = [m for m in markers if m["owner"]]

    if args.list or args.vague:
        shown = vague if args.vague else markers
        for m in shown:
            owner = f" [{m['owner']}]" if m["owner"] else ""
            print(f"{m['file']}:{m['line']}{owner}: {m['body'][:100]}")
        print(f"\n{len(shown)} shown / {len(markers)} total")
    else:
        by_dir = collections.Counter(m["file"].split("/")[1] if "/" in m["file"] else "root"
                                     for m in markers)
        print(f"TODO/FIXME/HACK markers: {len(markers)}"
              f"  (vague: {len(vague)}, owned: {len(owned)})")
        print(f"scope: {'src/ include/ tools/ (incl. paddle)' if args.include_paddle else 'src/ include/ tools/ (excl. paddle)'}\n")
        for name, count in by_dir.most_common():
            print(f"  {count:>5}  {name}")
        if vague:
            print(f"\n{len(vague)} marker(s) carry no actionable body -- these are the ones worth deleting:")
            for m in vague[:15]:
                print(f"  {m['file']}:{m['line']}: {m['text'][:90]}")
            if len(vague) > 15:
                print(f"  ... and {len(vague) - 15} more (run with --vague)")

    if args.fail_vague and vague:
        print(f"\nfail: {len(vague)} vague marker(s)", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
