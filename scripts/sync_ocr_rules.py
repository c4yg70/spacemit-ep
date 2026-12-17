#!/usr/bin/env python3
"""Build OCR's first-match JSON from the EP review contract and domain notes."""

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OCR = ROOT / ".opencodereview"
OUTPUT = OCR / "rule.json"
REVIEW = ROOT / ".agents/prompts/code-review.md"
DOCS = [
    "**/*.md", "**/*.markdown", "**/*.mdx", "**/*.rst", "**/*.adoc", "**/*.asciidoc", "**/*.html", "**/*.htm",
    "**/doc/**", "**/docs/**",
    *(f"**/{stem}{suffix}" for stem in ("README", "CHANGELOG", "CONTRIBUTING", "INSTALL", "BUILD", "USAGE", "MIGRATION")
      for suffix in ("", ".txt")),
]
CPP_EXTENSIONS = "c,cc,cpp,cxx,h,hh,hpp,hxx,inl,h.in,hpp.in"
HARNESS = [
    "AGENTS.md", "CLAUDE.md", ".agents/**", ".opencodereview/**", ".pre-commit-config.yaml",
    "scripts/check_agent_*.py", "scripts/clean_agent_workspace.sh", "scripts/sync_ocr_rules.py",
    "test/agent_workflow/**", "doc/ocr_review.md", "doc/testing/agent_workflow.md",
]


def group(patterns):
    return "{" + ",".join(patterns) + "}"


# OCR takes only the first matching project rule. Documentation must win over source paths.
CODE = ("执行链", "性能与验证", "注释")
ROUTES = [
    (group(HARNESS), ("工作流", "文档")),
    ("doc/experience/**", ("经验", "文档")),
    (group(DOCS), ("文档",)),
    (group(["src/spine_kernel_ext/**", "test/spine_kernel_ext/**", "test/benchmark/spine_kernel_ext/**"]),
     ("内核", *CODE)),
    (group(["src/paddle/**", "src/backend/tile_compiler/**", "src/optimizer/**",
            "test/backend/tile_compiler/**", "test/benchmark/tile_compiler/**"]), ("上游", "编译器", *CODE)),
    (group(["src/frontend/**", "src/backend/default/**", "src/framework/**",
            "test/backend/default/**", "test/framework/**"]), ("Default", *CODE)),
    (group(["test/benchmark/**", "test/ci_test/**", "tools/**", ".gitlab-ci.yml", ".gitlab/**",
            "scripts/test_ep_ci.sh"]), ("测试工具", *CODE)),
    ("**/*.{" + CPP_EXTENSIONS + "}", CODE),
    ("**/*", ("通用路径",)),
]


def render():
    parts = re.split(r"^## (.+)$", (OCR / "criteria.md").read_text(encoding="utf-8"), flags=re.MULTILINE)
    sections = {name: body.strip() for name, body in zip(parts[1::2], parts[2::2])}
    common = ("通用", "权限")
    used = set(common).union(*(labels for _, labels in ROUTES))
    if len(sections) != len(parts[1::2]) or set(sections) != used or not all(sections.values()):
        raise ValueError("check duplicate, empty, missing or unused headings in .opencodereview/criteria.md")

    text = REVIEW.read_text(encoding="utf-8")
    findings = re.findall(r"^- \[.+?\] 文件:行号 → .+$", text, re.MULTILINE)
    if len(findings) != 3:
        raise ValueError("expected three finding formats in .agents/prompts/code-review.md")
    for ref in re.findall(r"\.agents/[\w/-]+\.md\b", parts[0] + "\n".join(sections.values()), flags=re.ASCII):
        if not (ROOT / ref).is_file():
            raise ValueError(f"missing harness reference {ref}")

    base = [sections["通用"], "\n".join(findings), sections["权限"]]
    rules = [
        {"path": pattern, "rule": "\n\n".join(base + [sections[k] for k in labels]), "merge_system_rule": True}
        for pattern, labels in ROUTES
    ]
    # include controls selection, independently of path-based prompt resolution.
    config = {
        "rules": rules,
        "include": [
            *(pattern for pattern in DOCS if not pattern.endswith("/**")),
            "test/**/*.{" + CPP_EXTENSIONS + ",py}", "**/CMakeLists.txt", "**/*.cmake",
            ".opencodereview/rule.json", ".pre-commit-config.yaml", ".gitlab-ci.yml", ".gitlab/**/*.{yml,yaml}",
        ],
        "exclude": [
            ".agents/workspace/**", ".agents/history/**", ".agents/ci-test/**", ".claude/**", ".dump/**",
            ".agents/skills/build-verify/SKILL.md",
        ],
    }
    return json.dumps(config, ensure_ascii=False, indent=4) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="regenerate .opencodereview/rule.json")
    args = parser.parse_args()
    try:
        content = render()
        if args.write:
            OUTPUT.write_text(content, encoding="utf-8")
        elif not OUTPUT.is_file() or OUTPUT.read_text(encoding="utf-8") != content:
            raise ValueError("stale .opencodereview/rule.json, run python3 scripts/sync_ocr_rules.py --write")
    except (OSError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1
    print(f"OCR rules in sync ({len(ROUTES)} routes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
