"""Exercise OKF compatibility and EP maintenance rules on disposable bundles."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CHECKER = ROOT / "scripts/check_agent_experience.py"
VERSION = '---\nokf_version: "0.2"\n---\n'
INDEX = "# Topics\n* [Kernel](kernel/) - Arithmetic.\n"
ENTRY = "* [Wide add](add.md) - Check the assembly.\n"
TOPIC = "# Arithmetic\n" + ENTRY
LOG = "# Changes\n## 2026-12-17\n* Added [addition](kernel/add.md).\n"
NOTE = """---
type: New Topic
title: Wide add
description: Check the assembly.
extension: {level: 2}
sources:
  - {id: asm, resource: compiler output}
  - {resource: all tests}
---
Compare these instructions.[^asm] Check the target again.[^asm]

[^asm]: Disassembly
"""


class ExperienceTests(unittest.TestCase):
    def setUp(self):
        workspace = ROOT / ".agents/workspace"
        workspace.mkdir(parents=True, exist_ok=True)
        tmp = tempfile.TemporaryDirectory(dir=workspace)
        self.addCleanup(tmp.cleanup)
        self.bundle = Path(tmp.name)
        self.write("index.md", VERSION + INDEX)
        self.write("log.md", LOG)
        self.write("kernel/index.md", TOPIC)
        self.write("kernel/add.md", NOTE)

    def write(self, name, content):
        path = self.bundle / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")

    def check(self, *errors, format_only=False):
        cmd = [sys.executable, CHECKER, self.bundle]
        if format_only:
            cmd.append("--format-only")
        result = subprocess.run(cmd, text=True, capture_output=True)
        output = result.stderr + result.stdout
        self.assertEqual(result.returncode, 1 if errors else 0, output)
        self.assertNotIn("Traceback", output)
        for error in errors:
            self.assertIn(error, output)

    def test_relative_and_bundle_root_links_without_following_examples(self):
        self.write("kernel/add.md", NOTE + """
[Home](/index.md#topics) [Log](../log.md) [URL](https://example.org/)
`[^unused]` and `[old](missing.md)`

```markdown
[^unused]
[^unused]: Example
[old](missing.md)
```
""")
        self.check()

    def test_minimal_concept_and_optional_fields_keep_working(self):
        self.write("kernel/add.md", "---\ntype: Unknown\n---\n")
        self.check()
        event = "{by: human:user, at: 2025-01-01T00:00:00Z}"
        for verified in (event, f"[{event}]"):
            with self.subTest(verified=verified):
                fields = (f"status: draft\ngenerated: {event}\nverified: {verified}\n"
                          "stale_after: '2025-02-01T00:00:00+08:00'")
                self.write("kernel/add.md", NOTE.replace("sources:", fields + "\nsources:"))
                self.check()

    def test_guides_and_templates_are_concepts(self):
        self.write("README.md", "# Missing header\n")
        self.write("TEMPLATE.md", "---\ntype: [invalid\n---\n")
        self.check("[OKF]", "README.md", "TEMPLATE.md", "frontmatter", format_only=True)

    def test_type_must_be_a_nonempty_string(self):
        for data in ("- scalar", "title: Add", "type: ' '", "type: 1"):
            with self.subTest(data=data):
                self.write("kernel/add.md", f"---\n{data}\n---\n")
                self.check("[OKF]", "kernel/add.md", format_only=True)

    def test_only_root_index_may_declare_version(self):
        self.write("index.md", INDEX)
        self.check(format_only=True)
        self.check("[EP]", "okf_version")
        self.write("index.md", VERSION.replace('"0.2"', "0.2") + INDEX)
        self.write("kernel/index.md", VERSION + TOPIC)
        self.write("log.md", VERSION + LOG)
        self.check("[OKF]", "okf_version", "kernel/index.md", "log.md", format_only=True)

    def test_log_groups_use_real_dates_newest_first(self):
        for date in ("2026-02-30", "2026-1-1", "2026-12-18"):
            with self.subTest(date=date):
                self.write("log.md", LOG + f"## {date}\n* Revised.\n")
                self.check("[OKF]", "log.md", format_only=True)

    def test_index_and_log_structure(self):
        self.write("kernel/index.md", "# Section\n* No link here.\n")
        self.write("kernel/log.md", "# No date groups\n")
        self.check("[OKF]", "kernel/index.md", "kernel/log.md", format_only=True)

    def test_no_index_or_log_is_an_ep_maintenance_error(self):
        for name in ("index.md", "kernel/index.md", "log.md"):
            (self.bundle / name).unlink()
        self.check(format_only=True)
        self.check("[EP]", "index.md", "kernel/index.md", "log.md")

    def test_unwritten_concepts_only_fail_in_managed_bundle(self):
        self.write("kernel/add.md", NOTE + "\nSee [planned](./future.md).\n")
        self.write("log.md", LOG.replace("add.md", "old.md"))
        self.check(format_only=True)
        self.check("[EP]", "future.md", "old.md")

    def test_index_covers_each_concept_and_folder_once(self):
        self.write("index.md", VERSION + INDEX.replace("kernel/", "kernels/"))
        self.write("kernel/index.md", TOPIC + ENTRY.replace("add.md", "./add.md"))
        self.write("kernel/sub.md", "---\ntype: Reference\n---\n")
        self.check("[EP]", "kernels/", "kernel/index.md", "duplicate", "sub.md")

    def test_index_metadata_matches_concept(self):
        for field, text in (("title", "Wide add"), ("description", "Check the assembly.")):
            with self.subTest(field=field):
                self.write("kernel/add.md", NOTE.replace(text, "Changed"))
                self.check("[EP]", "kernel/index.md", "add.md", field)

    def test_sources_have_resources_and_unique_ids(self):
        for old, new, error in (("resource: compiler output", "title: no resource", "resource"),
                                ("resource: all tests", "id: asm, resource: all", "duplicate")):
            with self.subTest(error=error):
                self.write("kernel/add.md", NOTE.replace(old, new))
                self.check("kernel/add.md", error)

    def test_actual_footnotes_need_claim_definition_and_source(self):
        for old, new, error in (("id: asm", "id: stale", "source"),
                                ("[^asm]: Disassembly", "", "definition"),
                                ("[^asm]:", "[^asm]: First\n[^asm]:", "duplicate"),
                                (".[^asm]", ".", "unused")):
            with self.subTest(error=error):
                self.write("kernel/add.md", NOTE.replace(old, new))
                self.check("kernel/add.md", error, "asm")

    def test_generation_and_expiry_reject_incomplete_events_and_naive_times(self):
        for field in ("generated: {at: 2025-01-01T00:00:00Z}", "generated: {by: human:alice}",
                      "generated: {by: human:alice, at: 2025-01-01T00:00:00}",
                      "stale_after: '2026-01-01T00:00:00'"):
            with self.subTest(field=field):
                self.write("kernel/add.md", NOTE.replace("sources:", field + "\nsources:"))
                self.check("[EP]", "kernel/add.md", field.split(":")[0])

    def test_deeper_directories_cover_immediate_children_only(self):
        self.write("kernel/index.md", TOPIC + "* [RVV](rvv/) - Variants.\n")
        self.write("kernel/rvv/index.md", TOPIC)
        self.write("kernel/rvv/add.md", NOTE)
        self.check()
        self.write("kernel/index.md", TOPIC)
        self.check("[EP]", "kernel/index.md", "rvv")

    def test_invalid_explicit_source_paths_and_empty_actor_ids(self):
        for meta, error in (("resource: /missing.md", "missing.md"),
                            ("resource: missing.md", "missing.md"),
                            ("resource: references/gone.txt", "gone.txt"),
                            ("resource: ../gone.md", "gone.md")):
            with self.subTest(meta=meta):
                self.write("kernel/add.md", NOTE.replace("resource: compiler output", meta))
                self.check("kernel/add.md", error)
        for actor in ("human:", "process:", "bot/"):
            with self.subTest(actor=actor):
                event = f"verified: {{by: '{actor}', at: 2026-12-17T12:00:00Z}}"
                self.write("kernel/add.md", NOTE.replace("sources:", event + "\nsources:"))
                self.check("kernel/add.md", "verified")

    def test_verification_event_requires_actor_and_offset_time(self):
        for event in ("{at: 2025-01-01T00:00:00Z}", "{by: process:test, at: 2025-01-01T00:00:00}"):
            with self.subTest(event=event):
                self.write("kernel/add.md", NOTE.replace("sources:", f"verified: {event}\nsources:"))
                self.check("kernel/add.md", "verified")


if __name__ == "__main__":
    unittest.main()
