"""Run the harness checker in disposable Git repositories and preview retention."""

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from datetime import date
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
CHECKER = Path("scripts/check_agent_harness.py")
PROMPT = ".agents/prompts/code-review.md"
ROLE = ".agents/agents/codebase-scout.md"
SKILL = ".agents/skills/perf-guide/SKILL.md"
RUN = ".agents/shared/run.md"
DELEGATION = ".agents/shared/delegation.md"
RUN_DIR = ".agents/workspace/perf-<slug>-<yyyymmdd>/"
IGNORE = "/.agents/workspace/\n/.agents/history/\n"
WORKFLOW = f"""---
description: Investigate performance
argument-hint: "<scope>"
---
Read `{RUN}` and `{DELEGATION}`. Work in `{RUN_DIR}`.
Use `codebase-scout` and `{SKILL}`.
Write `<run-dir>/evidence/index.tsv` and `<run-dir>/handoff.md`.
"""
GUIDE = f"""---
name: perf-guide
description: Collect evidence
---
# `perf-guide`

See [artifacts](../../shared/run.md#artifacts) for `{RUN_DIR}`.
"""


class HarnessTests(unittest.TestCase):
    def setUp(self):
        workspace = ROOT / ".agents/workspace"
        workspace.mkdir(parents=True, exist_ok=True)
        tmp = tempfile.TemporaryDirectory(dir=workspace)
        self.addCleanup(tmp.cleanup)
        self.repo = Path(tmp.name)
        # A hook can export GIT_INDEX_FILE or GIT_DIR pointing at the real checkout.
        self.env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        self.env.update(GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1",
                        XDG_CONFIG_HOME=tmp.name)
        self.command("git", "init", "--quiet")
        (self.repo / CHECKER.parent).mkdir()
        shutil.copyfile(ROOT / CHECKER, self.repo / CHECKER)
        self.write(".gitignore", IGNORE)
        self.write("AGENTS.md", "## Rule 14 - Agent Workspace\n\n"
                   f"Prefix taken from the workflow (`perf`). See `{PROMPT}`.\n")
        self.write("CLAUDE.md", "@AGENTS.md\n")
        self.write(PROMPT, WORKFLOW)
        self.write(ROLE, "---\nname: codebase-scout\ndescription: Trace paths\ntools: read\n---\n")
        self.write(SKILL, GUIDE)
        self.write(DELEGATION, "Delegate read-only work.\n")
        self.write(RUN, f"""# Artifacts

Use `{RUN_DIR}`.

| 产物 | 编写者 | 内容 |
|---|---|---|
| `handoff.md` | owner | summary |
| `evidence/index.tsv` | owner | evidence |
| `experiments.tsv` | owner | experiments |
""")
        self.command("git", "add", ".")

    def write(self, name, content):
        path = self.repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")

    def command(self, *args, expected=0):
        result = subprocess.run(args, cwd=self.repo, env=self.env, text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        self.assertEqual(result.returncode, expected, result.stdout)
        self.assertNotIn("Traceback", result.stdout)
        return result.stdout

    def check(self, *errors):
        output = self.command(sys.executable, CHECKER, expected=1 if errors else 0)
        for error in errors:
            self.assertIn(error, output)

    def test_valid_workflow(self):
        self.check()

    def test_templates_and_fenced_examples_are_not_references(self):
        self.write(PROMPT, WORKFLOW + """
Use `.agents/agents/*.md`, `.agents/skills/<name>/SKILL.md` or `.agents/...`.

```md
`.agents/skills/example/SKILL.md` [example](../missing.md)
`.agents/workspace/fiction-<slug>-<yyyymmdd>/` `<run-dir>/example.md`
```
""")
        self.check()

    def test_claude_must_import_rules(self):
        self.write("CLAUDE.md", "Example: `@AGENTS.md`\n")
        self.check("CLAUDE.md")

    def test_prompt_requires_shared_docs_and_run_directory(self):
        for required in (RUN, DELEGATION, RUN_DIR):
            with self.subTest(required=required):
                self.write(PROMPT, WORKFLOW.replace(f"`{required}`", ""))
                self.check(PROMPT)

    def test_prefix_list_must_fit_the_cleanup_parsers_single_line(self):
        rules = (self.repo / "AGENTS.md").read_text()
        self.write("AGENTS.md", rules.replace("(`perf`)", "(\n`perf`)"))
        self.check("AGENTS.md")

    def test_example_table_is_not_the_registry(self):
        contents = (self.repo / RUN).read_text().replace("`experiments.tsv`", "`typo.tsv`")
        self.write(RUN, contents + "\n```md\n| `experiments.tsv` | owner | experiment |\n```\n")
        self.check(RUN, "experiments.tsv")

    def test_undeclared_prefix(self):
        self.write(PROMPT, WORKFLOW.replace("perf-<slug>", "unknown-<slug>"))
        self.check(PROMPT, "unknown")

    def test_artifacts_must_match_the_whole_table_entry(self):
        for correct, typo in (("evidence/index.tsv", "evidence/indx.tsv"),
                              ("evidence/index.tsv", "evidnce/index.tsv"),
                              ("handoff.md", "handof.md")):
            with self.subTest(typo=typo):
                self.write(PROMPT, WORKFLOW.replace(correct, typo))
                self.check(PROMPT, typo)

    def test_broken_skill_path(self):
        self.write(PROMPT, WORKFLOW + "Read `.agents/skills/missing/SKILL.md`.\n")
        self.check(PROMPT, ".agents/skills/missing/SKILL.md")

    def test_relative_link_resolves_from_its_document(self):
        self.write(SKILL, GUIDE.replace("run.md", "missing.md"))
        self.check(SKILL, "missing.md")

    def test_role_and_skill_need_external_references(self):
        for name, source in (("codebase-scout", ROLE), (SKILL, "perf-guide")):
            with self.subTest(name=name):
                self.write(PROMPT, WORKFLOW.replace(f"`{name}`", ""))
                self.check(source)

    def test_evidence_and_experiments_need_registry_entries(self):
        contents = (self.repo / RUN).read_text()
        for name in ("experiments.tsv", "evidence/index.tsv"):
            with self.subTest(name=name):
                self.write(PROMPT, WORKFLOW.replace("`<run-dir>/evidence/index.tsv`", ""))
                self.write(RUN, contents.replace(f"`{name}`", "`typo.tsv`"))
                self.check(RUN, name)

    def test_run_mapping_still_required_when_prompt_declares_prefix(self):
        self.write(RUN, (self.repo / RUN).read_text().replace(RUN_DIR, ""))
        self.check(RUN, "perf")

    def test_empty_links_are_not_fragment_references(self):
        self.write(PROMPT, WORKFLOW + "See [guide]().\n")
        self.check(PROMPT, "empty")

    def test_domain_skill_cannot_restart_a_prompt(self):
        self.write(SKILL, GUIDE + "Run [review](../../prompts/code-review.md).\n")
        self.check(SKILL, PROMPT)

    def test_principles_need_a_real_loading_trigger(self):
        name = ".agents/principles/orphan.md"
        self.write(name, "Use for algorithm selection.\n")
        self.check(name)
        rules = (self.repo / "AGENTS.md").read_text()
        self.write("AGENTS.md", rules + f"Before choosing an algorithm read `{name}`.\n")
        self.check()

    def test_circular_prompt_chain(self):
        self.write(PROMPT, WORKFLOW + "Continue with [other](other.md).\n")
        self.write(".agents/prompts/other.md", WORKFLOW + "Return to [review](code-review.md).\n")
        self.check(PROMPT, "other.md")

    def test_contributor_guide_points_to_retired_prompt(self):
        self.write("doc/operator_development_guide.md", "[old](../.agents/prompts/missing.md)\n")
        self.check("doc/operator_development_guide.md", "missing.md")

    def test_ignore_rules_keep_only_scratch_local(self):
        for directory in ("workspace", "history"):
            with self.subTest(directory=directory):
                self.write(".gitignore", IGNORE.replace(f"/.agents/{directory}/\n", ""))
                self.check(f".agents/{directory}/")
        self.write(".gitignore", IGNORE + f"/{PROMPT}\n")
        self.check(PROMPT)

    def test_experience_must_remain_shareable(self):
        self.write("doc/experience/kernel/sample.md", "---\ntype: Optimization\n---\n")
        self.write(".gitignore", IGNORE + "/doc/experience/\n")
        self.check("doc/experience/kernel/sample.md")

    def test_ignored_scratch_cannot_be_tracked(self):
        files = [f".agents/{directory}/local.md" for directory in ("workspace", "history")]
        for name in files:
            self.write(name, "local\n")
        self.command("git", "add", "--force", "--", *files)
        self.check(*files)

    def test_cleanup_previews_only_old_declared_runs(self):
        # Read Rule 14 from the checkout, but sweep only this disposable directory.
        root = self.repo / "workspace"
        prefixes = ("task", "opdev", "tile", "spk", "perf", "review", "tc-review")
        old = {f"{p}-old-20000101" for p in prefixes}
        kept = {f"{p}-kept-20000102" for p in prefixes}
        recent = {f"task-current-{date.today():%Y%m%d}"}
        skipped = {"task-legacy-20000101", "tasker-old-20000101", "unknown-old-20000101"}
        skipped.add("task-invalid-20000231")
        for name in old | kept | recent | skipped:
            path = root / name
            path.mkdir(parents=True)
            if name.startswith("task-") and not name.startswith("task-legacy-"):
                (path / "task.md").touch()
        output = self.command("bash", ROOT / "scripts/clean_agent_workspace.sh",
                              "--root", root, "--keep", "1")
        self.assertIn("dry run", output)
        ignored, _, selected = output.partition("would delete")
        for name in old | kept | recent | skipped:
            self.assertEqual(str(root / name) in ignored, name in skipped, output)
            self.assertEqual(str(root / name) in selected, name in old, output)
            self.assertTrue((root / name).is_dir())


if __name__ == "__main__":
    unittest.main()
