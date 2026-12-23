"""Exercise actual OCR selection and rule resolution without invoking an LLM."""

import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG = Path(".opencodereview/rule.json")
COMMON = ("AGENTS.md", "SECURITY.md", ".agents/prompts/code-review.md", ".agents/shared/risk.md",
          ".agents/shared/evidence.md", "base", "head", "中文", "L0", "[明确问题]", "[验证缺口]", "[设计建议]")
ROUTES = {
    "AGENTS.md": "check_agent_harness.py",
    "CLAUDE.md": "check_agent_harness.py",
    ".agents/skills/kernel-ext-dev/SKILL.md": "check_agent_harness.py",
    ".agents/prompts/performance.md": "check_agent_harness.py",
    ".opencodereview/rule.json": "check_agent_harness.py",
    "test/agent_workflow/test_agent_harness.py": "check_agent_harness.py",
    "doc/experience/kernel/rvv-fp16-widening.md": "Open Knowledge Format",
    "doc/experience/index.md": "Open Knowledge Format",
    "doc/okf-helper/references/INDEX.md": "OpenKernelFormat",
    "doc/spine_kernel_ext/ime2.md": "OpenKernelFormat",
    "src/spine_kernel_ext/README.md": "OpenKernelFormat",
    "src/paddle/docs/design.rst": "上游",
    "SECURITY.md": "保密",
    "README": "脱敏",
    "nested/INSTALL.txt": "脱敏",
    "src/spine_kernel_ext/src/rvv/spe_reduce.cc": "SEW/LMUL",
    "test/spine_kernel_ext/spe_kernel_ext_reduce_test.cc": "SEW/LMUL",
    "src/paddle/cinn/hlir/spe/eltwise.cc": "MakeSpeCall",
    "src/paddle/CMakeLists.txt": "上游",
    "src/backend/tile_compiler/spine_tile_compiler_capability.cc": "tile-compiler-architect",
    "test/optimizer/conv_matmul_specialization_test.cc": "tile-compiler-architect",
    "src/frontend/spacemit_op_manager.cc": "IsDefaultNodeSupported",
    "src/backend/default/impl/spine_compute_algorithm_dw.cc": "A→B→A",
    "test/backend/default/operator/convolution/conv_test.cc": "A→B→A",
    "test/benchmark/contrib_ops/yolo_decode_benchmark.cc": "performance-analysis",
    "test/e2e_models/run_e2e_tests.py": "epc_model_checker",
    "test/ci_test/tests/test_runner.py": "epc_model_checker",
    ".gitlab-ci.yml": "epc_model_checker",
    "src/utils/utils.h": "TODO",
    "CMakeLists.txt": "项目通用",
}


class PolicyTests(unittest.TestCase):
    def test_all_project_rules_carry_the_review_contract(self):
        rules = json.loads((ROOT / CONFIG).read_text(encoding="utf-8"))["rules"]
        self.assertEqual("**/*", rules[-1]["path"])
        self.assertEqual(len(rules), len({entry["path"] for entry in rules}))
        for entry in rules:
            with self.subTest(pattern=entry["path"]):
                self.assertIs(entry["merge_system_rule"], True)
                for item in COMMON:
                    self.assertIn(item, entry["rule"])


@unittest.skipUnless(shutil.which("ocr"), "requires OpenCodeReview CLI with delegate mode")
class OcrTests(unittest.TestCase):
    def setUp(self):
        workspace = ROOT / ".agents/workspace"
        workspace.mkdir(parents=True, exist_ok=True)
        tmp = tempfile.TemporaryDirectory(dir=workspace)
        self.addCleanup(tmp.cleanup)
        self.repo = Path(tmp.name) / "repo"
        self.repo.mkdir()
        self.env = {k: v for k, v in os.environ.items() if not k.startswith(("GIT_", "OCR_"))}
        self.env.update(HOME=tmp.name, XDG_CONFIG_HOME=tmp.name, GIT_CONFIG_NOSYSTEM="1")
        self.run_tool("git", "init", "--quiet")
        (self.repo / CONFIG.parent).mkdir()
        shutil.copyfile(ROOT / CONFIG, self.repo / CONFIG)

    def run_tool(self, *args):
        return subprocess.check_output(args, cwd=self.repo, env=self.env, text=True)

    def test_first_match_keeps_domain_checks_and_document_precedence(self):
        report = json.loads(self.run_tool("ocr", "delegate", "rule", "-f", "json", *ROUTES))
        resolved = {name: group for group in report["groups"] for name in group["files"]}
        for name, expected in ROUTES.items():
            with self.subTest(path=name):
                group = resolved[name]
                self.assertEqual("project", group["source"])
                self.assertIn(expected, group["rule"])
                if name.endswith((".cc", ".h")):
                    self.assertIn("TODO", group["rule"])
        self.assertEqual("**/*", resolved["CMakeLists.txt"]["pattern"])
        self.assertEqual(resolved["README"]["pattern"], resolved["src/spine_kernel_ext/README.md"]["pattern"])
        self.assertNotEqual(resolved["README"]["pattern"], resolved["AGENTS.md"]["pattern"])

    def test_preview_includes_review_inputs_but_never_scratch_or_device_access(self):
        excluded = {".agents/workspace/perf-x-20261217/task.md", ".agents/history/archive/report.md",
                    ".agents/skills/build-verify/SKILL.md", ".claude/local.md", ".dump/trace.md"}
        for name in set(ROUTES) | excluded:
            if name == CONFIG.as_posix():
                continue
            path = self.repo / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("Review selection fixture.\n", encoding="utf-8")
        self.run_tool("git", "add", ".")
        report = json.loads(self.run_tool("ocr", "delegate", "preview", "-f", "json"))
        selected = {item["path"] for item in report["reviewable_files"]}
        self.assertEqual(set(ROUTES), selected)
        skipped = {item["path"] for item in report["excluded_files"]}
        self.assertEqual(excluded, skipped)


if __name__ == "__main__":
    unittest.main()
