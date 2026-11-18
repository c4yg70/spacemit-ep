"""Cleanup must preserve the report and never hide an incomplete workspace."""

import json

import pytest

from common.cleanup import cleanup_workspaces, main
from common.report import write_json


def workspace(tmp_path):
    return {
        "run_id": "ci-owned", "errors": [], "workspaces": {
            "k3": {"host": "root@board", "work_root": str(tmp_path / "work"),
                   "run_id": "ci-owned-k3", "nfs_map": None, "ssh_config": None,
                   "password_env": "BOARD_PASSWORD", "known_hosts": None,
                   "status": "pending"},
        },
    }


def test_cleanup_retry_does_not_reconnect_to_an_already_removed_workspace(tmp_path):
    run = workspace(tmp_path)

    class Device:
        work_dir = str(tmp_path / "work" / "ci-owned-k3")
        calls = 0

        def cleanup(self, shared_dir, shared_root):
            self.calls += 1

    device = Device()
    cleanup_workspaces(run, {"k3": device})
    cleanup_workspaces(run)

    assert device.calls == 1
    assert run["workspaces"]["k3"]["status"] == "removed"
    assert run["errors"] == []


def test_unconfirmed_cleanup_is_a_run_error_and_remains_retryable(tmp_path):
    run = workspace(tmp_path)

    class Device:
        def cleanup(self, shared_dir, shared_root):
            raise OSError("SSH unavailable; workspace retained")

    cleanup_workspaces(run, {"k3": Device()})

    assert run["workspaces"]["k3"]["status"] == "error"
    assert run["errors"] == [{"stage": "cleanup", "target": "k3",
                              "message": "SSH unavailable; workspace retained"}]


def test_cleanup_rejects_workspace_belonging_to_a_different_run(tmp_path):
    run = workspace(tmp_path)
    run["workspaces"]["k3"]["run_id"] = "another-run-k3"
    cleanup_workspaces(run)
    assert run["workspaces"]["k3"]["status"] == "error"
    assert "identity" in run["errors"][0]["message"]


@pytest.mark.parametrize("workspaces", [[], {"k3": None}])
def test_malformed_cleanup_metadata_cannot_hide_a_cleanup_error(tmp_path, workspaces):
    run = {"errors": [], "workspaces": workspaces}
    write_json(tmp_path / "run.json", run)
    write_json(tmp_path / "plan.json", {"cases": [{"case_key": "model__accuracy__k3",
               "status": "SKIP", "message": "Not selected for execution"}]})

    assert main(["--output-dir", str(tmp_path)]) == 2
    result = json.loads((tmp_path / "results.json").read_text())
    assert result["summary"]["status"] == "ERROR"
    assert any(error["stage"] == "cleanup" for error in result["run"]["errors"])
    assert (tmp_path / "report.html").exists()
