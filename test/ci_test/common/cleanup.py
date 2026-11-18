# Copyright (c) 2026 SpacemiT. All rights reserved.
# Licensed under the MIT License

"""Remove recorded CI workspaces and recover reports without rerunning models."""

import argparse
import json
from pathlib import Path, PurePosixPath
import sys

if __package__:
    from .device import SSHDevice
    from .report import generate_reports, write_json
else:
    from device import SSHDevice
    from report import generate_reports, write_json


def cleanup_workspaces(run, devices=None):
    """Keep cleanup repeatable and failures visible in aggregate reports."""
    for target, workspace in run.get("workspaces", {}).items():
        if workspace.get("status") == "removed":
            continue
        try:
            if workspace["run_id"] != run["run_id"] + "-" + target:
                raise ValueError("Workspace identity does not match this run")
            device = (devices or {}).get(target) or SSHDevice(
                host=workspace["host"], work_root=workspace["work_root"],
                run_id=workspace["run_id"], ssh_config=workspace["ssh_config"],
                password_env=workspace["password_env"], known_hosts=workspace["known_hosts"],
            )
            shared_dir = shared_root = None
            if workspace["nfs_map"]:
                server, board = workspace["nfs_map"].split("=", 1)
                if not Path(server).is_absolute() or not PurePosixPath(board).is_absolute():
                    raise ValueError("NFS roots must be absolute")
                relative = PurePosixPath(device.work_dir).relative_to(PurePosixPath(board))
                shared_root = Path(server).resolve()
                shared_dir = shared_root.joinpath(*relative.parts)
            device.cleanup(shared_dir=shared_dir, shared_root=shared_root)
            workspace["status"] = "removed"
            print(f"Removed workspace: {device.work_dir}", flush=True)
        except Exception as error:
            workspace["status"] = "error"
            failure = {"stage": "cleanup", "target": target, "message": str(error)}
            if failure not in run["errors"]:
                run["errors"].append(failure)
            print(f"Workspace cleanup failed for {target}: {error}", file=sys.stderr, flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    run = None
    try:
        with (args.output_dir / "run.json").open(encoding="utf-8") as stream:
            run = json.load(stream)
        if not isinstance(run, dict):
            raise ValueError("run.json must contain an object")
        cleanup_workspaces(run)
        write_json(args.output_dir / "run.json", run)
    except Exception as error:
        print(f"Cannot recover workspace cleanup: {error}", file=sys.stderr)
        if isinstance(run, dict):
            if not isinstance(run.get("errors"), list):
                run["errors"] = []
            run["errors"].append({"stage": "cleanup", "message": str(error)})
            try:
                write_json(args.output_dir / "run.json", run)
            except OSError as persist_error:
                print(f"Cannot persist cleanup error: {persist_error}", file=sys.stderr)
    return generate_reports(args.output_dir, recover=True)


if __name__ == "__main__":
    sys.exit(main())
