# Copyright (c) 2026 SpacemiT. All rights reserved.
# Licensed under the MIT License

import hashlib
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tarfile
import time

import pytest

from common.device import DeviceError, SSHDevice


class LocalDevice(SSHDevice):
    """Exercise the real remote scripts without opening any SSH connection."""

    def _ssh_command(self, script):
        return ["bash", "-c", script]

    def _scp_command(self, source, destination):
        return ["cp", "-a", "--", str(source), destination]


def local_device(tmp_path):
    return LocalDevice("root@board", str(tmp_path / "remote space's"), "run-1")


@pytest.mark.parametrize("shared", [False, True])
def test_workspace_cleanup_preserves_other_runs_and_controller_logs(tmp_path, shared):
    device = local_device(tmp_path)
    work = Path(device.work_dir)
    work.mkdir(parents=True)
    (work / "package.so").write_bytes(b"library")
    sibling = work.parent / "another-run"
    sibling.mkdir()
    (sibling / "model.onnx").write_bytes(b"keep")
    report = tmp_path / "report" / "stdout.log"
    report.parent.mkdir()
    report.write_text("original failure")

    device.cleanup(shared_dir=work if shared else None, shared_root=tmp_path)

    assert not work.exists()
    assert (sibling / "model.onnx").read_bytes() == b"keep"
    assert report.read_text() == "original failure"


@pytest.mark.parametrize("shared", [False, True])
def test_workspace_cleanup_removes_empty_parent_and_can_be_repeated(tmp_path, shared):
    device = local_device(tmp_path)
    work = Path(device.work_dir)
    work.mkdir(parents=True)
    device.cleanup(shared_dir=work if shared else None, shared_root=tmp_path)
    device.cleanup(shared_dir=work if shared else None, shared_root=tmp_path)
    assert not work.parent.exists()


def test_workspace_cleanup_keeps_files_when_process_shutdown_is_unconfirmed(tmp_path, monkeypatch):
    device = local_device(tmp_path)
    work = Path(device.work_dir)
    pending = work / "cases" / "unfinished" / "token"
    pending.mkdir(parents=True)
    (pending / "pgid").write_text("123")
    (work / "library.so").write_bytes(b"still in use")
    monkeypatch.setattr(device, "_terminate_remote", lambda case_dir: False)

    with pytest.raises(DeviceError, match="cleanup"):
        device.cleanup(shared_dir=work, shared_root=tmp_path)

    assert (work / "library.so").exists()
    assert pending.exists()


def test_workspace_cleanup_does_not_signal_completed_process_ids(tmp_path, monkeypatch):
    device = local_device(tmp_path)
    work = Path(device.work_dir)
    completed = work / "cases" / "completed" / "token"
    completed.mkdir(parents=True)
    (completed / "pgid").write_text("123")
    (completed / "exitcode").write_text("0")

    def unexpected_signal(case_dir):
        raise AssertionError("A completed process ID may have been reused")

    monkeypatch.setattr(device, "_terminate_remote", unexpected_signal)
    device.cleanup(shared_dir=work, shared_root=tmp_path)
    assert not work.exists()


def test_workspace_cleanup_rejects_symlinks_in_shared_run_path(tmp_path):
    device = local_device(tmp_path)
    work = Path(device.work_dir)
    modelzoo = tmp_path / "modelzoo"
    modelzoo.mkdir()
    (modelzoo / "model.onnx").write_bytes(b"keep")
    work.parent.symlink_to(modelzoo, target_is_directory=True)
    (modelzoo / work.name).mkdir()

    with pytest.raises(DeviceError, match="symlink"):
        device.cleanup(shared_dir=work, shared_root=tmp_path)

    assert (modelzoo / "model.onnx").exists()


def test_workspace_cleanup_never_removes_the_shared_mount_root(tmp_path):
    device = LocalDevice("root@board", str(tmp_path), "run-1")
    work = Path(device.work_dir)
    work.mkdir()

    device.cleanup(shared_dir=work, shared_root=tmp_path)

    assert not work.exists()
    assert tmp_path.exists()


def archive(tmp_path, filename, root):
    path = tmp_path / filename
    with tarfile.open(path, "w:gz") as bundle:
        member = tarfile.TarInfo(f"{root}/lib/library.so")
        member.size = 7
        bundle.addfile(member, io.BytesIO(b"library"))
    return path


@pytest.mark.parametrize("host", ["", "-oProxyCommand=bad", "root@board other", "root@board\n"])
def test_host_cannot_be_interpreted_as_an_option_or_another_argument(tmp_path, host):
    with pytest.raises(DeviceError, match="host"):
        SSHDevice(host, str(tmp_path / "remote"), "run")


@pytest.mark.parametrize("run_id", ["../outside", ".", "..", "", "a/b"])
def test_run_directory_cannot_escape_owned_root(tmp_path, run_id):
    with pytest.raises(DeviceError, match="run_id"):
        SSHDevice("root@board", str(tmp_path / "remote"), run_id)


def test_password_is_only_passed_through_askpass_environment(tmp_path, monkeypatch):
    secret = "never-put-this-password-in-argv"
    monkeypatch.setenv("BOARD_PASSWORD", secret)
    device = SSHDevice(
        "root@board", str(tmp_path / "remote"), "run", password_env="BOARD_PASSWORD",
        ssh_config=tmp_path / "ssh config", known_hosts=tmp_path / "known hosts",
    )

    command = device._ssh_command("true")
    scp = device._scp_command(tmp_path / "archive.tgz", device.work_dir)
    environment = device._connection_env()

    assert "BatchMode=no" in command
    assert "-T" in command
    assert "NumberOfPasswordPrompts=1" in command
    assert "StrictHostKeyChecking=accept-new" in command
    assert str(tmp_path / "ssh config") in command
    assert secret not in repr(command) + repr(scp)
    assert environment["SSH_ASKPASS_REQUIRE"] == "force"
    assert environment["DISPLAY"]
    helper = Path(environment["SSH_ASKPASS"])
    assert os.access(helper, os.X_OK)
    answer = subprocess.run([str(helper)], env=environment, capture_output=True, text=True, check=True)
    assert answer.stdout == secret + "\n"
    assert answer.stderr == ""


def test_key_authentication_never_opens_a_password_prompt(tmp_path, monkeypatch):
    monkeypatch.delenv("SPACEMIT_CI_SSH_PASSWORD", raising=False)
    device = SSHDevice("root@board", str(tmp_path / "remote"), "run")

    assert "BatchMode=yes" in device._ssh_command("true")


def test_probe_records_hardware_evidence_without_guessing_chip_from_target(tmp_path):
    class ProbeDevice(SSHDevice):
        def _ssh_command(self, script):
            data = "riscv64\nboard-name\n8\nunknown,vendor-chip\0vendor,board\0"
            return [sys.executable, "-c", f"import sys; sys.stdout.write({data!r})"]

    device = ProbeDevice("root@board", str(tmp_path / "remote"), "run")

    result = device.probe("k3")

    assert result["machine"] == "riscv64"
    assert result["hostname"] == "board-name"
    assert result["cores"] == 8
    assert result["compatible"] == ["unknown,vendor-chip", "vendor,board"]
    assert "chip" not in result


def test_probe_rejects_wrong_architecture_before_model_execution(tmp_path):
    class WrongArchitecture(SSHDevice):
        def _ssh_command(self, script):
            return ["printf", "x86_64\\nboard\\n8\\n"]

    device = WrongArchitecture("root@board", str(tmp_path / "remote"), "run")

    with pytest.raises(DeviceError, match="riscv64"):
        device.probe("k1")


@pytest.mark.parametrize("cores", ["0", "-1", "unknown"])
def test_probe_requires_usable_core_count(tmp_path, cores):
    class BadCoreCount(SSHDevice):
        def _ssh_command(self, script):
            return ["printf", f"riscv64\\nboard\\n{cores}\\n"]

    with pytest.raises(DeviceError, match="cores"):
        BadCoreCount("root@board", str(tmp_path / "remote"), "run").probe("k1")


def test_probe_counts_usable_cpus_instead_of_all_online_cpus(tmp_path):
    class RestrictedCpus(LocalDevice):
        def _ssh_command(self, script):
            commands = (
                "uname() { printf 'riscv64\\n'; }; "
                "hostname() { printf 'board\\n'; }; "
                "getconf() { printf '16\\n'; }; "
                "nproc() { printf '8\\n'; };\n"
            )
            return ["bash", "-c", commands + script]

    device = RestrictedCpus("root@board", str(tmp_path / "remote"), "run")

    assert device.probe("k3")["cores"] == 8


def test_probe_reports_missing_nproc_as_unavailable_device_prerequisite(tmp_path):
    class MissingNproc(LocalDevice):
        def _ssh_command(self, script):
            commands = (
                "PATH=; uname() { printf 'riscv64\\n'; }; "
                "hostname() { printf 'board\\n'; };\n"
            )
            return ["bash", "-c", commands + script]

    device = MissingNproc("root@board", str(tmp_path / "remote"), "run")

    with pytest.raises(DeviceError, match="nproc") as raised:
        device.probe("k3")

    assert raised.value.unavailable is True


@pytest.mark.parametrize("target, compatible", [
    ("k1", "spacemit,k1-x"), ("k3", "spacemit,k3-pico-itx"),
    ("k3-x100", "spacemit,k3-pico-itx"),
])
def test_probe_verifies_target_from_known_board_compatible(tmp_path, target, compatible):
    class KnownBoard(SSHDevice):
        def _ssh_command(self, script):
            data = f"riscv64\nboard-name\n8\n{compatible}\0"
            return [sys.executable, "-c", f"import sys; sys.stdout.write({data!r})"]

    device = KnownBoard("root@board", str(tmp_path / "remote"), "run")

    result = device.probe(target)

    assert result["target_verified"] is True
    assert result["compatible"] == [compatible]


@pytest.mark.parametrize("target, compatible", [
    ("k1", "spacemit,k3-pico-itx"), ("k3", "spacemit,k1-x"),
    ("k3-x100", "spacemit,k1-x"),
    ("k1", "spacemit,k1-x\0spacemit,k3-pico-itx"),
])
def test_probe_blocks_known_chip_mismatch_before_results_can_be_mislabeled(tmp_path, target, compatible):
    class WrongBoard(SSHDevice):
        def _ssh_command(self, script):
            data = f"riscv64\nboard-name\n8\n{compatible}\0"
            return [sys.executable, "-c", f"import sys; sys.stdout.write({data!r})"]

    device = WrongBoard("root@board", str(tmp_path / "remote"), "run")

    with pytest.raises(DeviceError, match="target") as raised:
        device.probe(target)

    assert raised.value.unavailable is True


def test_probe_keeps_unrecognized_spacemit_compatible_unverified(tmp_path):
    class UnknownBoard(SSHDevice):
        def _ssh_command(self, script):
            data = "riscv64\nboard-name\n8\nspacemit,future-board\0"
            return [sys.executable, "-c", f"import sys; sys.stdout.write({data!r})"]

    result = UnknownBoard("root@board", str(tmp_path / "remote"), "run").probe("k3")

    assert result["target_verified"] is False
    assert result["compatible"] == ["spacemit,future-board"]


def accuracy_data(tmp_path, symlink=False):
    data = tmp_path / "golden space's $(false)"
    data.mkdir()
    content = b"configured model"
    model = data / "model.onnx"
    if symlink:
        source = tmp_path / "source.onnx"
        source.write_bytes(content)
        model.symlink_to(source)
    else:
        model.write_bytes(content)
    for name, extension in (("test_data_set_0", "pb"), ("test_case_1", "npy")):
        dataset = data / name
        dataset.mkdir()
        (dataset / f"input_0.{extension}").write_bytes(b"input")
        (dataset / f"output_0.{extension}").write_bytes(b"output")
    return data, hashlib.sha256(content).hexdigest()


@pytest.mark.parametrize("symlink", [False, True])
def test_remote_accuracy_preflight_verifies_model_and_counts_both_dataset_formats(tmp_path, symlink):
    data, expected = accuracy_data(tmp_path, symlink=symlink)
    device = local_device(tmp_path)

    assert device.validate_accuracy(str(data), 2, expected.upper()) == 2
    assert not Path(device.work_dir).exists()


@pytest.mark.parametrize("kind", ["file", "symlink", "broken-link", "directory"])
def test_remote_accuracy_preflight_rejects_config_that_can_override_case_tolerances(tmp_path, kind):
    data, expected = accuracy_data(tmp_path)
    config = data / "config.txt"
    content = "rtol: 1\natol: 1\npost_processing: override\n"
    if kind == "file":
        config.write_text(content)
    elif kind == "directory":
        config.mkdir()
    else:
        source = tmp_path / "override.txt"
        if kind == "symlink":
            source.write_text(content)
        config.symlink_to(source)

    with pytest.raises(DeviceError, match=r"config\.txt.*case tolerances") as raised:
        local_device(tmp_path).validate_accuracy(str(data), 1, expected)

    assert raised.value.unavailable is False
    assert config.exists() or config.is_symlink()
    if kind in ("file", "symlink"):
        assert config.read_text() == content


@pytest.mark.parametrize("models", [0, 2, "directory", "broken-link"])
def test_remote_accuracy_preflight_requires_exactly_one_regular_model(tmp_path, models):
    data, expected = accuracy_data(tmp_path)
    if models == 2:
        (data / "second.onnx").write_bytes(b"other model")
    else:
        (data / "model.onnx").unlink()
        if models == "directory":
            (data / "model.onnx").mkdir()
        elif models == "broken-link":
            (data / "model.onnx").symlink_to(tmp_path / "missing-model")

    with pytest.raises(DeviceError, match="ONNX") as raised:
        local_device(tmp_path).validate_accuracy(str(data), 1, expected)

    assert raised.value.unavailable is False


def test_remote_accuracy_preflight_rejects_golden_model_from_another_configuration(tmp_path):
    data, _ = accuracy_data(tmp_path)

    with pytest.raises(DeviceError, match="digest") as raised:
        local_device(tmp_path).validate_accuracy(str(data), 1, "0" * 64)

    assert raised.value.unavailable is False


def test_remote_accuracy_preflight_requires_distinct_datasets_for_concurrency(tmp_path):
    data, expected = accuracy_data(tmp_path)

    with pytest.raises(DeviceError, match="datasets") as raised:
        local_device(tmp_path).validate_accuracy(str(data), 3, expected)

    assert raised.value.unavailable is False


@pytest.mark.parametrize("missing", ["input_0.npy", "output_0.npy"])
def test_remote_accuracy_preflight_rejects_incomplete_golden_dataset(tmp_path, missing):
    data, expected = accuracy_data(tmp_path)
    (data / "test_case_1" / missing).unlink()

    with pytest.raises(DeviceError, match="input/output") as raised:
        local_device(tmp_path).validate_accuracy(str(data), 1, expected)

    assert raised.value.unavailable is False


def test_remote_accuracy_preflight_does_not_count_tensor_directories_as_files(tmp_path):
    data, expected = accuracy_data(tmp_path)
    tensor = data / "test_data_set_0" / "input_0.pb"
    tensor.unlink()
    tensor.mkdir()

    with pytest.raises(DeviceError, match="input/output"):
        local_device(tmp_path).validate_accuracy(str(data), 1, expected)


@pytest.mark.parametrize("path, minimum, digest", [
    ("relative", 1, "a" * 64), ("", 1, "a" * 64),
    ("valid", 0, "a" * 64), ("valid", True, "a" * 64), ("valid", 1.5, "a" * 64),
    ("valid", 1, ""), ("valid", 1, "g" * 64), ("valid", 1, "a" * 63),
])
def test_invalid_accuracy_preflight_request_does_not_open_connection(tmp_path, monkeypatch, path, minimum, digest):
    device = local_device(tmp_path)

    def unexpected_control(script):
        pytest.fail("invalid preflight request opened a connection")

    monkeypatch.setattr(device, "_control", unexpected_control)
    data = str(tmp_path) if path == "valid" else path
    with pytest.raises(DeviceError) as raised:
        device.validate_accuracy(data, minimum, digest)

    assert raised.value.unavailable is False


def test_accuracy_preflight_preserves_transport_unavailability(tmp_path, monkeypatch):
    device = local_device(tmp_path)

    def lost_connection(script):
        raise DeviceError("SSH transport unavailable", unavailable=True)

    monkeypatch.setattr(device, "_control", lost_connection)
    with pytest.raises(DeviceError) as raised:
        device.validate_accuracy(str(tmp_path), 1, "a" * 64)

    assert raised.value.unavailable is True


def test_deployment_extracts_both_bundles_under_owned_run(tmp_path):
    device = local_device(tmp_path)
    package = archive(tmp_path, "ort.tar.gz", "ort-release")
    runtime = archive(tmp_path, "runtime.tar.gz", "runtime-release")

    deployed = device.deploy(package, runtime)

    root = Path(device.work_dir)
    assert deployed["package_root"] == str(root / "ort" / "ort-release")
    assert deployed["library_path"].split(":") == [
        str(root / "runtime" / "runtime-release" / "lib"),
        str(root / "ort" / "ort-release" / "lib"),
    ]
    assert (Path(deployed["package_root"]) / "lib" / "library.so").read_bytes() == b"library"
    assert (root / "runtime" / "runtime-release" / "lib" / "library.so").exists()


@pytest.mark.parametrize("members", [
    ["first/lib/a", "second/lib/b"], ["../escape"], ["/escape"], [],
])
def test_bundle_layout_is_validated_before_any_remote_mutation(tmp_path, members):
    path = tmp_path / "invalid.tar"
    with tarfile.open(path, "w") as bundle:
        for name in members:
            bundle.addfile(tarfile.TarInfo(name))
    device = local_device(tmp_path)

    with pytest.raises(DeviceError, match="archive"):
        device.deploy(path)

    assert not Path(device.work_dir).exists()


def test_archive_link_cannot_write_outside_run_directory(tmp_path):
    path = tmp_path / "link.tar"
    with tarfile.open(path, "w") as bundle:
        member = tarfile.TarInfo("bundle/lib")
        member.type = tarfile.SYMTYPE
        member.linkname = "../../outside"
        bundle.addfile(member)

    with pytest.raises(DeviceError, match="archive"):
        local_device(tmp_path).deploy(path)


def test_upload_places_file_and_directory_at_exact_requested_destination(tmp_path):
    device = local_device(tmp_path)
    local = tmp_path / "local models"
    local.mkdir()
    (local / "model.onnx").write_bytes(b"model")

    remote_file = device.upload_path(local / "model.onnx", "models/a's/model.onnx")
    remote_dir = device.upload_path(local, "golden/renamed")
    device.upload_path(local, "golden/renamed")

    assert remote_file == str(Path(device.work_dir) / "models/a's/model.onnx")
    assert Path(remote_file).read_bytes() == b"model"
    assert (Path(remote_dir) / "model.onnx").read_bytes() == b"model"
    assert not (Path(remote_dir) / local.name).exists()


@pytest.mark.parametrize("relative", ["../outside", "/absolute", "x/../../escape", ".", "", "..\\escape"])
def test_upload_rejects_paths_outside_owned_run(tmp_path, relative):
    local = tmp_path / "model.onnx"
    local.write_bytes(b"model")
    device = local_device(tmp_path)

    with pytest.raises(DeviceError, match="relative"):
        device.upload_path(local, relative)

    assert not Path(device.work_dir).exists()


def test_execute_preserves_arguments_environment_and_cwd_as_literal_data(tmp_path):
    device = local_device(tmp_path)
    cwd = tmp_path / "cwd space's"
    cwd.mkdir()
    marker = tmp_path / "must-not-be-created"
    argument = f"'; touch {marker}; $(false)\nquote\""
    value = "line one\n'$HOME; $(false)"
    code = "import json,os,sys; print(json.dumps([sys.argv[1],os.environ['VALUE'],os.getcwd()])); print('diagnostic',file=sys.stderr)"
    output = tmp_path / "output"

    result = device.execute([sys.executable, "-c", code, argument], {"VALUE": value}, str(cwd), "case", 10, output)

    assert result["returncode"] == 0
    assert json.loads(result["stdout"]) == [argument, value, str(cwd)]
    assert result["stderr"] == "diagnostic\n"
    assert not marker.exists()
    for key in ("stdout_log", "stderr_log"):
        assert not Path(result[key]).is_absolute()
        assert Path(result[key]).parts[0] == "logs"
        assert (output / result[key]).is_file()
    assert list(Path(device.work_dir).glob("cases/case/*/exitcode"))


def test_remote_directory_names_do_not_change_script_placeholders(tmp_path):
    device = LocalDevice("root@board", str(tmp_path / "COMMAND directory"), "run")

    result = device.execute(["printf", "CASE_DIRECTORY COMMAND"], {}, str(tmp_path), "literal", 10, tmp_path / "output")

    assert result["stdout"] == "CASE_DIRECTORY COMMAND"


@pytest.mark.parametrize("returncode", [7, 255])
def test_remote_failure_does_not_mark_device_unavailable_or_block_next_case(tmp_path, returncode):
    device = local_device(tmp_path)
    output = tmp_path / "output"

    failed = device.execute(["bash", "-c", f"echo failure >&2; exit {returncode}"], {}, str(tmp_path), "failure", 10, output)
    following = device.execute(["printf", "following"], {}, str(tmp_path), "following", 10, output)

    assert failed["returncode"] == returncode
    assert failed["stderr"] == "failure\n"
    assert following["stdout"] == "following"
    assert following["returncode"] == 0


def test_timeout_kills_term_resistant_children_and_preserves_logs(tmp_path):
    device = local_device(tmp_path)
    child_file = tmp_path / "child.pid"
    command = ["bash", "-c", 'trap "" TERM; sleep 60 & child=$!; echo "$child" > "$1"; echo started; wait', "bash", str(child_file)]
    started = time.monotonic()

    try:
        with pytest.raises(DeviceError, match="timed out") as raised:
            device.execute(command, {}, str(tmp_path), "timeout", 0.5, tmp_path / "output")

        assert raised.value.unavailable is False
        assert (tmp_path / "output" / raised.value.stdout_log).read_text() == "started\n"
        assert (tmp_path / "output" / raised.value.stderr_log).exists()
        assert time.monotonic() - started < 10
        child = int(child_file.read_text())
        # Linux exposes process state here; zombies have exited and cannot run.
        state = Path("/proc") / str(child) / "stat"
        assert not state.exists() or state.read_text().split(") ", 1)[1].startswith("Z")
        logs = list((tmp_path / "output" / "logs").glob("*.stdout.log"))
        assert len(logs) == 1
        assert logs[0].read_text() == "started\n"
    finally:
        if child_file.exists():
            try:
                os.kill(int(child_file.read_text()), signal.SIGKILL)
            except ProcessLookupError:
                pass


def test_transport_failure_is_unavailable_even_when_exit_code_is_255(tmp_path):
    class LostConnection(SSHDevice):
        def _ssh_command(self, script):
            return ["bash", "-c", "echo connection-lost >&2; exit 255"]

    device = LostConnection("root@board", str(tmp_path / "remote"), "run")

    with pytest.raises(DeviceError, match="transport") as raised:
        device.execute(["true"], {}, str(tmp_path), "lost", 10, tmp_path / "output")

    assert raised.value.unavailable is True
    assert (tmp_path / "output" / raised.value.stdout_log).exists()
    assert (tmp_path / "output" / raised.value.stderr_log).exists()
    assert "connection-lost" in next((tmp_path / "output" / "logs").glob("*.stderr.log")).read_text()


def test_transport_failure_after_remote_exit_still_blocks_remaining_board_cases(tmp_path):
    class LostAfterExit(LocalDevice):
        def _ssh_command(self, script):
            return ["bash", "-c", script.replace('exit "$code"', "exit 255")]

    device = LostAfterExit("root@board", str(tmp_path / "remote"), "run")

    with pytest.raises(DeviceError, match="transport") as raised:
        device.execute(["true"], {}, str(tmp_path), "lost", 10, tmp_path / "output")

    assert raised.value.unavailable is True


def test_unconfirmed_timeout_cleanup_marks_device_unavailable(tmp_path):
    class CleanupFailure(LocalDevice):
        def _terminate_remote(self, case_dir):
            return False

    device = CleanupFailure("root@board", str(tmp_path / "remote"), "run")

    with pytest.raises(DeviceError, match="cleanup") as raised:
        device.execute(["sleep", "0.2"], {}, str(tmp_path), "timeout", 0.01, tmp_path / "output")

    assert raised.value.unavailable is True


def test_failed_ssh_start_still_exposes_created_log_paths(tmp_path, monkeypatch):
    def fail_to_start(*args, **kwargs):
        raise OSError("SSH executable unavailable")

    monkeypatch.setattr(subprocess, "Popen", fail_to_start)

    with pytest.raises(DeviceError) as raised:
        local_device(tmp_path).execute(["true"], {}, str(tmp_path), "start", 10, tmp_path / "output")

    assert raised.value.unavailable is True
    assert (tmp_path / "output" / raised.value.stdout_log).is_file()
    assert (tmp_path / "output" / raised.value.stderr_log).is_file()


class StopExecution(BaseException):
    pass


@pytest.mark.parametrize("interruption", [KeyboardInterrupt, SystemExit, StopExecution])
@pytest.mark.parametrize("cleanup_fails", [False, True])
def test_interrupt_cleans_remote_group_before_propagating_original_exception(tmp_path, monkeypatch, interruption, cleanup_fails):
    device = local_device(tmp_path)
    if cleanup_fails:
        monkeypatch.setattr(device, "_terminate_remote", lambda case_dir: False)
    child_file = tmp_path / "child.pid"
    command = ["bash", "-c", 'sleep 60 & child=$!; echo "$child" > "$1"; echo started; wait', "bash", str(child_file)]
    original_wait = subprocess.Popen.wait
    interrupted = []

    def interrupt_wait(process, timeout=None):
        if not interrupted and isinstance(process.args, list) and "setsid bash -c" in process.args[-1]:
            interrupted.append(process)
            deadline = time.monotonic() + 2
            while not child_file.exists() and time.monotonic() < deadline:
                time.sleep(0.01)
            assert child_file.exists()
            raise interruption("requested stop")
        return original_wait(process, timeout=timeout)

    monkeypatch.setattr(subprocess.Popen, "wait", interrupt_wait)
    try:
        with pytest.raises(interruption) as raised:
            device.execute(command, {}, str(tmp_path), "interrupt", 10, tmp_path / "output")

        assert raised.value.unavailable is cleanup_fails
        assert (tmp_path / "output" / raised.value.stdout_log).read_text() == "started\n"
        assert (tmp_path / "output" / raised.value.stderr_log).exists()
        if not cleanup_fails:
            # Linux exposes process state here; zombies have exited and cannot run.
            state = Path("/proc") / child_file.read_text().strip() / "stat"
            assert not state.exists() or state.read_text().split(") ", 1)[1].startswith("Z")
    finally:
        for pgid in Path(device.work_dir).glob("cases/interrupt/*/pgid"):
            try:
                os.killpg(int(pgid.read_text()), signal.SIGKILL)
            except ProcessLookupError:
                pass
        for process in interrupted:
            try:
                original_wait(process, timeout=2)
            except subprocess.TimeoutExpired:
                process.kill()
                original_wait(process)
