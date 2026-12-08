# Copyright (c) 2026 SpacemiT. All rights reserved.
# Licensed under the MIT License

"""Run isolated model tests through the system OpenSSH client."""

import errno
import math
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import posixpath
import re
import shlex
import shutil
import subprocess
import tarfile
import uuid


class DeviceError(RuntimeError):
    """A device operation failed; unavailable blocks later cases on this board."""

    def __init__(self, message, unavailable=False, stdout_log=None, stderr_log=None):
        super().__init__(message)
        self.unavailable = unavailable
        self.stdout_log = stdout_log
        self.stderr_log = stderr_log


def _identifier(value, field):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value):
        raise DeviceError(f"{field} must be a filename-safe identifier")


def _relative(value):
    if not isinstance(value, str) or not value or "\x00" in value:
        raise DeviceError("relative path must be nonempty")
    path = PurePosixPath(value)
    windows = PureWindowsPath(value)
    if (
        path.is_absolute() or windows.drive or windows.root or not path.parts
        or ".." in path.parts or ".." in windows.parts
    ):
        raise DeviceError("relative path must stay within the owned run directory")
    return path


def _archive_root(path):
    """Inspect local archives before allowing remote tar to extract them."""
    roots = set()
    members = []
    try:
        with tarfile.open(path) as bundle:
            for member in bundle:
                name = PurePosixPath(member.name)
                if not name.parts or name == PurePosixPath("."):
                    continue
                if name.is_absolute() or ".." in name.parts:
                    raise DeviceError("archive contains an unsafe member path")
                if not (member.isfile() or member.isdir() or member.issym() or member.islnk()):
                    raise DeviceError("archive contains an unsupported special file")
                roots.add(name.parts[0])
                members.append((member, name))
    except (OSError, tarfile.TarError) as error:
        raise DeviceError(f"cannot inspect archive: {error}") from error
    if len(roots) != 1:
        raise DeviceError("archive must contain exactly one top-level directory")
    root = roots.pop()
    for member, name in members:
        if len(name.parts) == 1 and not member.isdir():
            raise DeviceError("archive top-level root must be a directory")
        if member.issym() or member.islnk():
            target = member.linkname
            if member.issym():
                target = posixpath.join(str(name.parent), target)
            resolved = PurePosixPath(posixpath.normpath(target))
            if resolved.is_absolute() or not resolved.parts or resolved.parts[0] != root:
                raise DeviceError("archive link escapes its top-level directory")
    return root


class SSHDevice:
    """Own only work_root/run_id; never install libraries into the board OS."""

    def __init__(
        self, host, work_root, run_id, ssh_config=None,
        password_env="SPACEMIT_CI_SSH_PASSWORD", known_hosts=None, connect_timeout=10,
    ):
        if (
            not isinstance(host, str) or not host or host.startswith("-")
            or "\x00" in host or any(character.isspace() for character in host)
        ):
            raise DeviceError("host must be one SSH destination without whitespace or a leading '-'")
        _identifier(run_id, "run_id")
        root = PurePosixPath(work_root)
        if not root.is_absolute() or ".." in root.parts or "\x00" in str(root):
            raise DeviceError("work_root must be an absolute remote path without parent traversal")
        if not isinstance(password_env, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", password_env):
            raise DeviceError("password_env must name an environment variable")
        if (
            isinstance(connect_timeout, bool) or not isinstance(connect_timeout, (int, float))
            or not math.isfinite(connect_timeout) or connect_timeout <= 0
        ):
            raise DeviceError("connect_timeout must be positive and finite")
        self.host = host
        self.work_dir = str(root / run_id)
        self.ssh_config = ssh_config
        self.password_env = password_env
        self.known_hosts = known_hosts
        self.connect_timeout = connect_timeout

    def _connection_env(self):
        environment = os.environ.copy()
        if environment.get(self.password_env):
            environment["SSH_ASKPASS"] = str(Path(__file__).with_name("ssh_askpass.py").resolve())
            environment["SSH_ASKPASS_REQUIRE"] = "force"
            environment["SPACEMIT_CI_SSH_PASSWORD_ENV"] = self.password_env
            environment["DISPLAY"] = environment.get("DISPLAY") or "spacemit-ci:0"
        return environment

    def _options(self):
        password = bool(os.environ.get(self.password_env))
        options = [
            "-o", f"ConnectTimeout={math.ceil(self.connect_timeout)}",
            "-o", f"BatchMode={'no' if password else 'yes'}",
        ]
        if password:
            options.extend(["-o", "NumberOfPasswordPrompts=1"])
        if self.ssh_config is not None:
            options.extend(["-F", str(self.ssh_config)])
        if self.known_hosts is not None:
            path = str(self.known_hosts).replace("\\", "\\\\").replace('"', '\\"')
            options.extend([
                "-o", f'UserKnownHostsFile="{path}"',
                "-o", "StrictHostKeyChecking=accept-new",
            ])
        return options

    def _ssh_command(self, script):
        return ["ssh", "-T", *self._options(), "--", self.host, "bash -c " + shlex.quote(script)]

    def _scp_command(self, source, destination):
        # Explicit legacy SCP lets shell quoting work on boards without SFTP.
        return [
            "scp", "-O", "-r", *self._options(), "--", str(source),
            f"{self.host}:{shlex.quote(destination)}",
        ]

    def _control(self, script, timeout=None):
        try:
            result = subprocess.run(
                self._ssh_command(script), stdin=subprocess.DEVNULL, capture_output=True,
                text=True, errors="replace", env=self._connection_env(),
                start_new_session=True, timeout=timeout or self.connect_timeout + 30,
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            raise DeviceError("SSH control connection failed", unavailable=True) from error
        if result.returncode:
            raise DeviceError(
                f"remote control command failed with exit code {result.returncode}: {result.stderr.strip()}",
                unavailable=result.returncode == 255 or result.returncode < 0,
            )
        return result.stdout

    def probe(self, target):
        # /proc/device-tree/compatible is the Linux firmware ABI, not a host path.
        try:
            evidence = self._control(
                "set -eu\n"
                "for tool in uname hostname nproc; do\n"
                "    command -v \"$tool\" >/dev/null 2>&1 || { "
                "printf 'Required device tool missing: %s\\n' \"$tool\" >&2; exit 1; }\n"
                "done\nuname -m\nhostname\nnproc\n"
                "if [ -r /proc/device-tree/compatible ]; then cat /proc/device-tree/compatible; fi\n"
            ).split("\n", 3)
        except DeviceError as error:
            error.unavailable = True
            raise
        if len(evidence) < 3 or evidence[0].strip() != "riscv64":
            raise DeviceError("device machine must be riscv64", unavailable=True)
        try:
            cores = int(evidence[2])
            if cores <= 0:
                raise ValueError
        except ValueError as error:
            raise DeviceError("device cores from nproc must be a positive integer", unavailable=True) from error
        compatible = (
            [value for value in evidence[3].strip("\n\x00").split("\x00") if value]
            if len(evidence) > 3 else []
        )
        expected_chip = "k3" if target == "k3-x100" else target
        known_targets = {
            chip for chip in ("k1", "k3")
            if any(value.startswith(f"spacemit,{chip}-") for value in compatible)
        }
        if known_targets and known_targets != {expected_chip}:
            raise DeviceError(
                f"device compatible target {', '.join(sorted(known_targets))} "
                f"does not match requested target {target}", unavailable=True,
            )
        return {
            "target": target, "machine": evidence[0].strip(),
            "hostname": evidence[1].strip(), "cores": cores,
            "compatible": compatible, "target_verified": known_targets == {expected_chip},
        }

    def validate_accuracy(self, data_path, min_datasets, expected_sha256):
        """Check board-only golden data against the configured local model."""
        if (
            not isinstance(data_path, str) or "\x00" in data_path
            or not PurePosixPath(data_path).is_absolute()
        ):
            raise DeviceError("accuracy data_path must be an absolute remote path")
        if type(min_datasets) is not int or min_datasets <= 0:
            raise DeviceError("accuracy min_datasets must be a positive integer")
        if not isinstance(expected_sha256, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", expected_sha256):
            raise DeviceError("accuracy expected_sha256 must be a SHA-256 digest")
        script = (
            "data_path=" + shlex.quote(data_path) + "\n"
            "minimum=" + str(min_datasets) + "\n"
            "expected=" + shlex.quote(expected_sha256.lower()) + "\n"
        ) + r'''
set -euo pipefail
shopt -s nullglob
fail() { printf '%s\n' "$1" >&2; exit 1; }
[ -d "$data_path" ] || fail 'Accuracy data directory does not exist'
if [ -e "$data_path/config.txt" ] || [ -L "$data_path/config.txt" ]; then
    fail 'Golden config.txt is forbidden because it can override case tolerances and post_processing'
fi
models=("$data_path"/*.onnx)
[ "${#models[@]}" -eq 1 ] || fail 'Accuracy data must contain exactly one ONNX model'
[ -f "${models[0]}" ] || fail 'Accuracy ONNX model must be a regular file or a valid symlink'
checksum=$(sha256sum < "${models[0]}") || fail 'Cannot calculate ONNX model digest'
[ "${checksum%% *}" = "$expected" ] || fail 'Golden ONNX model digest differs from the configured model'
datasets=("$data_path"/test_data_set_* "$data_path"/test_case_*)
[ "${#datasets[@]}" -ge "$minimum" ] || fail 'Not enough distinct datasets for the requested concurrency'
for dataset in "${datasets[@]}"; do
    [ -d "$dataset" ] || fail 'Accuracy datasets must be directories'
    inputs=("$dataset"/input_*.npy)
    outputs=("$dataset"/output_*.npy)
    if [ "${#inputs[@]}" -eq 0 ]; then
        inputs=("$dataset"/input_*.pb)
        outputs=("$dataset"/output_*.pb)
    fi
    [ "${#inputs[@]}" -gt 0 ] && [ "${#outputs[@]}" -gt 0 ] || fail 'Golden input/output is missing'
    for tensor in "${inputs[@]}" "${outputs[@]}"; do
        [ -f "$tensor" ] || fail 'Golden input/output must be regular files or valid symlinks'
    done
done
printf '%s\n' "${#datasets[@]}"
'''
        response = self._control(script)
        try:
            count = int(response)
            if count < min_datasets:
                raise ValueError
        except (TypeError, ValueError) as error:
            raise DeviceError("Remote accuracy preflight returned an invalid dataset count") from error
        return count

    def _copy_to_remote(self, local, destination):
        local = Path(local).resolve()
        if not local.exists() or not (local.is_file() or local.is_dir()):
            raise DeviceError(f"upload source is not a file or directory: {local}")
        directory = local.is_dir()
        parent = destination if directory else str(PurePosixPath(destination).parent)
        self._control("mkdir -p -- " + shlex.quote(parent))
        source = str(local) + "/." if directory else str(local)
        try:
            result = subprocess.run(
                self._scp_command(source, destination), stdin=subprocess.DEVNULL,
                capture_output=True, text=True, errors="replace", env=self._connection_env(),
                start_new_session=True, timeout=self.connect_timeout + 300,
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            raise DeviceError("SCP upload connection failed", unavailable=True) from error
        if result.returncode:
            raise DeviceError(
                f"SCP upload failed with exit code {result.returncode}: {result.stderr.strip()}",
                unavailable=result.returncode == 255 or result.returncode < 0,
            )

    def deploy(self, package, runtime_package=None):
        bundles = [("ort", Path(package), _archive_root(package))]
        if runtime_package is not None:
            bundles.append(("runtime", Path(runtime_package), _archive_root(runtime_package)))
        roots = {}
        for name, path, root in bundles:
            directory = str(PurePosixPath(self.work_dir) / name)
            uploaded = str(PurePosixPath(self.work_dir) / "uploads" / f"{name}.tar")
            self._copy_to_remote(path, uploaded)
            self._control(
                f"mkdir -p -- {shlex.quote(directory)} && "
                f"tar -xf {shlex.quote(uploaded)} -C {shlex.quote(directory)}"
            )
            roots[name] = str(PurePosixPath(directory) / root)
        libraries = [str(PurePosixPath(roots[name]) / "lib") for name in ("runtime", "ort") if name in roots]
        return {"package_root": roots["ort"], "library_path": ":".join(libraries)}

    def upload_path(self, local, relative):
        destination = str(PurePosixPath(self.work_dir) / _relative(relative))
        self._copy_to_remote(local, destination)
        return destination

    def _remote_exitcode(self, case_dir):
        try:
            value = int(self._control("cat -- " + shlex.quote(case_dir + "/exitcode")).strip())
            return value if 0 <= value <= 255 else None
        except (DeviceError, ValueError):
            return None

    def _terminate_remote(self, case_dir):
        # The wrapper is outside the new session, so it can record a killed job's status.
        script = r'''
set -u
case_dir=CASE_DIRECTORY
mkdir -p -- "$case_dir" || exit 70
touch -- "$case_dir/cancelled" || exit 70
for ((n=0; n<20; n++)); do
    [ ! -s "$case_dir/pgid" ] || break
    [ ! -s "$case_dir/exitcode" ] || exit 0
    sleep 0.1
done
[ -s "$case_dir/pgid" ] || exit 71
read -r pgid < "$case_dir/pgid"
case "$pgid" in ''|*[!0-9]*) exit 72 ;; esac
[ "$pgid" -gt 1 ] || exit 72
group_alive() {
    states=$(ps -eo pgid=,stat=) || exit 73
    printf '%s\n' "$states" | awk -v group="$pgid" '$1 == group && $2 !~ /^Z/ { live=1 } END { exit !live }'
}
kill -TERM -- "-$pgid" 2>/dev/null || true
for ((n=0; n<10; n++)); do
    kill -0 -- "-$pgid" 2>/dev/null || break
    sleep 0.1
done
kill -KILL -- "-$pgid" 2>/dev/null || true
for ((n=0; n<20; n++)); do
    [ ! -s "$case_dir/exitcode" ] || break
    sleep 0.1
done
[ -s "$case_dir/exitcode" ] && ! group_alive && exit 0
exit 74
'''.replace("CASE_DIRECTORY", shlex.quote(case_dir), 1)
        try:
            self._control(script, timeout=self.connect_timeout + 8)
            return True
        except DeviceError:
            return False

    @staticmethod
    def _stop_local(process):
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()

    def execute(self, argv, env, cwd, case_key, timeout, output):
        _identifier(case_key, "case_key")
        if not argv or not all(isinstance(value, str) and "\x00" not in value for value in argv):
            raise DeviceError("argv must contain command strings without NUL characters")
        if (
            not isinstance(env, dict) or not all(
                isinstance(key, str) and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key)
                and isinstance(value, str) and "\x00" not in value for key, value in env.items()
            )
        ):
            raise DeviceError("env must map environment variable names to string values")
        if not isinstance(cwd, str) or "\x00" in cwd or not PurePosixPath(cwd).is_absolute():
            raise DeviceError("cwd must be an absolute remote path")
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
            raise DeviceError("timeout must be positive and finite")
        token = uuid.uuid4().hex
        case_dir = str(PurePosixPath(self.work_dir) / "cases" / case_key / token)
        relative_stdout = f"logs/{case_key}.{token}.stdout.log"
        relative_stderr = f"logs/{case_key}.{token}.stderr.log"
        logs = {"stdout_log": relative_stdout, "stderr_log": relative_stderr}
        output = Path(output)
        (output / "logs").mkdir(parents=True, exist_ok=True)
        command = "cd -- " + shlex.quote(cwd) + " && exec " + shlex.join(
            ["env", "--", *(f"{key}={value}" for key, value in env.items()), *argv]
        )
        script = r'''
set -u
umask 077
case_dir=CASE_DIRECTORY
mkdir -p -- "$case_dir" || exit 70
if [ -e "$case_dir/cancelled" ]; then printf '124\n' > "$case_dir/exitcode"; exit 124; fi
setsid bash -c COMMAND </dev/null > >(tee -- "$case_dir/stdout.log") 2> >(tee -- "$case_dir/stderr.log" >&2) &
pgid=$!
printf '%s\n' "$pgid" > "$case_dir/pgid"
if [ -e "$case_dir/cancelled" ]; then kill -TERM -- "-$pgid" 2>/dev/null || true; fi
wait "$pgid"
code=$?
printf '%s\n' "$code" > "$case_dir/exitcode.tmp"
mv -- "$case_dir/exitcode.tmp" "$case_dir/exitcode"
wait
exit "$code"
'''.replace("COMMAND", shlex.quote(command), 1).replace("CASE_DIRECTORY", shlex.quote(case_dir), 1)
        with (output / relative_stdout).open("wb") as stdout, (output / relative_stderr).open("wb") as stderr:
            try:
                process = subprocess.Popen(
                    self._ssh_command(script), stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr,
                    env=self._connection_env(), start_new_session=True,
                )
            except OSError as error:
                raise DeviceError("SSH transport could not start", unavailable=True, **logs) from error
            try:
                try:
                    process.wait(timeout=timeout)
                except subprocess.TimeoutExpired as error:
                    cleaned = self._terminate_remote(case_dir)
                    self._stop_local(process)
                    message = "remote command timed out"
                    if not cleaned:
                        message += "; remote process group cleanup could not be confirmed"
                    raise DeviceError(message, unavailable=not cleaned, **logs) from error
                returncode = self._remote_exitcode(case_dir)
                if returncode is None or process.returncode != returncode:
                    self._terminate_remote(case_dir)
                    raise DeviceError(
                        "SSH transport failed; remote exit status could not be confirmed",
                        unavailable=True, **logs,
                    )
            except DeviceError:
                raise
            except BaseException as error:
                try:
                    cleaned = self._terminate_remote(case_dir)
                except BaseException:
                    cleaned = False
                try:
                    self._stop_local(process)
                except BaseException:
                    process.kill()
                    cleaned = False
                error.unavailable = not cleaned
                error.stdout_log = relative_stdout
                error.stderr_log = relative_stderr
                raise
        return {
            "returncode": returncode,
            "stdout": (output / relative_stdout).read_text(encoding="utf-8", errors="replace"),
            "stderr": (output / relative_stderr).read_text(encoding="utf-8", errors="replace"),
            "stdout_log": relative_stdout, "stderr_log": relative_stderr,
        }

    def cleanup(self, shared_dir=None, shared_root=None):
        """Stop unfinished commands and remove only this run; prune an empty parent."""
        work = PurePosixPath(self.work_dir)
        if shared_dir is not None:
            shared_dir = Path(shared_dir).absolute()
            if shared_dir.resolve() != shared_dir:
                raise DeviceError("cleanup refuses a symlink in the shared run path")
            shared_root = Path(shared_root).resolve()
            if not shared_dir.is_relative_to(shared_root) or shared_dir == shared_root:
                raise DeviceError("cleanup must stay strictly inside the NFS root")
            if not shared_dir.exists():
                return
        prefix = "work_dir=" + shlex.quote(str(work)) + "\n"
        pending = self._control(prefix + r'''
set -euo pipefail
shopt -s nullglob
[ ! -L "$work_dir" ] && [ ! -L "${work_dir%/*}" ] || exit 70
for case_dir in "$work_dir"/cases/*/*; do
    [ -d "$case_dir" ] || continue
    [ -s "$case_dir/exitcode" ] || printf '%s\n' "${case_dir#"$work_dir"/cases/}"
done
''')
        for relative in pending.splitlines():
            path = _relative(relative)
            if len(path.parts) != 2 or not self._terminate_remote(str(work / "cases" / path)):
                raise DeviceError("workspace cleanup could not confirm remote process shutdown", unavailable=True)
        if shared_dir is not None:
            # Case directories are board-owned and private under NFS root-squash.
            # Package files belong to the controller, so each side removes its own files.
            self._control(prefix + 'set -eu\nrm -rf -- "$work_dir/cases"\n')
            shutil.rmtree(shared_dir)
            if shared_dir.parent != shared_root:
                try:
                    shared_dir.parent.rmdir()
                except FileNotFoundError:
                    pass
                except OSError as error:
                    if error.errno not in (errno.ENOTEMPTY, errno.EEXIST):
                        raise
        else:
            self._control(prefix + r'''
set -eu
rm -rf -- "$work_dir"
parent=${work_dir%/*}
if [ -d "$parent" ] && [ -z "$(ls -A -- "$parent")" ]; then
    rmdir -- "$parent"
fi
''')

    def close(self):
        """Retain the owned run directory so failed commands remain inspectable."""
