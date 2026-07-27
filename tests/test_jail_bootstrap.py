"""Behavioural regression: umount /.old failure must refuse exec (no host-root escape).

CI usually lacks CAP_SYS_ADMIN, so we run the real ``main()`` control flow with
mount/umount/pivot_root/execvp faked — never touching real ``/.old`` or ``/work``.
"""

from __future__ import annotations

import os
import sys
import tempfile
from types import SimpleNamespace
from typing import Callable

import pytest

from keel.sandbox import _jail_bootstrap as jb


class _ExecReplaced(Exception):
    """Sentinel: fake execvp records the call then raises instead of replacing the process."""


class _FakeCompletedProcess:
    def __init__(self, returncode: int, stderr: bytes = b"") -> None:
        self.returncode = returncode
        self.stdout = b""
        self.stderr = stderr


class _FakeSubprocess:
    def __init__(
        self,
        umount_rc: int,
        umount_stderr: bytes = b"",
        *,
        fail_match: Callable[[list[str]], tuple[int, bytes] | None] | None = None,
    ) -> None:
        self._umount_rc = umount_rc
        self._umount_stderr = umount_stderr
        self._fail_match = fail_match
        self.calls: list[list[str]] = []
        self.pass_fds_calls: list[tuple[list[str], tuple]] = []

    def run(self, args, capture_output=False, pass_fds=(), **_kwargs):  # noqa: ANN001
        argv = list(args)
        self.calls.append(argv)
        self.pass_fds_calls.append((argv, tuple(pass_fds)))
        if argv and argv[0] == "umount":
            return _FakeCompletedProcess(self._umount_rc, self._umount_stderr)
        if self._fail_match is not None:
            m = self._fail_match(argv)
            if m is not None:
                rc, stderr = m
                return _FakeCompletedProcess(rc, stderr)
        return _FakeCompletedProcess(0)


class _FakeLibc:
    def syscall(self, *_a, **_k) -> int:
        return 0  # pivot_root "succeeds"


class _FakeCtypes:
    def CDLL(self, *_a, **_k) -> _FakeLibc:  # noqa: N802 - match ctypes.CDLL
        return _FakeLibc()

    def get_errno(self) -> int:
        return 0


class _FakeOs:
    """Delegate to real os for temp-tree setup; never chdir/rmdir/exec on jail absolute paths.

    fstat/stat are overridden so the post-bind scope identity check can be controlled without a
    real mount: by default fd and ``…/work`` share one (st_dev, st_ino); tests can diverge them.
    """

    def __init__(
        self,
        real_os: object,
        *,
        fd_identity: SimpleNamespace | None = None,
        work_identity: SimpleNamespace | None = None,
    ) -> None:
        self._real = real_os
        self.chdir_calls: list[str] = []
        self.rmdir_calls: list[str] = []
        self.execvp_calls: list[tuple[str, list[str]]] = []
        self.close_calls: list[int] = []
        matching = SimpleNamespace(st_dev=1, st_ino=100)
        self._fd_identity = fd_identity if fd_identity is not None else matching
        self._work_identity = work_identity if work_identity is not None else matching

    def __getattr__(self, name: str):
        return getattr(self._real, name)

    def fstat(self, fd: int):  # noqa: ANN201
        return self._fd_identity

    def stat(self, path: str):  # noqa: ANN201
        # Post-bind check targets ``nr + "/work"``; keep other stats on the real filesystem.
        if path == "/work" or path.endswith("/work"):
            return self._work_identity
        return self._real.stat(path)

    def close(self, fd: int) -> None:
        self.close_calls.append(fd)
        try:
            self._real.close(fd)
        except OSError:
            pass

    def chdir(self, path: str) -> None:
        self.chdir_calls.append(path)
        # no-op: do not enter host /work or the temp new-root

    def rmdir(self, path: str) -> None:
        self.rmdir_calls.append(path)
        if path in ("/.old", "/work"):
            return
        return self._real.rmdir(path)

    def execvp(self, file: str, args) -> None:  # noqa: ANN001
        self.execvp_calls.append((file, list(args)))
        raise _ExecReplaced()


class _FakeTempfile:
    def __init__(self) -> None:
        self.dirs: list[str] = []

    def mkdtemp(self, *a, **k) -> str:
        d = tempfile.mkdtemp(*a, **k)
        self.dirs.append(d)
        return d


def _install_fakes(
    monkeypatch: pytest.MonkeyPatch,
    *,
    umount_rc: int,
    umount_stderr: bytes = b"",
    fail_match=None,
    fd_identity: SimpleNamespace | None = None,
    work_identity: SimpleNamespace | None = None,
):
    fake_sp = _FakeSubprocess(umount_rc, umount_stderr, fail_match=fail_match)
    fake_os = _FakeOs(os, fd_identity=fd_identity, work_identity=work_identity)
    fake_tf = _FakeTempfile()
    monkeypatch.setattr(jb, "subprocess", fake_sp)
    monkeypatch.setattr(jb, "ctypes", _FakeCtypes())
    monkeypatch.setattr(jb, "os", fake_os)
    monkeypatch.setattr(jb, "tempfile", fake_tf)
    monkeypatch.setattr(jb, "_MOUNT_BIN", "mount")
    monkeypatch.setattr(jb, "_UMOUNT_BIN", "umount")
    return SimpleNamespace(subprocess=fake_sp, os=fake_os, tempfile=fake_tf)


def _cleanup_temp_dirs(fake_tf: _FakeTempfile) -> None:
    import shutil

    for d in fake_tf.dirs:
        shutil.rmtree(d, ignore_errors=True)


def _open_scope_fd() -> tuple[str, int]:
    scope = tempfile.mkdtemp(prefix="keel-jail-scope-")
    fd = os.open(scope, os.O_DIRECTORY | os.O_CLOEXEC)
    return scope, fd


def _close_fd_quiet(fd: int) -> None:
    try:
        os.close(fd)
    except OSError:
        pass


def _is_scope_bind(argv: list[str]) -> bool:
    return (
        len(argv) >= 4
        and argv[0] == "mount"
        and argv[1] == "--bind"
        and argv[2].startswith("/proc/self/fd/")
        and argv[3].endswith("/work")
    )


def test_umount_busy_refuses_exec_with_126(monkeypatch, capsys):
    fakes = _install_fakes(
        monkeypatch,
        umount_rc=1,
        umount_stderr=b"umount: /.old: target is busy\n",
    )
    scope, scope_fd = _open_scope_fd()
    try:
        monkeypatch.setattr(sys, "argv", ["_jail_bootstrap.py", str(scope_fd), "payload", "--flag"])
        rc = jb.main()
        assert rc == 126
        assert fakes.os.execvp_calls == []
        assert ["umount", "-l", "/.old"] in fakes.subprocess.calls
        assert fakes.os.rmdir_calls == []
        err = capsys.readouterr().err
        assert "umount" in err and "target is busy" in err
    finally:
        _close_fd_quiet(scope_fd)
        _cleanup_temp_dirs(fakes.tempfile)
        import shutil

        shutil.rmtree(scope, ignore_errors=True)


def test_umount_ok_reaches_execvp_with_cmd(monkeypatch):
    """Happy path: matching fstat/stat identity reaches execvp (post-bind check passes)."""
    fakes = _install_fakes(monkeypatch, umount_rc=0)
    scope, scope_fd = _open_scope_fd()
    try:
        monkeypatch.setattr(sys, "argv", ["_jail_bootstrap.py", str(scope_fd), "payload", "--flag"])
        with pytest.raises(_ExecReplaced):
            jb.main()
        assert fakes.os.execvp_calls == [("payload", ["payload", "--flag"])]
        assert ["umount", "-l", "/.old"] in fakes.subprocess.calls
        assert scope_fd in fakes.os.close_calls
        # A regression that silently dropped pass_fds from the scope-bind _m() call would reopen the
        # original fd-lost-across-exec bug without any of the mocked fakes noticing — assert it directly.
        scope_bind_calls = [c for c in fakes.subprocess.pass_fds_calls if _is_scope_bind(c[0])]
        assert scope_bind_calls, "scope bind mount call was never made"
        assert scope_bind_calls[0][1] == (scope_fd,)
    finally:
        _close_fd_quiet(scope_fd)
        _cleanup_temp_dirs(fakes.tempfile)
        import shutil

        shutil.rmtree(scope, ignore_errors=True)


def test_scope_identity_mismatch_refuses_exec_with_126(monkeypatch, capsys):
    """If post-bind (dev,ino) disagrees with the pinned fd, abort before pivot_root/exec."""
    fakes = _install_fakes(
        monkeypatch,
        umount_rc=0,
        fd_identity=SimpleNamespace(st_dev=1, st_ino=100),
        work_identity=SimpleNamespace(st_dev=1, st_ino=999),
    )
    scope, scope_fd = _open_scope_fd()
    try:
        monkeypatch.setattr(sys, "argv", ["_jail_bootstrap.py", str(scope_fd), "payload", "--flag"])
        rc = jb.main()
        assert rc == 126
        assert fakes.os.execvp_calls == []
        work_umounts = [
            c for c in fakes.subprocess.calls
            if len(c) >= 3 and c[0] == "umount" and c[1] == "-l" and c[2].endswith("/work")
        ]
        assert work_umounts, "expected best-effort umount -l of the mismatched /work mount"
        assert not any(c == ["umount", "-l", "/.old"] for c in fakes.subprocess.calls)
        err = capsys.readouterr().err
        assert "scope identity mismatch" in err
        assert "TOCTOU" in err or "aborting" in err
    finally:
        _close_fd_quiet(scope_fd)
        _cleanup_temp_dirs(fakes.tempfile)
        import shutil

        shutil.rmtree(scope, ignore_errors=True)


def test_make_rprivate_failure_refuses_exec_with_126(monkeypatch, capsys):
    def fail_match(argv: list[str]):
        if argv[:2] == ["mount", "--make-rprivate"]:
            return (32, b"mount: /: permission denied\n")
        return None

    fakes = _install_fakes(monkeypatch, umount_rc=0, fail_match=fail_match)
    scope, scope_fd = _open_scope_fd()
    try:
        monkeypatch.setattr(sys, "argv", ["_jail_bootstrap.py", str(scope_fd), "payload"])
        rc = jb.main()
        assert rc == 126
        assert fakes.os.execvp_calls == []
        assert not any(c and c[0] == "umount" for c in fakes.subprocess.calls)
        err = capsys.readouterr().err
        assert "make-rprivate" in err
    finally:
        _close_fd_quiet(scope_fd)
        _cleanup_temp_dirs(fakes.tempfile)
        import shutil

        shutil.rmtree(scope, ignore_errors=True)


def test_scope_bind_failure_refuses_exec_with_126(monkeypatch, capsys):
    scope, scope_fd = _open_scope_fd()

    def fail_match(argv: list[str]):
        if _is_scope_bind(argv):
            return (1, b"mount: special device ... busy\n")
        return None

    fakes = _install_fakes(monkeypatch, umount_rc=0, fail_match=fail_match)
    try:
        monkeypatch.setattr(sys, "argv", ["_jail_bootstrap.py", str(scope_fd), "payload"])
        rc = jb.main()
        assert rc == 126
        assert fakes.os.execvp_calls == []
        err = capsys.readouterr().err
        assert "bind scope" in err
    finally:
        _close_fd_quiet(scope_fd)
        _cleanup_temp_dirs(fakes.tempfile)
        import shutil

        shutil.rmtree(scope, ignore_errors=True)


def test_ro_dir_bind_failure_refuses_exec_with_126(monkeypatch, capsys):
    def fail_match(argv: list[str]):
        if argv[:2] == ["mount", "--bind"] and "-o" in argv and "/usr" in argv:
            return (1, b"mount: /usr: no such file or directory\n")
        return None

    fakes = _install_fakes(monkeypatch, umount_rc=0, fail_match=fail_match)
    scope, scope_fd = _open_scope_fd()
    try:
        monkeypatch.setattr(sys, "argv", ["_jail_bootstrap.py", str(scope_fd), "payload"])
        rc = jb.main()
        assert rc == 126
        assert fakes.os.execvp_calls == []
    finally:
        _close_fd_quiet(scope_fd)
        _cleanup_temp_dirs(fakes.tempfile)
        import shutil

        shutil.rmtree(scope, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
