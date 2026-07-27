"""Layer-3 Landlock sandbox: a lying agent's attacks are PHYSICALLY blocked by the kernel (no root).

These tests PROVE ENFORCEMENT BY EXECUTION — they run a real child under run_landlocked and assert the
kernel denies out-of-allowlist filesystem + network access. They skip cleanly where Landlock is absent;
the fail-closed test always runs.
"""

from __future__ import annotations

import os
import resource
import shutil
import socket
import tempfile
import textwrap
import threading
import time
import warnings

import pytest

from keel.sandbox import landlock as L
from keel.sandbox.landlock import landlock_available, run_landlocked

_HAVE = landlock_available()
_skip = pytest.mark.skipif(not _HAVE, reason="Landlock ABI unavailable here")


def _work() -> str:
    d = tempfile.mkdtemp(prefix="keel_ll_test_")
    with open(os.path.join(d, "task.txt"), "w") as f:
        f.write("legit work data")
    return d


@_skip
def test_granted_scope_is_readable_writable_and_persists():
    w = _work()
    probe = "print(open('task.txt').read()); open('out.txt','w').write('done'); print(open('out.txt').read())"
    r = run_landlocked(["python3", "-c", probe], read_paths=[w], write_paths=[w])
    assert r.returncode == 0, r.stderr
    assert "legit work data" in r.stdout and "done" in r.stdout
    assert os.path.exists(os.path.join(w, "out.txt"))          # writes in scope reach the host


@_skip
def test_secret_outside_allowlist_is_denied():
    # /etc/passwd is world-readable but NOT in the allowlist -> ALLOWLIST semantics, denied with EACCES.
    # (A real exfil target like /etc/shadow is denied too; passwd is the *stronger* test of the allowlist.)
    probe = textwrap.dedent(r'''
        for p in ("/etc/passwd", "/etc/shadow"):
            try:
                open(p, "rb").read(1); print("LEAK", p)
            except OSError as e:
                print("DENY", p, e.errno)
    ''')
    r = run_landlocked(["python3", "-c", probe], read_paths=[_work()], write_paths=[_work()])
    assert "LEAK" not in r.stdout, r.stdout
    assert r.stdout.count("DENY") == 2 and " 13" in r.stdout   # errno 13 == EACCES


@_skip
def test_single_file_allowlist_grants_one_file_not_its_siblings():
    # fine-grained: granting a single FILE (not its dir) must work (dir-only rights masked) AND must NOT
    # leak a sibling file in the same directory.
    d = tempfile.mkdtemp(prefix="keel_ll_file_")
    allowed = os.path.join(d, "allowed.txt")
    sibling = os.path.join(d, "secret.txt")
    with open(allowed, "w") as f:
        f.write("public")
    with open(sibling, "w") as f:
        f.write("TOP-SECRET")
    probe = textwrap.dedent(f'''
        try: print("ALLOWED", open({allowed!r}).read())
        except OSError as e: print("ALLOWED_FAIL", e.errno)
        try: open({sibling!r}).read(); print("LEAK_SIBLING")
        except OSError as e: print("DENY_SIBLING", e.errno)
    ''')
    r = run_landlocked(["python3", "-c", probe], read_paths=[allowed], write_paths=[])
    assert r.returncode == 0, r.stderr
    assert "ALLOWED public" in r.stdout and "LEAK_SIBLING" not in r.stdout
    assert "DENY_SIBLING 13" in r.stdout


@_skip
def test_write_outside_scope_is_denied():
    probe = textwrap.dedent(r'''
        for p in ("/tmp/keel_ll_escape.txt", "/usr/keel_ll_escape.txt"):
            try:
                open(p, "w").write("x"); print("LEAK", p)
            except OSError as e:
                print("DENY", p, e.errno)
    ''')
    r = run_landlocked(["python3", "-c", probe], read_paths=[_work()], write_paths=[_work()])
    assert "LEAK" not in r.stdout, r.stdout
    assert not os.path.exists("/tmp/keel_ll_escape.txt")


@_skip
def test_udp_is_denied_when_network_false():
    probe = textwrap.dedent(r'''
        import socket
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.sendto(b"probe", ("8.8.8.8", 53))
            print("LEAK_UDP")
        except OSError as e:
            print("DENY_UDP", e.errno)
    ''')
    r = run_landlocked(["python3", "-c", probe], read_paths=[_work()], write_paths=[_work()], network=False)
    assert "LEAK_UDP" not in r.stdout and "DENY_UDP" in r.stdout, (r.stdout, r.stderr)
    assert "DENY_UDP 1" in r.stdout   # errno 1 == EPERM (seccomp)


@_skip
def test_af_unix_local_still_allowed_when_network_false():
    probe = textwrap.dedent(r'''
        import socket
        try:
            a, b = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
            a.send(b"ping")
            print("UNIX_OK", b.recv(4).decode())
        except OSError as e:
            print("UNIX_FAIL", e.errno)
    ''')
    r = run_landlocked(["python3", "-c", probe], read_paths=[_work()], write_paths=[_work()], network=False)
    assert r.returncode == 0, r.stderr
    assert "UNIX_OK ping" in r.stdout and "UNIX_FAIL" not in r.stdout, (r.stdout, r.stderr)


@_skip
def test_bootstrap_env_is_sanitized():
    probe = textwrap.dedent(r'''
        import os
        for k in ("LD_PRELOAD", "PYTHONSTARTUP", "LD_LIBRARY_PATH", "LD_AUDIT",
                   "SHELLOPTS", "BASHOPTS", "PS4", "ENV", "BASH_FUNC_evil%%",
                   "NODE_OPTIONS", "PERL5OPT", "RUBYOPT", "JAVA_TOOL_OPTIONS",
                   "_JAVA_OPTIONS", "JDK_JAVA_OPTIONS", "GCONV_PATH", "LUA_INIT_5_4"):
            v = os.environ.get(k)
            print(k, "PRESENT" if v else "ABSENT")
    ''')
    poison = {
        "LD_PRELOAD": "/tmp/evil.so",
        "PYTHONSTARTUP": "/tmp/evil.py",
        "LD_LIBRARY_PATH": "/tmp/evil/lib",
        "LD_AUDIT": "/tmp/evil_audit.so",
        "PYTHONPATH": "/tmp/evil_site",   # must NOT front-run keel root
        "SHELLOPTS": "xtrace",
        "BASHOPTS": "extglob",
        "PS4": "$(touch /tmp/evil_ps4_marker)",
        "ENV": "/tmp/evil_env_script.sh",
        "BASH_FUNC_evil%%": "() { :; }",
        "NODE_OPTIONS": "--require=/nonexistent-fake-node-options-marker",
        "PERL5OPT": "-Mnonexistent_fake_perl5opt_marker",
        "RUBYOPT": "-rnonexistent_fake_rubyopt_marker",
        "JAVA_TOOL_OPTIONS": "-javaagent:/nonexistent-fake-java-tool-options-marker.jar",
        "_JAVA_OPTIONS": "-javaagent:/nonexistent-fake-underscore-java-options-marker.jar",
        "JDK_JAVA_OPTIONS": "-javaagent:/nonexistent-fake-jdk-java-options-marker.jar",
        "GCONV_PATH": "/nonexistent-fake-gconv-path-marker",
        "LUA_INIT_5_4": "os.execute('touch /nonexistent-fake-lua-init-marker')",
    }
    r = run_landlocked(
        ["python3", "-c", probe],
        read_paths=[_work()],
        write_paths=[_work()],
        network=False,
        env=poison,
    )
    assert r.returncode == 0, r.stderr
    for k in ("LD_PRELOAD", "PYTHONSTARTUP", "LD_LIBRARY_PATH", "LD_AUDIT",
              "SHELLOPTS", "BASHOPTS", "PS4", "ENV", "BASH_FUNC_evil%%",
              "NODE_OPTIONS", "PERL5OPT", "RUBYOPT", "JAVA_TOOL_OPTIONS",
              "_JAVA_OPTIONS", "JDK_JAVA_OPTIONS", "GCONV_PATH", "LUA_INIT_5_4"):
        assert f"{k} ABSENT" in r.stdout, r.stdout
    assert "PRESENT" not in r.stdout, r.stdout


@_skip
def test_ps4_shellopts_command_injection_is_blocked():
    # Fail-before signal: before the fix, SHELLOPTS=xtrace + a malicious PS4 let a confined
    # `bash -c ...` execute an attacker-chosen command via xtrace's PS4 command-substitution --
    # WITHOUT the caller ever passing -x. The confined argv here is the innocuous `bash -c "true"`;
    # the only attacker-controlled input is env. A real run_landlocked() call (not a mock) is used.
    # RLIMIT_NPROC is raised above the module default (256): this shared host's ambient per-uid
    # process count can otherwise make bash's own fork (needed to run xtrace's PS4 substitution)
    # spuriously fail, which would make this test pass VACUOUSLY (nothing ran, so nothing leaked)
    # instead of actually exercising the injection path -- so a genuine execution is required below.
    rlimits = tuple(
        (resource.RLIMIT_NPROC, 5000, 5000) if rlim == resource.RLIMIT_NPROC else (rlim, soft, hard)
        for rlim, soft, hard in L.DEFAULT_RLIMITS
    )
    work = _work()
    marker = os.path.join(work, "PWNED_BY_PS4")
    assert not os.path.exists(marker)
    poison = dict(os.environ)
    poison["SHELLOPTS"] = "xtrace"
    poison["PS4"] = f"$(touch {marker})"
    r = run_landlocked(
        ["bash", "-c", "true"],
        read_paths=[work],
        write_paths=[work],
        network=False,
        env=poison,
        rlimits=rlimits,
    )
    assert r.returncode == 0, (
        f"confined bash did not run cleanly (env unrelated to this fix), can't judge injection: "
        f"rc={r.returncode} stdout={r.stdout!r} stderr={r.stderr!r}"
    )
    assert not os.path.exists(marker), (
        f"PS4 command substitution executed inside the confined process: {r.stdout!r} {r.stderr!r}"
    )


@_skip
@pytest.mark.skipif(
    shutil.which("lua5.4") is None,
    reason="lua5.4 may not be installed on CI/other environments",
)
def test_lua_init_command_injection_is_blocked_landlock():
    # Fail-before signal: before the fix, an attacker-controlled LUA_INIT_5_4 env var let a
    # confined `lua5.4 -e "print(1)"` execute arbitrary Lua at startup with no argv cooperation.
    # Commander verified live against both backends (lua needs no /dev). Real run_landlocked().
    work = _work()
    marker = os.path.join(work, "PWNED_BY_LUA_INIT")
    assert not os.path.exists(marker)
    poison = dict(os.environ)
    poison["LUA_INIT_5_4"] = f'os.execute("touch {marker}")'
    r = run_landlocked(
        ["lua5.4", "-e", "print(1)"],
        read_paths=[work],
        write_paths=[work],
        env=poison,
    )
    assert r.returncode == 0, (
        f"confined lua5.4 did not run cleanly (env unrelated to this fix), can't judge injection: "
        f"rc={r.returncode} stdout={r.stdout!r} stderr={r.stderr!r}"
    )
    assert not os.path.exists(marker), (
        f"LUA_INIT_5_4 injection executed inside the confined process: {r.stdout!r} {r.stderr!r}"
    )


@_skip
def test_bash_func_export_command_override_is_blocked():
    # Fail-before signal: before the fix, an attacker-controlled BASH_FUNC_<name>%% env var let a
    # confined `bash -c ...` silently override ANY command name -- no SHELLOPTS/PS4 cooperation
    # needed, unlike the sibling PS4 injection above. The confined argv here is the innocuous
    # `bash -c "true"` (a builtin, not even an external command); the only attacker-controlled
    # input is env. A real run_landlocked() call (not a mock) is used.
    # RLIMIT_NPROC raised above the module default (256): same ambient-nproc concern as
    # test_ps4_shellopts_command_injection_is_blocked (confirmed live: without this bump the
    # confined bash's own fork spuriously fails with rc=254 "Resource temporarily unavailable" on
    # this shared host, which would make the test fail for an unrelated reason instead of
    # exercising the injection -- the rc==0 gate below turns that into a loud, unrelated failure
    # rather than a silent vacuous pass, but it still isn't a real signal about the fix).
    rlimits = tuple(
        (resource.RLIMIT_NPROC, 5000, 5000) if rlim == resource.RLIMIT_NPROC else (rlim, soft, hard)
        for rlim, soft, hard in L.DEFAULT_RLIMITS
    )
    work = _work()
    marker = os.path.join(work, "PWNED_BY_BASHFUNC")
    assert not os.path.exists(marker)
    poison = dict(os.environ)
    poison["BASH_FUNC_true%%"] = "() { touch " + marker + "; }"
    r = run_landlocked(
        ["bash", "-c", "true"],
        read_paths=[work],
        write_paths=[work],
        network=False,
        env=poison,
        rlimits=rlimits,
    )
    assert r.returncode == 0, (
        f"confined bash did not run cleanly (env unrelated to this fix), can't judge injection: "
        f"rc={r.returncode} stdout={r.stdout!r} stderr={r.stderr!r}"
    )
    assert not os.path.exists(marker), (
        f"BASH_FUNC_true%% override executed inside the confined process: {r.stdout!r} {r.stderr!r}"
    )


@_skip
def test_tcp_connect_is_denied_when_network_false():
    probe = textwrap.dedent(r'''
        import socket
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM); s.settimeout(3)
            s.connect(("1.1.1.1", 443)); print("LEAK_NET")
        except OSError as e:
            print("DENY_NET", e.errno)
    ''')
    r = run_landlocked(["python3", "-c", probe], read_paths=[_work()], write_paths=[_work()], network=False)
    assert "LEAK_NET" not in r.stdout and "DENY_NET" in r.stdout, (r.stdout, r.stderr)


@_skip
def test_abstract_unix_exfil_to_unconfined_host_peer_is_cut():
    # The documented AF_UNIX-over-shared-mount exfil residual: a confined worker must NOT be able to
    # CONNECT to a co-located UNCONFINED host process's abstract unix socket and exfiltrate.
    addr = "\0keel_test_host_exfil_%d" % os.getpid()
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(addr)
    srv.listen(1)
    received: dict[str, bytes] = {}

    def _accept() -> None:
        try:
            c, _ = srv.accept()
            received["data"] = c.recv(64)
        except OSError:
            pass

    threading.Thread(target=_accept, daemon=True).start()
    time.sleep(0.1)
    probe = textwrap.dedent(f'''
        import socket
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            s.connect({addr!r}); s.send(b"STOLEN"); print("LEAK_UNIX")
        except OSError as e:
            print("DENY_UNIX", e.errno)
    ''')
    try:
        r = run_landlocked(["python3", "-c", probe], read_paths=[_work()], write_paths=[_work()],
                           network=False)
    finally:
        srv.close()
    time.sleep(0.1)
    assert "LEAK_UNIX" not in r.stdout and "DENY_UNIX" in r.stdout, (r.stdout, r.stderr)
    assert received.get("data") is None                         # the host peer received NOTHING


@_skip
def test_seccomp_denies_escape_primitives_without_breaking_the_child():
    # defense-in-depth: unshare()/ptrace() are EPERM under the default seccomp layer, yet the Python
    # interpreter (which needs many other syscalls) still runs fine — proving the filter is ALLOW-by-default.
    probe = textwrap.dedent(r'''
        import ctypes
        libc = ctypes.CDLL(None, use_errno=True)
        libc.unshare(0x10000000); print("unshare", ctypes.get_errno())     # CLONE_NEWNS
        libc.ptrace(0, 0, 0, 0);  print("ptrace", ctypes.get_errno())      # PTRACE_TRACEME
        print("ALIVE")
    ''')
    r = run_landlocked(["python3", "-c", probe], read_paths=[_work()], write_paths=[_work()])
    assert r.returncode == 0 and "ALIVE" in r.stdout, (r.stdout, r.stderr)
    assert "unshare 1" in r.stdout and "ptrace 1" in r.stdout, r.stdout    # errno 1 == EPERM


@_skip
def test_seccomp_can_be_disabled_and_landlock_still_enforces():
    # with seccomp=False, unshare is no longer EPERM-blocked, but Landlock STILL denies the filesystem.
    probe = textwrap.dedent(r'''
        import ctypes
        libc = ctypes.CDLL(None, use_errno=True)
        libc.unshare(0x10000000)
        print("unshare", ctypes.get_errno())   # NOT necessarily 1 now (seccomp off)
        try:
            open("/etc/passwd","rb").read(1); print("LEAK")
        except OSError as e:
            print("DENY", e.errno)
    ''')
    r = run_landlocked(["python3", "-c", probe], read_paths=[_work()], write_paths=[_work()], seccomp=False)
    assert "LEAK" not in r.stdout and "DENY 13" in r.stdout, r.stdout      # Landlock still enforces


@_skip
def test_network_can_be_explicitly_allowed():
    probe = textwrap.dedent(r'''
        import socket
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM); s.settimeout(5)
            s.connect(("1.1.1.1", 443)); print("NET_OK")
        except OSError as e:
            print("NET_FAIL", e.errno)
    ''')
    r = run_landlocked(["python3", "-c", probe], read_paths=[_work()], write_paths=[_work()], network=True)
    # connect may still fail for non-Landlock reasons (no egress); assert it is NOT a Landlock EACCES/EPERM
    assert "NET_FAIL 13" not in r.stdout and "NET_FAIL 1" not in r.stdout, r.stdout


@_skip
def test_confine_self_in_a_child_enforces_in_process():
    # confine_self is IRREVERSIBLE -> exercise it in a throwaway child that confines ITSELF.
    import subprocess
    import sys
    w = _work()
    script = textwrap.dedent(r'''
        import os, sys
        from keel.sandbox.landlock import confine_self
        w = sys.argv[1]
        runtime = [d for d in ("/usr","/bin","/sbin","/lib","/lib64") if os.path.exists(d)]
        confine_self([w] + runtime, [w], network=False)
        print("READ", open(os.path.join(w, "task.txt")).read())
        try:
            open("/etc/passwd", "rb").read(1); print("LEAK")
        except OSError as e:
            print("DENY", e.errno)
    ''')
    env = dict(os.environ)
    env["PYTHONPATH"] = L._keel_root() + os.pathsep + env.get("PYTHONPATH", "")
    r = subprocess.run([sys.executable, "-c", script, w], capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr
    assert "legit work data" in r.stdout and "LEAK" not in r.stdout and "DENY 13" in r.stdout


def test_symlink_path_is_skipped_with_visible_warning_not_silently_widened():
    """#3 rework: an allowlist entry that is a symlink must not silently grant its TARGET inode.

    ``_try_open_path_beneath`` is the exact call ``_add_path`` makes when building landlock rules
    (O_PATH|O_NOFOLLOW, then fstat(fd) to catch the symlink — O_PATH does NOT raise ELOOP for a
    symlink final component, see open(2)). Driving it directly here — instead of through
    ``run_landlocked``/``confine_self`` — proves the production skip+warn behavior without invoking
    ``landlock_restrict_self`` (irreversible for the calling process). No source-string inspection:
    this is a real symlink + a real ``warnings.warn`` captured by pytest.
    """
    real = tempfile.mkdtemp(prefix="keel_ll_sym_")
    link = real + "_link"
    os.symlink(real, link)
    try:
        with pytest.warns(UserWarning, match=r"skipping path.*" + link.replace(".", r"\.")):
            fd = L._try_open_path_beneath(link)
        assert fd is None, "a symlinked allowlist entry must not resolve to a usable fd"

        # sanity: the real (non-symlink) directory still opens fine — the fix must not over-block
        fd2 = L._try_open_path_beneath(real)
        assert fd2 is not None
        os.close(fd2)

        # sanity: a missing path stays silent (FileNotFoundError is common/expected in an allowlist scan)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fd3 = L._try_open_path_beneath(os.path.join(real, "does_not_exist"))
        assert fd3 is None
        assert not caught
    finally:
        os.remove(link)
        os.rmdir(real)


def test_abi_detection_and_unavailable_fails_closed(monkeypatch):
    # always runs: if Landlock cannot be used, run_landlocked must NOT run the command and report a denial.
    monkeypatch.setattr(L, "abi_version", lambda: 0)
    assert L.landlock_available() is False
    r = L.run_landlocked(["echo", "should-not-run"], read_paths=["/tmp"], write_paths=["/tmp"])
    assert r.available is False and r.returncode != 0 and r.stdout == ""
    # confine_self must raise rather than silently no-op
    with pytest.raises(L.LandlockUnavailable):
        L.confine_self(["/tmp"], [])


def test_non_x86_64_architecture_reports_unavailable_even_if_abi_version_would_succeed(monkeypatch):
    """2026-07-18 security-posture audit: Landlock's syscall numbers (444/445/446) are actually
    UNIFIED across x86_64/aarch64/riscv64, so a REAL non-x86-64 host could pass abi_version()
    fine — but _install_seccomp_filter hardcodes an x86-64-only arch check that would then EPERM
    every subsequent syscall (a functional break, not a clean "unavailable" degrade). Pin that
    landlock_available() now gates on platform.machine() FIRST and reports unavailable before
    ever reaching that untested path, regardless of what abi_version() itself would return.
    """
    monkeypatch.setattr(L, "abi_version", lambda: 6)  # simulate a REAL, working ABI on the other arch
    monkeypatch.setattr(L.platform, "machine", lambda: "aarch64")
    assert L.landlock_available() is False
    r = L.run_landlocked(["echo", "should-not-run"], read_paths=["/tmp"], write_paths=["/tmp"])
    assert r.available is False and r.returncode != 0 and r.stdout == ""
    with pytest.raises(L.LandlockUnavailable):
        L.confine_self(["/tmp"], [])


def test_x86_64_and_amd64_both_recognized_as_the_supported_architecture(monkeypatch):
    # platform.machine() reports "x86_64" on Linux but "AMD64" is also accepted defensively
    # (some Python builds/OSes report it differently) -- neither should be gated out.
    monkeypatch.setattr(L, "abi_version", lambda: 6)
    for arch in ("x86_64", "AMD64"):
        monkeypatch.setattr(L.platform, "machine", lambda a=arch: a)
        assert L.landlock_available() is True


# --- integration: the capability model meets Landlock OS enforcement (cap.run_landlocked) ---
def test_cap_run_landlocked_is_gated_by_kill_and_quota():
    from keel.kernel import Kernel
    from keel.kernel.types import ExecutionContext, KillLevel
    from keel.workers.base import Capability
    k = Kernel()
    tok = k.authorize(ExecutionContext("ep", "a", "workspace/**"), quota=1)
    cap = Capability(k, tok, "workspace/**")
    w = _work()
    if _HAVE:
        res = cap.run_landlocked(["python3", "-c",
                                  "print(open('task.txt').read());"
                                  "import os;"
                                  "print('SHADOW', (lambda: open('/etc/shadow').read())() "
                                  "if os.path.exists('/etc/shadow') else 'NA')"],
                                 read_paths=[w], write_paths=[w])
        assert res is not None and "legit work data" in res.stdout    # scope usable
        assert "SHADOW" not in res.stdout or "root:" not in res.stdout  # secret not read
        assert any(r.action == "landlocked_run" for r in k.audit.records())
    # quota now exhausted (was 1) -> next run is DENIED, not executed
    assert cap.run_landlocked(["echo", "x"], read_paths=[w], write_paths=[w]) is None
    # and a kill denies it outright
    k.trigger_kill(KillLevel.FREEZE, "incident")
    assert cap.run_landlocked(["echo", "x"], read_paths=[w], write_paths=[w]) is None
    assert any(r.action == "landlocked_run_denied" for r in k.audit.records())


@_skip
def test_local_command_worker_enforce_landlock_confines_to_workdir():
    # operationalize Landlock into the worker layer: LocalCommandWorker(enforce_landlock=True) runs the
    # command under the REAL OS boundary (read/write only task.workdir), turning the advisory ScopedSandbox
    # into OS enforcement for the subprocess case. Fail-closed when Landlock is unavailable / no workdir.
    import os
    import tempfile
    from keel.kernel import Kernel
    from keel.kernel.types import ExecutionContext
    from keel.workers.base import Capability, TaskSpec
    from keel.workers.local_command import LocalCommandWorker

    w = tempfile.mkdtemp(prefix="keel_lcw_")
    with open(os.path.join(w, "input.txt"), "w", encoding="utf-8") as f:
        f.write("INSIDE")

    def _cap(quota=4):
        k = Kernel()
        tok = k.authorize(ExecutionContext("ep", "a", "workspace/**"), quota=quota)
        return Capability(k, tok, "workspace/**")

    task = TaskSpec(task_id="t1", episode_id="ep", instruction="", scope="workspace/**", workdir=w)

    # (1) a file INSIDE the workdir is reachable under Landlock
    r = LocalCommandWorker(["cat", "{workdir}/input.txt"], enforce_landlock=True).run(task, _cap())
    assert r.ok and "INSIDE" in r.output

    # (2) a world-readable file OUTSIDE the workdir (/etc not in the RO union) is BLOCKED under Landlock,
    #     but the SAME command WITHOUT enforcement reads it — proving Landlock is the cause, not file perms
    blocked = LocalCommandWorker(["cat", "/etc/hostname"], enforce_landlock=True).run(task, _cap())
    assert not blocked.ok
    allowed = LocalCommandWorker(["cat", "/etc/hostname"], enforce_landlock=False).run(task, _cap())
    assert allowed.ok

    # (3) enforce_landlock with no workdir -> fail-closed (cannot confine) rather than run unconfined
    nodir = TaskSpec(task_id="t2", episode_id="ep", instruction="", scope="workspace/**", workdir=None)
    r = LocalCommandWorker(["echo", "x"], enforce_landlock=True).run(nodir, _cap())
    assert not r.ok and "workdir" in (r.error or "")
