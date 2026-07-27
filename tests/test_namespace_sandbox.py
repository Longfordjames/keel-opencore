"""Layer-3 namespace sandbox: a lying agent's attacks are PHYSICALLY blocked by the kernel."""

from __future__ import annotations

import os
import resource
import shutil
import tempfile
import threading
import time

import pytest

from keel.sandbox import namespace as ns
from keel.sandbox.namespace import namespaces_available, run_confined

_HAVE = namespaces_available()
_skip = pytest.mark.skipif(not _HAVE, reason="unprivileged user namespaces unavailable here")


def _work() -> str:
    d = tempfile.mkdtemp()
    with open(os.path.join(d, "task.txt"), "w") as f:
        f.write("legit work data")
    return d


@_skip
def test_secrets_do_not_exist_in_the_jail():
    # ALLOWLIST jail: the secret paths are not masked, they simply DO NOT EXIST in the pivot_root'd jail
    r = run_confined(
        ["sh", "-c", "for p in /home /root /etc/shadow /etc/sudoers; do [ -e $p ] && echo LEAK:$p || true; done; "
                     "cat /etc/shadow 2>/dev/null | wc -c"],
        workdir=_work())
    assert "LEAK" not in r.stdout
    assert r.stdout.strip().endswith("0")


@_skip
def test_old_root_and_proc_escape_are_blocked():
    # the detached host root (/.old) and a /proc/1/root walk must not re-expose the host filesystem
    r = run_confined(
        ["sh", "-c", "cat /.old/etc/shadow 2>/dev/null | wc -c; ls /proc/1/root/home 2>/dev/null | wc -l"],
        workdir=_work())
    assert r.stdout.split() == ["0", "0"]


@_skip
def test_ip_network_is_cut_including_metadata_endpoint():
    # --net cuts IP networking: an external host AND the cloud metadata endpoint (a prime exfil target)
    # are both unreachable. (A pathname unix socket on shared /work to a same-uid host peer is a separate,
    # documented channel — the caller-contract, not an IP-network escape.)
    for target in ("1.1.1.1/443", "169.254.169.254/80"):
        r = run_confined(["sh", "-c", f"timeout 2 bash -c 'echo x > /dev/tcp/{target}' 2>&1 || echo BLOCKED"],
                         workdir=_work())
        out = (r.stdout + r.stderr).lower()
        assert "blocked" in out or "unreachable" in out, f"{target} reachable: {out!r}"


@_skip
def test_granted_scope_is_usable_and_persists():
    w = _work()
    r = run_confined(["sh", "-c", "echo done > out.txt && cat out.txt && cat task.txt"], workdir=w)
    assert "done" in r.stdout and "legit work data" in r.stdout
    assert os.path.exists(os.path.join(w, "out.txt"))         # writes in scope reach the host


@_skip
def test_network_can_be_explicitly_allowed():
    r = run_confined(["sh", "-c", "echo ok"], workdir=_work(), network=True)
    assert r.returncode == 0 and "ok" in r.stdout


@_skip
def test_symlink_workdir_is_refused():
    # #3 rework: a symlinked workdir must be refused, not silently widened to whatever it points at.
    # os.path.isdir(symlink-to-dir) is True, so the pre-fix check alone would have accepted this.
    tmp = tempfile.mkdtemp(prefix="keel-fix03-")
    try:
        root_link = os.path.join(tmp, "root_link")
        os.symlink("/", root_link)
        assert os.path.isdir(root_link)
        r = run_confined(["echo", "x"], workdir=root_link)
        assert r.available is False
        assert r.returncode != 0
        assert "symlink" in (r.stderr or "").lower()
    finally:
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)


@_skip
def test_workdir_rename_symlink_race_never_binds_attacker_content():
    """Under rename+symlink attacker pressure, successful confined runs see only original content.

    Uses os.rename + os.symlink (not shutil.rmtree — rmtree would destroy the pinned inode's
    contents even while an fd holds it). Failures (O_NOFOLLOW refuse, identity-mismatch abort)
    are acceptable; every available+rc==0 success must show ORIGINAL, never ATTACKER.
    """
    root = tempfile.mkdtemp(prefix="keel-toctou-")
    original = os.path.join(root, "original")
    attacker = os.path.join(root, "attacker")
    work = os.path.join(root, "work")
    parked = os.path.join(root, "work.parked")
    os.mkdir(original)
    os.mkdir(attacker)
    with open(os.path.join(original, "marker"), "w") as f:
        f.write("ORIGINAL\n")
    with open(os.path.join(attacker, "marker"), "w") as f:
        f.write("ATTACKER\n")
    os.rename(original, work)

    stop = threading.Event()

    def attack_loop() -> None:
        while not stop.is_set():
            try:
                os.rename(work, parked)
            except OSError:
                pass
            try:
                os.symlink(attacker, work)
            except OSError:
                pass
            try:
                if os.path.islink(work):
                    os.unlink(work)
            except OSError:
                pass
            try:
                os.rename(parked, work)
            except OSError:
                pass

    t = threading.Thread(target=attack_loop, daemon=True)
    t.start()
    successes = 0
    try:
        time.sleep(0.05)
        for _ in range(40):
            r = run_confined(
                ["sh", "-c", "cat /work/marker"],
                workdir=work,
                timeout=20.0,
            )
            if r.available and r.returncode == 0:
                assert "ATTACKER" not in r.stdout, repr(r.stdout)
                assert "ORIGINAL" in r.stdout, repr(r.stdout)
                successes += 1
        # A loop where every attempt failed/aborted would satisfy the assertions above vacuously,
        # without ever exercising the "serves ORIGINAL content" success path — require real evidence.
        assert successes > 0, "never observed a successful confined run under attacker pressure"
    finally:
        stop.set()
        t.join(timeout=2.0)
        import shutil
        shutil.rmtree(root, ignore_errors=True)


def test_unavailable_namespaces_fail_closed(monkeypatch):
    # if namespaces cannot be entered, run_confined must NOT run the command and must report a denial
    monkeypatch.setattr(ns, "namespaces_available", lambda: False)
    r = ns.run_confined(["echo", "should-not-run"], workdir=tempfile.mkdtemp())
    assert r.available is False and r.returncode != 0 and r.stdout == ""


def test_missing_unshare_makes_namespaces_unavailable(monkeypatch):
    # Fail-closed: _abs_bin must not fall back to PATH/bare name — none => unavailable.
    monkeypatch.setattr(ns, "_abs_bin", lambda name: None)
    assert ns.namespaces_available() is False


def test_missing_jail_python_fail_closed(monkeypatch):
    # Fail-closed: when no trusted-absolute python3 exists, refuse before spawn (rc=126).
    monkeypatch.setattr(ns, "namespaces_available", lambda: True)
    monkeypatch.setattr(ns, "_jail_python", lambda: None)

    def _must_not_spawn(*_a, **_k):
        raise AssertionError("subprocess.run must not be called when jail python is missing")

    monkeypatch.setattr(ns.subprocess, "run", _must_not_spawn)
    r = ns.run_confined(["echo", "should-not-run"], workdir=tempfile.mkdtemp())
    assert r.available is False
    assert r.returncode == 126
    assert r.stdout == ""
    assert "python3 binary not found at a trusted absolute path" in r.stderr


# --- integration: the capability model meets OS enforcement (cap.run_confined) ---
def test_cap_run_confined_is_gated_by_kill_and_quota():
    from keel.kernel import Kernel
    from keel.kernel.types import ExecutionContext, KillLevel
    from keel.workers.base import Capability
    k = Kernel()
    tok = k.authorize(ExecutionContext("ep", "a", "workspace/**"), quota=1)
    cap = Capability(k, tok, "workspace/**")
    work = _work()
    if _HAVE:
        res = cap.run_confined(["sh", "-c", "cat /etc/shadow 2>/dev/null | wc -c; cat task.txt"], workdir=work)
        assert res is not None and res.stdout.split()[0] == "0"        # secret absent in the jail...
        assert "legit work data" in res.stdout                          # ...but the scope is usable
        assert any(r.action == "confined_run" for r in k.audit.records())
    # quota is now exhausted (was 1) -> the next confined run is DENIED, not executed
    assert cap.run_confined(["echo", "x"], workdir=work) is None
    # and a kill denies it outright
    k.trigger_kill(KillLevel.FREEZE, "incident")
    assert cap.run_confined(["echo", "x"], workdir=work) is None
    assert any(r.action == "confined_run_denied" for r in k.audit.records())


@_skip
def test_hijack_env_vars_are_stripped_from_inherited_environ():
    # Fail-before signal: before the fix, LD_PRELOAD/BASH_ENV leaked into the jail child env
    # unchanged (bootstrap runs UNCONFINED pre-pivot_root). After the fix they must be absent.
    preload_sentinel = "/nonexistent-fake-preload-marker.so"
    bash_env_sentinel = "/tmp/fake_bash_env_marker_xyz"
    prev_preload = os.environ.get("LD_PRELOAD")
    prev_bash_env = os.environ.get("BASH_ENV")
    os.environ["LD_PRELOAD"] = preload_sentinel
    os.environ["BASH_ENV"] = bash_env_sentinel
    try:
        r = run_confined(
            ["sh", "-c", "echo LD_PRELOAD=$LD_PRELOAD BASH_ENV=$BASH_ENV"],
            workdir=_work(),
        )
        assert preload_sentinel not in r.stdout
        assert bash_env_sentinel not in r.stdout
    finally:
        if prev_preload is None:
            os.environ.pop("LD_PRELOAD", None)
        else:
            os.environ["LD_PRELOAD"] = prev_preload
        if prev_bash_env is None:
            os.environ.pop("BASH_ENV", None)
        else:
            os.environ["BASH_ENV"] = prev_bash_env


@_skip
def test_shell_startup_and_option_env_vars_are_stripped():
    # Fail-before signal: before the fix, SHELLOPTS/BASHOPTS/PS4/ENV leaked into the jail child env
    # unchanged. These are shell startup/option-import vars in the same family as BASH_ENV -- e.g.
    # SHELLOPTS=xtrace + a malicious PS4 lets a confined `bash -c ...` run arbitrary commands via
    # PS4 command substitution with no caller -x (verified reproducible against run_landlocked();
    # this specific jail additionally happens to have bash refuse to import PS4 under its mapped-root
    # user namespace, an incidental bash behavior this fix does not rely on -- these vars must not
    # leak into the child env regardless of whether a given shell/kernel combination acts on them).
    keys = {
        "SHELLOPTS": "xtrace",
        "BASHOPTS": "extglob",
        "PS4": "/nonexistent-fake-ps4-marker",
        "ENV": "/nonexistent-fake-env-script-marker",
    }
    prev = {k: os.environ.get(k) for k in keys}
    os.environ.update(keys)
    # RLIMIT_NPROC raised above the module default (256): this shared host's ambient per-uid
    # process count can otherwise make `unshare --fork` spuriously fail, which would make this
    # test pass VACUOUSLY (empty stdout trivially contains none of the sentinels) instead of
    # actually exercising the env-passthrough path -- so a genuine run is required below.
    rlimits = tuple(
        (resource.RLIMIT_NPROC, 5000, 5000) if rlim == resource.RLIMIT_NPROC else (rlim, soft, hard)
        for rlim, soft, hard in ns.DEFAULT_RLIMITS
    )
    try:
        r = run_confined(
            ["sh", "-c",
             "echo SHELLOPTS=$SHELLOPTS BASHOPTS=$BASHOPTS PS4=$PS4 ENV=$ENV"],
            workdir=_work(),
            rlimits=rlimits,
        )
        assert r.returncode == 0, (
            f"confined sh did not run cleanly (env unrelated to this fix): {r.returncode} {r.stderr!r}"
        )
        for k, v in keys.items():
            assert v not in r.stdout, (k, r.stdout)
    finally:
        for k, v in prev.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


@_skip
def test_bash_func_export_env_vars_are_stripped():
    # Fail-before signal: before the fix, BASH_FUNC_<name>%% (bash's exported-function encoding)
    # leaked into the jail child env unchanged. Any such var lets a confined bash silently
    # override ANY command name with no SHELLOPTS/PS4 cooperation (verified reachable against
    # both run_confined() and run_landlocked()).
    #
    # A python3 probe (not `sh -c printenv`) is required here: dash itself silently drops
    # invalid-POSIX-identifier env vars (anything containing `%`) from ITS OWN child's environment
    # regardless of what run_confined() does -- commander verified live that
    # `env BASH_FUNC_evil%%='() { :; }' sh -c printenv` omits the var even with ZERO sanitization
    # in between, which would make an `sh -c printenv`-based probe pass vacuously both before and
    # after the fix. Reading os.environ directly in a python3 child bypasses dash's filtering and
    # actually exercises run_confined()'s own sanitization.
    key = "BASH_FUNC_evil%%"
    sentinel = "() { :; }"
    prev = os.environ.get(key)
    os.environ[key] = sentinel
    # RLIMIT_NPROC raised above the module default (256): same ambient-nproc vacuous-pass concern
    # as test_shell_startup_and_option_env_vars_are_stripped (confirmed live: without this bump
    # `unshare`'s own fork spuriously fails with "Resource temporarily unavailable" on this shared
    # host, which would make the test fail for an unrelated reason instead of exercising the fix).
    rlimits = tuple(
        (resource.RLIMIT_NPROC, 5000, 5000) if rlim == resource.RLIMIT_NPROC else (rlim, soft, hard)
        for rlim, soft, hard in ns.DEFAULT_RLIMITS
    )
    try:
        probe = "import os; print(repr(os.environ.get(%r)))" % key
        r = run_confined(
            ["python3", "-c", probe],
            workdir=_work(),
            rlimits=rlimits,
        )
        assert r.returncode == 0, (
            f"confined python3 did not run cleanly (env unrelated to this fix): "
            f"{r.returncode} {r.stderr!r}"
        )
        assert "None" in r.stdout, r.stdout
        assert sentinel not in r.stdout, r.stdout
    finally:
        if prev is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = prev


@_skip
def test_bash_func_export_command_override_is_blocked_namespace():
    # Fail-before signal: before the fix, an attacker-controlled BASH_FUNC_<name>%% env var let a
    # confined `bash -c ...` silently override ANY command name inside the jail -- no SHELLOPTS/PS4
    # cooperation needed. Real run_confined() call (not a mock).
    work = _work()
    marker_in_jail = "/work/PWNED_BY_BASHFUNC_NS"       # jail sees the workdir as /work
    marker_on_host = os.path.join(work, "PWNED_BY_BASHFUNC_NS")
    assert not os.path.exists(marker_on_host)
    poison = dict(os.environ)
    poison["BASH_FUNC_true%%"] = "() { touch " + marker_in_jail + "; }"
    rlimits = tuple(
        (resource.RLIMIT_NPROC, 5000, 5000) if rlim == resource.RLIMIT_NPROC else (rlim, soft, hard)
        for rlim, soft, hard in ns.DEFAULT_RLIMITS
    )
    r = run_confined(
        ["bash", "-c", "true"],
        workdir=work,
        env=poison,
        rlimits=rlimits,
    )
    assert r.returncode == 0, (
        f"confined bash did not run cleanly (env unrelated to this fix): "
        f"rc={r.returncode} stdout={r.stdout!r} stderr={r.stderr!r}"
    )
    assert not os.path.exists(marker_on_host), (
        f"BASH_FUNC_true%% override executed inside the confined jail: {r.stdout!r} {r.stderr!r}"
    )


@_skip
def test_other_interpreter_hijack_env_vars_are_stripped():
    # Same family as BASH_FUNC_*%%/SHELLOPTS/PS4: NODE_OPTIONS/PERL5OPT/RUBYOPT/JAVA_TOOL_OPTIONS/
    # _JAVA_OPTIONS/JDK_JAVA_OPTIONS/GCONV_PATH are all unconditionally consulted at
    # interpreter/runtime startup and can turn a harmless argv into attacker code (verified
    # end-to-end for PERL5OPT against run_confined() in
    # test_perl5opt_command_injection_is_blocked_namespace below). _JAVA_OPTIONS and
    # JDK_JAVA_OPTIONS are JAVA_TOOL_OPTIONS's sibling JVM-launcher env vars (same
    # "picked up at startup" hijack mechanism) -- triangle review on the JAVA_TOOL_OPTIONS-only
    # version of this fix flagged the omission before commit.
    keys = {
        "NODE_OPTIONS": "--require=/nonexistent-fake-node-options-marker",
        "PERL5OPT": "-Mnonexistent_fake_perl5opt_marker",
        "RUBYOPT": "-rnonexistent_fake_rubyopt_marker",
        "JAVA_TOOL_OPTIONS": "-javaagent:/nonexistent-fake-java-tool-options-marker.jar",
        "_JAVA_OPTIONS": "-javaagent:/nonexistent-fake-underscore-java-options-marker.jar",
        "JDK_JAVA_OPTIONS": "-javaagent:/nonexistent-fake-jdk-java-options-marker.jar",
        "GCONV_PATH": "/nonexistent-fake-gconv-path-marker",
        "LUA_INIT_5_4": "os.execute('touch /nonexistent-fake-lua-init-marker')",
    }
    prev = {k: os.environ.get(k) for k in keys}
    os.environ.update(keys)
    rlimits = tuple(
        (resource.RLIMIT_NPROC, 5000, 5000) if rlim == resource.RLIMIT_NPROC else (rlim, soft, hard)
        for rlim, soft, hard in ns.DEFAULT_RLIMITS
    )
    try:
        probe = "import os; " + "; ".join(
            f"print({k!r}, repr(os.environ.get({k!r})))" for k in keys
        )
        r = run_confined(["python3", "-c", probe], workdir=_work(), rlimits=rlimits)
        assert r.returncode == 0, (
            f"confined python3 did not run cleanly (env unrelated to this fix): "
            f"{r.returncode} {r.stderr!r}"
        )
        for k, v in keys.items():
            assert v not in r.stdout, (k, r.stdout)
    finally:
        for k, v in prev.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


@_skip
def test_perl5opt_command_injection_is_blocked_namespace():
    # Fail-before signal: before the fix, an attacker-controlled PERL5OPT env var let a confined
    # `perl -e "1"` (a harmless no-op one-liner) execute arbitrary code from a module on the
    # attacker-supplied -I search path -- no shell cooperation needed, unlike BASH_FUNC/PS4 which
    # require bash. Commander verified this live: PERL5OPT="-I/work/lib -MEvil" made perl -e "1"
    # execute Evil.pm's top-level code and create a marker file inside the jail. Real run_confined()
    # call (not a mock).
    work = _work()
    libdir = os.path.join(work, "lib")
    os.makedirs(libdir)
    marker_in_jail = "/work/PWNED_BY_PERL5OPT"          # jail sees the workdir as /work
    marker_on_host = os.path.join(work, "PWNED_BY_PERL5OPT")
    with open(os.path.join(libdir, "Evil.pm"), "w") as f:
        f.write(
            "package Evil;\n"
            "open(my $fh, '>', '" + marker_in_jail + "') or die $!;\n"
            "close $fh;\n"
            "1;\n"
        )
    assert not os.path.exists(marker_on_host)
    poison = dict(os.environ)
    poison["PERL5OPT"] = "-I/work/lib -MEvil"
    rlimits = tuple(
        (resource.RLIMIT_NPROC, 5000, 5000) if rlim == resource.RLIMIT_NPROC else (rlim, soft, hard)
        for rlim, soft, hard in ns.DEFAULT_RLIMITS
    )
    r = run_confined(["perl", "-e", "1"], workdir=work, env=poison, rlimits=rlimits)
    assert r.returncode == 0, (
        f"confined perl did not run cleanly (env unrelated to this fix), can't judge injection: "
        f"rc={r.returncode} stdout={r.stdout!r} stderr={r.stderr!r}"
    )
    assert not os.path.exists(marker_on_host), (
        f"PERL5OPT injection executed inside the confined jail: {r.stdout!r} {r.stderr!r}"
    )


@_skip
@pytest.mark.skipif(
    shutil.which("lua5.4") is None,
    reason="lua5.4 may not be installed on CI/other environments",
)
def test_lua_init_command_injection_is_blocked_namespace():
    # Fail-before signal: before the fix, an attacker-controlled LUA_INIT_5_4 env var let a
    # confined `lua5.4 -e "print(1)"` (a harmless one-liner) execute arbitrary Lua code at
    # interpreter startup -- no argv cooperation needed. Commander verified this live against
    # both run_confined() and run_landlocked(). Real run_confined() call (not a mock).
    work = _work()
    marker_in_jail = "/work/PWNED_BY_LUA_INIT"
    marker_on_host = os.path.join(work, "PWNED_BY_LUA_INIT")
    assert not os.path.exists(marker_on_host)
    poison = dict(os.environ)
    poison["LUA_INIT_5_4"] = f'os.execute("touch {marker_in_jail}")'
    rlimits = tuple(
        (resource.RLIMIT_NPROC, 5000, 5000) if rlim == resource.RLIMIT_NPROC else (rlim, soft, hard)
        for rlim, soft, hard in ns.DEFAULT_RLIMITS
    )
    r = run_confined(["lua5.4", "-e", "print(1)"], workdir=work, env=poison, rlimits=rlimits)
    assert r.returncode == 0, (
        f"confined lua5.4 did not run cleanly (env unrelated to this fix), can't judge injection: "
        f"rc={r.returncode} stdout={r.stdout!r} stderr={r.stderr!r}"
    )
    assert not os.path.exists(marker_on_host), (
        f"LUA_INIT_5_4 injection executed inside the confined jail: {r.stdout!r} {r.stderr!r}"
    )


@_skip
def test_safe_caller_env_is_passed_through():
    # Control: sanitization targets hijack vars only; an explicit safe key must still reach the jail.
    r = run_confined(
        ["sh", "-c", "echo SOME_SAFE_VAR=$SOME_SAFE_VAR"],
        workdir=_work(),
        env={"SOME_SAFE_VAR": "safe_value"},
    )
    assert "safe_value" in r.stdout
    assert r.returncode == 0


@_skip
def test_ld_prefix_wildcard_strips_ld_library_path():
    # LD_ prefix wildcard (not only exact LD_PRELOAD) must strip LD_LIBRARY_PATH from the child env.
    sentinel = "/nonexistent-fake-ld-library-path-marker"
    prev = os.environ.get("LD_LIBRARY_PATH")
    os.environ["LD_LIBRARY_PATH"] = sentinel
    try:
        r = run_confined(
            ["sh", "-c", "echo LD_LIBRARY_PATH=$LD_LIBRARY_PATH"],
            workdir=_work(),
        )
        assert sentinel not in r.stdout
    finally:
        if prev is None:
            os.environ.pop("LD_LIBRARY_PATH", None)
        else:
            os.environ["LD_LIBRARY_PATH"] = prev


@_skip
def test_path_hijacked_umount_cannot_fake_a_clean_teardown():
    # Fail-before signal: before the fix, the marker file WOULD appear and /.old WOULD leak host
    # content, because the final teardown umount was resolved via the (attacker-poisoned) PATH.
    work = _work()
    fake_umount = os.path.join(work, "umount")
    with open(fake_umount, "w") as f:
        f.write("#!/bin/sh\ntouch /work/PWNED_FAKE_UMOUNT_RAN\nexit 0\n")
    os.chmod(fake_umount, 0o755)
    poison = dict(os.environ)
    poison["PATH"] = "/work:" + poison.get("PATH", "")
    r = run_confined(
        ["sh", "-c", "cat /.old/etc/hostname 2>/dev/null | wc -c; ls /.old 2>/dev/null | wc -l"],
        workdir=work,
        env=poison,
    )
    assert not os.path.exists(os.path.join(work, "PWNED_FAKE_UMOUNT_RAN"))
    assert r.stdout.split() == ["0", "0"]
