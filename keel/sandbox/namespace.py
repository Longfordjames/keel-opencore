"""NamespaceSandbox — Layer-3 OS enforcement via unprivileged Linux namespaces (`unshare`).

The capability plane (policy gate + tokens) gates the resource an agent DECLARES. A subverted agent that
LIES — declares an in-scope file but opens `/etc/shadow`, or exfiltrates over the network — bypasses it.
That is the documented layer-3 gap (docs/MONITOR_CEILING.md): Keel decides and records a capability; it
is a control PLANE, not a syscall SANDBOX. This module is the missing enforcement, built from
*unprivileged* Linux user+mount+net+pid namespaces (no root required), which PHYSICALLY:

  * cut IP NETWORKING (`--net` → only a down loopback): external hosts, the host's own IP, the cloud
    metadata endpoint, DNS, and netns-scoped abstract unix sockets are all unreachable. (NOTE: a
    *pathname* unix socket on the shared /work mount can still talk to a CO-LOCATED host process running
    as the same uid with access to the workdir path — a filesystem-mediated IPC channel `--net` cannot
    cover. So /work must not be shared with untrusted host processes; see `run_confined`.);
  * build a chroot ALLOWLIST jail (`pivot_root`): the jail contains ONLY read-only system dirs
    (/usr,/bin,/lib), a minimal /etc with NO secrets, /dev nulls, /proc, /tmp, and the granted scope at
    /work. Everything else — /home, /root, /etc/shadow, /var — simply DOES NOT EXIST in the jail. This is
    an allowlist (robust against `umount`: the host root is detached), not a denylist of known secrets;
  * cap resources (RLIMIT cpu / address-space / file-size / nproc) before exec.

Under it, a worker's `cat /etc/shadow` finds no such file and `curl evil.example` fails with *Network is
unreachable* — enforced by the kernel, not the worker's cooperation. This is the real boundary the
in-process `ScopedSandbox` could only *advise*.

HONEST LIMITS: requires Linux unprivileged user namespaces (check `namespaces_available()`); the worker
sees its scope as `/work` (not the host path); and it confines a SUBPROCESS, not Keel's own process. Pure
stdlib (subprocess, resource, os, sys).
"""

from __future__ import annotations

import os
import resource
import subprocess
from dataclasses import dataclass

# (rlimit, soft, hard). Defaults: 30s CPU, 2 GiB address space, 256 MiB files, 256 procs.
DEFAULT_RLIMITS: tuple[tuple[int, int, int], ...] = (
    (resource.RLIMIT_CPU, 30, 30),
    (resource.RLIMIT_AS, 2 * 1024**3, 2 * 1024**3),
    (resource.RLIMIT_FSIZE, 256 * 1024**2, 256 * 1024**2),
    (resource.RLIMIT_NPROC, 256, 256),
)

_BOOTSTRAP = os.path.join(os.path.dirname(__file__), "_jail_bootstrap.py")

# Interpreter/loader hijack vars stripped from child env (bootstrap runs UNCONFINED before pivot_root);
# also other interpreter/runtime startup option vars (NODE_OPTIONS/PERL5OPT/RUBYOPT/…).
# Defined locally (not imported from landlock) to avoid a circular import: landlock imports this module.
_HIJACK_ENV_EXACT = frozenset({
    "LD_PRELOAD", "LD_LIBRARY_PATH", "LD_AUDIT",
    "PYTHONSTARTUP", "PYTHONHOME", "BASH_ENV",
    "SHELLOPTS", "BASHOPTS", "PS4", "ENV",
    "NODE_OPTIONS", "PERL5OPT", "RUBYOPT", "JAVA_TOOL_OPTIONS", "_JAVA_OPTIONS",
    "JDK_JAVA_OPTIONS", "GCONV_PATH",
    "LUA_INIT", "LUA_INIT_5_2", "LUA_INIT_5_3", "LUA_INIT_5_4",
})


def _jail_python() -> str | None:
    """A python interpreter whose stdlib lives under /usr (bound read-only INTO the jail), so the
    bootstrap keeps working after pivot_root detaches the host root. A venv python under /home would
    vanish with the host root mid-bootstrap (its umount of /.old would then fail, leaving an escape)."""
    for p in ("/usr/bin/python3", "/bin/python3", "/usr/local/bin/python3"):
        if os.path.exists(p):
            return p
    # Fail closed: never fall back to PATH / bare name — caller-supplied child env PATH is
    # what subprocess uses when argv[0] has no `/` (same attack surface as mount/umount PATH hijack).
    return None


def _abs_bin(name: str) -> str | None:
    for p in ("/usr/bin/" + name, "/bin/" + name, "/usr/local/bin/" + name):
        if os.path.exists(p):
            return p
    # Fail closed: same posture as _jail_bootstrap._require_bin — no shutil.which / bare-name fallback.
    return None


@dataclass
class SandboxResult:
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool = False
    available: bool = True          # False if namespaces could not be entered (caller MUST fail closed)


def namespaces_available() -> bool:
    """True iff unprivileged user+mount namespaces work here (so callers can fail closed if not)."""
    try:
        unshare = _abs_bin("unshare")
        if unshare is None:
            return False
        r = subprocess.run(
            [unshare, "--user", "--map-root-user", "--mount", "true"],
            capture_output=True, timeout=10,
        )
        return r.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def run_confined(
    argv: list[str],
    *,
    workdir: str,
    network: bool = False,
    rlimits=DEFAULT_RLIMITS,
    timeout: float = 30.0,
    env: dict[str, str] | None = None,
) -> SandboxResult:
    """Run ``argv`` inside an unprivileged chroot+network namespace jail rooted at ``workdir`` (mounted
    as /work). Returns a SandboxResult.

    network=False (default) cuts IP networking (external/host/metadata/DNS + netns abstract sockets all
    unreachable); rlimits cap resources. The worker sees ONLY /work + minimal read-only system dirs — no
    /home, /root, or /etc secrets exist. CALLER CONTRACT: ``workdir`` is shared read-write with the host,
    so a pathname unix socket there is an IPC channel to a co-located same-uid host process — pass a
    dedicated workdir NOT accessible to untrusted host processes. If namespaces are unavailable, returns
    available=False WITHOUT running anything: the caller MUST treat that as a denial, never as success.

    Child env is sanitized before spawn: ``LD_*``, ``LD_PRELOAD``, ``LD_LIBRARY_PATH``, ``LD_AUDIT``,
    ``PYTHONSTARTUP``, ``PYTHONHOME``, and ``BASH_ENV`` are stripped (the bootstrap interpreter runs
    UNCONFINED before ``pivot_root``). Also stripped: ``SHELLOPTS``, ``BASHOPTS``, ``PS4``, ``ENV`` —
    shell startup/option-import vars in the same family as ``BASH_ENV``; ``PS4`` + ``SHELLOPTS=xtrace``
    lets a confined ``bash -c ...`` run arbitrary command substitution with no caller ``-x``.
    Also stripped: ``BASH_FUNC_*%%`` (bash's exported-function encoding) — an attacker-controlled
    ``BASH_FUNC_<name>%%`` lets a confined ``bash -c ...`` silently override ANY command name with no
    ``SHELLOPTS``/``PS4`` cooperation needed (verified reachable against both ``run_confined()`` and
    ``run_landlocked()``).
    Also stripped: ``NODE_OPTIONS``, ``PERL5OPT``, ``RUBYOPT``, ``JAVA_TOOL_OPTIONS``,
    ``_JAVA_OPTIONS``, ``JDK_JAVA_OPTIONS``, ``GCONV_PATH``, ``LUA_INIT``, ``LUA_INIT_5_2``,
    ``LUA_INIT_5_3``, ``LUA_INIT_5_4``
    — other interpreter/runtime startup option vars in the same hijack family (the two extra JVM
    vars are ``JAVA_TOOL_OPTIONS`` siblings picked up by the same launcher mechanism); ``PERL5OPT`` + a
    module on an attacker-supplied ``-I`` path lets a confined ``perl -e "1"`` run arbitrary code
    with no shell cooperation (verified reachable end-to-end against ``run_confined()`` via
    ``PERL5OPT``); ``LUA_INIT`` / ``LUA_INIT_5_x`` run before any user chunk, so a harmless
    ``lua5.4 -e ...`` still executes attacker code (verified reachable end-to-end against BOTH
    ``run_confined()`` and ``run_landlocked()`` via ``LUA_INIT_5_4`` — unlike ``PERL5OPT`` on
    landlock, where missing ``/dev`` blocked perl before the hijack path could be exercised, this
    is a genuinely symmetric confirmed finding).
    ``PYTHONPATH`` is cleared — the jail bootstrap must not import
    keel and must not inherit a caller ``PYTHONPATH`` that could front-run a malicious ``sitecustomize``.

    Scope bind defense (two layers — NOT operation-level atomicity):

    (a) ``workdir`` is opened with ``O_NOFOLLOW`` and the directory fd is kept open, passed into the
    bootstrap across ``unshare`` via ``pass_fds``, and bound with ``mount --bind /proc/self/fd/<fd>``.
    That pins the intended inode through the full unshare/fork/exec chain and is the only bind
    plumbing known to work against a cross-namespace fd in this topology (``open_tree`` /
    ``move_mount`` and raw ``mount(2)`` on the magic symlink both fail with EINVAL here).

    (b) util-linux ``mount(8)`` still canonicalizes paths in userspace before ``mount(2)``, so a
    narrow race remains between that resolve and the syscall. The bootstrap therefore compares
    ``fstat(scope_fd)`` vs ``stat(<newroot>/work)`` after the bind and aborts with rc=126 on
    mismatch — BEFORE ``pivot_root`` / exec. The guaranteed property is detect-and-abort: the
    confined command never runs against verified-wrong content. The bind operation itself is not
    claimed atomic or race-free.

    HONEST LIMIT (red-team #3): ``workdir`` itself being a symlink is rejected atomically (single
    O_NOFOLLOW open, no separate islink()-then-realpath() pair — that would leave a check/use race for
    an attacker to swap the target in between). An attacker-controlled symlink further UP the tree (an
    ancestor directory of workdir) is not defended here — closing that fully needs a raw
    openat2(RESOLVE_NO_SYMLINKS) walk plus fd-passing the pinned inode through the ``mount --bind`` the
    bootstrap subprocess runs later, which is out of scope for this finding. The caller contract above
    (dedicated workdir, not shared with untrusted processes) is what bounds that residual."""
    if not namespaces_available():
        return SandboxResult(126, "", "namespaces unavailable", available=False)
    py = _jail_python()
    if py is None:
        return SandboxResult(126, "", "python3 binary not found at a trusted absolute path",
                              available=False)
    if not workdir:
        return SandboxResult(126, "", f"workdir {workdir!r} is not a directory", available=False)
    # Single atomic open+O_NOFOLLOW: os.path.isdir(symlink-to-dir) is True, so the old check alone
    # would silently widen the jail root to whatever the symlink points at (e.g. "/"). A symlink final
    # component fails this open (ELOOP/ENOTDIR) in the SAME syscall that validates "is a directory" —
    # no separate islink()-then-realpath() pair, which would leave a race window to swap the target.
    try:
        fd = os.open(workdir, os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
    except OSError as exc:
        return SandboxResult(
            126, "", f"workdir {workdir!r} is a symlink or not a directory: {exc.strerror or exc}",
            available=False,
        )
    # Keep the directory fd pinned for the bootstrap bind; close on every exit path (success,
    # timeout, or raise). try starts immediately after open succeeds so an exception between open
    # and an outer finally cannot leak the fd.
    try:
        # namespaces_available() already checked _abs_bin("unshare") is not None above, but TCB
        # control flow must not rely on `assert` (stripped under python -O) to enforce that.
        unshare = _abs_bin("unshare")
        if unshare is None:
            return SandboxResult(126, "", "unshare binary not found at a trusted absolute path",
                                  available=False)
        unshare_cmd = [unshare, "--user", "--map-root-user", "--mount", "--fork", "--pid"]
        if not network:
            unshare_cmd.append("--net")
        full = unshare_cmd + [py, _BOOTSTRAP, str(fd)] + list(argv)

        def _preexec() -> None:                       # set RLIMITs before exec; inherited by the whole jail
            for rlim, soft, hard in rlimits:
                try:
                    resource.setrlimit(rlim, (soft, hard))
                except (ValueError, OSError):
                    pass

        child_env = dict(os.environ) if env is None else dict(env)
        for key in list(child_env):
            if (
                key in _HIJACK_ENV_EXACT
                or key.startswith("LD_")
                or (key.startswith("BASH_FUNC_") and key.endswith("%%"))
            ):
                del child_env[key]
        # Bootstrap is pure stdlib (must not import keel). Clearing PYTHONPATH closes the sitecustomize
        # front-run window while the interpreter still runs UNCONFINED (pre-pivot_root). Unlike landlock,
        # we do NOT set PYTHONPATH to the keel package root.
        child_env.pop("PYTHONPATH", None)

        try:
            r = subprocess.run(
                full, capture_output=True, text=True, timeout=timeout,
                preexec_fn=_preexec, env=child_env, pass_fds=(fd,),
            )
            return SandboxResult(r.returncode, r.stdout, r.stderr)
        except subprocess.TimeoutExpired as e:
            return SandboxResult(124, e.stdout or "", (e.stderr or "") + "\n[timeout]", timed_out=True)
    finally:
        os.close(fd)
