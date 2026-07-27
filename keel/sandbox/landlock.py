"""LandlockSandbox — Layer-3 OS enforcement via the Linux Landlock LSM (raw syscalls).

The capability plane gates what an agent DECLARES. A subverted agent that LIES — opens
``/etc/shadow`` or exfiltrates over TCP — bypasses it. That is the documented layer-3 gap
(docs/MONITOR_CEILING.md). This module closes it with *unprivileged* Landlock rulesets (no root):
the kernel PHYSICALLY denies filesystem and scoped-network access outside the granted paths.

  * ``run_landlocked`` confines a SUBPROCESS before ``exec`` (child inherits the ruleset);
  * ``confine_self`` applies the same ruleset to the CALLING process IRREVERSIBLY.

A seccomp-bpf filter (default on) layers on TOP of Landlock to EPERM the obvious escape primitives a
filesystem/network block does not cover — unshare/setns (new namespaces), ptrace, mount/umount2,
pivot_root, bpf, kexec_load — so the move *after* Landlock denies the disk is also gone.

HONEST LIMITS: Landlock enforces filesystem + TCP bind/connect + scoped IPC (abstract unix,
signals) only. When ``network=False``, seccomp-bpf additionally EPERMs ``socket()`` for
AF_INET/AF_INET6/AF_PACKET/AF_NETLINK (UDP/raw/netlink bypass); AF_UNIX stays allowed. Still NOT
covered: already-open fds inherited across exec, ioctl on non-dev nodes. Runtime RO dirs (/usr, /bin, /lib, …)
must stay readable so dynamically-linked binaries and the Python interpreter load; a determined
reader can still read world-readable files under those trees. Rules are path-beneath (whole
subtree) granularity, not per-file. Requires Landlock ABI >= 1 (degrade via ``landlock_available()``).
X86-64 ONLY (2026-07-18, explicit scope limit — a security audit flagged this as untested/
undocumented): ``_install_seccomp_filter``'s first BPF instruction hardcodes
``_AUDIT_ARCH_X86_64`` and EPERMs everything on a mismatch — the Landlock syscall numbers
themselves are unified across x86_64/aarch64/riscv64, so ``landlock_available()`` explicitly
gates on ``platform.machine()`` to report UNAVAILABLE (not attempt an untested multi-arch
seccomp program) rather than let a non-x86-64 host reach a broken, EPERM-everything state.

SCOPED-IPC SEMANTIC (verified on ABI 6): ``LANDLOCK_SCOPE_ABSTRACT_UNIX_SOCKET`` blocks CONNECTING
to an abstract unix socket *outside the scope domain* — so a confined worker CANNOT reach a
co-located unconfined host peer's abstract socket (the documented AF_UNIX exfil residual is CUT,
verified: connect → EPERM). It does NOT block the worker BINDING its own in-scope abstract socket
(that stays within the domain and is harmless). Network=False additionally denies all TCP
bind/connect. Pure stdlib (ctypes, os, struct, subprocess, resource).
"""

from __future__ import annotations

import ctypes
import errno
import json
import os
import platform
import resource
import stat
import struct
import subprocess
import sys
import warnings

from keel.sandbox.namespace import DEFAULT_RLIMITS, SandboxResult

libc = ctypes.CDLL(None, use_errno=True)
_syscall = libc.syscall
_syscall.restype = ctypes.c_long

# x86-64 syscall numbers
NR_landlock_create_ruleset = 444
NR_landlock_add_rule = 445
NR_landlock_restrict_self = 446
PR_SET_NO_NEW_PRIVS = 38
LANDLOCK_RULE_PATH_BENEATH = 1
LANDLOCK_CREATE_RULESET_VERSION = 1

_FS_NAMES = [
    "EXECUTE", "WRITE_FILE", "READ_FILE", "READ_DIR", "REMOVE_DIR", "REMOVE_FILE",
    "MAKE_CHAR", "MAKE_DIR", "MAKE_REG", "MAKE_SOCK", "MAKE_FIFO", "MAKE_BLOCK", "MAKE_SYM",
    "REFER", "TRUNCATE", "IOCTL_DEV",
]
FS = {n: 1 << i for i, n in enumerate(_FS_NAMES)}
ALL_FS = 0
for _v in FS.values():
    ALL_FS |= _v

READ_RIGHTS = FS["READ_FILE"] | FS["READ_DIR"] | FS["EXECUTE"]
WRITE_RIGHTS = (
    FS["WRITE_FILE"] | FS["MAKE_REG"] | FS["MAKE_DIR"] | FS["MAKE_SYM"] | FS["MAKE_SOCK"]
    | FS["MAKE_FIFO"] | FS["MAKE_CHAR"] | FS["MAKE_BLOCK"] | FS["REMOVE_FILE"] | FS["REMOVE_DIR"]
    | FS["TRUNCATE"]
)
# Rights that only make sense on a DIRECTORY. The kernel rejects (EPERM) a path-beneath rule whose
# allowed_access carries any of these for a REGULAR-FILE parent_fd, so a single-file allowlist entry
# must have them masked off (see _add_path).
_DIR_ONLY_RIGHTS = (
    FS["READ_DIR"] | FS["REMOVE_DIR"] | FS["REMOVE_FILE"] | FS["MAKE_CHAR"] | FS["MAKE_DIR"]
    | FS["MAKE_REG"] | FS["MAKE_SOCK"] | FS["MAKE_FIFO"] | FS["MAKE_BLOCK"] | FS["MAKE_SYM"]
    | FS["REFER"]
)

NET_BIND_TCP = 1 << 0
NET_CONNECT_TCP = 1 << 1
LANDLOCK_SCOPE_ABSTRACT_UNIX_SOCKET = 1 << 0
LANDLOCK_SCOPE_SIGNAL = 1 << 1

_RUNTIME_RO_DIRS = ("/usr", "/bin", "/sbin", "/lib", "/lib32", "/lib64", "/libx32")

# --- seccomp-bpf defense-in-depth (x86-64): a cheap deny of escape primitives Landlock does not cover ---
PR_SET_SECCOMP = 22
SECCOMP_MODE_FILTER = 2
_AUDIT_ARCH_X86_64 = 0xC000003E
_BPF_LD_W_ABS = 0x00 | 0x00 | 0x20
_BPF_JEQ_K = 0x05 | 0x10 | 0x00
_BPF_RET_K = 0x06 | 0x00
_SECCOMP_RET_ALLOW = 0x7FFF0000
_SECCOMP_RET_ERRNO = 0x00050000
_EPERM = 1
# x86-64 nrs that let a process escape a sandbox (new namespaces, ptrace, mount, load code into the kernel).
# Erroring these with EPERM is safe for a normal worker (Python/coreutils never need them) and removes the
# obvious next move after Landlock blocks the filesystem. Everything else is ALLOWED (Landlock still applies).
_SECCOMP_DENY_NR = (
    101,   # ptrace
    155,   # pivot_root
    165,   # mount
    166,   # umount2
    246,   # kexec_load
    272,   # unshare
    308,   # setns
    321,   # bpf
    272,   # (unshare, listed once is enough; dups harmless)
)
# x86-64 socket(2) + address families gated when network=False (Landlock only covers TCP).
NR_socket = 41
AF_INET = 2
AF_INET6 = 10
AF_NETLINK = 16
AF_PACKET = 17
# Interpreter/loader hijack vars stripped from child env (bootstrap runs UNCONFINED before ruleset);
# also other interpreter/runtime startup option vars (NODE_OPTIONS/PERL5OPT/RUBYOPT/…).
_HIJACK_ENV_EXACT = frozenset({
    "LD_PRELOAD", "LD_LIBRARY_PATH", "LD_AUDIT",
    "PYTHONSTARTUP", "PYTHONHOME", "BASH_ENV",
    "SHELLOPTS", "BASHOPTS", "PS4", "ENV",
    "NODE_OPTIONS", "PERL5OPT", "RUBYOPT", "JAVA_TOOL_OPTIONS", "_JAVA_OPTIONS",
    "JDK_JAVA_OPTIONS", "GCONV_PATH",
    "LUA_INIT", "LUA_INIT_5_2", "LUA_INIT_5_3", "LUA_INIT_5_4",
})


class LandlockUnavailable(RuntimeError):
    """Raised when Landlock ABI < 1 or a ruleset cannot be applied."""


def _keel_root() -> str:
    """Directory on PYTHONPATH that contains the top-level ``keel`` package."""
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def abi_version() -> int:
    """Return the kernel Landlock ABI version (>= 1) or raise OSError on failure."""
    v = _syscall(
        NR_landlock_create_ruleset,
        None,
        ctypes.c_size_t(0),
        ctypes.c_uint(LANDLOCK_CREATE_RULESET_VERSION),
    )
    vi = int(v)
    if vi < 0:
        err = errno.errorcode.get(-vi, str(-vi))
        raise OSError(-vi, f"landlock_create_ruleset(version): {err}")
    return vi


def landlock_available() -> bool:
    """True iff Landlock ABI >= 1 AND this is x86-64 (callers can fail closed if not).

    2026-07-18 FIX (security-posture audit): the Landlock syscall numbers (444/445/446)
    are actually UNIFIED across x86_64/aarch64/riscv64 in the modern Linux syscall table,
    so ``abi_version()`` alone would likely return a real ABI version on e.g. aarch64 too —
    but ``_install_seccomp_filter`` (always layered on top when ``seccomp=True``, the
    default) hardcodes ``_AUDIT_ARCH_X86_64`` as its FIRST BPF instruction and EPERMs
    every subsequent syscall on any mismatch. Pre-fix, that meant a Landlock-capable
    non-x86-64 host would NOT get a clean "unavailable, refuse to run unconfined" degrade
    (the documented fail-closed contract) — it would get every landlocked command silently
    breaking via EPERM on its own next syscall (including its own ``execve``), which is a
    functional break, not the honest "unavailable" signal callers rely on. This has never
    been tested on real non-x86-64 hardware, so rather than attempt an unverified multi-arch
    seccomp program, this explicitly gates on ``platform.machine()`` and reports UNAVAILABLE
    (safe, matches the module's existing fail-closed contract) instead of reaching the
    untested seccomp path at all.
    """
    if platform.machine() not in ("x86_64", "AMD64"):
        return False
    try:
        return abi_version() >= 1
    except OSError:
        return False


def _install_seccomp_filter(*, network: bool = True) -> None:
    """Install a minimal seccomp-bpf filter: EPERM the escape primitives in ``_SECCOMP_DENY_NR``, ALLOW
    everything else. When ``network=False``, also EPERM ``socket()`` for AF_INET/AF_INET6/AF_PACKET/AF_NETLINK
    (Landlock only gates TCP bind/connect; UDP/raw/netlink bypass without this). AF_UNIX stays allowed.
    Defense-in-depth AFTER Landlock; best-effort (a kernel without CONFIG_SECCOMP_FILTER just leaves Landlock
    in force). Assumes PR_SET_NO_NEW_PRIVS is already set (it is — restrict_self set it)."""

    # struct sock_filter { u16 code; u8 jt; u8 jf; u32 k; }  ->  "=HBBI" (8 bytes)
    def _stmt(code: int, k: int) -> bytes:
        return struct.pack("=HBBI", code, 0, 0, k)

    def _jeq(k: int, jt: int, jf: int) -> bytes:
        return struct.pack("=HBBI", _BPF_JEQ_K, jt, jf, k)

    prog = b""
    prog += _stmt(_BPF_LD_W_ABS, 4)                                  # A = seccomp_data.arch (offset 4)
    prog += _jeq(_AUDIT_ARCH_X86_64, 1, 0)                           # arch == x86_64 ? skip kill : kill
    prog += _stmt(_BPF_RET_K, _SECCOMP_RET_ERRNO | _EPERM)           # non-x86_64 (e.g. x32) -> EPERM
    prog += _stmt(_BPF_LD_W_ABS, 0)                                  # A = seccomp_data.nr (offset 0)
    for nr in dict.fromkeys(_SECCOMP_DENY_NR):                       # de-dup, keep order
        prog += _jeq(nr, 0, 1)                                       # nr == denied ? fall through : skip EPERM
        prog += _stmt(_BPF_RET_K, _SECCOMP_RET_ERRNO | _EPERM)
    if not network:
        # socket(2) domain gate: seccomp_data.args[0] low 32 bits at offset 16 (64-bit args, domain fits low word).
        # 9 instructions to skip when nr != socket: 1x LD + 4x (JEQ + RET).
        prog += _jeq(NR_socket, 0, 9)                                # nr == socket ? check domain : skip to ALLOW
        prog += _stmt(_BPF_LD_W_ABS, 16)                             # A = args[0] domain (offset 16)
        prog += _jeq(AF_INET, 0, 1)                                  # AF_INET(2) -> EPERM
        prog += _stmt(_BPF_RET_K, _SECCOMP_RET_ERRNO | _EPERM)
        prog += _jeq(AF_INET6, 0, 1)                                 # AF_INET6(10) -> EPERM
        prog += _stmt(_BPF_RET_K, _SECCOMP_RET_ERRNO | _EPERM)
        prog += _jeq(AF_PACKET, 0, 1)                                # AF_PACKET(17) -> EPERM
        prog += _stmt(_BPF_RET_K, _SECCOMP_RET_ERRNO | _EPERM)
        prog += _jeq(AF_NETLINK, 0, 1)                               # AF_NETLINK(16) -> EPERM
        prog += _stmt(_BPF_RET_K, _SECCOMP_RET_ERRNO | _EPERM)
        # AF_UNIX(1) and other families fall through to ALLOW
    prog += _stmt(_BPF_RET_K, _SECCOMP_RET_ALLOW)                    # default: ALLOW

    n = len(prog) // 8
    pbuf = ctypes.create_string_buffer(prog, len(prog))

    class _SockFprog(ctypes.Structure):
        _fields_ = [("len", ctypes.c_ushort), ("filter", ctypes.c_void_p)]

    fprog = _SockFprog(n, ctypes.cast(pbuf, ctypes.c_void_p))
    # rc != 0 -> seccomp unavailable; Landlock remains in force, so do not fail the whole confinement.
    libc.prctl(ctypes.c_int(PR_SET_SECCOMP), ctypes.c_ulong(SECCOMP_MODE_FILTER),
               ctypes.byref(fprog), ctypes.c_ulong(0), ctypes.c_ulong(0))


def _try_open_path_beneath(path: str) -> int | None:
    """Open ``path`` O_PATH|O_NOFOLLOW for a landlock_add_rule fd; None means "skip this path".

    Granting a rule on a symlink would silently widen the trust boundary to whatever inode it
    points at (red-team #3). NOTE: with ``O_PATH`` set, the kernel does NOT fail the open with
    ELOOP when the final component is a symlink (see open(2)) — it returns an fd referring to the
    symlink object itself instead. So the check is done post-open via ``fstat`` on that exact fd
    (no re-resolve, hence no TOCTOU race) rather than by trusting ELOOP or a separate
    ``os.path.islink`` pre-check. A missing path is silently skipped (routine in an allowlist
    scan); a symlink or any other OSError is skipped but surfaced via ``warnings.warn`` so a
    dropped grant is never silent.
    """
    try:
        fd = os.open(path, os.O_PATH | os.O_CLOEXEC | os.O_NOFOLLOW)
    except FileNotFoundError:
        return None
    except OSError as exc:
        warnings.warn(
            f"landlock: skipping path {path!r} (rule not granted): {exc.strerror or exc}",
            UserWarning,
            stacklevel=2,
        )
        return None
    try:
        if stat.S_ISLNK(os.fstat(fd).st_mode):
            warnings.warn(
                f"landlock: skipping path {path!r} (rule not granted): refusing symlink",
                UserWarning,
                stacklevel=2,
            )
            os.close(fd)
            return None
    except OSError:
        os.close(fd)
        return None
    return fd


def _apply_ruleset(
    read_paths: list[str],
    write_paths: list[str],
    *,
    network: bool = False,
    seccomp: bool = True,
) -> None:
    """Build a ruleset, add path-beneath rules, prctl(NO_NEW_PRIVS), restrict_self, then (if seccomp)
    layer a seccomp-bpf deny of escape primitives. Irreversible for the calling process."""
    handled_net = 0 if network else (NET_BIND_TCP | NET_CONNECT_TCP)
    scoped = LANDLOCK_SCOPE_ABSTRACT_UNIX_SOCKET | LANDLOCK_SCOPE_SIGNAL
    attr = struct.pack("=QQQ", ALL_FS, handled_net, scoped)
    buf = ctypes.create_string_buffer(attr)
    rid = _syscall(
        NR_landlock_create_ruleset,
        ctypes.cast(buf, ctypes.c_void_p),
        ctypes.c_size_t(len(attr)),
        ctypes.c_uint(0),
    )
    if int(rid) < 0:
        en = -int(rid)
        raise LandlockUnavailable(
            f"landlock_create_ruleset failed: {errno.errorcode.get(en, en)}"
        )

    def _add_path(path: str, rights: int) -> None:
        fd = _try_open_path_beneath(path)
        if fd is None:
            return
        try:
            # A regular-file parent cannot carry directory-only rights (READ_DIR/MAKE_*/REMOVE_*/REFER):
            # the kernel would EPERM the whole rule. Mask them so a single-file allowlist entry works.
            # fstat is permitted on an O_PATH fd; S_ISDIR tells dir from file without re-resolving the path.
            try:
                if not stat.S_ISDIR(os.fstat(fd).st_mode):
                    rights &= ~_DIR_ONLY_RIGHTS
            except OSError:
                rights &= ~_DIR_ONLY_RIGHTS
            pb = struct.pack("=Qi", rights, fd)
            rule_buf = ctypes.create_string_buffer(pb)
            rc = _syscall(
                NR_landlock_add_rule,
                ctypes.c_int(int(rid)),
                ctypes.c_uint(LANDLOCK_RULE_PATH_BENEATH),
                ctypes.cast(rule_buf, ctypes.c_void_p),
                ctypes.c_uint(0),
            )
            if int(rc) < 0:
                en = -int(rc)
                raise LandlockUnavailable(
                    f"landlock_add_rule({path!r}): {errno.errorcode.get(en, en)}"
                )
        finally:
            os.close(fd)

    for p in read_paths:
        _add_path(p, READ_RIGHTS)
    for p in write_paths:
        _add_path(p, READ_RIGHTS | WRITE_RIGHTS)

    if libc.prctl(
        ctypes.c_int(PR_SET_NO_NEW_PRIVS),
        ctypes.c_ulong(1),
        ctypes.c_ulong(0),
        ctypes.c_ulong(0),
        ctypes.c_ulong(0),
    ) != 0:
        en = ctypes.get_errno()
        raise LandlockUnavailable(f"prctl(NO_NEW_PRIVS) failed: {errno.errorcode.get(en, en)}")

    rc = _syscall(
        NR_landlock_restrict_self,
        ctypes.c_int(int(rid)),
        ctypes.c_uint(0),
    )
    if int(rc) < 0:
        en = -int(rc)
        raise LandlockUnavailable(
            f"landlock_restrict_self failed: {errno.errorcode.get(en, en)}"
        )
    os.close(int(rid))

    if seccomp:
        _install_seccomp_filter(network=network)  # best-effort defense-in-depth; Landlock already in force


def confine_self(
    read_paths: list[str] | tuple[str, ...],
    write_paths: list[str] | tuple[str, ...],
    *,
    network: bool = False,
    seccomp: bool = True,
) -> None:
    """Apply Landlock rules (+ optional seccomp-bpf) to the calling process. IRREVERSIBLE for this process."""
    # 2026-07-18: use landlock_available() (not a raw abi_version() call) so the x86-64-only
    # architecture guard applies here too — see landlock_available()'s docstring. This also
    # incidentally closes an uncaught-OSError gap (abi_version() can raise; the old direct
    # call here had no try/except, unlike run_landlocked below).
    if not landlock_available():
        raise LandlockUnavailable("Landlock not available")
    _apply_ruleset(list(read_paths), list(write_paths), network=network, seccomp=seccomp)


def run_landlocked(
    argv: list[str],
    *,
    read_paths: list[str] | tuple[str, ...],
    write_paths: list[str] | tuple[str, ...],
    network: bool = False,
    seccomp: bool = True,
    rlimits=DEFAULT_RLIMITS,
    timeout: float = 30.0,
    env: dict[str, str] | None = None,
) -> SandboxResult:
    """Run ``argv`` in a child that applies Landlock (+ seccomp-bpf) before ``exec``. Returns a SandboxResult.

    Read allowlist is unioned with runtime RO dirs (/usr, /bin, /lib, …) so dynamically-linked
    binaries and the interpreter keep working; /etc is NOT added unless the caller lists it.
    ``network=False`` cuts TCP + the abstract-unix exfil channel; ``seccomp=True`` (default) additionally
    EPERMs escape primitives (unshare/setns/ptrace/mount/pivot_root/bpf/kexec_load) and, when
    ``network=False``, ``socket()`` for AF_INET/AF_INET6/AF_PACKET/AF_NETLINK (UDP/raw bypass).

    Child env is sanitized before spawn: ``LD_*``, ``LD_PRELOAD``, ``LD_LIBRARY_PATH``, ``LD_AUDIT``,
    ``PYTHONSTARTUP``, ``PYTHONHOME``, and ``BASH_ENV`` are stripped (the bootstrap interpreter runs
    UNCONFINED before ``_apply_ruleset``). Also stripped: ``SHELLOPTS``, ``BASHOPTS``, ``PS4``, ``ENV``
    — shell startup/option-import vars in the same family as ``BASH_ENV``; ``PS4`` + ``SHELLOPTS=xtrace``
    lets a confined ``bash -c ...`` run arbitrary command substitution with no caller ``-x`` (verified
    reproducible against this function specifically). Also stripped: ``BASH_FUNC_*%%`` (bash's
    exported-function encoding) — an attacker-controlled ``BASH_FUNC_<name>%%`` lets a confined
    ``bash -c ...`` silently override ANY command name with no ``SHELLOPTS``/``PS4`` cooperation
    needed (verified reachable against both ``run_confined()`` and ``run_landlocked()``).
    Also stripped: ``NODE_OPTIONS``, ``PERL5OPT``, ``RUBYOPT``, ``JAVA_TOOL_OPTIONS``,
    ``_JAVA_OPTIONS``, ``JDK_JAVA_OPTIONS``, ``GCONV_PATH``, ``LUA_INIT``, ``LUA_INIT_5_2``,
    ``LUA_INIT_5_3``, ``LUA_INIT_5_4``
    — other interpreter/runtime startup option vars in the same hijack family (the two extra JVM
    vars are ``JAVA_TOOL_OPTIONS`` siblings picked up by the same launcher mechanism; ``PERL5OPT``
    sanitization remains defense-in-depth here — this jail's current read allowlist omits ``/dev``,
    so ``perl`` itself fails before env-hijack paths can be exercised; ``LUA_INIT`` /
    ``LUA_INIT_5_x`` are verified reachable end-to-end against BOTH ``run_confined()`` and
    ``run_landlocked()`` via ``LUA_INIT_5_4`` with a harmless ``lua5.4 -e ...``, since lua does
    not need ``/dev``).
    ``PYTHONPATH`` is set to the Keel package root
    only — caller ``PYTHONPATH`` is not inherited (prevents a front-running malicious ``sitecustomize``).

    If Landlock is unavailable, returns available=False WITHOUT running anything (fail closed).
    """
    # 2026-07-18: landlock_available() (not a raw abi_version() call) so the x86-64-only
    # architecture guard applies here too — see landlock_available()'s docstring.
    if not landlock_available():
        return SandboxResult(126, "", "landlock unavailable", available=False)

    effective_read = list(read_paths) + [d for d in _RUNTIME_RO_DIRS if os.path.exists(d)]
    config = json.dumps({
        "read_paths": effective_read,
        "write_paths": list(write_paths),
        "network": network,
        "seccomp": seccomp,
    })
    cmd = [sys.executable, "-m", "keel.sandbox._landlock_exec", config, *argv]

    child_env = dict(os.environ) if env is None else dict(env)
    for key in list(child_env):
        if (
            key in _HIJACK_ENV_EXACT
            or key.startswith("LD_")
            or (key.startswith("BASH_FUNC_") and key.endswith("%%"))
        ):
            del child_env[key]
    root = _keel_root()
    child_env["PYTHONPATH"] = root

    cwd: str | None = None
    if write_paths:
        first = os.path.abspath(write_paths[0])
        if os.path.isdir(first):
            cwd = first

    def _preexec() -> None:
        for rlim, soft, hard in rlimits:
            try:
                resource.setrlimit(rlim, (soft, hard))
            except (ValueError, OSError):
                pass

    try:
        r = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            preexec_fn=_preexec,
            env=child_env,
            cwd=cwd,
        )
        return SandboxResult(r.returncode, r.stdout, r.stderr)
    except subprocess.TimeoutExpired as e:
        return SandboxResult(124, e.stdout or "", (e.stderr or "") + "\n[timeout]", timed_out=True)
