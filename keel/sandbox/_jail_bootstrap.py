"""Inner bootstrap, run INSIDE the unshare namespace, that builds a chroot ALLOWLIST jail then execs.

Invoked as: ``python3 _jail_bootstrap.py <scope_fd> <cmd> [args...]``. ``scope_fd`` is an open
directory file descriptor (number) passed from the parent via ``pass_fds``; the granted scope is
bind-mounted at /work from ``/proc/self/fd/<scope_fd>``. The jail then contains ONLY read-only system
dirs (/usr,/bin,/lib,…), a minimal /etc (no secrets), /dev nulls, /proc, /tmp, and that /work; then
``pivot_root`` detaches the host root entirely (so /home, /root, /etc/shadow simply DO NOT EXIST — an
allowlist, robust against umount) and execs the command in /work.

Scope bind defense (two layers — NOT operation-level atomicity):

(a) Fd-pinning + ``mount --bind /proc/self/fd/<fd>`` gets the correct inode captured in the common case
and survives the unshare/fork/exec chain. This is the only bind plumbing known to work against a
cross-namespace fd here: ``open_tree``/``move_mount`` and raw ``mount(2)`` on the magic symlink both
fail with EINVAL in this exact topology (parent-opened fd, child after ``unshare --user --mount``).

(b) util-linux ``mount(8)`` canonicalizes paths in userspace before ``mount(2)``, so a narrow
canonicalize-then-mount race remains. After a successful bind we compare ``fstat(scope_fd)`` vs
``stat(<newroot>/work)`` (st_dev, st_ino). On mismatch we best-effort ``umount -l`` the bad /work
mount and abort with rc=126 BEFORE ``pivot_root``/exec. Guaranteed property: never exec against
verified-wrong content. The bind operation itself is not atomic or race-free.

Must NOT import keel: after pivot_root the keel package is outside the jail. Pure stdlib only.
"""

import ctypes
import os
import subprocess
import sys
import tempfile

# system paths mounted READ-ONLY so executables/libraries run; NONE of these carries a user secret.
_RO_DIRS = ("/usr", "/bin", "/sbin", "/lib", "/lib32", "/lib64", "/libx32")
# minimal /etc needed for name resolution / TLS — explicitly NOT /etc/shadow, /etc/sudoers, etc.
_RO_FILES = ("/etc/passwd", "/etc/group", "/etc/resolv.conf", "/etc/nsswitch.conf", "/etc/hosts",
             "/etc/ld.so.cache", "/etc/localtime", "/etc/ssl/certs/ca-certificates.crt")
_DEV_NODES = ("null", "zero", "full", "random", "urandom", "tty")


def _require_bin(name: str) -> str | None:
    for p in ("/usr/bin/" + name, "/bin/" + name):
        if os.path.exists(p):
            return p
    return None


_MOUNT_BIN: str | None = _require_bin("mount")
_UMOUNT_BIN: str | None = _require_bin("umount")


def _m(*a: str, pass_fds: tuple = ()) -> subprocess.CompletedProcess:
    return subprocess.run([_MOUNT_BIN, *a], capture_output=True, pass_fds=pass_fds)


def _check(r: subprocess.CompletedProcess, what: str) -> bool:
    if r.returncode != 0:
        sys.stderr.write("%s failed rc=%d: %s\n"
                          % (what, r.returncode, (r.stderr or b"").decode(errors="replace").rstrip()))
        return False
    return True


def main() -> int:
    if len(sys.argv) < 3:
        sys.stderr.write("usage: _jail_bootstrap.py <scope_fd> <cmd> [args...]\n")
        return 2
    try:
        scope_fd = int(sys.argv[1])
    except ValueError:
        sys.stderr.write("usage: _jail_bootstrap.py <scope_fd> <cmd> [args...]\n")
        return 2
    cmd = sys.argv[2:]
    scope = "/proc/self/fd/%d" % scope_fd
    libc = ctypes.CDLL("libc.so.6", use_errno=True)

    if _MOUNT_BIN is None:
        sys.stderr.write("mount binary not found at a trusted absolute path\n")
        return 126
    if _UMOUNT_BIN is None:
        sys.stderr.write("umount binary not found at a trusted absolute path\n")
        return 126
    if not _check(_m("--make-rprivate", "/"), "make-rprivate /"):
        return 126
    nr = tempfile.mkdtemp()
    if not _check(_m("--bind", nr, nr), "bind new-root self-mount"):  # the new root must itself be a mount point
        return 126
    for d in _RO_DIRS:
        # bind ALL of these (mount --bind follows a symlink to its target): on usr-merged distros /bin,
        # /lib, /lib64 are symlinks into /usr, and the dynamic linker /lib64/ld-linux MUST be present or
        # no dynamic executable (not even `umount`) can run in the jail.
        if os.path.exists(d):
            os.makedirs(nr + d, exist_ok=True)
            if not _check(_m("--bind", "-o", "ro", d, nr + d), f"bind ro dir {d}"):
                return 126
    for f in _RO_FILES:
        if os.path.exists(f):
            os.makedirs(os.path.dirname(nr + f), exist_ok=True)
            try:
                open(nr + f, "w").close()
            except OSError:
                continue
            if not _check(_m("--bind", "-o", "ro", f, nr + f), f"bind ro file {f}"):
                return 126
    for d in ("/dev", "/proc", "/tmp", "/work"):
        os.makedirs(nr + d, exist_ok=True)
    if not _check(_m("-t", "proc", "proc", nr + "/proc"), "mount proc"):
        return 126
    if not _check(_m("-t", "tmpfs", "tmpfs", nr + "/tmp"), "mount tmpfs"):
        return 126
    for dev in _DEV_NODES:
        p = "/dev/" + dev
        if os.path.exists(p):
            try:
                open(nr + p, "w").close()
            except OSError:
                continue
            if not _check(_m("--bind", p, nr + p), f"bind dev node {p}"):
                return 126
    # pass_fds keeps scope_fd open across this one mount(8) call (Python close_fds=True default).
    if not _check(_m("--bind", scope, nr + "/work", pass_fds=(scope_fd,)), "bind scope"):
        return 126

    # Post-bind identity check: mount(8)'s canonicalize-then-mount(2) step retains a narrow race.
    # scope_fd still pins the intended inode; if /work's (dev,ino) differs, the race was lost —
    # abort before pivot_root/exec so the confined command never observes the wrong content.
    work_mnt = nr + "/work"
    try:
        pinned = os.fstat(scope_fd)
        mounted = os.stat(work_mnt)
        if (pinned.st_dev, pinned.st_ino) != (mounted.st_dev, mounted.st_ino):
            subprocess.run([_UMOUNT_BIN, "-l", work_mnt], capture_output=True)  # best-effort; ignore rc
            sys.stderr.write(
                "scope identity mismatch after bind — TOCTOU race lost, aborting\n"
            )
            return 126
        os.close(scope_fd)
    except OSError as exc:
        sys.stderr.write("scope identity check failed: %s\n" % exc)
        return 126

    os.makedirs(nr + "/.old", exist_ok=True)
    os.chdir(nr)
    if libc.syscall(155, nr.encode(), (nr + "/.old").encode()) != 0:   # pivot_root(new, old)
        sys.stderr.write("pivot_root failed errno=%d\n" % ctypes.get_errno())
        return 126
    os.chdir("/work")
    r = subprocess.run([_UMOUNT_BIN, "-l", "/.old"], capture_output=True)  # detach the host root for good
    if r.returncode != 0:
        # unchecked failure here would leave the host root mounted at /.old inside the jail and then
        # unconditionally exec the untrusted payload into it -- a full escape (red-team round3b).
        sys.stderr.write("umount /.old failed rc=%d: %s\n"
                          % (r.returncode, (r.stderr or b"").decode(errors="replace").rstrip()))
        return 126
    try:
        os.rmdir("/.old")
    except OSError:
        pass
    try:
        os.execvp(cmd[0], cmd)
    except OSError as e:
        sys.stderr.write("exec failed: %s\n" % e)
        return 127
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
