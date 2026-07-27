"""Inner exec helper: apply Landlock rules then exec the target command.

Invoked as: ``python3 -m keel.sandbox._landlock_exec <config_json> <argv0> [argv1...]``.
Config JSON carries ``read_paths``, ``write_paths``, ``network``. Imports ``keel`` (no pivot_root,
so the package stays on the host filesystem) and reuses ``landlock._apply_ruleset``.
"""

from __future__ import annotations

import json
import os
import sys


def main() -> int:
    if len(sys.argv) < 3:
        sys.stderr.write("usage: python -m keel.sandbox._landlock_exec <config_json> <cmd> [args...]\n")
        return 2
    try:
        cfg = json.loads(sys.argv[1])
        read_paths = cfg["read_paths"]
        write_paths = cfg["write_paths"]
        network = bool(cfg.get("network", False))
        seccomp = bool(cfg.get("seccomp", True))
    except (json.JSONDecodeError, KeyError, TypeError) as e:
        sys.stderr.write(f"bad config: {e}\n")
        return 126

    from keel.sandbox.landlock import LandlockUnavailable, _apply_ruleset

    try:
        _apply_ruleset(read_paths, write_paths, network=network, seccomp=seccomp)
    except LandlockUnavailable as e:
        sys.stderr.write(f"landlock apply failed: {e}\n")
        return 126

    argv = sys.argv[2:]
    try:
        os.execvp(argv[0], argv)
    except OSError as e:
        sys.stderr.write(f"exec failed: {e}\n")
        return 127
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
