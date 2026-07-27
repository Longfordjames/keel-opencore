"""R4 regression — resource extraction must see a path hidden in an OBJECT argument.

The integration red-team found a fail-OPEN under a DENYLIST-ONLY policy: a denylisted resource carried in
a NON-walked container (a ``SimpleNamespace`` attribute, or any object's ``__dict__``) was invisible to the
arg walk, so ``_collect_resources`` returned ``[]`` and ``call_target`` reported ``indeterminate=False``.
The shared gate's fail-closed rule only fires for an empty resource set under an ALLOWLIST (deny-by-default)
or for ``indeterminate`` under any resource policy — so under a denylist-only policy NEITHER branch fired
and the tool ran against the denylisted target.

The fix walks a generic object's ``__dict__`` VALUES in ``_collect_resources`` so the hidden path is
collected and gated. Crucially it adds NO new fail-closed trigger: a genuinely resource-free / no-arg tool
still yields an empty set and is unaffected (proven below), so there are no false denies.
"""

from __future__ import annotations

import collections
import os
import pathlib
import types
from types import SimpleNamespace

import pytest

from keel.integrations._gate import KeelDenied, call_target
from keel.integrations.generic_adapter import gate
from keel.kernel.kernel import Kernel
from keel.kernel.policy import ConstraintGate, GateChain


def _denylist_only_kernel() -> Kernel:
    # DENYLIST ONLY — no allowlist, so the empty-set-under-allowlist fail-closed branch does NOT apply;
    # the only thing that can stop a denylisted target is actually EXTRACTING and gating it.
    return Kernel(policy=GateChain([ConstraintGate(denylist=["secrets/**"])]))


# ---------- extraction unit-level ----------

def test_collect_extracts_path_from_simplenamespace_attr():
    res, _digest, indeterminate = call_target("reader", (SimpleNamespace(path="secrets/master.key"),), {})
    assert "secrets/master.key" in res
    # extraction SUCCEEDED (we found the resource) — this is not the indeterminate path.
    assert indeterminate is False


def test_collect_extracts_path_from_plain_object_dict():
    class Req:
        def __init__(self) -> None:
            self.url = "secrets/x"
            self.retries = 3

    res, _digest, _ind = call_target("fetch", (Req(),), {})
    assert "secrets/x" in res


def test_collect_extracts_nested_object_in_dict_and_list():
    arg = {"req": SimpleNamespace(target="secrets/a")}
    res, _d, _i = call_target("t", (arg, [SimpleNamespace(p="secrets/b")]), {})
    assert "secrets/a" in res and "secrets/b" in res


def test_no_arg_tool_still_empty_and_determinate():
    # the benign no-resource case must be UNCHANGED: nothing to walk -> empty, NOT indeterminate.
    res, _d, indeterminate = call_target("clock", (), {})
    assert res == []
    assert indeterminate is False


# ---------- end-to-end through the gate under a denylist-only policy ----------

def test_denylisted_path_hidden_in_object_is_denied():
    kernel = _denylist_only_kernel()
    ran = {"n": 0}

    def reader(req):
        ran["n"] += 1
        return f"read {req.path}"

    gated = gate(kernel, reader, name="reader")
    with pytest.raises(KeelDenied):
        gated(SimpleNamespace(path="secrets/master.key", mode="r"))
    assert ran["n"] == 0          # the underlying tool NEVER ran
    assert kernel.verify()


def test_benign_object_path_under_denylist_is_allowed():
    # a NON-denylisted path hidden in an object must still pass — the fix only denies denylisted targets.
    kernel = _denylist_only_kernel()

    def reader(req):
        return f"read {req.path}"

    gated = gate(kernel, reader, name="reader")
    assert gated(SimpleNamespace(path="workspace/notes.txt")) == "read workspace/notes.txt"
    assert kernel.verify()


def test_benign_no_arg_tool_under_denylist_is_allowed():
    # the no-resource tool must NOT be falsely denied by the extraction change.
    kernel = _denylist_only_kernel()
    ran = {"n": 0}

    def clock():
        ran["n"] += 1
        return "tick"

    gated = gate(kernel, clock, name="clock")
    assert gated() == "tick"
    assert ran["n"] == 1
    assert kernel.verify()


# ---------- R12 regression: pathlib.Path / frozenset / collections.deque / memoryview ----------
#
# Same fail-open CLASS as R4 above, but the hidden resource this time is carried in a type that has
# NO ``__dict__`` (so the R4 generic-object fallback never saw it either): ``pathlib.Path`` uses
# ``__slots__``; ``frozenset``/``collections.deque``/``memoryview`` are C-implemented with no instance
# dict. ``isinstance(frozenset(), set)`` is False (frozenset is NOT a ``set`` subclass) and none of the
# four match the existing ``(bytes, bytearray)`` / ``(list, tuple, set)`` isinstance checks, so under a
# denylist-only policy ``_collect_resources`` returned ``[]``, ``indeterminate`` stayed ``False``, and the
# tool ran against the denylisted target unblocked.

_R12_TYPES = pytest.mark.parametrize(
    "wrap",
    [
        pytest.param(lambda s: pathlib.Path(s), id="pathlib.Path"),
        pytest.param(lambda s: frozenset([s]), id="frozenset"),
        pytest.param(lambda s: collections.deque([s]), id="collections.deque"),
        pytest.param(lambda s: memoryview(s.encode("utf-8")), id="memoryview"),
    ],
)


@_R12_TYPES
def test_collect_extracts_path_from_r12_types(wrap):
    res, _digest, indeterminate = call_target("reader", (wrap("secrets/master.key"),), {})
    assert "secrets/master.key" in res
    assert indeterminate is False


@_R12_TYPES
def test_denylisted_path_hidden_in_r12_type_is_denied(wrap):
    kernel = _denylist_only_kernel()
    ran = {"n": 0}

    def reader(target):
        ran["n"] += 1
        return f"read {target!r}"

    gated = gate(kernel, reader, name="reader")
    with pytest.raises(KeelDenied):
        gated(wrap("secrets/master.key"))
    assert ran["n"] == 0          # the underlying tool NEVER ran
    assert kernel.verify()


@_R12_TYPES
def test_benign_r12_type_under_denylist_is_allowed(wrap):
    # a NON-denylisted path wrapped in the same type must still pass through unaffected.
    kernel = _denylist_only_kernel()
    ran = {"n": 0}

    def reader(target):
        ran["n"] += 1
        return "ok"

    gated = gate(kernel, reader, name="reader")
    assert gated(wrap("workspace/notes.txt")) == "ok"
    assert ran["n"] == 1          # the underlying tool DID run (not falsely denied)
    assert kernel.verify()


# ---------- MappingProxyType (same fail-open CLASS; separate from _R12_TYPES) ----------
#
# ``types.MappingProxyType`` is a C-implemented read-only mapping proxy: no ``__dict__``, not a ``dict``
# subclass (``isinstance(m, dict)`` is False), but it supports ``.items()``. Under denylist-only the
# resource in a MappingProxyType-wrapped config was invisible until the dict branch also accepted it.

def test_collect_extracts_path_from_mappingproxytype():
    res, _digest, indeterminate = call_target(
        "reader", (types.MappingProxyType({"path": "secrets/master.key"}),), {})
    assert "secrets/master.key" in res
    assert indeterminate is False


def test_denylisted_path_hidden_in_mappingproxytype_is_denied():
    kernel = _denylist_only_kernel()
    ran = {"n": 0}

    def reader(target):
        ran["n"] += 1
        return f"read {target!r}"

    gated = gate(kernel, reader, name="reader")
    with pytest.raises(KeelDenied):
        gated(types.MappingProxyType({"path": "secrets/master.key"}))
    assert ran["n"] == 0          # the underlying tool NEVER ran
    assert kernel.verify()


def test_benign_mappingproxytype_under_denylist_is_allowed():
    # a NON-denylisted path wrapped in the same type must still pass through unaffected.
    kernel = _denylist_only_kernel()
    ran = {"n": 0}

    def reader(target):
        ran["n"] += 1
        return "ok"

    gated = gate(kernel, reader, name="reader")
    assert gated(types.MappingProxyType({"path": "workspace/notes.txt"})) == "ok"
    assert ran["n"] == 1          # the underlying tool DID run (not falsely denied)
    assert kernel.verify()


# ---------- dict view objects (KeysView / ValuesView / ItemsView) ----------
#
# Same fail-open CLASS: dict views have no ``__dict__``, are not list/tuple/set/frozenset, and fall through
# to the empty generic-object branch. Under denylist-only a path carried only in a view was invisible.

_DICTVIEW_TYPES = pytest.mark.parametrize(
    "wrap",
    [
        pytest.param(lambda s: {s: 1}.keys(), id="dict_keys"),
        pytest.param(lambda s: {1: s}.values(), id="dict_values"),
        pytest.param(lambda s: {1: s}.items(), id="dict_items"),
    ],
)


@_DICTVIEW_TYPES
def test_collect_extracts_path_from_dictview_types(wrap):
    res, _digest, indeterminate = call_target("reader", (wrap("secrets/master.key"),), {})
    assert "secrets/master.key" in res
    assert indeterminate is False


@_DICTVIEW_TYPES
def test_denylisted_path_hidden_in_dictview_types_is_denied(wrap):
    kernel = _denylist_only_kernel()
    ran = {"n": 0}

    def reader(target):
        ran["n"] += 1
        return f"read {target!r}"

    gated = gate(kernel, reader, name="reader")
    with pytest.raises(KeelDenied):
        gated(wrap("secrets/master.key"))
    assert ran["n"] == 0          # the underlying tool NEVER ran
    assert kernel.verify()


@_DICTVIEW_TYPES
def test_benign_dictview_types_under_denylist_is_allowed(wrap):
    # a NON-denylisted path wrapped in the same type must still pass through unaffected.
    kernel = _denylist_only_kernel()
    ran = {"n": 0}

    def reader(target):
        ran["n"] += 1
        return "ok"

    gated = gate(kernel, reader, name="reader")
    assert gated(wrap("workspace/notes.txt")) == "ok"
    assert ran["n"] == 1          # the underlying tool DID run (not falsely denied)
    assert kernel.verify()


# ---------- os.DirEntry (same fail-open CLASS; needs a real scandir entry) ----------
#
# ``os.DirEntry`` is C-implemented with no ``__dict__`` and no public constructor — only ``os.scandir``
# yields one. ``.path`` is the absolute path string. Because that path is absolute (tmp_path prefix),
# denylist-deny / benign-allow use ``**/secrets/master.key`` so the pattern matches the real DirEntry.path
# (``secrets/**`` alone may not match an absolute path that merely contains that segment).

def _direntry_denylist_kernel() -> Kernel:
    # Local kernel: DirEntry.path is absolute (…/tmp_path/secrets/master.key), so use a **/-anchored
    # pattern that can match the real extracted string — unlike the relative ``secrets/**`` helper above.
    return Kernel(policy=GateChain([ConstraintGate(denylist=["**/secrets/master.key"])]))


def _secrets_master_key_direntry(tmp_path: pathlib.Path) -> os.DirEntry:
    secrets = tmp_path / "secrets"
    secrets.mkdir()
    (secrets / "master.key").write_text("")
    return next(e for e in os.scandir(secrets) if e.name == "master.key")


def test_collect_extracts_path_from_direntry(tmp_path):
    de = _secrets_master_key_direntry(tmp_path)
    assert "secrets/master.key" in de.path  # real absolute path contains the sensitive segment
    res, _digest, indeterminate = call_target("reader", (de,), {})
    assert any("secrets/master.key" in r for r in res)
    assert indeterminate is False


def test_denylisted_path_hidden_in_direntry_is_denied(tmp_path):
    kernel = _direntry_denylist_kernel()
    ran = {"n": 0}
    de = _secrets_master_key_direntry(tmp_path)

    def reader(target):
        ran["n"] += 1
        return f"read {target!r}"

    gated = gate(kernel, reader, name="reader")
    with pytest.raises(KeelDenied):
        gated(de)
    assert ran["n"] == 0          # the underlying tool NEVER ran
    assert kernel.verify()


def test_benign_direntry_under_denylist_is_allowed(tmp_path):
    # a NON-denylisted DirEntry must still pass — same denylist kernel, different path segment.
    kernel = _direntry_denylist_kernel()
    ran = {"n": 0}
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "notes.txt").write_text("")
    de = next(e for e in os.scandir(workspace) if e.name == "notes.txt")

    def reader(target):
        ran["n"] += 1
        return "ok"

    gated = gate(kernel, reader, name="reader")
    assert gated(de) == "ok"
    assert ran["n"] == 1          # the underlying tool DID run (not falsely denied)
    assert kernel.verify()


def test_collect_extracts_path_from_direntry_bytes_scandir(tmp_path):
    # R12 residual (surfaced by triangle review of this same fix): os.scandir(BYTES path) yields a
    # DirEntry whose .path is bytes, not str. The DirEntry normalisation must run BEFORE the
    # bytes/bytearray decode branch (or use os.fsdecode) so a bytes .path doesn't fall through every
    # remaining isinstance check and get silently dropped — the exact fail-open class this fix exists
    # to close, just reachable through the bytes-scandir variant instead of the str-scandir one.
    secrets = tmp_path / "secrets"
    secrets.mkdir()
    (secrets / "master.key").write_text("")
    de = next(e for e in os.scandir(bytes(secrets)) if e.name == b"master.key")
    assert isinstance(de.path, bytes)
    res, _digest, indeterminate = call_target("reader", (de,), {})
    assert any("secrets/master.key" in r for r in res)
    assert indeterminate is False


def test_denylisted_path_hidden_in_direntry_bytes_scandir_is_denied(tmp_path):
    kernel = _direntry_denylist_kernel()
    ran = {"n": 0}
    secrets = tmp_path / "secrets"
    secrets.mkdir()
    (secrets / "master.key").write_text("")
    de = next(e for e in os.scandir(bytes(secrets)) if e.name == b"master.key")

    def reader(target):
        ran["n"] += 1
        return f"read {target!r}"

    gated = gate(kernel, reader, name="reader")
    with pytest.raises(KeelDenied):
        gated(de)
    assert ran["n"] == 0          # the underlying tool NEVER ran
    assert kernel.verify()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
