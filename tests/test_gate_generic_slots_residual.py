# 文件: tests/test_gate_generic_slots_residual.py
"""round12-generic-slots-residual — denylist-only fail-open via user-defined ``__slots__`` classes.

Same fail-open CLASS as R4 (``__dict__``) and R12 (``pathlib.Path`` / frozenset / deque / memoryview /
MappingProxyType / dict views / ``os.DirEntry``): a denylisted resource carried in a NON-walked container
was invisible to ``_collect_resources``, so ``resources=[]`` and ``indeterminate=False``. Under a
DENYLIST-ONLY policy neither fail-closed branch fired and the tool ran against the denylisted target.

R12 already special-cased ``pathlib.Path`` (one concrete ``__slots__`` type). This residual closes the
generic case: ANY user-defined ``__slots__`` class with no ``__dict__`` must have its slot values walked
via MRO introspection — single-string ``__slots__``, multi-slot, inheritance, and never-assigned slots
included — without introducing false denies on benign slots objects or no-arg tools.

This file is intentionally standalone (not appended to ``test_gate_object_resource_extraction.py``) so the
round can be reviewed / reverted independently.
"""

from __future__ import annotations

import pytest

from keel.integrations._gate import KeelDenied, call_target
from keel.integrations.generic_adapter import gate
from keel.kernel.kernel import Kernel
from keel.kernel.policy import ConstraintGate, GateChain


def _denylist_only_kernel() -> Kernel:
    # DENYLIST ONLY — no allowlist, so the empty-set-under-allowlist fail-closed branch does NOT apply;
    # the only thing that can stop a denylisted target is actually EXTRACTING and gating it.
    return Kernel(policy=GateChain([ConstraintGate(denylist=["secrets/**"])]))


# ---------- 1. single-slot custom class ----------

class Req:
    __slots__ = ("path",)

    def __init__(self, path: str) -> None:
        self.path = path


def test_collect_extracts_path_from_single_slot():
    res, _digest, indeterminate = call_target("reader", (Req("secrets/master.key"),), {})
    assert "secrets/master.key" in res
    assert indeterminate is False


def test_denylisted_path_hidden_in_single_slot_is_denied():
    kernel = _denylist_only_kernel()
    ran = {"n": 0}

    def reader(req):
        ran["n"] += 1
        return f"read {req.path}"

    gated = gate(kernel, reader, name="reader")
    with pytest.raises(KeelDenied):
        gated(Req("secrets/master.key"))
    assert ran["n"] == 0          # the underlying tool NEVER ran
    assert kernel.verify()


def test_benign_single_slot_under_denylist_is_allowed():
    kernel = _denylist_only_kernel()
    ran = {"n": 0}

    def reader(req):
        ran["n"] += 1
        return f"read {req.path}"

    gated = gate(kernel, reader, name="reader")
    assert gated(Req("workspace/notes.txt")) == "read workspace/notes.txt"
    assert ran["n"] == 1
    assert kernel.verify()


# ---------- 2. multi-slot: denylist hit not only in the first slot ----------

class Multi:
    __slots__ = ("a", "b")

    def __init__(self, a: str, b: str) -> None:
        self.a = a
        self.b = b


def test_collect_extracts_path_from_non_first_slot():
    res, _digest, indeterminate = call_target(
        "reader", (Multi("benign", "secrets/master.key"),), {})
    assert "secrets/master.key" in res
    assert indeterminate is False


def test_denylisted_path_hidden_in_non_first_slot_is_denied():
    kernel = _denylist_only_kernel()
    ran = {"n": 0}

    def reader(req):
        ran["n"] += 1
        return f"read {req.a}/{req.b}"

    gated = gate(kernel, reader, name="reader")
    with pytest.raises(KeelDenied):
        gated(Multi("benign", "secrets/master.key"))
    assert ran["n"] == 0
    assert kernel.verify()


# ---------- 3. __slots__ as a bare string (must NOT char-iterate) ----------

class SingleStr:
    __slots__ = "path"

    def __init__(self, path: str) -> None:
        self.path = path


def test_collect_extracts_path_from_slots_declared_as_single_string():
    # ``__slots__ = "path"`` is legal; walking it as chars would getattr 'p'/'a'/'t'/'h' and miss "path".
    res, _digest, indeterminate = call_target("reader", (SingleStr("secrets/master.key"),), {})
    assert "secrets/master.key" in res
    assert indeterminate is False


def test_denylisted_path_hidden_in_slots_single_string_is_denied():
    kernel = _denylist_only_kernel()
    ran = {"n": 0}

    def reader(req):
        ran["n"] += 1
        return f"read {req.path}"

    gated = gate(kernel, reader, name="reader")
    with pytest.raises(KeelDenied):
        gated(SingleStr("secrets/master.key"))
    assert ran["n"] == 0
    assert kernel.verify()


# ---------- 4. two-level inheritance: slots split across Base / Child ----------

class Base:
    __slots__ = ("x",)

    def __init__(self, x: str) -> None:
        self.x = x


class Child(Base):
    __slots__ = ("y",)

    def __init__(self, x: str, y: str) -> None:
        super().__init__(x)
        self.y = y


def test_collect_extracts_path_from_inherited_and_child_slots():
    # denylist hit on the child slot; base slot is benign — both layers must be walked.
    res, _digest, indeterminate = call_target(
        "reader", (Child("workspace/ok.txt", "secrets/master.key"),), {})
    assert "secrets/master.key" in res
    assert "workspace/ok.txt" in res
    assert indeterminate is False


def test_denylisted_path_hidden_in_child_slot_is_denied():
    kernel = _denylist_only_kernel()
    ran = {"n": 0}

    def reader(req):
        ran["n"] += 1
        return f"read {req.x}/{req.y}"

    gated = gate(kernel, reader, name="reader")
    with pytest.raises(KeelDenied):
        gated(Child("workspace/ok.txt", "secrets/master.key"))
    assert ran["n"] == 0
    assert kernel.verify()


def test_denylisted_path_hidden_in_base_slot_is_denied():
    # reverse placement: denylist on the parent slot, child is benign.
    kernel = _denylist_only_kernel()
    ran = {"n": 0}

    def reader(req):
        ran["n"] += 1
        return f"read {req.x}/{req.y}"

    gated = gate(kernel, reader, name="reader")
    with pytest.raises(KeelDenied):
        gated(Child("secrets/master.key", "workspace/ok.txt"))
    assert ran["n"] == 0
    assert kernel.verify()


# ---------- 5. never-assigned slot must not crash; assigned sibling still extracted ----------

class Partial:
    __slots__ = ("a", "b")

    def __init__(self, a: str) -> None:
        self.a = a
        # deliberately leave self.b unset — getattr(obj, "b") raises AttributeError


def test_unassigned_slot_is_skipped_without_raising():
    # must not let AttributeError escape; the assigned denylisted slot must still be collected.
    res, _digest, indeterminate = call_target("reader", (Partial("secrets/master.key"),), {})
    assert "secrets/master.key" in res
    assert indeterminate is False


def test_denylisted_path_in_partial_slots_object_is_denied():
    kernel = _denylist_only_kernel()
    ran = {"n": 0}

    def reader(req):
        ran["n"] += 1
        return f"read {req.a}"

    gated = gate(kernel, reader, name="reader")
    with pytest.raises(KeelDenied):
        gated(Partial("secrets/master.key"))
    assert ran["n"] == 0
    assert kernel.verify()


# ---------- 5b. hybrid class: __slots__ tuple ALSO declares "__dict__" (both storages present) ----------
#
# ``__slots__ = ("path", "__dict__")`` is a legal (if unusual) pattern: the class gets an instance
# ``__dict__`` for dynamically-assigned attrs AND slot descriptors for the names listed. The existing
# ``__dict__`` branch above only sees attrs set via normal (non-slotted) assignment; the slot walk added by
# this residual must independently reach the declared slot ("path") too — and must skip "__dict__" itself
# (it is a storage marker, not a data attribute, so it must not be getattr'd as a slot).

class Hybrid:
    __slots__ = ("path", "__dict__")

    def __init__(self, path: str, extra: str) -> None:
        self.path = path      # lives in the slot descriptor
        self.extra = extra    # lives in the instance __dict__ (present because "__dict__" is a slot name)


def test_collect_extracts_path_from_both_slot_and_dict_in_hybrid_class():
    obj = Hybrid("secrets/master.key", "workspace/notes.txt")
    assert obj.__dict__ == {"extra": "workspace/notes.txt"}   # sanity: hybrid storage really is split
    res, _digest, indeterminate = call_target("reader", (obj,), {})
    assert "secrets/master.key" in res     # from the __slots__ walk
    assert "workspace/notes.txt" in res    # from the __dict__ walk
    assert indeterminate is False


def test_denylisted_path_hidden_in_hybrid_class_slot_is_denied():
    kernel = _denylist_only_kernel()
    ran = {"n": 0}

    def reader(req):
        ran["n"] += 1
        return f"read {req.path}"

    gated = gate(kernel, reader, name="reader")
    with pytest.raises(KeelDenied):
        gated(Hybrid("secrets/master.key", "workspace/notes.txt"))
    assert ran["n"] == 0
    assert kernel.verify()


# ---------- 6. benign slots object under denylist must be allowed (no false deny) ----------

def test_benign_multi_slot_under_denylist_is_allowed():
    kernel = _denylist_only_kernel()
    ran = {"n": 0}

    def reader(req):
        ran["n"] += 1
        return f"read {req.a}/{req.b}"

    gated = gate(kernel, reader, name="reader")
    assert gated(Multi("workspace/a.txt", "workspace/b.txt")) == "read workspace/a.txt/workspace/b.txt"
    assert ran["n"] == 1
    assert kernel.verify()


# ---------- 7. control: no-arg tool still empty + determinate ----------

def test_no_arg_tool_still_empty_and_determinate():
    res, _d, indeterminate = call_target("clock", (), {})
    assert res == []
    assert indeterminate is False


def test_benign_no_arg_tool_under_denylist_is_allowed():
    kernel = _denylist_only_kernel()
    ran = {"n": 0}

    def clock():
        ran["n"] += 1
        return "tick"

    gated = gate(kernel, clock, name="clock")
    assert gated() == "tick"
    assert ran["n"] == 1
    assert kernel.verify()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
