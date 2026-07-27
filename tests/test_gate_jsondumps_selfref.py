"""Regression: call_target must not let json.dumps raise through the public gate contract.

When args/kwargs contain a self-referential container (or a dict key that is not
str/int/float/bool/None), json.dumps(..., sort_keys=True, default=str) raises
ValueError/TypeError. That exception used to bypass authorize_call entirely — no
KeelDenied, no call_blocked audit event — violating the documented adapter contract
("Denied calls raise KeelDenied").

The fix fail-closes via indeterminate=True + a repr()-based digest fallback, so
authorize_call denies under a resource ConstraintGate with a proper audit trail.
"""

from __future__ import annotations

import hashlib
import json
import re

import pytest

from keel.integrations._gate import KeelDenied, call_target
from keel.integrations.langgraph_adapter import gate_tool
from keel.kernel.kernel import Kernel
from keel.kernel.policy import ConstraintGate, GateChain

_HEX64 = re.compile(r"^[0-9a-f]{64}$")


def _assert_digest(digest: str) -> None:
    assert isinstance(digest, str) and digest
    assert _HEX64.match(digest), f"digest must be 64 lowercase hex chars, got {digest!r}"


def test_call_target_self_referential_dict_arg_sets_indeterminate():
    d: dict = {}
    d["x"] = d
    _resources, digest, indeterminate = call_target("t", (), {"payload": d})
    assert indeterminate is True
    _assert_digest(digest)


def test_call_target_non_str_dict_key_sets_indeterminate():
    class NonJsonKey:
        def __hash__(self) -> int:
            return 42

        def __eq__(self, other: object) -> bool:
            return isinstance(other, NonJsonKey)

    nested = {NonJsonKey(): "value"}
    _resources, digest, indeterminate = call_target("t", (nested,), {})
    assert indeterminate is True
    _assert_digest(digest)


def test_call_target_circular_ref_in_kwargs_values():
    d: dict = {}
    d["self"] = d
    # Circular structure lives in a kwargs *value*; positional args stay plain.
    _resources, digest, indeterminate = call_target(
        "t", ("workspace/ok.txt",), {"meta": {"cycle": d}}
    )
    assert indeterminate is True
    _assert_digest(digest)


def test_gate_tool_self_referential_arg_denied_not_crashed():
    kernel = Kernel(policy=GateChain([ConstraintGate(denylist=["secrets/**"])]))
    ran: list[int] = []

    def real_tool(payload):
        ran.append(1)
        return "TOOL EXECUTED"

    real_tool.name = "my_tool"
    gated = gate_tool(kernel, real_tool)

    d: dict = {}
    d["x"] = d
    with pytest.raises(KeelDenied):
        gated(payload=d)

    assert ran == []  # tool body never executed
    blocked = [r for r in kernel.audit.records() if r.action == "call_blocked"]
    assert len(blocked) == 1
    reason = str(blocked[0].payload.get("reason", "")).lower()
    assert "indeterminate" in reason or "resource" in reason


def test_call_target_normal_args_digest_unchanged():
    name = "reader"
    args = ("workspace/notes.txt", 3)
    kwargs = {"mode": "r", "flag": True}
    expected_blob = json.dumps(
        {"name": name, "args": args, "kwargs": kwargs},
        sort_keys=True,
        default=str,
    )
    expected = hashlib.sha256(expected_blob.encode("utf-8", "surrogatepass")).hexdigest()

    _resources, digest, indeterminate = call_target(name, args, kwargs)
    assert indeterminate is False
    assert digest == expected
