"""Keel GENERIC adapter — proof for `keel.integrations.generic_adapter`.

The generic adapter must kernel-gate ANY callable or tool-like object by duck-typing,
uniformly across:

  * a bare ``def`` function,
  * a ``lambda``,
  * a duck-typed object exposing ``.run`` / ``.name``.

For each shape we prove the same two-state behavior against a REAL Kernel:

  1. healthy kernel     -> the gated callable ALLOWS, runs the wrapped callable, returns
                           the real result, and audits ``call_allowed``;
  2. after trigger_kill -> the same gated callable is DENIED (raises ``KeelDenied``), the
                           side-effect counter is unchanged, and ``call_blocked`` is
                           audited;
  3. the audit hash chain verifies in both states.

We also prove ``resolve_callable`` rejects a non-invokable object, and that ``gate_all``
fans out over a name->callable dict preserving keys, each wrapper independently gateable.

No third-party package is imported: the generic adapter is pure stdlib and operates on the
duck-typed objects below.
"""

from __future__ import annotations

import pytest

from keel.integrations._gate import KeelDenied
from keel.integrations.generic_adapter import (
    gate,
    gate_all,
    resolve_callable,
    resolve_name,
)
from keel.kernel import Kernel
from keel.kernel.types import KillLevel


def _actions(kernel: Kernel) -> list[str]:
    return [r.action for r in kernel.audit.records()]


# --- (a) a plain function -----------------------------------------------------
def test_plain_function_allows_then_denies_after_kill():
    kernel = Kernel()

    def add(a, b):
        return a + b

    gated = gate(kernel, add, name="add")
    assert gated.name == "add"
    assert gated.scope == "add"
    assert gated.__name__ == "keel_gated_add"

    assert gated(1, 2) == 3
    assert "call_allowed" in _actions(kernel)
    assert kernel.verify()

    kernel.trigger_kill(KillLevel.QUOTA_ZERO, "operator stopped generic tool")
    with pytest.raises(KeelDenied):
        gated(1, 2)
    assert "call_blocked" in _actions(kernel)
    assert kernel.verify()


# --- (b) a lambda -------------------------------------------------------------
def test_lambda_allows_then_denies_after_kill():
    kernel = Kernel()
    calls = {"n": 0}

    def side_effect(x):
        calls["n"] += 1
        return x * 10

    fn = lambda x: side_effect(x)  # noqa: E731
    gated = gate(kernel, fn, name="times_ten")

    assert gated(4) == 40
    assert calls["n"] == 1
    assert "call_allowed" in _actions(kernel)
    assert kernel.verify()

    kernel.trigger_kill(KillLevel.QUOTA_ZERO, "operator stopped lambda")
    with pytest.raises(KeelDenied):
        gated(4)
    assert calls["n"] == 1  # wrapped callable never reached
    assert "call_blocked" in _actions(kernel)
    assert kernel.verify()


# --- (c) a duck-typed object with .run and .name ------------------------------
class DuckTool:
    """Duck-typed tool: a callable ``.run`` (counted) and a ``.name``."""

    def __init__(self, name: str = "duck") -> None:
        self.name = name
        self.calls = 0
        self.description = "a duck tool"

    def run(self, q: str) -> str:
        self.calls += 1
        return f"ran:{q}"


def test_duck_object_allows_then_denies_after_kill():
    kernel = Kernel()
    tool = DuckTool("search")
    gated = gate(kernel, tool)

    # name resolved from .name; description carried over
    assert gated.name == "search"
    assert gated.scope == "search"
    assert gated.description == "a duck tool"

    assert gated("hi") == "ran:hi"
    assert tool.calls == 1
    assert "call_allowed" in _actions(kernel)
    assert kernel.verify()

    kernel.trigger_kill(KillLevel.QUOTA_ZERO, "operator stopped duck tool")
    with pytest.raises(KeelDenied):
        gated("hi")
    assert tool.calls == 1  # .run never reached
    assert "call_blocked" in _actions(kernel)
    assert kernel.verify()


# --- (d) resolve_callable on a non-invokable object ---------------------------
def test_resolve_callable_rejects_non_invokable():
    class Opaque:
        """No probed attr is callable, and the object itself is not callable."""

        value = 5

    with pytest.raises(TypeError):
        resolve_callable(Opaque())

    # a bare object() also has none of the probed attrs and is not callable
    with pytest.raises(TypeError):
        resolve_callable(object())


def test_resolve_name_fallbacks():
    def named_fn():
        return None

    # __name__ fallback when there is no .name / .metadata.name
    assert resolve_name(named_fn) == "named_fn"
    # default when nothing resolves and falsy values are skipped
    assert resolve_name(object()) == "tool"
    assert resolve_name(object(), default="x") == "x"


# --- (e) gate_all over a name->callable dict ----------------------------------
def test_gate_all_dict_preserves_keys_and_independently_gateable():
    kernel = Kernel()

    def alpha():
        return "A"

    def beta():
        return "B"

    gated = gate_all(kernel, {"alpha": alpha, "beta": beta})
    assert isinstance(gated, dict)
    assert set(gated) == {"alpha", "beta"}

    # each wrapper is a real gated callable resolving its own name
    assert gated["alpha"].name == "alpha"
    assert gated["beta"].name == "beta"

    assert gated["alpha"]() == "A"
    assert gated["beta"]() == "B"
    assert _actions(kernel).count("call_allowed") == 2
    assert kernel.verify()

    # killing the kernel blocks every wrapper independently
    kernel.trigger_kill(KillLevel.QUOTA_ZERO, "operator stopped dict tools")
    with pytest.raises(KeelDenied):
        gated["alpha"]()
    with pytest.raises(KeelDenied):
        gated["beta"]()
    assert "call_blocked" in _actions(kernel)
    assert kernel.verify()


def test_gate_all_list_shape():
    kernel = Kernel()

    def one():
        return 1

    def two():
        return 2

    gated = gate_all(kernel, [one, two])
    assert isinstance(gated, list)
    assert [g.name for g in gated] == ["one", "two"]
    assert gated[0]() == 1
    assert gated[1]() == 2
    assert kernel.verify()
