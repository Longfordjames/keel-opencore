"""Durable-execution integration (Temporal).

`gate_activity` wraps a Temporal-style durable activity so every attempt routes through the
Keel kernel: authorized (policy + capability token), audited into the hash chain, and
refused when the kill switch is active. Because the gate mints and consumes exactly one
quota unit per call, a durable workflow that *replays* a step re-authorizes it — every
attempt (including retries after a worker crash) is independently audited.

`gate_workflow_steps` applies the same gating to every activity in a list or dict.

No `temporalio` package is imported at module top level; gating works on plain duck-typed
activity objects (what the tests use). Any real Temporal import is lazy, inside a function.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable

from keel.integrations._gate import KeelDenied, authorize_call, call_target, scan_tool_for_injection

if TYPE_CHECKING:
    from keel.kernel.kernel import Kernel


def gate_activity(kernel: "Kernel", activity: Any, *, episode_id: str = "temporal", resource_of=None, taint: Any = None) -> Callable[..., Any]:
    """Return a capability-gated, audited wrapper around a durable Temporal activity.

    On allow the wrapped activity runs normally; on kernel-deny (kill switch, quota-zero,
    rate limit, risk) the call raises KeelDenied and the inner activity is never invoked.
    """
    name = getattr(activity, "name", getattr(activity, "__name__", "activity"))
    inner = _activity_callable(activity)
    scan_tool_for_injection(kernel, activity, taint, episode_id, name=name)

    def gated(*args: Any, **kwargs: Any) -> Any:
        _res, _dig, _ind = call_target(name, args, kwargs, resource_of=resource_of)
        token = authorize_call(kernel, name, episode_id=episode_id, scope=name,
                               resources=_res, indeterminate=_ind, args_digest=_dig, tracker=taint)
        if token is None:
            raise KeelDenied(name, "kernel refused durable activity")
        return inner(*args, **kwargs)

    gated.__name__ = f"keel_gated_{name}"
    gated.name = name  # type: ignore[attr-defined]
    gated.description = getattr(activity, "description", name)  # type: ignore[attr-defined]
    return gated


def gate_workflow_steps(
    kernel: "Kernel", steps: list[Any] | dict[str, Any], *, episode_id: str = "temporal"
) -> list[Any] | dict[str, Any]:
    """Wrap every activity in *steps* (list or name->activity dict) through `gate_activity`."""
    if isinstance(steps, dict):
        return {key: gate_activity(kernel, step, episode_id=episode_id) for key, step in steps.items()}
    return [gate_activity(kernel, step, episode_id=episode_id) for step in steps]


def _activity_callable(activity: Any) -> Callable[..., Any]:
    for attr in ("run", "func", "fn", "__call__"):
        fn = getattr(activity, attr, None)
        if callable(fn):
            return fn
    if callable(activity):
        return activity
    raise TypeError(f"object {activity!r} is not an invokable Temporal activity")
