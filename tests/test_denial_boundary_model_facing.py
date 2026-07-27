"""Model-facing denial boundary: caller-visible KeelDenied text must NOT name the kernel cause.

REVIEW OUTCOME: a prior iteration proposed threading the kernel's true refusal cause out to
the ``keel/integrations/`` adapter family so ``KeelDenied`` would name the real cause instead
of a per-framework constant. A three-family adversarial design review (xAI, Google, Anthropic)
killed that design. The caller-facing constant is a DELIBERATE model-facing non-disclosure
boundary, not an unfinished bug. These tests pin that boundary so a future iteration cannot
silently "fix" it into a security oracle.

MEASURED EVIDENCE (execution/AST at HEAD — not invented):

  E1. Three distinct refusal causes (policy denylist / kill-switch / rate-limit) driven through
      ``generic_adapter.gate`` produce a caller-visible ``str(e)`` that is BYTE-IDENTICAL in all
      three (1 distinct string of 3), while the audit's ``call_blocked`` reason is DISTINCT in
      all three:
        policy      -> audit "resource 'secrets/api_key' is denylisted"
        kill        -> audit "kill_active"
        rate-limit  -> audit "rate_limit"
  E2. The policy cause text embeds the denylisted RESOURCE PATH
      (``keel/keel/kernel/policy.py`` builds ``resource '<path>' is denylisted``).
  E3. The exception is model-facing by the adapters' own contract. Verbatim from
      ``keel/keel/integrations/openai_agents_adapter.py`` (``gate_function_tool``):
      "A denied call raises KeelDenied (the SDK surfaces this as a tool failure / refusal to
      the model)."
  E4. AST census of ``keel/keel/integrations/``: 13 ``raise KeelDenied(...)`` statements across
      9 files; exactly 10 of them, across 8 files, sit directly behind ``if token is None:``
      after an ``authorize_call(...)`` and pass a string CONSTANT. The other 3
      (``mcp_adapter`` rug-pull, ``mcp_adapter`` skill-inspector, ``tool_binding``
      manifest-hash) are NOT authorize_call denials and are out of scope for the constancy
      pin — but are named so they are not silently reclassified.
  E5. The boundary is justified by "the operator gets the true cause from the audit instead".
      That justification USED TO HOLD for MINT refusals only: the generic ``tokens.consume``
      failure recorded ``{token_id, scope, amount, ok}`` with NO ``reason`` key, so an
      args_digest mismatch and an exhausted quota were audited identically. Probe d226
      measured NINE causes sharing that reason-less record (SIX byte-identical at default
      arguments). NOW CLOSED: ``TokenAuthority`` returns a closed-vocabulary code, the kernel
      records it, and ``authorize_call``'s ``call_blocked`` carries it — re-measured with the
      same probe, its 14 rows (12 distinct causes; TWO extra rows re-drive ``agent_mismatch`` as
      echo-controls, so three rows carry that one cause) went from 7 distinct records to 14, on
      12 distinct reason codes. Pinned by
      ``keel/tests/test_spend_reason_fidelity.py``, which also asserts those codes never reach
      the model-facing channel this module guards. SURVIVING LIMIT: a code is the FIRST failing
      check in a documented severity order, not the root cause. (An earlier draft of E5
      asserted the record type has no reason key at all; that generalized one measured path to
      four and is corrected, not annotated.)

SCOPE OF THE PIN, stated because the module docstring is where it would otherwise be assumed:
runtime coverage is ``generic_adapter.gate`` / ``keel_guardrail`` / ``keel_node`` only. The
other six adapters are pinned STRUCTURALLY by the AST test (their raise sites' shape), not by
being driven. All nine route through the same ``authorize_call``, which is why the structural
pin is meaningful — but it is not the same evidence as execution.
"""

from __future__ import annotations

import ast
import pathlib

import pytest

from keel.integrations import generic_adapter, langgraph_adapter, openai_agents_adapter
from keel.integrations._gate import KeelDenied
from keel.kernel.kernel import Kernel, KernelConfig
from keel.kernel.policy import ConstraintGate, GateChain
from keel.kernel.types import KillLevel


def _cfg(**kw) -> KernelConfig:
    base = dict(token_quota=100, rate_limit_per_minute=10**9)
    base.update(kw)
    return KernelConfig(**base)


def _policy_kernel() -> Kernel:
    return Kernel(
        config=_cfg(),
        policy=GateChain([ConstraintGate(denylist=["secrets/**"])]),
    )


def _killed_kernel() -> Kernel:
    k = Kernel(config=_cfg(), policy=GateChain([]))
    k.trigger_kill(KillLevel.FREEZE, "test", "ep")
    return k


def _rate_kernel() -> Kernel:
    return Kernel(config=_cfg(rate_limit_per_minute=0), policy=GateChain([]))


def _last_blocked_reason(k: Kernel) -> str:
    blocked = [r for r in k.audit.records() if r.action == "call_blocked"]
    assert blocked, "expected a call_blocked audit record"
    return blocked[-1].payload["reason"]


def _drive_generic(k: Kernel, arg: str = "secrets/api_key") -> tuple[str, str, str]:
    """Run one gated call expected to deny; return (str(exc), exc.reason, audit_reason)."""
    def tool(path: str) -> str:  # pragma: no cover - never reached on deny
        return path

    gated = generic_adapter.gate(k, tool, name="reader", episode_id="ep")
    with pytest.raises(KeelDenied) as ei:
        gated(arg)
    exc = ei.value
    return str(exc), exc.reason, _last_blocked_reason(k)


def test_caller_facing_denial_text_does_not_vary_with_cause():
    """Prevents KeelDenied from becoming a cause-oracle across policy/kill/rate refusals.

    Two independent properties, because INVARIANCE ALONE IS NOT NON-DISCLOSURE (verify-leg
    finding, and it was a real hole in an earlier draft of this test):

      (1) INVARIANCE across causes — the caller-visible text is the same for all three.
      (2) NON-CONTAINMENT — that text contains neither the audited cause nor the resource
          path. Needed because (1) is cause-INDEPENDENT: a constant-shaped leak such as
          ``f"kernel refused generic tool call ({path})"`` keeps all three drives
          byte-identical, so (1) alone would PASS while the denylist target leaked. The
          structural test below also catches that particular shape (an f-string is not an
          ``ast.Constant``), but this test should not depend on another test to be sound.

    Scope of the wording claim, corrected after a verify leg killed the earlier phrasing:
    THIS test pins invariance, not exact literal wording. The structural test below DOES
    pin exact wording, deliberately — see its docstring. So "rewording stays legal" is true
    of this test and FALSE of the module as a whole.
    """
    texts: set[str] = set()
    reasons: set[str] = set()
    for k in (_policy_kernel(), _killed_kernel(), _rate_kernel()):
        text, reason, audit = _drive_generic(k)
        texts.add(text)
        reasons.add(reason)
        # (2) non-containment: neither the kernel's cause nor the target may appear.
        assert audit not in text, f"caller text leaked the audited cause {audit!r}: {text!r}"
        assert "secrets/api_key" not in text, f"caller text leaked the resource path: {text!r}"
        for code in ("kill_active", "rate_limit", "denylist"):
            assert code not in text, f"caller text leaked cause token {code!r}: {text!r}"
    # (1) invariance across causes
    assert len(texts) == 1, f"caller-visible str(e) varied with cause: {texts!r}"
    assert len(reasons) == 1, f"KeelDenied.reason varied with cause: {reasons!r}"


def test_the_audit_still_distinguishes_all_three_causes():
    """Positive control: the audit must still name three distinct refusal causes.

    Without this, ``test_caller_facing_denial_text_does_not_vary_with_cause`` would still
    pass if the kernel stopped distinguishing causes at all — T1 pins non-disclosure, T2
    pins that there is something being withheld.
    """
    audit_reasons = {
        _drive_generic(_policy_kernel())[2],
        _drive_generic(_killed_kernel())[2],
        _drive_generic(_rate_kernel())[2],
    }
    assert len(audit_reasons) == 3, f"audit collapsed causes: {audit_reasons!r}"


def test_structured_refusal_surfaces_do_not_vary_with_cause():
    """Prevents structured adapter refusal payloads from naming the kernel cause.

    ``openai_agents_adapter.keel_guardrail``: its ``output_info`` dict (key literally named
    ``reason``) must be identical across the three causes.

    ``langgraph_adapter.keel_node`` default path: for the two causes it actually gates
    (kill-switch, rate-limit) the returned blocked-dict must be identical.

    HONEST SCOPE (three limits, all from verify legs):

      * ``keel_node`` is capability-only BY CONTRACT — its own docstring says "On deny
        (kill switch / rate / risk)" and it passes no resources to ``authorize_call`` — so a
        resource-policy denial is NOT one of its gated causes and is NOT asserted on it.
        That is the contract, not a hole.
      * The ``keel_node`` equality is WEAKER than it looks: that dict carries no cause field
        today, so equality catches a future cause field that VARIES with the cause and does
        NOT catch one that is constant. Stated rather than implied — it is not the strong
        non-disclosure pin the test name suggests on its own.
      * This test has no positive control of its own; it inherits non-vacuity from
        ``test_the_audit_still_distinguishes_all_three_causes``, which drives the same three
        kernel factories. The ``tripwire_triggered`` / ``keel_blocked`` asserts do prove a
        real denial occurred in each case, but not that the three causes differed underneath.
    """
    class _Agent:
        name = "planner"

    guard_infos: list[dict] = []
    for k in (_policy_kernel(), _killed_kernel(), _rate_kernel()):
        guard = openai_agents_adapter.keel_guardrail(k, episode_id="ep")
        res = guard(agent=_Agent(), tool_input="secrets/api_key")
        assert res.tripwire_triggered is True
        guard_infos.append(res.output_info)
    assert guard_infos[0] == guard_infos[1] == guard_infos[2]
    assert "reason" in guard_infos[0]

    node_blocks: list[dict] = []
    for k in (_killed_kernel(), _rate_kernel()):
        node = langgraph_adapter.keel_node(k, "plan", lambda s: s)
        out = node({"episode_id": "ep"})
        assert isinstance(out, dict) and out.get("keel_blocked") is True
        node_blocks.append(out)
    assert node_blocks[0] == node_blocks[1]


# Exact authorize_call-denial constants from the E4 census (basename + text; NOT line numbers).
_EXPECTED_AUTH_CONSTANTS = frozenset({
    ("autogen_adapter.py", "kernel refused AutoGen tool call"),
    ("crewai_adapter.py", "kernel refused CrewAI tool call"),
    ("generic_adapter.py", "kernel refused generic tool call"),
    ("langgraph_adapter.py", "kernel refused node execution"),
    ("langgraph_adapter.py", "kernel refused tool invocation"),
    ("llamaindex_adapter.py", "kernel refused llamaindex tool"),
    ("llamaindex_adapter.py", "kernel refused llamaindex query"),
    ("mcp_adapter.py", "kernel refused MCP tool call"),
    ("openai_agents_adapter.py", "kernel refused function-tool call"),
    ("temporal_adapter.py", "kernel refused durable activity"),
})

_EXPECTED_OUT_OF_SCOPE = frozenset({
    ("mcp_adapter.py", "constant", "MCP tool definition changed since pinning (possible rug-pull)"),
    ("mcp_adapter.py", "dynamic", None),  # f"skill inspector denied: {self._reason}"
    ("tool_binding.py", "constant", "MCP tool manifest changed since token issuance (possible rug-pull)"),
})


def _is_keel_denied_call(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call):
        return False
    f = node.func
    if isinstance(f, ast.Name):
        return f.id == "KeelDenied"
    return isinstance(f, ast.Attribute) and f.attr == "KeelDenied"


def _is_none_compare(test: ast.AST) -> bool:
    return (
        isinstance(test, ast.Compare)
        and len(test.ops) == 1
        and isinstance(test.ops[0], ast.Is)
        and len(test.comparators) == 1
        and isinstance(test.comparators[0], ast.Constant)
        and test.comparators[0].value is None
    )


def _fn_calls_authorize(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    for stmt in fn.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if _stmt_has_authorize_shallow(stmt):
            return True
    return False


def _stmt_has_authorize_shallow(stmt: ast.AST) -> bool:
    """Walk stmt but do not enter nested function/class bodies."""
    stack = [stmt]
    while stack:
        n = stack.pop()
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if isinstance(n, ast.Call):
            f = n.func
            if isinstance(f, ast.Name) and f.id == "authorize_call":
                return True
            if isinstance(f, ast.Attribute) and f.attr == "authorize_call":
                return True
        for child in ast.iter_child_nodes(n):
            if not isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                stack.append(child)
    return False


def _raises_in_none_body(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> list[ast.Raise]:
    found: list[ast.Raise] = []

    def walk_body(body: list[ast.stmt], in_none: bool) -> None:
        for stmt in body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if isinstance(stmt, ast.If):
                nested_none = in_none or _is_none_compare(stmt.test)
                walk_body(stmt.body, nested_none)
                walk_body(stmt.orelse, in_none)
                continue
            if isinstance(stmt, ast.Raise) and in_none:
                found.append(stmt)
                continue
            # compound containers that can nest a raise without being an If
            for attr in ("body", "handlers", "finalbody", "orelse"):
                sub = getattr(stmt, attr, None)
                if isinstance(sub, list):
                    walk_body(sub, in_none)
            if isinstance(stmt, ast.Try):
                for h in stmt.handlers:
                    walk_body(h.body, in_none)

    walk_body(fn.body, False)
    return found


def test_every_authorize_call_denial_site_raises_with_a_constant():
    """Structural pin: authorize_call denial sites raise KeelDenied with a Constant reason.

    Collects every ``raise KeelDenied`` in ``keel/keel/integrations/``, classifies the second
    argument as CONSTANT vs DYNAMIC, and asserts the authorize_call-denial CONSTANT set is
    exactly the 10 sites of E4 (basename + constant text — NOT line numbers). Count pinned
    at 10 so adding a site fails until reviewed. The 3 out-of-scope sites of E4 are the
    known rug-pull / skill-inspector / manifest-hash raises.

    WHY THE EXACT TEXT IS PINNED, not merely "is it a Constant": requiring a Constant blocks
    only the RUNTIME-valued leaks (an f-string or variable carrying the cause). It does not
    block a CONSTANT that names the cause class — ``raise KeelDenied(name, "kernel refused:
    policy")`` is a perfectly good ``ast.Constant`` and still an oracle. Pinning the text
    closes that. The deliberate cost, which a verify leg was right to flag: an innocuous
    REWORDING also fails here and must update ``_EXPECTED_AUTH_CONSTANTS``. That is the
    intended tripwire — the reviewer re-confirms the new wording discloses nothing — but it
    means "rewording stays legal" is FALSE for this test, and the claim is corrected in
    ``test_caller_facing_denial_text_does_not_vary_with_cause`` rather than left standing.

    HONEST LIMITS (each verified against this function's own code, not assumed):

      * It matches a ``raise KeelDenied(...)`` whose reason is positional ``args[1]``, inside
        an ``x is None`` body, in a function that also calls ``authorize_call``. It checks
        the comparison is ``<something> is None`` — it does NOT verify that something is
        named ``token``.
      * A cause threaded via an f-string OR a bare variable is what it CATCHES (neither is
        an ``ast.Constant``).
      * Forms it cannot analyse FAIL LOUDLY rather than pass silently: a keyword
        ``reason=...`` form trips the ``len(args) >= 2`` assert, and a raise built
        indirectly (a variable holding the exception) changes ``len(all_sites)`` and trips
        the total-count assert. It pins the shape of the sites as written; it is not a
        theorem about every future site.
      * ``if not token:`` / ``if token == None:`` are NOT recognised as the None-test, so a
        site written that way would fall out of ``auth_constants`` — which trips the
        exact-set assert rather than passing unnoticed.
    """
    root = pathlib.Path(__file__).resolve().parents[1] / "keel" / "integrations"
    auth_constants: set[tuple[str, str]] = set()
    all_sites: list[tuple[str, str, str | None]] = []

    for path in sorted(root.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        # every raise KeelDenied in the module (for out-of-scope census)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Raise) or not _is_keel_denied_call(node.exc):
                continue
            assert isinstance(node.exc, ast.Call)
            assert len(node.exc.args) >= 2, f"{path.name}: KeelDenied needs (name, reason)"
            reason_node = node.exc.args[1]
            if isinstance(reason_node, ast.Constant) and isinstance(reason_node.value, str):
                all_sites.append((path.name, "constant", reason_node.value))
            else:
                all_sites.append((path.name, "dynamic", None))

        for fn in ast.walk(tree):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if not _fn_calls_authorize(fn):
                continue
            for raise_node in _raises_in_none_body(fn):
                if not _is_keel_denied_call(raise_node.exc):
                    continue
                assert isinstance(raise_node.exc, ast.Call)
                reason_node = raise_node.exc.args[1]
                assert isinstance(reason_node, ast.Constant) and isinstance(reason_node.value, str), (
                    f"{path.name}: authorize_call denial raise must use a string Constant reason"
                )
                auth_constants.add((path.name, reason_node.value))

    assert len(auth_constants) == 10, (
        f"expected 10 authorize_call-denial Constant sites, found {len(auth_constants)}: "
        f"{sorted(auth_constants)}"
    )
    assert auth_constants == _EXPECTED_AUTH_CONSTANTS

    # Everything that is NOT one of the 10 authorize_call-denial constants, as
    # (basename, kind, text|None). Pinned so an out-of-scope site cannot be silently
    # reclassified into (or out of) the boundary.
    leftover = frozenset(
        (name, kind, text)
        for name, kind, text in all_sites
        if (name, text) not in _EXPECTED_AUTH_CONSTANTS
    )
    assert leftover == _EXPECTED_OUT_OF_SCOPE, (
        f"out-of-scope KeelDenied sites drifted: {sorted(leftover)!r}"
    )
    assert len(all_sites) == 13, f"expected 13 raise KeelDenied sites, found {len(all_sites)}"
