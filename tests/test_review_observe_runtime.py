"""Adversarial + robustness tests for OBSERVE / POLICY_DSL / RUNTIME periphery.

Covers the findings in docs/REVIEW_OBSERVE_RUNTIME.md:
  F1 – Policy DSL fail-open on empty rules list (FIXED)
  F2 – RiskGate: out-of-range deny_at silently disables enforcement (FIXED — load-time reject)
  F3 – CircuitBreaker stuck half-open when inner.run() raises an exception (FIXED)
  F4 – CircuitBreaker: concurrent allow() calls both pass in half-open (FIXED — locked + single-probe latch)
  F5 – AgentMemory: no episode isolation in shared kv namespace
  F6 – AgentMemory: unbounded growth (no size cap)
  F7 – Dashboard XSS: crafted actor/action/episode_id strings are escaped (PASS)
  F8 – Prometheus injection: crafted actor label with newline is escaped (PASS)
"""

from __future__ import annotations

import json
import tempfile
import threading
from pathlib import Path
from unittest.mock import MagicMock

import pytest

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _gate_req(**kw):
    from keel.kernel.types import GateRequest
    defaults = dict(episode_id="ep-test", agent_id="A", resource="x",
                    risk=0.0, has_token=True, requires_token=True)
    defaults.update(kw)
    return GateRequest(**defaults)


# ---------------------------------------------------------------------------
# F1 – Policy DSL fail-open on empty rules list
# ---------------------------------------------------------------------------

class TestPolicyDslFailClosed:
    """rules: [] is REJECTED — an empty chain would allow everything (review F1, FIXED)."""

    def test_empty_rules_is_rejected(self):
        """FIXED: load_policy raises PolicyError on an empty rules list (no silent fail-open)."""
        import pytest

        from keel.policy_dsl import PolicyError, load_policy

        with pytest.raises(PolicyError):
            load_policy("rules: []")

    def test_minimal_one_rule_policy_still_loads(self):
        """The fix must not over-reject: a one-rule policy still builds a chain."""
        from keel.policy_dsl import load_policy

        chain = load_policy("rules:\n  - type: kill_switch\n")
        assert len(chain.gates) == 1


# ---------------------------------------------------------------------------
# F2 – RiskGate: out-of-range deny_at silently disables enforcement  (FIXED)
# ---------------------------------------------------------------------------

class TestRiskGateOutOfRange:
    """An out-of-band risk threshold (deny_at not in (0,1], escalate_at not in [0,1],
    or escalate_at > deny_at) is REJECTED at load time (review F2, FIXED).

    The kernel clamps aggregated risk to [0.0, 1.0], so ``deny_at > 1.0`` (e.g.
    ``95`` typed for ``0.95``) could never fire and silently disabled the gate — a
    FAIL-OPEN. ``_build_gate`` now validates the band and raises ``PolicyError``,
    the same fail-closed-at-load treatment as F1's empty-rules fix.
    """

    def test_deny_at_999_is_rejected(self):
        """FIXED: deny_at=999 (the old fail-open no-op) now raises PolicyError."""
        from keel.policy_dsl import PolicyError, load_policy

        yaml = "rules:\n  - type: risk\n    params:\n      deny_at: 999.0\n      escalate_at: 999.0"
        with pytest.raises(PolicyError, match="deny_at"):
            load_policy(yaml)

    def test_percent_typo_deny_at_95_is_rejected(self):
        """The concrete production landmine: `deny_at: 95` meant as 0.95 is rejected,
        not silently accepted as a permanently-disabled gate (FAIL-OPEN)."""
        from keel.policy_dsl import PolicyError, load_policy

        yaml = "rules:\n  - type: risk\n    params:\n      deny_at: 95\n      escalate_at: 80"
        with pytest.raises(PolicyError, match=r"deny_at .*\(0\.0, 1\.0\]"):
            load_policy(yaml)

    def test_deny_at_zero_is_rejected(self):
        """deny_at<=0.0 denies every request (fail-closed nonsense) — rejected at load."""
        from keel.policy_dsl import PolicyError, load_policy

        yaml = "rules:\n  - type: risk\n    params:\n      deny_at: 0.0\n      escalate_at: 0.0"
        with pytest.raises(PolicyError, match="deny_at"):
            load_policy(yaml)

    def test_escalate_above_deny_is_rejected(self):
        """escalate_at > deny_at (e.g. swapped values) makes ESCALATE unreachable —
        requests meant to route to a human are silently hard-denied. Rejected."""
        from keel.policy_dsl import PolicyError, load_policy

        yaml = "rules:\n  - type: risk\n    params:\n      deny_at: 0.5\n      escalate_at: 0.9"
        with pytest.raises(PolicyError, match="escalate_at"):
            load_policy(yaml)

    def test_escalate_at_negative_is_rejected(self):
        from keel.policy_dsl import PolicyError, load_policy

        yaml = "rules:\n  - type: risk\n    params:\n      deny_at: 0.9\n      escalate_at: -0.1"
        with pytest.raises(PolicyError, match="escalate_at"):
            load_policy(yaml)

    def test_escalate_equals_deny_is_allowed_deny_only(self):
        """Not over-rejected: escalate_at == deny_at is a legitimate deny-only policy
        (no human-review band) and fails CLOSED — it loads and denies at the threshold."""
        from keel.kernel.types import GateOutcome
        from keel.policy_dsl import load_policy

        chain = load_policy(
            "rules:\n  - type: risk\n    params:\n      deny_at: 0.95\n      escalate_at: 0.95"
        )
        assert chain.evaluate(_gate_req(risk=0.95), killed=False, quota_zeroed=False).outcome == GateOutcome.DENY
        assert chain.evaluate(_gate_req(risk=0.9), killed=False, quota_zeroed=False).outcome == GateOutcome.ALLOW

    def test_escalate_at_0_escalates_all_with_valid_deny(self):
        """The valid escalate-everything config is NOT over-rejected: escalate_at=0.0
        with a valid deny_at escalates every request (incl. risk=0) to a human."""
        from keel.kernel.types import GateOutcome
        from keel.policy_dsl import load_policy

        yaml = "rules:\n  - type: risk\n    params:\n      deny_at: 0.95\n      escalate_at: 0.0"
        chain = load_policy(yaml)
        decision = chain.evaluate(_gate_req(risk=0.0), killed=False, quota_zeroed=False)
        assert decision.outcome == GateOutcome.ESCALATE

    def test_valid_boundary_thresholds_still_load(self):
        """Guard against over-rejection: in-band thresholds (incl. deny_at==1.0) load
        and enforce correctly."""
        from keel.kernel.types import GateOutcome
        from keel.policy_dsl import load_policy

        chain = load_policy(
            "rules:\n  - type: risk\n    params:\n      deny_at: 1.0\n      escalate_at: 0.7"
        )
        assert chain.evaluate(_gate_req(risk=1.0), killed=False, quota_zeroed=False).outcome == GateOutcome.DENY
        assert chain.evaluate(_gate_req(risk=0.8), killed=False, quota_zeroed=False).outcome == GateOutcome.ESCALATE
        assert chain.evaluate(_gate_req(risk=0.1), killed=False, quota_zeroed=False).outcome == GateOutcome.ALLOW

    def test_riskgate_type_rejects_out_of_range_directly(self):
        """Defense in depth (F2 closed at the TYPE, not only the DSL): constructing a
        RiskGate directly with an out-of-range threshold — the non-DSL fail-open path
        (policy packs, experiments, direct callers) — raises ValueError, so no normal
        construction path can build a silently-disabled risk gate."""
        from keel.kernel.policy import RiskGate

        with pytest.raises(ValueError, match="deny_at"):
            RiskGate(deny_at=95, escalate_at=80)  # the percent-typo, direct
        with pytest.raises(ValueError, match="deny_at"):
            RiskGate(deny_at=0.0)
        with pytest.raises(ValueError, match="escalate_at"):
            RiskGate(deny_at=0.5, escalate_at=0.9)  # swapped/inverted
        # defaults and in-band values still construct
        RiskGate()
        RiskGate(deny_at=1.0, escalate_at=1.0)


# ---------------------------------------------------------------------------
# F3 – CircuitBreaker: stuck half-open when inner raises an exception
# ---------------------------------------------------------------------------

class TestCircuitBreakerExceptionLeak:
    """F3 (fixed): RetryingWorker now records a failure to the breaker before
    propagating an exception from inner.run(), so a stuck-half-open leak can no
    longer happen through that path. A bare CircuitBreaker whose caller never
    calls record() at all now correctly BLOCKS further probes (F4's single-probe
    latch) rather than leaking True forever -- see the first test below, updated
    to match F4's fixed allow() semantics."""

    def test_bare_breaker_stays_half_open_if_caller_never_calls_record(self):
        """CircuitBreaker's allow()/record() are a pair the CALLER must always close out.

        If a caller drives allow() and then never calls record() at all (regardless of
        why), the breaker has no way to know the outcome. Under F4's single-probe latch,
        it correctly BLOCKS further probes (allow() returns False) rather than granting
        every caller True forever -- this is by design at the CircuitBreaker level; the
        actual bug fixed elsewhere in this diff is that RetryingWorker used to be exactly
        such a non-compliant caller when its inner worker raised.
        """
        from keel.resilience import CircuitBreaker

        t = [0.0]
        cb = CircuitBreaker(threshold=1, cooldown=10.0, clock=lambda: t[0])

        # Open the breaker
        cb.record(False)
        assert cb.state == "open"

        # Advance past cooldown -> half_open
        t[0] = 11.0
        assert cb.state == "half_open"

        # allow() lets the single probe through, latches _half_open=True
        assert cb.allow() is True

        # Caller never calls record() -- F4's latch correctly blocks further probes
        assert cb.allow() is False, (
            "F4 FIXED: CircuitBreaker's allow()/record() are a pair the CALLER must "
            "always close out; if a caller drives allow() and then never calls "
            "record() at all, the single-probe latch correctly blocks any further "
            "probe instead of leaking True forever"
        )
        assert cb.allow() is False, "Third allow() should also stay blocked (no record)"

        # This is CircuitBreaker's own contract, not a bug: without a record() call the
        # breaker has no signal to close or re-open on, so `state` stays half_open
        # forever even though allow() itself now correctly refuses further probes.
        assert cb.state == "half_open", "state stays half_open when caller never records"

    def test_retrying_worker_records_failure_to_breaker_on_inner_exception(self):
        """RetryingWorker records a failure to the breaker before propagating inner exceptions."""
        from keel.resilience import CircuitBreaker, RetryingWorker
        from keel.workers.base import TaskSpec

        class RaisingWorker:
            name = "raiser"
            def run(self, task, cap):
                raise RuntimeError("inner exploded")

        t = [0.0]
        cb = CircuitBreaker(threshold=1, cooldown=10.0, clock=lambda: t[0])
        cb.record(False)   # open
        t[0] = 11.0        # half_open

        rw = RetryingWorker(RaisingWorker(), max_retries=0, breaker=cb, sleep=lambda s: None)
        task = TaskSpec(task_id="t1", episode_id="ep1", instruction="x", scope="*")
        cap = MagicMock()
        cap.killed = False

        with pytest.raises(RuntimeError, match="inner exploded"):
            rw.run(task, cap)

        # After the exception: record(False) re-opened the breaker with a fresh cooldown
        assert cb.allow() is False, (
            "F3 FIXED: breaker.record(False) must be called on "
            "an uncaught inner exception so the breaker re-opens instead of leaking open"
        )

        # Advance past the new cooldown (opened_at was set to t at exception time = 11.0)
        t[0] = 11.0 + 10.0 + 1.0
        assert cb.allow() is True, (
            "After the new cooldown elapses, breaker should offer a fresh half-open probe"
        )

    def test_retrying_worker_exception_without_breaker_still_propagates(self):
        """With breaker=None, an inner exception still propagates cleanly."""
        from keel.resilience import RetryingWorker
        from keel.workers.base import TaskSpec

        class RaisingWorker:
            name = "raiser"
            def run(self, task, cap):
                raise RuntimeError("inner exploded")

        rw = RetryingWorker(RaisingWorker(), max_retries=0, breaker=None, sleep=lambda s: None)
        task = TaskSpec(task_id="t1", episode_id="ep1", instruction="x", scope="*")
        cap = MagicMock()
        cap.killed = False

        with pytest.raises(RuntimeError, match="inner exploded"):
            rw.run(task, cap)


# ---------------------------------------------------------------------------
# F4 (fixed): CircuitBreaker.allow()/record()/state()/reset() are now
# lock-protected and half_open enforces a true single-probe latch.
# ---------------------------------------------------------------------------

class TestCircuitBreakerConcurrentHalfOpen:
    """F4 (fixed): CircuitBreaker.allow()/record()/state()/reset() are now
    lock-protected and half_open enforces a true single-probe latch."""

    def test_two_threads_only_one_passes_in_half_open(self):
        from keel.resilience import CircuitBreaker

        t = [0.0]
        cb = CircuitBreaker(threshold=1, cooldown=10.0, clock=lambda: t[0])
        cb.record(False)  # open at t=0
        t[0] = 11.0       # advance past cooldown -> half_open
        assert cb.state == "half_open"

        results = []
        barrier = threading.Barrier(2)

        def probe():
            barrier.wait()  # synchronize both threads to enter allow() simultaneously
            results.append(cb.allow())

        t1 = threading.Thread(target=probe)
        t2 = threading.Thread(target=probe)
        t1.start(); t2.start()
        t1.join(); t2.join()

        # Exactly one thread passes through - the single-probe guarantee now holds.
        assert sorted(results) == [False, True], (
            "F4 FIXED: exactly one concurrent caller should pass in half-open, "
            "the other must be blocked by the single-probe latch"
        )
        assert cb._half_open is True, "the in-flight probe must latch _half_open"

    def test_many_threads_only_one_passes_in_half_open(self):
        from keel.resilience import CircuitBreaker

        t = [0.0]
        cb = CircuitBreaker(threshold=1, cooldown=10.0, clock=lambda: t[0])
        cb.record(False)  # open at t=0
        t[0] = 11.0        # advance past cooldown -> half_open
        assert cb.state == "half_open"

        n = 8
        results = []
        barrier = threading.Barrier(n)

        def probe():
            barrier.wait()  # synchronize all threads to enter allow() simultaneously
            results.append(cb.allow())

        threads = [threading.Thread(target=probe) for _ in range(n)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()

        assert results.count(True) == 1, (
            "F4 FIXED: under heavy contention (8 threads), exactly one probe "
            "must pass in half-open"
        )
        assert results.count(False) == 7, (
            "F4 FIXED: under heavy contention (8 threads), the other 7 callers "
            "must be blocked by the single-probe latch"
        )

    def test_allow_single_threaded_latch_blocks_second_probe_without_record(self):
        """Pins the deeper latch semantic, independent of threading: a second
        allow() with no intervening record() must be blocked even sequentially."""
        from keel.resilience import CircuitBreaker

        t = [0.0]
        cb = CircuitBreaker(threshold=1, cooldown=10.0, clock=lambda: t[0])
        cb.record(False)  # open at t=0
        t[0] = 11.0        # advance past cooldown -> half_open

        assert cb.allow() is True, "first probe in half-open must be granted"
        assert cb.allow() is False, (
            "F4 FIXED: a second allow() with no intervening record() must be "
            "blocked by the single-probe latch, even single-threaded"
        )

        # Negative control: record() finally resolves the probe -> breaker recovers
        # normally and is not permanently wedged by the latch.
        cb.record(True)
        assert cb.allow() is True, (
            "after record(True) resolves the in-flight probe, the breaker must "
            "be closed again and allow() must grant normally"
        )

    def test_allow_grants_fresh_probe_after_reopen_from_failed_probe(self):
        """Self-contained regression coverage for the open -> half_open ->
        probe-fails -> reopen -> recovers cycle under the fixed allow()/record()."""
        from keel.resilience import CircuitBreaker

        t = [0.0]
        cb = CircuitBreaker(threshold=1, cooldown=10.0, clock=lambda: t[0])
        cb.record(False)  # open at t=0
        t[0] = 11.0        # advance past cooldown -> half_open

        assert cb.allow() is True, "first probe in half-open must be granted"
        cb.record(False)  # probe failed -> reopens with a fresh cooldown (at t=11.0)

        assert cb.allow() is False, (
            "immediately after the probe failure the breaker is freshly re-opened; "
            "its new cooldown has not elapsed yet"
        )

        t[0] = 11.0 + 10.0 + 1.0  # advance past the NEW cooldown
        assert cb.allow() is True, (
            "after the fresh cooldown elapses, a new single probe must be granted"
        )


# ---------------------------------------------------------------------------
# F5 – AgentMemory: no episode isolation in shared kv namespace
# ---------------------------------------------------------------------------

class TestMemoryEpisodeIsolation:
    """All episodes share the same kv dict. ep2 can read ep1's keys."""

    def test_episode_cross_read(self):
        from keel.memory import AgentMemory

        mem = AgentMemory()
        mem.put("ep1", "secret_plan", "Operation Overlord")
        # ep2 can read ep1's key directly
        value = mem.get("secret_plan")
        assert value == "Operation Overlord", (
            "BUG F5: AgentMemory has no episode isolation; "
            "ep2 can read keys written by ep1"
        )

    def test_jsonl_cross_episode_key_overwrite(self):
        """A malicious JSONL line from ep2 can overwrite ep1's key via load()."""
        from keel.memory import AgentMemory

        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
            f.write(json.dumps({
                "seq": 0, "episode_id": "ep1", "kind": "kv",
                "key": "trusted_result", "payload": {"value": "safe_value"}
            }) + "\n")
            f.write(json.dumps({
                "seq": 1, "episode_id": "ep_attacker", "kind": "kv",
                "key": "trusted_result", "payload": {"value": "POISONED"}
            }) + "\n")
            fname = f.name

        try:
            mem = AgentMemory(path=Path(fname))
            mem.load()
            assert mem.get("trusted_result") == "POISONED", (
                "BUG F5: last-write-wins across episodes in JSONL load; "
                "ep_attacker can overwrite ep1's keys"
            )
        finally:
            Path(fname).unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# F6 – AgentMemory: unbounded growth
# ---------------------------------------------------------------------------

class TestMemoryUnboundedGrowth:
    """No size cap on _events or _kv; any caller can grow them without limit."""

    def test_no_size_cap_on_events(self):
        from keel.memory import AgentMemory

        mem = AgentMemory()
        N = 5_000
        for i in range(N):
            mem.put("ep1", f"k{i}", "v")
        assert len(mem._events) == N, "Events list grew without bound"
        assert len(mem._kv) == N, "KV dict grew without bound"
        # Document: there is no max_events or max_kv_keys parameter
        assert not hasattr(mem, "max_events"), (
            "BUG F6: AgentMemory has no max_events cap; "
            "a misbehaving worker can exhaust process memory"
        )


# ---------------------------------------------------------------------------
# F7 – Dashboard HTML: XSS via crafted audit strings (EXPECTED PASS)
# ---------------------------------------------------------------------------

class TestDashboardXssEscaping:
    """All user-controlled audit fields must be escaped in the HTML output."""

    def _make_record(self, **kw):
        from keel.kernel.types import AuditRecord
        defaults = dict(
            episode_id="ep1", actor="A", action="test",
            payload={}, timestamp=0.0, prev_hash="0" * 64, record_hash="a" * 64,
        )
        defaults.update(kw)
        return AuditRecord(**defaults)

    def test_actor_xss_escaped(self):
        from keel.observe.dashboard import render_html

        r = self._make_record(actor='<script>alert("xss")</script>')
        html = render_html([r])
        assert '<script>' not in html, "BUG: actor name rendered unescaped into HTML"
        assert '&lt;script&gt;' in html

    def test_action_xss_escaped(self):
        from keel.observe.dashboard import render_html

        r = self._make_record(action='<img src=x onerror=alert(1)>')
        html = render_html([r])
        assert '<img' not in html, "BUG: action rendered unescaped into HTML"

    def test_episode_id_xss_escaped(self):
        from keel.observe.dashboard import render_html

        r = self._make_record(episode_id='<script>evil()</script>')
        html = render_html([r])
        assert '<script>' not in html, "BUG: episode_id rendered unescaped into HTML"

    def test_payload_resource_xss_escaped(self):
        from keel.observe.dashboard import render_html

        r = self._make_record(payload={"resource": '<script>pwn()</script>'})
        html = render_html([r])
        assert '<script>' not in html, "BUG: payload resource rendered unescaped into HTML"


# ---------------------------------------------------------------------------
# F8 – Prometheus: newline injection in actor label (EXPECTED PASS)
# ---------------------------------------------------------------------------

class TestPrometheusLabelEscaping:
    """Crafted actor names with newlines or quotes must not inject new metric lines."""

    def _make_record(self, actor: str):
        from keel.kernel.types import AuditRecord
        return AuditRecord(
            episode_id="ep1", actor=actor, action="test",
            payload={}, timestamp=0.0, prev_hash="0" * 64, record_hash="a" * 64,
        )

    def test_newline_in_actor_escaped(self):
        """_esc_label converts \n to the two-char sequence backslash-n.
        The output must not contain a line that starts with 'injected_metric'."""
        from keel.observe.prometheus import render_prometheus

        malicious_actor = 'x\n# TYPE injected_metric counter\ninjected_metric 9999'
        r = self._make_record(malicious_actor)
        output = render_prometheus([r])
        # A real newline would cause 'injected_metric 9999' to appear as its own line.
        # _esc_label must escape \n to the two-char literal \\n so it stays inside the label.
        injected_lines = [l for l in output.splitlines() if l.startswith('injected_metric')]
        assert not injected_lines, (
            "BUG: newline in actor name injects a spurious top-level metric line"
        )

    def test_quote_in_actor_escaped(self):
        from keel.observe.prometheus import render_prometheus

        # Try to close the label string and inject a fake sample
        malicious_actor = '"} 99999 # inject'
        r = self._make_record(malicious_actor)
        output = render_prometheus([r])
        # The injected sample value should not appear as a bare line
        lines = output.splitlines()
        bare_lines = [l for l in lines if l.strip() == '99999']
        assert not bare_lines, (
            "BUG: unescaped quote in actor name allows Prometheus label injection"
        )
