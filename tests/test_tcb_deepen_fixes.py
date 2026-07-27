"""Regression tests for the TCB-deepen fixes: composition Attack 1 (_ScopedKernel) + F4 (corrupt load)."""

from __future__ import annotations

from keel.kernel import Kernel
from keel.kernel.audit import AuditChain
from keel.kernel.types import ExecutionContext
from keel.scheduler.scheduler import _ScopedKernel
from keel.workers.base import Capability


def _cap(scope="data/**"):
    k = Kernel()
    tok = k.authorize(ExecutionContext(episode_id="e", agent_id="a", scope=scope), quota=5)
    return k, Capability(_ScopedKernel(k, scope), tok, scope)


# --- Attack 1: a nested authorize may not escalate beyond the worker's scope -------------

def test_scoped_kernel_blocks_scope_escalation():
    k, cap = _cap("data/**")
    evil = cap._kernel.authorize(ExecutionContext(episode_id="e", agent_id="atk", scope="secret/x"))
    assert evil is None                                          # escalation denied
    denied = [r for r in k.audit.records() if r.action == "nested_authorize_denied"]
    assert denied and denied[-1].payload["requested"] == "secret/x"   # tamper-evident


def test_scoped_kernel_allows_in_scope_nested_authorize():
    k, cap = _cap("data/**")
    ok = cap._kernel.authorize(ExecutionContext(episode_id="e", agent_id="a", scope="data/sub"))
    assert ok is not None                                        # in-scope nested authorize is fine


def test_scoped_kernel_passthrough_spend_and_record():
    k, cap = _cap("data/**")
    assert cap.spend(1, action="x") is True                      # consume passes through the proxy
    cap.record("did_thing", {"k": "v"})
    assert any(r.action == "did_thing" for r in k.audit.records())  # record passes through
    assert k.verify()


# --- F4: a corrupt audit file loads to False, not an exception ---------------------------

def test_corrupt_jsonl_load_returns_false(tmp_path):
    p = tmp_path / "audit.jsonl"
    c = AuditChain(p)
    c.append("e", "A", "ok", {"i": 1})
    p.write_text(p.read_text(encoding="utf-8") + "{ this is not json\n", encoding="utf-8")
    assert AuditChain(p).load_and_verify() is False              # corrupt -> False, no exception


def test_truncated_record_load_returns_false(tmp_path):
    p = tmp_path / "audit.jsonl"
    c = AuditChain(p)
    c.append("e", "A", "ok", {"i": 1})
    p.write_text('{"episode_id": "e", "actor": "A"}\n', encoding="utf-8")  # missing required fields
    assert AuditChain(p).load_and_verify() is False


# --- F2: a worker may spend only its OWN granted token, not a foreign token_id ----------

def test_scoped_kernel_denies_foreign_token_consume():
    k = Kernel()
    mine = k.authorize(ExecutionContext(episode_id="epA", agent_id="me", scope="data/**"), quota=5)
    foreign = k.authorize(ExecutionContext(episode_id="epB", agent_id="other", scope="data/**"), quota=5)
    proxy = _ScopedKernel(k, "data/**", mine.token_id)
    # spending another episode/agent's token through my proxy is denied + audited
    assert proxy.consume(foreign, "data/**", 1) is False
    denied = [r for r in k.audit.records() if r.action == "foreign_token_consume_denied"]
    assert denied and denied[-1].payload["token_id"] == foreign.token_id
    assert k.tokens.remaining_quota(foreign.token_id) == 5     # foreign quota untouched
    # spending my OWN token still works
    assert proxy.consume(mine, "data/**", 1) is True
