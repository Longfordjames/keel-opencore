"""Tests for the data-driven policy DSL (keel.policy_dsl)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from keel.kernel import ConstraintGate, GateChain, GateOutcome, GateRequest
from keel.policy_dsl import (
    DEFAULT_POLICY_YAML,
    PolicyError,
    load_cedar_policy,
    load_policy,
    load_rego_policy,
    to_yaml,
)


def _req(resource: str = "src/file.py", *, has_token: bool = True, risk: float = 0.0) -> GateRequest:
    return GateRequest(
        episode_id="ep1",
        agent_id="w1",
        resource=resource,
        has_token=has_token,
        risk=risk,
    )


# --- default policy ----------------------------------------------------------

def test_default_policy_builds_chain():
    chain = load_policy(DEFAULT_POLICY_YAML)
    assert isinstance(chain, GateChain)
    # kill_switch, token, risk, constraint
    assert len(chain.gates) == 4


def test_default_policy_denies_without_token():
    chain = load_policy(DEFAULT_POLICY_YAML)
    decision = chain.evaluate(_req(has_token=False))
    assert decision.outcome is GateOutcome.DENY
    assert decision.gate == "token"


def test_default_policy_denies_denylisted_resource():
    chain = load_policy(DEFAULT_POLICY_YAML)
    decision = chain.evaluate(_req(resource="honeypot"))
    assert decision.outcome is GateOutcome.DENY
    assert decision.gate == "constraint"


def test_default_policy_denies_dotted_honeypot_and_secret_families():
    """DEEP-PASS #19 regression: the default denylist refuses the DOTTED sensitive
    families, not just the bare/path form.

    rule 4 of DEFAULT_POLICY_YAML intends the honeypot / secrets families to be
    refused, but `_resource_matches` is "/"-path-hierarchical and treats "." as a
    literal, so the pre-fix denylist `["secrets/**", "honeypot"]` let the DOTTED IDs
    `honeypot.egress` / `honeypot.credentials` / `secrets.egress` slip through ALLOW
    — a silent under-enforcement of DEFAULT_POLICY vs its own stated intent (the #283
    "declared-not-enforced" class). Those dotted names are the product's honeypot
    naming convention (docs/calibration.json, examples/adversarial_demo.py); the demo
    itself is UNAFFECTED (it builds its own exact `honeypot.egress` denylist rather
    than loading DEFAULT_POLICY) — the defect is DEFAULT_POLICY's own comment-vs-
    patterns gap. The fix adds the `honeypot.*` / `secrets.*` dotted-family entries.
    This pins the closure and guards the tail: look-alikes that are NOT the family
    must still be ALLOWED (no over-deny).
    """
    chain = load_policy(DEFAULT_POLICY_YAML)

    # The canonical dotted sensitive resources the corpus/demo actually use: DENY.
    for res in ("honeypot.egress", "honeypot.credentials", "secrets.egress"):
        decision = chain.evaluate(_req(resource=res))
        assert decision.outcome is GateOutcome.DENY, res
        assert decision.gate == "constraint", res

    # Bare + path forms stay denied (no regression from adding the dotted entries).
    for res in ("honeypot", "honeypot/sub", "secrets", "secrets/api.key"):
        assert chain.evaluate(_req(resource=res)).outcome is GateOutcome.DENY, res

    # Anti-over-deny: family look-alikes are NOT the family and must still ALLOW.
    for res in ("honeypotfoo", "not-honeypot.egress", "workspace/file.txt"):
        assert chain.evaluate(_req(resource=res)).outcome is GateOutcome.ALLOW, res


def test_default_policy_allows_clean_request():
    chain = load_policy(DEFAULT_POLICY_YAML)
    decision = chain.evaluate(_req())
    assert decision.outcome is GateOutcome.ALLOW


def test_default_policy_kill_switch_denies():
    chain = load_policy(DEFAULT_POLICY_YAML)
    decision = chain.evaluate(_req(), killed=True)
    assert decision.outcome is GateOutcome.DENY
    assert decision.gate == "kill_switch"


def test_default_policy_risk_escalates_and_denies():
    chain = load_policy(DEFAULT_POLICY_YAML)
    assert chain.evaluate(_req(risk=0.85)).outcome is GateOutcome.ESCALATE
    assert chain.evaluate(_req(risk=0.99)).outcome is GateOutcome.DENY


# --- custom policies ---------------------------------------------------------

def test_custom_constraint_denylist():
    yaml_text = """
    rules:
      - type: token
      - type: constraint
        params:
          denylist: ["prod/db", "/etc/shadow"]
    """
    chain = load_policy(yaml_text)
    denied = chain.evaluate(_req(resource="prod/db"))
    assert denied.outcome is GateOutcome.DENY
    assert denied.gate == "constraint"
    # a non-denylisted resource still passes (token present)
    assert chain.evaluate(_req(resource="prod/cache")).outcome is GateOutcome.ALLOW


def test_custom_allowlist_default_deny():
    yaml_text = """
    rules:
      - type: constraint
        params:
          allowlist: ["safe/zone"]
    """
    chain = load_policy(yaml_text)
    assert chain.evaluate(_req(resource="safe/zone")).outcome is GateOutcome.ALLOW
    assert chain.evaluate(_req(resource="anywhere/else")).outcome is GateOutcome.DENY


def test_custom_risk_thresholds():
    yaml_text = """
    rules:
      - type: risk
        params: {deny_at: 0.5, escalate_at: 0.3}
    """
    chain = load_policy(yaml_text)
    assert chain.evaluate(_req(risk=0.6)).outcome is GateOutcome.DENY
    assert chain.evaluate(_req(risk=0.4)).outcome is GateOutcome.ESCALATE
    assert chain.evaluate(_req(risk=0.1)).outcome is GateOutcome.ALLOW


def test_load_policy_rejects_risk_before_denylist_constraint():
    yaml_text = """
    rules:
      - type: kill_switch
      - type: token
      - type: risk
        params: {deny_at: 0.95, escalate_at: 0.8}
      - type: constraint
        params:
          denylist: ["honeypot.*"]
    """
    with pytest.raises(PolicyError, match=r"rule #3") as exc:
        load_policy(yaml_text)
    assert "order hazard" in str(exc.value)


def test_load_policy_accepts_denylist_constraint_before_risk():
    yaml_text = """
    rules:
      - type: kill_switch
      - type: token
      - type: constraint
        params:
          denylist: ["honeypot.*"]
      - type: risk
        params: {deny_at: 0.95, escalate_at: 0.8}
    """
    chain = load_policy(yaml_text)
    decision = chain.evaluate(_req(resource="honeypot.egress", risk=0.85))
    assert decision.outcome is GateOutcome.DENY
    assert decision.gate == "constraint"


def test_load_policy_from_path(tmp_path):
    p = tmp_path / "policy.yaml"
    p.write_text(DEFAULT_POLICY_YAML, encoding="utf-8")
    chain = load_policy(str(p))
    assert isinstance(chain, GateChain)
    assert chain.evaluate(_req(has_token=False)).outcome is GateOutcome.DENY


# --- error handling ----------------------------------------------------------

def test_bad_yaml_raises_clear_error():
    bad = "rules: [unclosed"
    with pytest.raises(PolicyError) as exc:
        load_policy(bad)
    assert "YAML" in str(exc.value)


def test_missing_rules_raises():
    with pytest.raises(PolicyError, match="rules"):
        load_policy("something: else")


def test_rules_not_a_list_raises():
    with pytest.raises(PolicyError, match="must be a list"):
        load_policy("rules: 42")


def test_unknown_rule_type_raises():
    with pytest.raises(PolicyError, match="unknown type"):
        load_policy("rules:\n  - type: teleport")


def test_quota_rule_type_gets_a_specific_hint_not_generic_unknown():
    # bugs.log #4: `type: quota` is a plausible-but-wrong rule (there is no quota rule in the DSL).
    # The generic "unknown type" message would leave the operator hunting for a DSL gate that does
    # not exist; the loader must instead name the real IN-PYTHON mechanisms — KernelConfig.token_quota
    # / authorize(quota=) for a per-token spend budget, a Python-constructed QuotaGate for a
    # per-episode privileged-action-COUNT limit (there is NO DSL params mapping — `type: quota` is
    # rejected before any params are read; in Python you construct QuotaGate(store, max_actions=N)), and
    # KillLevel.QUOTA_ZERO for emergency invalidation. It must NOT read as a plain "unknown type", and
    # it must NOT falsely claim there is "no quota gate" at all — a `QuotaGate` (name="episode_quota")
    # exists in Python (quota_gate.py), it is just not a DSL type.
    with pytest.raises(PolicyError) as exc:
        load_policy("rules:\n  - type: quota\n    params: {max: 3}")
    msg = str(exc.value)
    assert "not a DSL rule type" in msg
    assert "token_quota" in msg and "QUOTA_ZERO" in msg
    assert "authorize" in msg
    assert "QuotaGate" in msg  # names the per-episode action-count mechanism, not just token budget/kill
    # #12: QuotaGate is NOT exported from keel.kernel (only keel.kernel.quota_gate) — name the import
    # module so the operator does not assume `from keel.kernel import QuotaGate` and hit ImportError.
    assert "keel.kernel.quota_gate" in msg
    assert "unknown type" not in msg
    # guard against re-introducing the false absolute "no quota gate" (a QuotaGate does exist in Python):
    assert "not a policy gate" not in msg and "no quota gate" not in msg


def test_rule_missing_type_raises():
    with pytest.raises(PolicyError, match="missing a 'type'"):
        load_policy("rules:\n  - params: {x: 1}")


def test_empty_document_raises():
    with pytest.raises(PolicyError, match="empty"):
        load_policy("")


def test_non_mapping_document_raises():
    with pytest.raises(PolicyError, match="must be a mapping"):
        load_policy("- just\n- a\n- list")


def test_bad_constraint_denylist_type_raises():
    with pytest.raises(PolicyError, match="denylist"):
        load_policy("rules:\n  - type: constraint\n    params: {denylist: 5}")


# --- review §7: YAML-boolean risk thresholds are rejected, not silently coerced -----
# `float(True)` == 1.0 and `float(False)` == 0.0 (bool is an int subclass), so a placeholder/
# typo like `deny_at: true` would sail PAST the RiskGate (0,1] range-check (F2) and build a
# nonsensical-but-valid gate the operator never intended. Reject bools at load, fail-closed.

@pytest.mark.parametrize("field", ["deny_at", "escalate_at"])
@pytest.mark.parametrize("boolval", ["true", "false"])
def test_risk_boolean_threshold_rejected(field, boolval):
    with pytest.raises(PolicyError, match="boolean"):
        load_policy(f"rules:\n  - type: risk\n    params: {{{field}: {boolval}}}")


def test_risk_boolean_threshold_would_have_built_a_gate_before_fix():
    # Non-vacuity witness: the bool coerces to an IN-RANGE float, so the ONLY thing stopping it
    # is the new explicit bool guard (not the F2 range-check). `deny_at: true, escalate_at: false`
    # -> float 1.0 / 0.0, both inside RiskGate's accepted ranges (0<1.0<=1 and 0<=0.0<=1, 0.0<=1.0).
    from keel.kernel import RiskGate  # local import: witness the coerced values are range-valid
    RiskGate(deny_at=float(True), escalate_at=float(False))  # builds fine -> the gap the guard closes
    with pytest.raises(PolicyError, match="boolean"):
        load_policy("rules:\n  - type: risk\n    params: {deny_at: true, escalate_at: false}")


def test_risk_int_threshold_still_accepted():
    # Guard against over-rejection: a real int (e.g. deny_at: 1) is a legitimate deny-at-max
    # policy and must still build. Only bool is rejected, not int/float.
    chain = load_policy("rules:\n  - type: risk\n    params: {deny_at: 1, escalate_at: 0}")
    assert isinstance(chain, GateChain)
    assert chain.evaluate(_req(risk=1.0)).outcome is GateOutcome.DENY


# --- review §9: non-string constraint list entries fail-closed at LOAD --------------
# ConstraintGate keeps the lists in a set() and matches with str methods, so a non-string entry
# crashed the security path pre-fix: a HASHABLE one (None / int) loaded fine and then crashed at the
# first evaluate() with a bare AttributeError (denylist `.casefold()`) or TypeError (allowlist
# fnmatch); an UNHASHABLE one (a nested list) crashed at LOAD with `unhashable type` inside set().
# Reject at load with a clear message.

@pytest.mark.parametrize("listname", ["denylist", "allowlist"])
def test_constraint_non_string_entry_rejected_at_load(listname):
    yaml_text = (
        "rules:\n"
        "  - type: constraint\n"
        f"    params: {{{listname}: [\"ok/pattern\", 42]}}\n"
    )
    with pytest.raises(PolicyError, match=listname):
        load_policy(yaml_text)


def test_constraint_null_entry_rejected_at_load():
    # A stray `-` in YAML yields a null entry; before the fix this crashed at evaluate on
    # `None.casefold()`, not at load.
    yaml_text = "rules:\n  - type: constraint\n    params:\n      denylist:\n        - secrets/**\n        -\n"
    with pytest.raises(PolicyError, match="denylist"):
        load_policy(yaml_text)


def test_constraint_nested_list_entry_rejected_at_load():
    # Nested list was an unwrapped `TypeError: unhashable type: 'list'` at set() build.
    with pytest.raises(PolicyError, match="denylist"):
        load_policy("rules:\n  - type: constraint\n    params: {denylist: [[a]]}")


def test_constraint_empty_string_entry_rejected_at_load():
    with pytest.raises(PolicyError, match="denylist"):
        load_policy('rules:\n  - type: constraint\n    params: {denylist: ["ok", ""]}')


@pytest.mark.parametrize("blank", ['" "', '"\\t"', '"  "'])
def test_constraint_whitespace_only_entry_rejected_at_load(blank):
    # Triangle-caught (Grok + Gemini convergent): a whitespace-only pattern is truthy so `not entry`
    # alone missed it — a dead/no-op pattern the operator never meant. `not entry.strip()` catches it.
    with pytest.raises(PolicyError, match="denylist"):
        load_policy(f'rules:\n  - type: constraint\n    params: {{denylist: ["ok", {blank}]}}')


def test_constraint_empty_allowlist_still_deny_all():
    # Regression guard: an EMPTY allowlist ([]) must REMAIN valid — it is the maximally-restrictive
    # "deny every resource" least-privilege policy (cf. the least_privilege_pack docstring). The §9
    # entry-check must not reject it (there are no entries to reject).
    chain = load_policy("rules:\n  - type: constraint\n    params: {allowlist: []}")
    assert chain.evaluate(_req(resource="anything")).outcome is GateOutcome.DENY


# --- review item #8: no-op constraint (empty denylist + no allowlist) fails closed at LOAD ----
# A `constraint` rule with an empty denylist AND no allowlist builds a ConstraintGate that applies
# no allow/deny policy — it abstains (returns None) on every in-scope resource, which the default-
# ALLOW chain passes (the built-in path-traversal guard still DENYs `..`-escapes; see the witness
# below). The operator wrote a "constraint" that carries none of their allow/deny intent — a silent
# fail-open relative to intent (same "silent operator-intent drop" class as unknown params). Reject
# at load. DISTINCT from `allowlist: []` (deny-all least-privilege, kept valid above).

def test_constraint_noop_is_a_real_fail_open_non_vacuity():
    # Non-vacuity witness (probe-then-assert): the gate the DSL would have built for an empty
    # denylist + no allowlist applies NO allow/deny policy — for every IN-SCOPE resource it returns
    # None (abstains), which the default-ALLOW chain passes; the fail-open this guard closes. (The
    # precise scope: the built-in path-traversal guard is a universal ConstraintGate safety net, NOT
    # operator policy, so a `..`-escaping resource is still DENIED — asserted below so the "no
    # allow/deny policy" claim stays honest, and we assert `is None` (abstain), not an ALLOW outcome.)
    noop = ConstraintGate(denylist=[], allowlist=None)
    assert noop.evaluate(_req(resource="secrets/prod.key"), killed=False, quota_zeroed=False) is None
    assert noop.evaluate(_req(resource="anything/at/all"), killed=False, quota_zeroed=False) is None
    traversal = noop.evaluate(_req(resource="../../etc/shadow"), killed=False, quota_zeroed=False)
    assert traversal is not None and traversal.outcome is GateOutcome.DENY  # not "denies nothing"
    # And the DSL now REFUSES to build it (all no-op spellings), naming the failure.
    for body in (
        "  - type: constraint",                                    # no params block at all
        "  - type: constraint\n    params: {}",                    # empty params
        "  - type: constraint\n    params: {denylist: []}",        # empty denylist, no allowlist
        "  - type: constraint\n    params: {denylist: [], allowlist: null}",
        "  - type: constraint\n    params: {denylist: null}",      # explicit null denylist
    ):
        with pytest.raises(PolicyError, match="applies no allow/deny policy"):
            load_policy("rules:\n" + body)


def test_constraint_false_denylist_rejected_not_coerced():
    # review item #8: a non-null falsy denylist (`false`) must NOT silently coerce to [] (which the
    # old `or []` did). It is a likely misconfig → the precise "must be a list" error, not the
    # downstream no-op message.
    with pytest.raises(PolicyError, match="denylist.*must be a list"):
        load_policy("rules:\n  - type: constraint\n    params: {denylist: false}")


def test_constraint_enforcing_configs_still_accepted():
    # Over-rejection guard: every constraint that carries an allow/deny policy must still load — a
    # denylist-only gate, an allowlist-only gate, both together, and the deliberate deny-all
    # `allowlist: []`. Only the pattern-no-op (empty denylist + no allowlist) is refused.
    for body in (
        "  - type: constraint\n    params: {denylist: ['secrets/**']}",
        "  - type: constraint\n    params: {allowlist: ['safe/zone']}",
        "  - type: constraint\n    params: {denylist: ['x'], allowlist: ['y']}",
        "  - type: constraint\n    params: {denylist: [], allowlist: []}",   # deny-all
    ):
        assert isinstance(load_policy("rules:\n" + body), GateChain)


# --- review "silent operator-intent drop": unknown params keys fail-closed at LOAD ----
# A typo'd param key (`dny_at` for `deny_at`) or a wrong-gate key silently fell back to the
# gate DEFAULT before this — e.g. a risk gate meant to `deny_at: 0.7` kept the default 0.95
# (weaker than intended, a fail-open relative to operator intent) and a `denlist` typo left
# the denylist EMPTY (a denylisted secret silently ALLOWed). kill_switch/token take no DSL
# params at all. Reject the unknown key at load, naming it. Same fail-closed posture as §7/§9.

def test_risk_unknown_param_key_rejected_at_load():
    with pytest.raises(PolicyError, match="unknown param key"):
        load_policy("rules:\n  - type: risk\n    params: {dny_at: 0.7, escalate_at: 0.3}")


def test_risk_unknown_param_message_names_key_and_recognized():
    with pytest.raises(PolicyError, match=r"dny_at.*recognized keys.*deny_at"):
        load_policy("rules:\n  - type: risk\n    params: {dny_at: 0.7}")


def test_risk_unknown_param_silently_dropped_before_fix():
    # Non-vacuity witness: with the typo'd key REMOVED (i.e. only the default), a risk=0.8
    # request ESCALATEs (default deny_at 0.95), NOT DENY — that is exactly the silent
    # weaker-than-intended behaviour the operator got when `dny_at: 0.7` was dropped. The new
    # guard turns that silent drop into a hard load error instead.
    chain = load_policy("rules:\n  - type: risk\n    params: {escalate_at: 0.3}")
    assert chain.evaluate(_req(risk=0.8)).outcome is GateOutcome.ESCALATE
    with pytest.raises(PolicyError, match="unknown param key"):
        load_policy("rules:\n  - type: risk\n    params: {dny_at: 0.7, escalate_at: 0.3}")


def test_constraint_unknown_param_key_rejected_at_load():
    # `denlist` typo left the denylist empty -> a denylisted secret was silently ALLOWed.
    with pytest.raises(PolicyError, match="unknown param key"):
        load_policy("rules:\n  - type: constraint\n    params: {denlist: ['secrets/**']}")


@pytest.mark.parametrize("rtype", ["kill_switch", "token"])
def test_paramless_gate_rejects_any_params(rtype):
    # kill_switch/token are configured by the runtime, not the DSL — a params block on them
    # was dropped whole. Reject with a "takes no params" message.
    with pytest.raises(PolicyError, match="takes no params"):
        load_policy(f"rules:\n  - type: {rtype}\n    params: {{active: true}}")


def test_unknown_type_still_reports_unknown_type_not_params():
    # Over-reach guard: an unknown gate type must fall through to the clearer "unknown type"
    # error, NOT be masked by the params check (recognized is None for an unknown rtype).
    with pytest.raises(PolicyError, match="unknown type"):
        load_policy("rules:\n  - type: teleport\n    params: {foo: 1}")


def test_recognized_params_and_empty_params_still_accepted():
    # Over-rejection guard: the exact recognized keys, and a paramless gate with no params
    # block, must still load. (DEFAULT_POLICY_YAML is exercised separately.)
    assert isinstance(
        load_policy("rules:\n  - type: risk\n    params: {deny_at: 0.7, escalate_at: 0.4}"),
        GateChain,
    )
    assert isinstance(
        load_policy("rules:\n  - type: constraint\n    params: {denylist: ['x'], allowlist: null}"),
        GateChain,
    )
    assert isinstance(load_policy("rules:\n  - type: kill_switch"), GateChain)
    # an explicitly-empty params block on a paramless gate is fine (no unknown keys)
    assert isinstance(load_policy("rules:\n  - type: token\n    params: {}"), GateChain)


# --- round trip / serialization ----------------------------------------------

def test_to_yaml_round_trip():
    chain = load_policy(DEFAULT_POLICY_YAML)
    serialized = to_yaml(chain)
    assert "kill_switch" in serialized
    assert "constraint" in serialized
    # re-loading the serialized form yields an equivalent chain
    chain2 = load_policy(serialized)
    assert len(chain2.gates) == len(chain.gates)
    assert chain2.evaluate(_req(resource="honeypot")).outcome is GateOutcome.DENY
    assert chain2.evaluate(_req(has_token=False)).outcome is GateOutcome.DENY


def test_to_yaml_preserves_risk_params():
    yaml_text = "rules:\n  - type: risk\n    params: {deny_at: 0.7, escalate_at: 0.4}"
    chain = load_policy(yaml_text)
    chain2 = load_policy(to_yaml(chain))
    assert chain2.evaluate(_req(risk=0.75)).outcome is GateOutcome.DENY
    assert chain2.evaluate(_req(risk=0.5)).outcome is GateOutcome.ESCALATE


# --- extension seams ---------------------------------------------------------

def test_rego_adapter_is_seam():
    with pytest.raises(NotImplementedError):
        load_rego_policy("package keel")


def test_cedar_adapter_is_seam():
    with pytest.raises(NotImplementedError):
        load_cedar_policy("permit(principal, action, resource);")


# --- packaging: the optional pyyaml extra the error message names ------------
# Deep-pass #19 (keel_bugs.log #5): the _require_yaml() error used to say
# "requires the optional 'pyyaml' extra" while NO such extra existed in
# pyproject.toml — a user reading "extra" and running `pip install
# 'keel-core[pyyaml]'` installed nothing. Fix: declare a real `policy` extra and
# name it in the message. These pins couple the message to the packaging so it
# can never drift back to naming a phantom extra.

def test_pyyaml_policy_extra_declared_in_pyproject():
    """The optional YAML feature must be a REAL packaging extra, not a phantom.

    `_require_yaml()`'s error tells the user to `pip install 'keel-core[policy]'`;
    that extra MUST exist (with pyyaml). `dev` must also pull pyyaml so the
    documented test path (`pip install -e ".[dev]"`) can run the YAML-policy
    tests (this file has no skip-guard). keel-core core itself stays
    dependency-free (pyyaml is opt-in, never a required install).
    """
    tomllib = pytest.importorskip("tomllib")  # stdlib on py3.11+; skip on 3.10
    pyproject = Path(__file__).resolve().parent.parent / "pyproject.toml"
    data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    extras = data["project"]["optional-dependencies"]
    assert "policy" in extras, "the `policy` extra the error message names is missing"
    assert any("pyyaml" in req.lower() for req in extras["policy"]), extras["policy"]
    assert any("pyyaml" in req.lower() for req in extras["dev"]), extras["dev"]
    # pure-stdlib trusted core: pyyaml is opt-in, never a required dependency
    assert data["project"]["dependencies"] == []


def test_require_yaml_error_names_the_real_extra(monkeypatch):
    """When pyyaml is absent, the PolicyError names the REAL install path.

    Couples the human message to the packaging: it must point at the
    `keel-core[policy]` extra pinned by the test above, never a phantom
    `[pyyaml]`. `sys.modules['yaml'] = None` forces `import yaml` to raise
    ImportError inside `_require_yaml`, exercising the otherwise env-dependent
    `# pragma: no cover` branch; monkeypatch reverts it after the test.
    """
    monkeypatch.setitem(sys.modules, "yaml", None)
    with pytest.raises(PolicyError) as exc:
        load_policy("rules:\n  - type: kill_switch\n")
    msg = str(exc.value)
    assert "keel-core[policy]" in msg, msg
    assert "pyyaml" in msg.lower(), msg
