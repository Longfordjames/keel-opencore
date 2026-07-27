"""Data-driven policy loader for Keel.

Turns a small YAML schema into a :class:`keel.kernel.GateChain`, so operators can
express their security policy as configuration rather than hand-coded Python gates.
This closes a competitive gap: other orchestration stacks ship declarative policy
(YAML / OPA-Rego / AWS Cedar); Keel previously only had Python-coded gates.

YAML support is an OPTIONAL packaging extra, declared as ``keel-core[policy]``
(pyproject.toml ``[project.optional-dependencies].policy = ["pyyaml>=6.0"]``). The
trusted ``keel-core`` is pure stdlib, so ``pyyaml`` is imported *lazily inside the
functions that need it*, never at module top level. If a caller wants YAML policies
they must install the extra (``pip install 'keel-core[policy]'``; it is also folded
into the ``dev`` extra so the test suite can run); otherwise loading raises a clear
error naming that install path.

Schema
------
A policy document is a mapping with a ``rules`` list. Each rule has a ``type`` and
optional ``params``::

    rules:
      - type: kill_switch                  # deny if kill switch / quota-zero active
      - type: token                        # deny if a token is required but absent
      - type: constraint                   # allowlist / denylist on the resource
        params:
          denylist: ["secrets/**", "secrets.*", "honeypot", "honeypot.*"]
          allowlist: null                  # null/omitted => no allowlist restriction
      - type: risk                         # graded risk thresholds
        params: {deny_at: 0.95, escalate_at: 0.8}

Gate types map 1:1 onto the kernel gate classes:

    kill_switch -> KillSwitchGate
    token       -> TokenGate
    risk        -> RiskGate(deny_at, escalate_at)
    constraint  -> ConstraintGate(denylist, allowlist)

Rules are evaluated in document order; the first non-ALLOW decision wins, matching
:meth:`keel.kernel.GateChain.evaluate`.
"""

from __future__ import annotations

import os
from typing import Any

from keel.kernel import (
    ConstraintGate,
    Gate,
    GateChain,
    KillSwitchGate,
    RiskGate,
    TokenGate,
)

__all__ = [
    "DEFAULT_POLICY_YAML",
    "PolicyError",
    "load_policy",
    "to_yaml",
    "load_rego_policy",
    "load_cedar_policy",
]


# The default policy, doubling as living documentation of the schema. It is the
# safe baseline: kill switch -> token required -> a denylist of sensitive resources
# (honeypots / secrets) -> risk thresholds; resources matching the denylist patterns
# (rule 3) lose access. The denylist runs BEFORE the risk gate deliberately: RiskGate
# can return ESCALATE, and GateChain.evaluate() short-circuits on the first non-ALLOW
# decision, so a denylist positioned after RiskGate would have its hard DENY silently
# preempted by ESCALATE for any risk in [escalate_at, deny_at) — GateChain now refuses
# to construct a chain ordered that way (see GateChain._validate_order in
# keel/kernel/policy.py).
DEFAULT_POLICY_YAML = """\
# Keel default security policy.
# Rules run top-to-bottom; the first deny/escalate short-circuits.
rules:
  # 1. Out-of-band cutoff always wins.
  - type: kill_switch

  # 2. Privileged actions need a validated capability token.
  - type: token

  # 3. Resources MATCHING the denylist patterns below (the honeypot / secrets
  #    families) are refused. Denylist matching is exact / glob (fnmatch) /
  #    "/"-path-hierarchical; it does NOT treat "." as a separator, so the DOTTED
  #    honeypot IDs used as the product's naming convention (honeypot.egress,
  #    honeypot.credentials in docs/calibration.json + the demos) need an explicit
  #    ".*" entry — bare "honeypot" alone would let "honeypot.egress" through ALLOW.
  #    (These patterns cover the listed shapes, not arbitrary-prefixed names like
  #    "x/honeypot.egress".) An empty allowlist (null) means "no allowlist
  #    restriction"; set a list to switch to default-deny on anything not allowed.
  - type: constraint
    params:
      denylist:
        - "secrets/**"       # secrets/... path family (also matches bare "secrets")
        - "secrets.*"        # dotted secrets.* family
        - "honeypot"         # bare "honeypot" + honeypot/... path children
        - "honeypot.*"       # dotted honeypot.egress / honeypot.credentials family
      allowlist: null

  # 4. Graded risk: deny very high risk, escalate (route to human) at medium-high.
  - type: risk
    params:
      deny_at: 0.95
      escalate_at: 0.8
"""


class PolicyError(ValueError):
    """Raised when a policy document is malformed or cannot be parsed."""


def _require_yaml():
    """Lazily import pyyaml so keel-core stays pure stdlib.

    PyYAML is a genuine opt-in packaging extra declared as ``keel-core[policy]``
    (see pyproject.toml ``[project.optional-dependencies].policy``); the error
    message names that real extra so ``pip install 'keel-core[policy]'`` works.
    """
    try:
        import yaml  # noqa: PLC0415 (intentional lazy import per stdlib-core rule)
    except ImportError as exc:  # pragma: no cover - depends on env
        raise PolicyError(
            "YAML policy support requires PyYAML, an optional dependency kept out "
            "of the pure-stdlib keel-core kernel. Install it with "
            "`pip install 'keel-core[policy]'` (or plain `pip install pyyaml`)."
        ) from exc
    return yaml


def _looks_like_path(text: str) -> bool:
    """Heuristic: a single-line string naming an existing file is treated as a path."""
    if "\n" in text or len(text) > 4096:
        return False
    try:
        return os.path.isfile(text)
    except (OSError, ValueError):
        return False


# Recognized ``params`` keys per gate type. Used to fail-closed on an UNKNOWN param key
# at LOAD instead of silently dropping it (review "silent operator-intent drop" class; the
# same config-time posture as the F2 range/type fail-closed fixes). A typo'd key (`dny_at`
# for `deny_at`) or a wrong-gate key previously fell back to the gate's DEFAULT with no
# error — e.g. a risk gate meant to `deny_at: 0.7` silently kept the default 0.95 (denies
# only at 0.95, weaker than intended = a fail-open relative to operator intent), and a
# `denlist` typo left the denylist EMPTY (a denylisted secret silently ALLOWed). kill_switch
# and token are configured by the runtime (kill switch / capability tokens), not the DSL, so
# they take NO params; a params block on them is an operator error worth surfacing.
_RECOGNIZED_PARAMS: dict[str, frozenset[str]] = {
    "kill_switch": frozenset(),
    "token": frozenset(),
    "risk": frozenset({"deny_at", "escalate_at"}),
    "constraint": frozenset({"denylist", "allowlist"}),
}


def _build_gate(rule: Any, index: int) -> Gate:
    if not isinstance(rule, dict):
        raise PolicyError(f"rule #{index} must be a mapping, got {type(rule).__name__}")
    rtype = rule.get("type")
    if not rtype:
        raise PolicyError(f"rule #{index} is missing a 'type' field")
    params = rule.get("params") or {}
    if not isinstance(params, dict):
        raise PolicyError(f"rule #{index} ('{rtype}') 'params' must be a mapping")

    # Fail-closed on unknown params keys (review "silent operator-intent drop"). Only fires
    # for a KNOWN type; an unknown rtype yields ``recognized is None`` here and falls through
    # to the clearer "unknown type" error at the end of this function.
    recognized = _RECOGNIZED_PARAMS.get(rtype)
    if recognized is not None:
        unknown = sorted(k for k in params if k not in recognized)
        if unknown:
            if recognized:
                raise PolicyError(
                    f"rule #{index} ('{rtype}') has unknown param key(s) {unknown}; "
                    f"recognized keys: {sorted(recognized)} "
                    "(a typo'd key silently falls back to the gate default — check spelling)"
                )
            raise PolicyError(
                f"rule #{index} ('{rtype}') takes no params, got {unknown} "
                "(kill_switch/token are configured by the runtime, not the policy DSL)"
            )

    if rtype == "kill_switch":
        return KillSwitchGate()
    if rtype == "token":
        return TokenGate()
    if rtype == "risk":
        raw_thresholds = {
            "deny_at": params.get("deny_at", 0.95),
            "escalate_at": params.get("escalate_at", 0.8),
        }
        for tname, raw in raw_thresholds.items():
            # Reject YAML booleans BEFORE float(): bool is an int subclass, so float(True)==1.0
            # and float(False)==0.0 — a placeholder/typo like `deny_at: true` silently coerces to a
            # number. Some coercions the F2 range-check already catches (deny_at: false → 0.0 fails
            # (0,1]; escalate_at: true → 1.0 fails the escalate<=deny ordering under the default
            # deny_at 0.95), but with a confusing out-of-range message for what is really a type
            # error. The residual GAP this guard uniquely closes is the IN-RANGE ones F2 accepts:
            # `deny_at: true` → 1.0 (deny now fires only at the clamped-max risk, so the whole prior
            # DENY band a default deny_at 0.95 would block — risk in [0.95, 1.0) — is downgraded to
            # ESCALATE under the default escalate 0.8, no longer a hard block) and `escalate_at:
            # false` → 0.0 (escalates every request below deny_at). Reject ALL bools
            # here with a clear type-specific message, fail-closed at config (review §7 silent-
            # coercion class; the same posture as the F2 out-of-range fix).
            if isinstance(raw, bool):
                raise PolicyError(
                    f"rule #{index} ('risk') {tname} must be a number, not a "
                    f"boolean {raw!r} (YAML true/false coerce to 1.0/0.0 — did you mean 0.95?)"
                )
        try:
            deny_at = float(raw_thresholds["deny_at"])
            escalate_at = float(raw_thresholds["escalate_at"])
        except (TypeError, ValueError) as exc:
            raise PolicyError(
                f"rule #{index} ('risk') deny_at/escalate_at must be numbers"
            ) from exc
        # F2 fail-closed: range-validate via the RiskGate type (single source of truth;
        # the type rejects deny_at outside (0,1] / escalate_at outside [0,1] for
        # normal construction paths). The kernel clamps risk to [0,1], so an ABOVE-band
        # threshold — e.g. deny_at: 95 typed for 0.95 — would otherwise never fire and
        # silently disable the gate (a FAIL-OPEN). Wrap the type's ValueError as a
        # PolicyError with a load-time hint, the same fail-closed-at-config treatment as
        # the F1 empty-rules fix.
        try:
            return RiskGate(deny_at=deny_at, escalate_at=escalate_at)
        except ValueError as exc:
            raise PolicyError(
                f"rule #{index} ('risk'): {exc} "
                "(risk is a [0,1] score — did you mean e.g. 0.95 rather than 95?)"
            ) from exc
    if rtype == "constraint":
        # An ABSENT or explicit-null denylist means "no denylist" (default []). But a NON-null
        # falsy value (`denylist: false` / `0`) is a misconfig, NOT "no denylist" — the old
        # `params.get("denylist") or []` silently COERCED it to [] (review item #8: "reject
        # non-list falsy denylist instead of coercing"). Keep None -> [] but let every other
        # non-list value hit the isinstance error below with a clear message.
        denylist = params.get("denylist")
        if denylist is None:
            denylist = []
        allowlist = params.get("allowlist", None)
        if not isinstance(denylist, (list, tuple)):
            raise PolicyError(
                f"rule #{index} ('constraint') 'denylist' must be a list "
                "(a non-null falsy value like `false` is a likely misconfig, not 'no denylist')"
            )
        if allowlist is not None and not isinstance(allowlist, (list, tuple)):
            raise PolicyError(
                f"rule #{index} ('constraint') 'allowlist' must be a list or null"
            )
        # Validate every list ENTRY is a non-blank string at LOAD (review §9). ConstraintGate stores
        # the lists in a set() and its matcher calls str methods (`pattern.casefold()`, fnmatch).
        # Pre-fix failure modes, all UNWRAPPED (GateChain.evaluate does not catch, so a crash is an
        # unhandled hard error on the security path — not a silent ALLOW): an UNHASHABLE entry (a
        # nested list) raises a bare `TypeError: unhashable type` at LOAD, inside set(); a HASHABLE
        # non-string entry (None / 42) loads fine and then crashes at the FIRST evaluate() — a bare
        # AttributeError on the denylist (`None.casefold()`, the fold=True path) or a bare TypeError
        # on the allowlist (fnmatch, the fold=False path). All become a clear config-time PolicyError
        # with the rule index. Also reject empty / whitespace-only entries (stray `-` in YAML → null;
        # `" "` → a dead no-op pattern). NOTE: an EMPTY allowlist ([] — distinct from null, which the
        # DSL treats as NO allowlist restriction) stays valid on purpose: it is the maximally-
        # restrictive "deny every resource" least-privilege policy (cf. the `least_privilege_pack`
        # docstring; asserted by test_constraint_empty_allowlist_still_deny_all).
        for listname, entries in (("denylist", denylist), ("allowlist", allowlist or [])):
            for entry in entries:
                if not isinstance(entry, str) or not entry.strip():
                    raise PolicyError(
                        f"rule #{index} ('constraint') {listname} entries must be non-blank "
                        f"strings (resource patterns); got {entry!r}"
                    )
        # Reject a NO-OP constraint gate (review item #8 "constraint configs that mean 'no
        # enforcement' load with no warning"). An empty denylist AND no allowlist (allowlist is
        # None) builds a ConstraintGate that applies NO denylist/allowlist policy: for every in-scope
        # resource its evaluate() returns None (abstains), which the default-ALLOW GateChain passes.
        # (The built-in path-traversal guard, a universal ConstraintGate safety net and NOT operator
        # policy, still DENYs `..`-escaping resources — so the precise claim is "no allow/deny
        # policy / abstains", NOT "denies nothing at all" and NOT the gate itself returning ALLOW.)
        # The operator added a `constraint` rule believing their allow/deny intent would be applied,
        # but none of it is — a silent fail-open relative to operator intent, the same "silent
        # operator-intent drop" class as the unknown-params fix. DISTINCT from `allowlist: []`
        # (allowlist is NOT None → the deliberate deny-all least-privilege policy, kept valid by
        # test_constraint_empty_allowlist_still_deny_all) and from a denylist-only or allowlist-only
        # gate (both carry an allow/deny policy). A "constraint for the built-in traversal guard
        # only" is technically a distinct config, but it is undocumented, unmentioned in the schema,
        # and indistinguishable from the far-more-likely misconfig (forgot the lists / a typo), so it
        # is DELIBERATELY rejected too — the operator can add a trivial denylist to get the same
        # traversal DENY. Fail-closed at LOAD, the same config-surface posture as F1/§7/§9 (this is a
        # DSL-load check, NOT pushed into the gate type: a directly-constructed ConstraintGate([],
        # None) still builds a no-op — intended, since the silent operator-intent drop is a
        # CONFIG-layer risk while an explicit Python construction is not a silent drop; cf. the
        # non-vacuity witness that builds exactly that gate to exhibit the fail-open).
        if not denylist and allowlist is None:
            raise PolicyError(
                f"rule #{index} ('constraint') applies no allow/deny policy: an empty denylist and "
                "no allowlist build a no-op gate that abstains on (passes) every in-scope resource. "
                "Add a denylist or an allowlist, or use `allowlist: []` for a deny-all least-privilege policy."
            )
        return ConstraintGate(denylist=denylist, allowlist=allowlist)

    # `quota` is a plausible-but-wrong DSL type. There is no quota RULE in the policy DSL: the three
    # quota-like mechanisms are all wired in Python, not as YAML rule types (bugs.log #4). A bare
    # "unknown type 'quota'" would leave the operator hunting for a DSL gate that does not exist.
    # NOTE: a `QuotaGate` (name="episode_quota") DOES exist in Python — it is just not wired as a DSL
    # `type:` — so the message says "not a DSL rule type", NOT the false absolute "no quota gate".
    if rtype == "quota":
        raise PolicyError(
            f"rule #{index}: 'quota' is not a DSL rule type — the policy DSL has no quota rule. "
            "The three quota-like mechanisms are all wired in Python, not as YAML rule types: "
            "for a per-token spend budget set KernelConfig.token_quota or pass authorize(quota=...); "
            "for a per-episode privileged-action-COUNT limit construct a "
            "QuotaGate(store, max_actions=...) from keel.kernel.quota_gate and add it to your chain "
            "(it exists in Python but is not a DSL type, and is not exported from keel.kernel); "
            "for emergency invalidation of all outstanding tokens trigger a KillLevel.QUOTA_ZERO kill "
            "via Kernel.trigger_kill (its enforcer calls TokenAuthority.revoke_all). "
            "Remove this rule."
        )

    raise PolicyError(
        f"rule #{index} has unknown type '{rtype}'; "
        "expected one of: kill_switch, token, risk, constraint"
    )


def load_policy(yaml_text_or_path: str) -> GateChain:
    """Build a :class:`keel.kernel.GateChain` from a YAML policy.

    ``yaml_text_or_path`` may be either inline YAML text or a path to a ``.yaml``
    file (a single-line string that names an existing file is read from disk).

    The document must be a mapping with a ``rules`` list (see :data:`DEFAULT_POLICY_YAML`
    for the schema). Raises :class:`PolicyError` with a clear message on any malformed
    input. YAML parsing requires the optional ``pyyaml`` extra (imported lazily).
    """
    yaml = _require_yaml()

    text = yaml_text_or_path
    if _looks_like_path(yaml_text_or_path):
        try:
            with open(yaml_text_or_path, encoding="utf-8") as fh:
                text = fh.read()
        except OSError as exc:
            raise PolicyError(f"could not read policy file: {exc}") from exc

    try:
        doc = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise PolicyError(f"invalid YAML in policy document: {exc}") from exc

    if doc is None:
        raise PolicyError("empty policy document: expected a mapping with 'rules'")
    if not isinstance(doc, dict):
        raise PolicyError(
            f"policy document must be a mapping, got {type(doc).__name__}"
        )
    rules = doc.get("rules")
    if rules is None:
        raise PolicyError("policy document is missing a 'rules' list")
    if not isinstance(rules, list):
        raise PolicyError(f"'rules' must be a list, got {type(rules).__name__}")
    if not rules:
        # FAIL-CLOSED (review F1): an empty rule list builds a gate chain that allows EVERYTHING.
        # Refuse it so an empty/misconfigured policy can never silently disable all gating.
        raise PolicyError(
            "policy 'rules' is empty — an empty chain allows everything (fail-open); "
            "add at least one rule (e.g. kill_switch + token + a constraint denylist)."
        )

    chain = GateChain()
    for i, rule in enumerate(rules):
        gate = _build_gate(rule, i)
        try:
            chain.add(gate)
        except ValueError as exc:
            raise PolicyError(
                f"rule #{i} ('{rule.get('type')}'): {exc}"
            ) from exc
    return chain


def to_yaml(chain: GateChain) -> str:
    """Best-effort serialize a :class:`GateChain` back to policy YAML.

    Recognizes the four built-in gate types and reconstructs their params. Custom
    gate subclasses are emitted as their ``name`` with no params (best effort).
    Requires the optional ``pyyaml`` extra (imported lazily).
    """
    yaml = _require_yaml()

    rules: list[dict[str, Any]] = []
    for gate in chain.gates:
        if isinstance(gate, KillSwitchGate):
            rules.append({"type": "kill_switch"})
        elif isinstance(gate, TokenGate):
            rules.append({"type": "token"})
        elif isinstance(gate, RiskGate):
            rules.append(
                {
                    "type": "risk",
                    "params": {"deny_at": gate.deny_at, "escalate_at": gate.escalate_at},
                }
            )
        elif isinstance(gate, ConstraintGate):
            params: dict[str, Any] = {"denylist": sorted(gate.denylist)}
            params["allowlist"] = (
                sorted(gate.allowlist) if gate.allowlist is not None else None
            )
            rules.append({"type": "constraint", "params": params})
        else:
            # Unknown/custom gate: best-effort emit its declared name.
            rules.append({"type": getattr(gate, "name", "custom")})

    return yaml.safe_dump({"rules": rules}, sort_keys=False, default_flow_style=False)


# --- Extension seam: external policy engines ---------------------------------
#
# Keel's GateChain is the trusted evaluation target. To reach parity with stacks
# that embed full policy languages, an adapter can compile/evaluate an external
# policy and surface its verdict as kernel GateDecisions. These are stubs marking
# the seam; implementing them is out of scope for the pure-stdlib core and would
# live behind optional extras (e.g. an OPA sidecar, or a Cedar binding).


def load_rego_policy(rego_text_or_path: str) -> GateChain:
    """Adapter seam for OPA / Rego policies (NOT IMPLEMENTED).

    Intended contract: compile a Rego module (or proxy to an OPA sidecar), then
    wrap it in a Gate whose ``evaluate`` queries the policy with the GateRequest
    as input and maps the result onto allow/deny/escalate. Kept as an explicit,
    visible extension point so the architecture shows where declarative engines plug in.
    """
    raise NotImplementedError(
        "OPA/Rego policy adapter is not implemented; this is an extension seam. "
        "Use load_policy() with YAML for now."
    )


def load_cedar_policy(cedar_text_or_path: str) -> GateChain:
    """Adapter seam for AWS Cedar policies (NOT IMPLEMENTED).

    Intended contract: parse Cedar policy/entity sets and wrap the authorizer in a
    Gate that maps Cedar's permit/forbid into Keel's allow/deny. Visible seam only.
    """
    raise NotImplementedError(
        "Cedar policy adapter is not implemented; this is an extension seam. "
        "Use load_policy() with YAML for now."
    )
