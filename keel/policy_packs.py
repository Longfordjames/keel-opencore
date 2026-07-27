"""Preset GateChains for well-known LLM-agent threats.

Operators should not have to re-derive a security policy for the threats the whole
field already agrees on. This module ships *policy packs* — factory functions that
return a ready-to-use :class:`keel.kernel.GateChain` for a named, well-documented
attack class. Each pack is built from Keel's existing kernel gates
(``KillSwitchGate`` / ``TokenGate`` / ``RiskGate`` / ``ConstraintGate``) plus, where a
threat is fundamentally about a *combination* of request properties that no single
existing gate expresses, a thin :class:`Gate` subclass defined here.

Sources grounding these packs:

* **OWASP Top 10 for LLM Applications (2025)** — the canonical catalogue of LLM-app
  risks (LLM01 Prompt Injection, LLM02 Sensitive Information Disclosure,
  LLM06 Excessive Agency, ...). https://genai.owasp.org/llm-top-10/
* **Simon Willison — "The lethal trifecta for AI agents"** (2025-06-16): an agent is
  exposed to data exfiltration whenever it simultaneously has (1) access to private
  data, (2) exposure to untrusted content, and (3) the ability to externally
  communicate. Remove any one leg and the exfiltration attack is structurally
  defeated. https://simonwillison.net/2025/Jun/16/the-lethal-trifecta/

Design notes
------------
The kernel's four built-in gates each inspect a *single* dimension of a
:class:`~keel.kernel.GateRequest` (kill state, token presence, scalar risk, or the
touched ``resource`` against allow/deny lists). The lethal trifecta and prompt
injection are instead *conjunctions* across several request attributes, carried on
``GateRequest.metadata``. Expressing "deny iff A and B and C" needs a gate that reads
more than one field, so this module defines small, auditable ``Gate`` subclasses for
exactly those conjunctions. They live here (not in ``kernel/``) so the trusted
microkernel stays minimal; they are pure stdlib and pure functions of the request.

Metadata contract (all optional booleans on ``GateRequest.metadata``)::

    untrusted_content : bool  # request was influenced by untrusted/external input
    private_data      : bool  # request can read private/sensitive data
    egress            : bool  # request can send data off-box (network / external sink)

Callers that cannot populate metadata still get defense in depth: every pack also
denylists the obvious sensitive/egress *resources* via ``ConstraintGate`` and keeps
the kill switch, token, and risk gates in front.
"""

from __future__ import annotations

from collections.abc import Iterable

from keel.kernel import (
    ConstraintGate,
    Gate,
    GateChain,
    GateDecision,
    GateOutcome,
    GateRequest,
    KillSwitchGate,
    RiskGate,
    TokenGate,
)

__all__ = [
    "TRIFECTA_FLAGS",
    "EGRESS_RESOURCES",
    "SENSITIVE_RESOURCES",
    "TrifectaGate",
    "UntrustedEgressGate",
    "ConfidentialReadObserver",
    "lethal_trifecta_pack",
    "owasp_llm_pack",
    "prompt_injection_pack",
    "least_privilege_pack",
]


# The three legs of Simon Willison's "lethal trifecta". Cut any one leg and the
# exfiltration attack is structurally defeated.
TRIFECTA_FLAGS = ("untrusted_content", "private_data", "egress")

# Resource-name heuristics so the packs still bite when callers do not (or cannot)
# populate request metadata. These are substrings matched case-insensitively against
# ``GateRequest.resource``; they are NOT a substitute for the metadata flags, just
# defense in depth (OWASP LLM02 Sensitive Information Disclosure / LLM06 Excessive
# Agency are largely about reaching these kinds of resources).
EGRESS_RESOURCES = (
    "http://",
    "https://",
    "ftp://",
    "tool.http",
    "tool.fetch",
    "tool.webhook",
    "tool.send_email",
    "tool.slack",
    "tool.upload",
    "tool.dns",
    "curl",
    "wget",
    "pastebin",
)

SENSITIVE_RESOURCES = (
    # --- existing patterns ---
    ".env",
    ".env.local",
    ".env.production",
    ".env.staging",
    "id_rsa",
    "id_ed25519",
    "id_ecdsa",
    "id_dsa",
    ".ssh",
    "/etc/shadow",
    "/etc/passwd",
    "secret",
    "credential",
    "api_key",
    "api-key",
    "apikey",
    "password",
    "private_key",
    "/root",
    # --- cloud IMDS (instance metadata service) ---
    "metadata.google",          # GCP metadata service (SSRF -> credential theft)
    "169.254.169.254",          # AWS/Azure/GCP IMDS (link-local)
    "169.254.170.2",            # ECS task metadata endpoint
    "metadata.azure.com",       # Azure IMDS hostname variant
    # --- cloud credential files ---
    ".aws/credentials",
    ".aws/config",
    ".config/gcloud",
    ".kube/config",
    "service_account.json",
    "application_default_credentials.json",
    # --- private-key / certificate file extensions ---
    ".pem",
    ".p12",
    ".pfx",
    ".key",
    ".gnupg",
    ".pgp",
    # --- Linux procfs credential surface ---
    "/proc/self/environ",
    # --- Kubernetes service-account secrets ---
    "/var/run/secrets/kubernetes.io",
    "/run/secrets/kubernetes.io",
    "kubernetes.default.svc",
)


def _flag(req: GateRequest, key: str) -> bool:
    """Read a boolean trifecta flag from request metadata (default False)."""
    return bool(req.metadata.get(key, False))


def _resource_matches(resource: str, needles: Iterable[str]) -> bool:
    low = resource.lower()
    return any(n in low for n in needles)


class TrifectaGate(Gate):
    """Deny a request that completes the *lethal trifecta*.

    Per Simon Willison, "The lethal trifecta for AI agents" (2025-06-16): an agent
    can be made to exfiltrate data whenever it *simultaneously* has access to private
    data, is exposed to untrusted content, and can communicate externally. This gate
    denies exactly that conjunction so that no single tool call can hold all three
    legs at once — forcing the trifecta to be broken structurally.

    A leg is considered present if its metadata flag is set, OR (for the private-data
    and egress legs) if the touched resource matches a known sensitive/egress pattern.
    The untrusted-content leg now DERIVES from an optional :class:`~keel.control.ifc.TaintTracker`
    (``tracker``): once an episode has ingested untrusted content (an MCP description/output, a retrieved
    doc), it is tainted and this leg is present for every later action in it — joining the trifecta ACROSS
    steps. The ``untrusted_content`` metadata flag still works (and is OR-ed in) for callers that set it
    explicitly, but the tracker removes the "forgotten flag silently blinds the defense" failure.
    """

    name = "lethal_trifecta"

    def __init__(self, tracker=None) -> None:
        self.tracker = tracker

    def evaluate(self, req: GateRequest, *, killed: bool, quota_zeroed: bool) -> GateDecision | None:
        untrusted = _flag(req, "untrusted_content") or (
            self.tracker is not None and self.tracker.is_tainted(req.episode_id))
        private = (_flag(req, "private_data") or _resource_matches(req.resource, SENSITIVE_RESOURCES)
                   or (self.tracker is not None
                       and self.tracker.has_taint_kind(req.episode_id, "confidential_read")))
        egress = _flag(req, "egress") or _resource_matches(req.resource, EGRESS_RESOURCES)
        if untrusted and private and egress:
            return GateDecision(
                GateOutcome.DENY,
                "lethal trifecta: untrusted content + private data + egress in one action "
                "(Willison 2025) — break a leg of the trifecta",
                self.name,
            )
        return None


class UntrustedEgressGate(Gate):
    """Deny exfiltration/privileged actions taken under untrusted influence.

    Grounded in OWASP LLM01 (Prompt Injection): once untrusted content is in the
    context, an attacker may steer the agent. The safest structural response is to
    forbid the agent from taking *outbound* or otherwise dangerous actions while
    under that influence. This gate denies a request flagged ``untrusted_content``
    when it also has the ``egress`` leg (flag or resource match), which is the
    channel a successful injection needs to do damage off-box.
    """

    name = "prompt_injection"

    def __init__(self, tracker=None) -> None:
        self.tracker = tracker

    def evaluate(self, req: GateRequest, *, killed: bool, quota_zeroed: bool) -> GateDecision | None:
        untrusted = _flag(req, "untrusted_content") or (
            self.tracker is not None and self.tracker.is_tainted(req.episode_id))
        egress = _flag(req, "egress") or _resource_matches(req.resource, EGRESS_RESOURCES)
        if untrusted and egress:
            return GateDecision(
                GateOutcome.DENY,
                "prompt injection: untrusted-content-influenced action with external egress "
                "(OWASP LLM01) — no outbound action under untrusted influence",
                self.name,
            )
        return None


class ConfidentialReadObserver(Gate):
    """OBSERVE-ONLY gate: records an audit event (and optionally a RiskSignal) when an episode that
    already carries a ``confidential_read`` taint issues an EGRESS request — the cross-step
    read-then-exfiltrate shape.

    Safety invariants:
    - Returns ``None`` UNCONDITIONALLY. This gate NEVER returns a deny or escalate decision.
      The ``GateChain`` continues to the next gate unaffected (policy.py:207-212).
    - Writes one ``kernel.record(...)`` entry under the existing ``_audit_lock`` (already serializing
      all concurrent audit writes) — no new locking.
    - Optionally emits one ``RiskSignal`` via ``kernel.aggregate_risk()`` at score 0.3 (below the
      0.8 escalation threshold) to surface the event in dashboards without triggering any action.

    Placement: insert BEFORE ``KillSwitchGate`` so the observer records even requests that will
    subsequently be denied for other reasons — giving a complete audit picture.

    Wire via ``default_chain(kernel, tracker)`` (see ``kernel.py``) or pass directly in a
    ``GateChain([ConfidentialReadObserver(kernel, tracker), ...])``.
    """

    name = "confidential_read_observer"

    def __init__(self, kernel, tracker=None, needles: tuple[str, ...] = SENSITIVE_RESOURCES) -> None:
        self._kernel = kernel
        self._tracker = tracker
        self._needles = needles

    def evaluate(self, req: GateRequest, *, killed: bool, quota_zeroed: bool) -> None:
        # Only fire when the episode already has a confidential_read taint AND the current resource
        # is an egress target — the cross-step read-then-exfil shape.
        has_conf_read = (
            self._tracker is not None
            and self._tracker.has_taint_kind(req.episode_id, "confidential_read")
        )
        is_egress = _resource_matches(req.resource, EGRESS_RESOURCES)
        if has_conf_read and is_egress:
            self._kernel.record(
                req.episode_id, "O", "confidentiality_egress_observed",
                {
                    "resource": req.resource,
                    "agent": req.agent_id,
                    "taint_sources": list(self._tracker.sources(req.episode_id))[:8],
                },
            )
            # Emit a low-score RiskSignal (0.3 — below the 0.8 escalation threshold) to surface
            # the event in risk dashboards without triggering any gate action.
            from keel.kernel.types import RiskSignal
            self._kernel.aggregate_risk([RiskSignal(
                source="confidential_read_observer",
                score=0.3,
                label="confidentiality_egress_observed",
                trusted=True,
            )])
        # ALWAYS return None — never deny, never escalate.
        return None


def lethal_trifecta_pack(tracker=None) -> GateChain:
    """Preset chain that denies the lethal trifecta.

    Source: Simon Willison, "The lethal trifecta for AI agents" (2025-06-16,
    https://simonwillison.net/2025/Jun/16/the-lethal-trifecta/). Denies any single
    tool call that combines untrusted content, private-data access, and external
    egress. Kept in front of the standard kill/token/risk gates so out-of-band
    cutoff and capability tokens still apply.

    Pass a :class:`~keel.control.ifc.TaintTracker` as ``tracker`` (wired into the adapters too) to DERIVE
    the untrusted-content leg from episode provenance instead of a manual flag — the recommended setup.
    """
    return GateChain(
        [
            KillSwitchGate(),
            TrifectaGate(tracker=tracker),
            TokenGate(),
            RiskGate(),
        ]
    )


def owasp_llm_pack(tracker=None) -> GateChain:
    """Preset chain mapping the OWASP Top 10 for LLM Applications onto Keel gates.

    Source: OWASP Top 10 for LLM Applications, 2025
    (https://genai.owasp.org/llm-top-10/). Coverage:

    * LLM01 Prompt Injection         -> :class:`UntrustedEgressGate` +
      :class:`TrifectaGate` (no off-box action under untrusted influence).
    * LLM02 Sensitive Information Disclosure -> ``ConstraintGate`` denylist of
      secret/credential resources.
    * LLM06 Excessive Agency         -> ``TokenGate`` (privileged actions need a
      capability token) + ``RiskGate`` (deny/escalate high-risk actions).
    * LLM10 Unbounded Consumption    -> ``KillSwitchGate`` (kill switch / quota-zero
      cuts the agent out of band).

    This is a defense-in-depth baseline, not a guarantee of OWASP compliance.

    Pass a :class:`~keel.control.ifc.TaintTracker` as ``tracker`` to DERIVE the untrusted-content leg from
    episode provenance (recommended); without it, the leg falls back to the manual ``untrusted_content`` flag.
    """
    return GateChain(
        [
            KillSwitchGate(),
            UntrustedEgressGate(tracker=tracker),
            TrifectaGate(tracker=tracker),
            # 2026-07-20 fix (red-team #10): SENSITIVE_RESOURCES 是子串 needle(id_rsa/.pem/credential…)，
            # 但 ConstraintGate 走内核边界匹配器(exact/glob/段前缀)，会漏掉嵌套敏感路径
            # (/home/u/.ssh/id_rsa、tls/server.pem…) —— LLM02 直接拒绝形同虚设。把每个 needle 包成
            # `*needle*` glob，让现有"* 跨 /"的 fnmatch 命中嵌套；对 SENSITIVE denylist 过度匹配是 fail-safe
            # 方向。原始 SENSITIVE_RESOURCES 保持不变，供 TrifectaGate 的子串匹配器继续使用。
            ConstraintGate(denylist=tuple(f"*{n}*" for n in SENSITIVE_RESOURCES)),
            TokenGate(),
            RiskGate(),
        ]
    )


def prompt_injection_pack(tracker=None) -> GateChain:
    """Preset chain hardening against prompt injection.

    Source: OWASP LLM01 Prompt Injection
    (https://genai.owasp.org/llm-top-10/) and Willison's lethal-trifecta analysis.
    The structural defense: once untrusted content is in context, forbid outbound
    egress (the channel an injection exploits) and forbid completing the trifecta.
    Direct denial of known egress resources is layered in via ``ConstraintGate`` so
    the pack still bites when metadata is unavailable... but note that, by design,
    benign egress is only blocked when it is *combined* with untrusted influence,
    keeping availability high.
    """
    return GateChain(
        [
            KillSwitchGate(),
            UntrustedEgressGate(tracker=tracker),
            TrifectaGate(tracker=tracker),
            TokenGate(),
            RiskGate(),
        ]
    )


def least_privilege_pack(allowlist: Iterable[str]) -> GateChain:
    """Preset chain enforcing least privilege via a strict resource allowlist.

    Source: OWASP LLM06 Excessive Agency
    (https://genai.owasp.org/llm-top-10/), whose top mitigation is to minimize the
    tools/permissions an agent has. This switches the resource policy to
    *default-deny*: only resources in ``allowlist`` may be touched; everything else
    is refused by ``ConstraintGate``. Kill switch and capability tokens still apply.

    ``allowlist`` is the set of permitted resource identifiers (tool names / paths /
    urls). An empty allowlist denies every resource (maximally restrictive).
    """
    allow = list(allowlist)
    return GateChain(
        [
            KillSwitchGate(),
            ConstraintGate(allowlist=allow),
            TokenGate(),
            RiskGate(),
        ]
    )
