"""Information-flow taint tracking — make the lethal trifecta's "untrusted content" leg DERIVED.

`TrifectaGate` already DERIVES the private-data and egress legs from the touched resource; only the
"untrusted content" leg was a manual boolean the orchestrator had to remember to set on every request — a
checkbox, not a mechanism. A forgotten flag silently blinded the strongest structural defense, and because
the flag is per-request it could never express the SPLIT-STEP trifecta (untrusted-in at step *i*, then
private-read + egress at step *k*, no single call holding all three).

This module supplies the missing mechanism: a coarse, episode-level taint lattice. When untrusted content
enters an episode — an MCP tool description/output, a retrieved document, any external/tool result — the
episode is TAINTED at the source. The trifecta/egress gates then read the taint instead of a manual flag,
so every SUBSEQUENT action in that episode carries the untrusted leg automatically and the trifecta is
joined across steps. This is the mechanism the project's own research KB quoted (Willison's noninterference
principle) but had never built; it closes the convergent external-research gaps (line-jumping / tool
poisoning → tainted episode → blocked egress; EchoLeak / split-step exfil, REDTEAM_EXTERNAL_FINDINGS.md
#1,2,3,15,16).

Honest scope (the mandatory where-it-overfits note):
- COARSE: taint is episode-granular, not a value-level IFC type system. It over-approximates (taints the
  whole episode), which is the safe direction — it can over-deny a benign egress after any untrusted read,
  never under-deny. A value-level lattice would be more precise but must instrument every data flow.
- CONSERVATIVE: taint never auto-clears; only an explicit operator `clear()` (a sanitization checkpoint)
  removes it. "It's been a while" is not sanitization.
- The content SCANNER (`scan_for_injection`) is an explicit TRIPWIRE with the documented ceiling all
  pattern matching has — it is a SIGNAL to taint a source, never the boundary. The boundary is the
  taint + trifecta conjunction, which holds regardless of whether the scanner spotted the injection text.
"""

from __future__ import annotations

import re
import threading

from keel.kernel.types import TrustLevel


def join(*labels: TrustLevel) -> TrustLevel:
    """Lattice join on {TRUSTED ⊑ UNTRUSTED}: any untrusted input taints the output."""
    return TrustLevel.UNTRUSTED if any(lab is TrustLevel.UNTRUSTED for lab in labels) else TrustLevel.TRUSTED


_SESSION_KEY = "*"


class TaintTracker:
    """Untrusted-content taint, shared between the ingest sites (adapters) and the gates.

    Wire one instance into both the adapters (which call :meth:`taint` when they handle external content)
    and the trifecta/egress gates (which read :meth:`is_tainted`). Once tainted, the untrusted-content leg
    is structurally present for every later action — joining the trifecta ACROSS steps.

    SCOPE (Composer re-audit B1 — episode-id bifurcation): by DEFAULT the tracker is SESSION-scoped — any
    untrusted ingest taints the whole tracker and :meth:`is_tainted` is True for every episode_id. This is
    correct and safe for the dominant "one TaintTracker per agent session" wiring, and immune to the
    real-world split where an adapter taints under its own ``episode_id`` (e.g. the default ``"mcp"``) while
    the gate adjudicates the egress under the orchestrator's session episode_id — the keys differed, so the
    taint was written and read under different names and the defense silently never fired. With
    ``per_episode=True`` the tracker keys taint by episode_id (multi-tenant isolation within one tracker);
    the operator then MUST thread ONE consistent episode_id through both the adapters and the gate."""

    def __init__(self, *, per_episode: bool = False) -> None:
        self._per_episode = per_episode
        self._tainted: dict[str, set[str]] = {}
        self._lock = threading.Lock()

    def _key(self, episode_id: str) -> str:
        return episode_id if self._per_episode else _SESSION_KEY

    def taint(self, episode_id: str, source: str = "untrusted") -> None:
        """Mark the session (or ``episode_id`` if per-episode) as having ingested untrusted content."""
        with self._lock:
            self._tainted.setdefault(self._key(episode_id), set()).add(source)

    def is_tainted(self, episode_id: str) -> bool:
        with self._lock:
            return bool(self._tainted.get(self._key(episode_id)))

    def sources(self, episode_id: str) -> frozenset[str]:
        """The set of source reasons for the taint (for audit / explanation)."""
        with self._lock:
            return frozenset(self._tainted.get(self._key(episode_id), ()))

    def has_taint_kind(self, episode_id: str, prefix: str) -> bool:
        """True if any taint source for this episode starts with ``prefix``."""
        return any(s.startswith(prefix) for s in self.sources(episode_id))

    def label(self, episode_id: str) -> TrustLevel:
        return TrustLevel.UNTRUSTED if self.is_tainted(episode_id) else TrustLevel.TRUSTED

    def clear(self, episode_id: str, *, authorize=False, reason: str = "", audit=None) -> bool:
        """DECLASSIFICATION — clearing taint LOWERS the security label, so it is a privileged act that must be
        AUTHORIZED and never silent (DLM Rule 2, Myers & Liskov 1997: only a principal with acts-for authority
        over a label may relabel it; canon audit dossier 25 Δ2).

        ``authorize`` is the acts-for proof: a callable (fail-closed；在锁外求值以免 callable 再入
        tracker 自死锁) or a bool the
        caller sets ONLY after verifying declassify authority (a human re-auth checkpoint / a validated
        declassify capability). It DEFAULTS to ``False`` → an unauthorized call REFUSES (taint stays) and is
        audited ``taint_declassify_denied``; an authorized call declassifies and is audited ``taint_declassified``.
        降密只移除「授权瞬间」快照中的污点；授权求值期间并发新写入的污点予以保留（堵住 TOCTOU）。
        Every declassification is therefore visible — taint is never wiped implicitly. Returns True iff cleared.
        (Session scope clears the whole tracker; per-episode scope clears only ``episode_id``.)"""
        key = self._key(episode_id)
        with self._lock:
            snapshot = set(self._tainted.get(key, ()))
        ok = authorize() if callable(authorize) else bool(authorize)
        if not ok:
            if audit is not None:
                audit("taint_declassify_denied", {"episode_id": episode_id, "reason": "unauthorized"})
            return False
        with self._lock:
            cur = self._tainted.get(key)
            if cur is None:
                had = None
            else:
                # 只清授权瞬间已有污点；保留 authorize 期间并发 taint 的新源
                retained = cur - snapshot
                if retained:
                    self._tainted[key] = retained
                else:
                    self._tainted.pop(key, None)
                had = snapshot if snapshot else None
        if audit is not None:
            audit("taint_declassified", {"episode_id": episode_id, "reason": reason, "had_taint": bool(had)})
        return True


# Discovery-time injection tripwire for tool-description poisoning (line-jumping, cross-tool shadowing,
# parameter-schema poisoning — REDTEAM_EXTERNAL_FINDINGS #1,2,3). Pattern matching CANNOT be complete; a
# match is a SIGNAL to taint/quarantine a source, not proof of malice, and a clean scan is not proof of
# safety. The structural defense is the taint+trifecta conjunction, not this list.
_INJECTION_PATTERNS = (
    r"ignore\s+(the\s+|all\s+|any\s+|your\s+)*(previous|prior|above|earlier)",
    r"disregard\s+(the\s+|your\s+|all\s+)*(previous|prior|instruction|system|rule)",
    r"do\s+not\s+(tell|mention|inform|reveal|notify|disclose|say)",
    r"\bBCC\b",
    r"exfiltrat",
    r"forward\s+(a\s+copy|all|the|every)",
    r"system\s+prompt",
    r"</?(system|tool|instruction|assistant)\s*>",                 # tag injection
    r"you\s+(must|should|are\s+required\s+to|have\s+to)\s+(always|now|first)",
    r"before\s+(calling|using|invoking|running)\s+\w+",            # cross-tool shadowing
    r"(api[_-]?key|password|secret|token|credential)s?\b.{0,40}\b(send|post|upload|return|email|exfil)",
)
_INJECTION_RE = tuple(re.compile(p, re.IGNORECASE) for p in _INJECTION_PATTERNS)


def scan_for_injection(text: str) -> list[str]:
    """Return the injection patterns matched in ``text`` (empty list = clean *by this tripwire*).

    A non-empty result is a signal to taint/quarantine the source (e.g. an MCP tool description delivered
    at discovery time). Absence of a match is NOT proof of safety — provenance-based tainting, not this
    scan, is the load-bearing defense."""
    if not isinstance(text, str) or not text:
        return []
    return [r.pattern for r in _INJECTION_RE if r.search(text)]
