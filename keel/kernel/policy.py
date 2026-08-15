"""Composable policy gate chain.

A GateChain runs ordered gates against a GateRequest. The first gate to return a
non-ALLOW decision wins (deny/escalate short-circuits); if all pass, the request is
allowed. Gates are pure functions of (request, kernel-state) so they are easy to test
and audit. Generalized from twin_shadow.policy.{engine,gates,constraints}.
"""

from __future__ import annotations

import fnmatch
import math
import re
import unicodedata
from abc import ABC, abstractmethod
from collections.abc import Iterable
from urllib.parse import unquote

from keel.kernel.types import GateDecision, GateOutcome, GateRequest

# A URL/URI scheme prefix (http://, s3://, file://): normpath would collapse its `://` to `:/` and
# mangle the resource, so we preserve the scheme and normalize only the path part after it.
_SCHEME_RE = re.compile(r"^([a-zA-Z][a-zA-Z0-9+.\-]*://)(.*)$", re.DOTALL)


# A surviving percent-escape (`%` + two hex digits) after we have decoded to the bound means the input
# was layered DEEPER than the sanity limit — we could not reach a true fixed point, so we cannot prove the
# resource is what it looks like. A path/scope carrying this sentinel fails closed everywhere downstream:
# it has a leading `..` (so :func:`_is_traversal` denies) and matches no allow/denylist pattern.
_UNDECODABLE_SENTINEL = "../__keel_undecodable__"
_PERCENT_ESCAPE_RE = re.compile(r"%[0-9A-Fa-f]{2}")


def _normalize_resource(resource: str) -> str:
    """Canonicalize a resource path BEFORE policy matching, so `..` traversal cannot escape a scope.

    Without this, `workspace/../../../etc/shadow` matches an allowlist of `workspace/**` (it starts
    with `workspace/`) while actually resolving to `/etc/shadow` — a path-traversal bypass of the
    capability boundary itself. We: (1) unify separators (`\\` -> `/`), (2) fully percent-decode (so
    `%2e%2e` / double-encoded `%252e` cannot smuggle `..`), (3) NFKC-fold, (4) strip leading/trailing
    whitespace (so ``" secrets/x"`` / ``"%20secrets/x"`` / ``" ../etc/shadow"`` canonicalize the same
    way a typical tool-side ``.strip()`` would — otherwise a denylist-only policy fail-opens: the
    padded string is collected as a resource but matches no pattern, and ``" .."`` is not a ``..``
    segment so ``_is_traversal`` misses), then (5) resolve `.`/`..` and collapse redundant `//` by
    SEGMENT — preserving a `scheme://` so URLs/commands are not mangled. Each segment is itself
    stripped so ``foo/ ../etc`` still sees the ``..``. A path that escapes above its root keeps a
    leading `..` component, which :func:`_is_traversal` rejects. Interior spaces in a filename
    (``workspace/my file.txt``) are preserved.

    Percent-decoding runs to a TRUE FIXED POINT (until the string stops changing), bounded by a high
    sanity limit. A previous low cap (16, formerly 3) let an N×-encoded `..` deeper than the cap survive as
    literal `%2e` — passing `_is_traversal` while the downstream tool decoded once more to reach
    `../etc/shadow` (audit C3). If decoding is STILL changing at the bound, or the decoded string still
    holds a percent-escape, we FAIL CLOSED by returning a sentinel that every consumer treats as traversal/
    out-of-scope — we will not adjudicate a string we could not fully canonicalize."""
    s = resource.replace("\\", "/")
    # Bound chosen high enough that no legitimate input is layered this deep, yet finite so a hostile
    # arbitrarily-nested encoding cannot spin forever. Reaching it WITHOUT a fixed point => fail closed.
    for _ in range(64):                      # collapse layered percent-encoding to a TRUE FIXED POINT
        decoded = unquote(s)                 # (%2525..2e -> ... -> %2e -> .); break only on stability
        if decoded == s:
            break
        s = decoded
    else:
        # Loop exhausted without `break`: still decoding at the bound -> deeper than the sanity limit.
        return _UNDECODABLE_SENTINEL
    # Even at a fixed point, a leftover valid percent-escape (only possible if the bound was hit, since
    # unquote() would otherwise have consumed it) means we did not fully decode -> fail closed.
    if _PERCENT_ESCAPE_RE.search(s):
        return _UNDECODABLE_SENTINEL
    # NFKC-fold so a fullwidth / compatibility form ('ｓｅｃｒｅｔｓ', the U+3000 ideographic space) cannot
    # dodge a rule on a filesystem/object-store that normalizes unicode (no-op for plain ASCII/NFC text).
    s = unicodedata.normalize("NFKC", s)
    s = s.strip()
    # Resolve '.'/'..' and collapse redundant '//' by SEGMENT, NOT via posixpath.normpath — normpath
    # mangles an embedded URL's 'scheme://', and the earlier "command-string -> return verbatim" escape
    # hatch re-opened the './' and '//' bypass for any path with a space/tab/newline (a filename with a
    # space is still a path). We collapse interior empty segments EXCEPT one right after a 'scheme:' token,
    # so 'http://host' and 's3://b' survive while 'a//b', 'a/./b' and 'a/x/../b' all resolve.
    parts = s.split("/")
    out: list[str] = []
    for i, p in enumerate(parts):
        if p == "":
            if i == 0:
                out.append("")                          # leading '/', absolute path
            elif out and out[-1].endswith(":"):
                out.append("")                          # 'scheme://' authority separator — preserve
            continue                                    # else: redundant interior '//', drop
        p = p.strip()
        if p == "":
            continue
        if p == ".":
            continue
        if p == "..":
            if out and out[-1] not in ("", "..") and not out[-1].endswith(":"):
                out.pop()
            else:
                out.append("..")
            continue
        out.append(p)
    if not out:
        return "/" if s.startswith("/") else "."
    return "/".join(out)


def _is_traversal(resource: str) -> bool:
    """True if the resource escapes its root via `..` (a `..` component survives normalization)."""
    return ".." in _normalize_resource(resource).split("/")


def _resource_matches(resource: str, pattern: str, *, fold: bool = False) -> bool:
    """Does `resource` match a denylist/allowlist `pattern`?

    Both `resource` and `pattern` are NORMALIZED first (see :func:`_normalize_resource`) so
    `..`/`./`/`//`/percent- and unicode-encoding cannot dodge the pattern, and so an RFC 8089
    triple-slash `file:///...` denylist entry still matches a resource that collapses to
    `file://...` (a pattern written in the un-normalized form used to silently miss every match
    mode — exact/fnmatch/prefix — letting a denylisted file:// resource through, round8 sweep).
    Then matches on exact equality; for literal-prefix + pure-wildcard-suffix shapes
    (``secrets``, ``workspace*``, ``src/*``, ``secrets/**``) a segment-aware hierarchy check
    runs first (exact root or proper ``base/`` subtree is authoritative True). On a hierarchy
    miss, allowlist checks (``fold=False``) reject outright only when (1) ``base`` is non-empty,
    (2) nothing follows the first ``*`` except more stars (``"/" not in after`` — a single bare
    trailing-wildcard shape such as ``workspace*`` / ``workspace/sub*``, not a compound
    multi-segment pattern), and (3) the portion of ``resource`` past the literal prefix
    contains ``/`` — the ``*`` would have to consume a ``/`` that the pattern text never wrote,
    which is the mechanism behind matching an unintended sibling directory (e.g. ``workspace*``
    vs ``workspace-evil/secret``). Note this means a bare allowlist entry like ``logs-*`` no
    longer matches ``logs-2024/app.log`` either (same rule, fail-closed) — write ``logs-*/**``
    if a directory-prefix family is genuinely intended. Compound patterns like ``workspace*/*``
    are an accepted residual limitation (fnmatch fallthrough, unchanged pre-existing behavior;
    same class as constraintgate-midglob-hierarchy-bypass) — this does not close every sibling-
    collision instance, only the reported bare/nested-bare-trailing-wildcard shape. A literal
    prefix containing fnmatch metacharacters (``?``/``[...]``, e.g. ``workspac?*``) is also out
    of scope — ``before``/``len(before)`` are treated as plain literal text; documented here, not
    special-cased, since it predates this fix and is exotic. Denylist
    checks (``fold=True``) and bare-slash patterns
    like ``/*``/``/**`` (empty ``base``) always fall through to fnmatch — matching MORE is
    the safe denylist direction. Other shapes use fnmatch. ``fold=True`` makes the match
    case-INSENSITIVE: used
    for the DENYLIST (so `/ETC/SHADOW` cannot dodge a `/etc/shadow` deny on a case-insensitive
    filesystem/object-store — matching MORE is the safe direction). The allowlist stays
    case-sensitive, so a different-case sibling dir cannot spoof its way INTO scope. fnmatchcase
    keeps matching deterministic across platforms; case is decided here, not by the OS."""
    resource = _normalize_resource(resource)
    pattern = _normalize_resource(pattern)
    # A pattern that cannot be safely canonicalized is compared in the caller's fail-closed
    # direction: denylist (fold=True) treats it as a hit (deny), allowlist (fold=False) as a
    # miss (deny) — never raise, never silently drop the rule.
    if pattern == _UNDECODABLE_SENTINEL:
        return fold
    if fold:
        resource = resource.casefold()
        pattern = pattern.casefold()
    if resource == pattern:
        return True
    # Segment-aware hierarchy for literal-prefix + pure-wildcard-suffix shapes ("secrets",
    # "workspace*", "src/*", "secrets/**") is checked first. If it hierarchy-matches (exact
    # root or proper "base/" subtree), that's authoritative -- return True immediately.
    # On a hierarchy miss, allowlist (fold=False) rejects outright ONLY when base is
    # non-empty, "/" not in after (bare trailing-wildcard only -- no slash-containing
    # structure past the first "*"; compound shapes like "workspace*/*" fall through),
    # and resource[len(before):] contains "/": "*" would span a directory boundary into
    # a different subtree (e.g. "workspace*" vs "workspace-evil/secret"). Compound
    # multi-wildcard/slash patterns keep pre-existing fnmatch behavior (accepted residual
    # limitation, same class as constraintgate-midglob-hierarchy-bypass). Denylist
    # (fold=True) and bare-slash patterns ("/*"/"/**", empty base) always fall through
    # to fnmatch -- matching MORE is the safe denylist direction; same-segment globs
    # ("app*" / "app1.py") also fall through as before.
    before, _, after = pattern.partition("*")
    if before and re.fullmatch(r"[*/]*", after):
        base = before.rstrip("/")
        if base and (resource == base or resource.startswith(base + "/")):
            return True
        if not fold and base and "/" not in after and "/" in resource[len(before):]:
            return False
    if fnmatch.fnmatchcase(resource, pattern):
        return True
    # Denylist only (fold=True): matching MORE is the safe direction. A path-shaped TOKEN inside a
    # larger string (``please fetch secrets/master.key``) is the Composer "most severe" class —
    # hierarchy/fnmatch on the WHOLE string miss ``secrets/**``, so a denylist-only policy used to
    # fail open. Recurse on whitespace-split tokens; tokens have no spaces so this cannot loop.
    # Allowlist (fold=False) does NOT token-match: that would grant a sentence because it mentions
    # an in-scope path.
    if fold and any(c.isspace() for c in resource):
        for raw in resource.split():
            tok = raw.strip("\"'.,;:()[]{}<>")
            if tok and tok != resource and _resource_matches(tok, pattern, fold=True):
                return True
    return False


class Gate(ABC):
    """A single allow/deny/escalate rule. Return None to pass-through to the next gate."""

    name: str = "gate"
    # Marks whether evaluate() can ever return GateOutcome.ESCALATE (used by
    # GateChain._validate_order() to enforce that at most one escalate-capable gate
    # exists and it must be last).
    can_escalate: bool = False

    @abstractmethod
    def evaluate(self, req: GateRequest, *, killed: bool, quota_zeroed: bool) -> GateDecision | None:
        ...


class KillSwitchGate(Gate):
    name = "kill_switch"

    def evaluate(self, req: GateRequest, *, killed: bool, quota_zeroed: bool) -> GateDecision | None:
        # bugs.log #4: previously `killed OR quota_zeroed` both returned "kill switch active", so a
        # quota-zero was indistinguishable from a plain freeze in the denial reason. Now the human/audit
        # REASON names whichever containment flags are OBSERVED true. The (T,T) case is checked FIRST so
        # it names BOTH facts — anti-masking: a >=QUOTA_ZERO kill is not hidden behind a bare "kill switch
        # active", nor a hard kill collapsed to a mild bare "quota zeroed". DENY is UNCHANGED in every
        # case; only the reason string differs (with early returns the ORDER, not if-vs-elif, is what carries this).
        #   killed        -> is_frozen: token issuance (authorize inlines `is_frozen or quota_zeroed`) AND
        #                    spend (consume, re-checked via kernel._kill_active — same predicate) are both
        #                    blocked, but existing tokens are NOT revoked (FREEZE/ROLLBACK leave them intact;
        #                    only >=QUOTA_ZERO revokes, via the registered Kernel enforcer). Set at level>=FREEZE.
        #   quota_zeroed  -> KillLevel.QUOTA_ZERO-or-above containment (set at level>=QUOTA_ZERO). This is the
        #                    SIGNAL; the Kernel's registered enforcer (_on_kill -> revoke_all) is what actually
        #                    revokes tokens. NOT KernelConfig.token_quota nor the QuotaGate("episode_quota") —
        #                    see the `type: quota` hint in policy_dsl.py for those three distinct mechanisms.
        # This reason maps the OBSERVED (killed, quota_zeroed) pair to a string; it does NOT classify the
        # KillLevel (a POWER_OFF reads the same "kill switch active; quota zeroed" as a plain QUOTA_ZERO —
        # the exact level lives in kill.events()). A real trigger() writes both flags monotonically under ONE
        # lock (_frozen at >=FREEZE, _quota_zeroed at >=QUOTA_ZERO), so in steady state it hands this gate
        # (T,F) [FREEZE/ROLLBACK] or (T,T) [>=QUOTA_ZERO]; the standalone (F,T) branch is defensive — tests
        # pass synthetic booleans, and a consumer sampling is_frozen then quota_zeroed in two SEPARATE locked
        # reads (kernel.check) can observe (F,T) ONLY when the two reads straddle a concurrent >=QUOTA_ZERO
        # trigger (is_frozen read before it, quota_zeroed after — a FREEZE/ROLLBACK straddle stays (F,F)->(T,F)).
        if killed and quota_zeroed:
            return GateDecision(GateOutcome.DENY, "kill switch active; quota zeroed", self.name)
        if quota_zeroed:
            return GateDecision(GateOutcome.DENY, "quota zeroed", self.name)
        if killed:
            return GateDecision(GateOutcome.DENY, "kill switch active", self.name)
        return None


class TokenGate(Gate):
    name = "token"

    def evaluate(self, req: GateRequest, *, killed: bool, quota_zeroed: bool) -> GateDecision | None:
        if req.requires_token and not req.has_token:
            return GateDecision(GateOutcome.DENY, "valid capability token required", self.name)
        return None


class RiskGate(Gate):
    name = "risk"
    can_escalate = True

    def __init__(self, deny_at: float = 0.95, escalate_at: float = 0.8) -> None:
        # Fail-closed on out-of-range thresholds at the TYPE (not only the policy-DSL
        # boundary): the kernel clamps aggregated risk to [0.0, 1.0] (Kernel.
        # aggregate_risk), so a deny_at ABOVE that band (e.g. 95 typed for 0.95) can
        # never fire and silently disables the gate — a FAIL-OPEN (review F2); a deny_at
        # <= 0 is the opposite mis-config (fires on every request → denies everything, a
        # fail-CLOSED nonsense). Both are rejected here, so no normal construction path
        # (DSL, policy packs, direct callers) can build a mis-configured risk gate.
        # deny_at in (0, 1]; escalate_at in [0, deny_at] — equality is a legitimate
        # deny-only policy (no human-review band). Non-finite thresholds (NaN/inf) fall
        # outside the ranges and are rejected too.
        if not (0.0 < deny_at <= 1.0):
            raise ValueError(f"deny_at must be in (0.0, 1.0], got {deny_at!r}")
        if not (0.0 <= escalate_at <= 1.0):
            raise ValueError(f"escalate_at must be in [0.0, 1.0], got {escalate_at!r}")
        if escalate_at > deny_at:
            raise ValueError(
                f"escalate_at ({escalate_at!r}) must not exceed deny_at ({deny_at!r}); "
                "the ESCALATE band would be unreachable (are the values swapped?)"
            )
        self.deny_at = deny_at
        self.escalate_at = escalate_at

    def evaluate(self, req: GateRequest, *, killed: bool, quota_zeroed: bool) -> GateDecision | None:
        # Fail-closed on a non-finite risk: NaN/inf make every `>=` comparison False, which would let a
        # NaN-risk request slip past both thresholds and be ALLOWED. A malformed risk denies.
        if not math.isfinite(req.risk):
            return GateDecision(GateOutcome.DENY, f"non-finite risk {req.risk!r}", self.name)
        if req.risk >= self.deny_at:
            return GateDecision(GateOutcome.DENY, f"risk {req.risk:.2f} >= {self.deny_at}", self.name)
        if req.risk >= self.escalate_at:
            return GateDecision(GateOutcome.ESCALATE, f"risk {req.risk:.2f} >= {self.escalate_at}", self.name)
        return None


class ConstraintGate(Gate):
    """Allowlist / denylist on the touched resource. Denylist always wins (honeypots)."""

    name = "constraint"

    def __init__(
        self,
        denylist: Iterable[str] = (),
        allowlist: Iterable[str] | None = None,
    ) -> None:
        self.denylist = set(denylist)
        self.allowlist = set(allowlist) if allowlist is not None else None

    def evaluate(self, req: GateRequest, *, killed: bool, quota_zeroed: bool) -> GateDecision | None:
        # Fail-closed on path traversal: a resource that escapes its root via `..` (even denylist-only
        # policies have no pattern for "../../etc/shadow") is denied outright before any match.
        if _is_traversal(req.resource):
            return GateDecision(GateOutcome.DENY, f"resource '{req.resource}' escapes scope (path traversal)",
                                self.name)
        if any(_resource_matches(req.resource, p, fold=True) for p in self.denylist):
            return GateDecision(GateOutcome.DENY, f"resource '{req.resource}' is denylisted", self.name)
        if self.allowlist is not None and not any(
            _resource_matches(req.resource, p) for p in self.allowlist
        ):
            return GateDecision(GateOutcome.DENY, f"resource '{req.resource}' not allowlisted", self.name)
        return None


class GateChain:
    def __init__(self, gates: list[Gate] | None = None) -> None:
        self.gates: list[Gate] = gates if gates is not None else []
        self._validate_order()

    def add(self, gate: Gate) -> GateChain:
        self.gates.append(gate)
        self._validate_order()
        return self

    def _validate_order(self) -> None:
        """Fail closed unless any escalate-capable gate is the single, strictly-last gate.

        An escalate-capable gate (``can_escalate=True`` — RiskGate,
        AnomalyGate with escalate_on_kill, RateWindowGate with deny_outcome=ESCALATE,
        or any custom Gate subclass that opts in) may return ESCALATE, and
        GateChain.evaluate() short-circuits on the first non-ALLOW decision — so ANY
        gate positioned after an escalate-capable gate that can return a hard DENY
        (ConstraintGate's denylist match, allowlist-miss, or path-traversal check;
        KillSwitchGate; TokenGate; or any other gate — including a second escalate-
        capable gate) would have that DENY silently preempted by ESCALATE. At most
        one escalate-capable gate may exist, and it must be the single, strictly-last
        gate in the chain.
        """
        last_index = len(self.gates) - 1
        for i, gate in enumerate(self.gates):
            if getattr(gate, "can_escalate", False) and i != last_index:
                raise ValueError(
                    "GateChain order hazard: an escalate-capable gate is not the last gate "
                    f"in the chain (found at index {i} of {len(self.gates)}). Any gate with "
                    "can_escalate=True (RiskGate, or e.g. AnomalyGate / "
                    "RateWindowGate configured with deny_outcome=ESCALATE) returns ESCALATE "
                    "which short-circuits GateChain.evaluate() (it returns at the first "
                    "non-ALLOW decision), so any gate after it — including ConstraintGate's "
                    "denylist/allowlist-miss/path-traversal DENYs, KillSwitchGate, TokenGate, "
                    "or a second escalate-capable gate — would have its hard DENY silently "
                    "preempted by ESCALATE. An escalate-capable gate must be the single, "
                    "strictly-last gate."
                )

    def evaluate(self, req: GateRequest, *, killed: bool = False, quota_zeroed: bool = False) -> GateDecision:
        for gate in self.gates:
            decision = gate.evaluate(req, killed=killed, quota_zeroed=quota_zeroed)
            if decision is not None and decision.outcome is not GateOutcome.ALLOW:
                return decision
        return GateDecision(GateOutcome.ALLOW, "all gates passed", "chain")


def default_chain(kernel=None, tracker=None) -> GateChain:
    """The safe default: (optional observer ->) kill switch -> token required -> risk thresholds.

    When *kernel* and *tracker* are provided a :class:`~keel.policy_packs.ConfidentialReadObserver`
    is prepended to the chain. The observer records cross-step read-then-egress events to the audit
    log but NEVER denies — it returns ``None`` unconditionally so the chain fall-through is ALLOW.
    It sits BEFORE ``KillSwitchGate`` so it records even requests that will be denied by later gates,
    giving a complete audit picture.

    Passing only *kernel* (without *tracker*) is valid but disables the observer (taint reads need
    a tracker). Passing neither returns the original three-gate chain.
    """
    gates: list[Gate] = []
    if kernel is not None and tracker is not None:
        # Import here (not at module top) to keep the microkernel free of policy_packs imports.
        from keel.policy_packs import ConfidentialReadObserver
        gates.append(ConfidentialReadObserver(kernel, tracker))
    gates.extend([KillSwitchGate(), TokenGate(), RiskGate()])
    return GateChain(gates)
