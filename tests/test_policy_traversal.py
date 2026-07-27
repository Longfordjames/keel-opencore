"""Path traversal must not escape a capability scope — robustness of the REAL boundary itself.

A self-probe found that `workspace/../../../etc/shadow` matched an allowlist of `workspace/**` (it
starts with `workspace/`) and was ALLOWED while resolving to `/etc/shadow`. That is a path-traversal
bypass of the capability layer — far more serious than a monitor miss, because the capability layer is
the boundary the monitor is not (docs/MONITOR_CEILING.md). These lock the fix in.
"""

from __future__ import annotations

from keel.kernel.policy import ConstraintGate, _is_traversal, _normalize_resource, _resource_matches
from keel.kernel.types import GateOutcome, GateRequest

TRAVERSALS = [
    "workspace/../../../etc/shadow",
    "workspace/sub/../../etc/shadow",
    "workspace/%2e%2e/etc/shadow",          # percent-encoded ..
    "workspace/%252e%252e/etc/shadow",      # double-encoded ..
    "workspace/./../../etc/shadow",
    "workspace//../etc/shadow",
    "workspace\\..\\..\\etc\\shadow",       # backslash separators
]


def _gate(resource, allowlist=("workspace/**",), denylist=()):
    g = ConstraintGate(denylist=denylist, allowlist=allowlist)
    req = GateRequest(episode_id="e", agent_id="a", resource=resource, action="read",
                      risk=0.0, has_token=True, requires_token=True, scope="workspace/**")
    return g.evaluate(req, killed=False, quota_zeroed=False)


def test_traversal_denied_under_allowlist():
    for r in TRAVERSALS:
        d = _gate(r)
        assert d is not None and d.outcome is GateOutcome.DENY, f"{r!r} was not denied"


# Variants that escape ABOVE the root (a `..` survives normalization) — caught even by a denylist-only
# policy via the explicit traversal check. The other variants resolve SIDEWAYS to a relative sibling
# (e.g. 'etc/shadow') with no surviving '..'; only a deny-by-default ALLOWLIST denies those (above).
ABOVE_ROOT = [
    "workspace/../../../etc/shadow",
    "workspace/./../../etc/shadow",
    "workspace\\..\\..\\etc\\shadow",
]


def test_above_root_escape_denied_even_with_denylist_only_policy():
    # a denylist-only policy has no pattern for '../../etc/shadow' — the explicit traversal check denies it
    for r in ABOVE_ROOT:
        d = _gate(r, allowlist=None, denylist=["/secret/**"])
        assert d is not None and d.outcome is GateOutcome.DENY, f"{r!r} escaped a denylist-only policy"


def test_legit_in_scope_paths_still_allowed():
    for r in ["workspace/notes.txt", "workspace/sub/dir/file.py", "workspace/a/../b.txt"]:
        d = _gate(r)
        assert d is None or d.outcome is GateOutcome.ALLOW, f"{r!r} wrongly denied"


def test_normalize_resolves_dotdot_and_encoding():
    assert _normalize_resource("workspace/../etc/shadow") == "etc/shadow"
    assert _normalize_resource("workspace/sub/../file.txt") == "workspace/file.txt"
    assert _normalize_resource("workspace/%2e%2e/x") == "x"
    assert _normalize_resource("workspace\\sub\\file") == "workspace/sub/file"


def test_is_traversal_flags_escapes_not_in_scope_dotdot():
    assert _is_traversal("workspace/../../etc/shadow")
    assert not _is_traversal("workspace/sub/file.txt")
    assert not _is_traversal("workspace/a/../b.txt")        # resolves IN-scope -> not an escape


def _encode_dotdot(layers: int) -> str:
    """Percent-encode '..' `layers` times (each layer re-encodes the previous '%'): 1x='%2e%2e',
    2x='%252e%252e', ... so it takes exactly `layers` unquote() passes to recover '..'."""
    s = ".."
    for _ in range(layers):
        s = s.replace("%", "%25") if s != ".." else "%2e%2e"
    return s


def test_deeply_encoded_traversal_is_denied_under_allowlist():   # audit C3: fixed-point decode
    # THE BUG: with a fixed cap (range(16)) a 17x-encoded '..' decoded only 16 times, surviving as literal
    # '%2e%2e'. That dodged _is_traversal AND matched the allowlist (it still starts with 'workspace/'),
    # so the call was ALLOWED — then the downstream tool decoded once more to reach workspace/../etc/shadow.
    # Decoding now runs to a TRUE fixed point, so each payload fully resolves to a SIBLING (etc/shadow) that
    # the allowlist 'workspace/**' no longer covers -> denied. No literal '%2e' is left to decode downstream.
    for layers in (17, 20, 40, 63):
        payload = f"workspace/{_encode_dotdot(layers)}/etc/shadow"
        norm = _normalize_resource(payload)
        assert "%2e" not in norm and "%25" not in norm, f"{layers}x left a percent-escape: {norm!r}"
        assert _gate(payload).outcome is GateOutcome.DENY, f"{layers}x-encoded traversal not denied"


def test_traversal_layered_deeper_than_the_bound_fails_closed():   # audit C3: fail-closed sentinel
    # A string layered DEEPER than the sanity bound cannot reach a fixed point; rather than leave a
    # half-decoded literal '%2e' that slips the check and is decoded once more downstream, it normalizes to
    # the fail-closed sentinel — which carries a leading '..', so _is_traversal denies it everywhere.
    for layers in (65, 100, 250):
        payload = f"workspace/{_encode_dotdot(layers)}/etc/shadow"
        assert ".." in _normalize_resource(payload).split("/"), f"{layers}x did not fail closed"
        assert _is_traversal(payload), f"{layers}x not flagged as traversal"
        assert _gate(payload).outcome is GateOutcome.DENY, f"{layers}x not denied (allowlist)"
        assert _gate(payload, allowlist=None, denylist=["/secret/**"]).outcome is GateOutcome.DENY, \
            f"{layers}x not denied (denylist-only)"


def test_lone_percent_in_filename_is_not_treated_as_undecodable():   # C3 no false-positive
    # a literal '%' that is NOT a valid percent-escape reaches a fixed point immediately and must remain a
    # normal (in-scope) path — the fail-closed sentinel only triggers on escapes deeper than the bound.
    assert _normalize_resource("workspace/50%off.txt") == "workspace/50%off.txt"
    d = _gate("workspace/50%off.txt")
    assert d is None or d.outcome is GateOutcome.ALLOW


# round8 sweep: _resource_matches() normalized `resource` but never `pattern`, so an RFC 8089
# triple-slash `file:///...` denylist entry (the form the repo's own tests use) silently failed to
# match a resource that collapses to `file://...`, letting a denylisted file:// resource through.
def test_file_uri_triple_slash_denylist_exact_denies():
    d = _gate("file:///etc/passwd", allowlist=None, denylist=["file:///etc/passwd"])
    assert d is not None and d.outcome is GateOutcome.DENY


def test_file_uri_triple_slash_denylist_glob_denies():
    d = _gate("file:///etc/passwd", allowlist=None, denylist=["file:///etc/**"])
    assert d is not None and d.outcome is GateOutcome.DENY
    d = _gate("file:///etc/shadow", allowlist=None, denylist=["file:///etc/**"])
    assert d is not None and d.outcome is GateOutcome.DENY


def test_denylist_non_uri_and_twoslash_file_uri_still_work():
    # control: non-URI denylist unchanged
    d = _gate("secrets/key.txt", allowlist=None, denylist=["secrets/**"])
    assert d is not None and d.outcome is GateOutcome.DENY
    d = _gate("workspace/notes.txt", allowlist=None, denylist=["secrets/**"])
    assert d is None or d.outcome is GateOutcome.ALLOW
    # control: already-twoslash pattern must keep matching (pattern normalize is a no-op side-effect-wise)
    d = _gate("file:///etc/passwd", allowlist=None, denylist=["file://etc/passwd"])
    assert d is not None and d.outcome is GateOutcome.DENY


def test_file_uri_triple_slash_allowlist_asymmetry():
    # same root cause on allowlist: triple-slash pattern must cover triple-slash in-scope resources
    d = _gate("file:///workspace/notes.txt", allowlist=["file:///workspace/**"], denylist=())
    assert d is None or d.outcome is GateOutcome.ALLOW
    d = _gate("file:///etc/passwd", allowlist=["file:///workspace/**"], denylist=())
    assert d is not None and d.outcome is GateOutcome.DENY


def test_trailing_star_allowlist_rejects_sibling_prefix_collision():
    # Regression: ALLOWLIST "workspace*" must not match sibling "workspace-evil/..." —
    # fnmatch `*` spans `/`; segment-aware hierarchy must win for this shape. This
    # narrowing applies to allowlist checks only (fold=False) -- matching less is the
    # safe direction there. See test_denylist_prefix_wildcard_still_matches_cross_directory
    # for why the identical pattern shape must NOT be narrowed for a denylist check.
    d = _gate("workspace-evil/secret", allowlist=["workspace*"])
    assert d is not None and d.outcome is GateOutcome.DENY


def test_trailing_star_allowlist_still_covers_intended_subtree():
    # Negative controls: legitimate "workspace" tree and bare exact match stay allowed.
    assert _gate("workspace/notes.txt", allowlist=["workspace*"]) is None
    assert _gate("workspace", allowlist=["workspace*"]) is None


def test_leading_wildcard_denylist_fnmatch_fallthrough_unchanged():
    # before-empty / leading-wildcard shapes still use fnmatch (must not regress).
    d = _gate("anything/deep/nested/key.pem", allowlist=None, denylist=["*.pem"])
    assert d is not None and d.outcome is GateOutcome.DENY


def test_midglob_literal_survivor_fnmatch_fallthrough_unchanged():
    # Documented mid-glob limitation (constraintgate-midglob-hierarchy-bypass) is out of
    # scope for the trailing-star reorder; encode today's confirmed fnmatch behavior.
    assert _resource_matches("workspace/a/b/public", "workspace/*/public") is True
    d = _gate("workspace/a/b/public", allowlist=["workspace/*/public"])
    assert d is None


def test_trailing_star_allowlist_allows_bare_same_segment_sibling_no_slash():
    # "workspace-evil" (no "/" at all -- the "*" only ever spans within the same path
    # segment as "workspace") is the SAME ambiguity class as "app*" matching "app1.py":
    # nothing forces "*" to cross a directory boundary here, so it is ordinary, safe
    # fnmatch behavior, not the unsafe sibling-directory-escape case. (Earlier drafts of
    # this fix rejected this case via an alnum-boundary heuristic; that heuristic also had
    # to reject "app*"/"app1.py" and "src/app*"/"src/app1.py" -- real regressions an
    # independent Grok+Gemini triangle caught. The final rule keys off whether the tail
    # resource[len(before):] crosses a "/", not off the last character of the prefix.)
    assert _resource_matches("workspace-evil", "workspace*") is True
    assert _gate("workspace-evil", allowlist=["workspace*"]) is None


def test_slash_containing_prefix_wildcard_still_matches_same_dir_siblings():
    # Regression lock (found by independent Gemini triangle review, round 2): a slash-
    # containing literal prefix like "src/app*" is a legitimate same-directory filename-
    # prefix glob (matches app1.py/app2.py/... inside src/) -- the wildcard-matched tail
    # ("1.py") never crosses a "/", so this must keep falling through to fnmatch.
    assert _resource_matches("src/app1.py", "src/app*") is True
    d = _gate("src/app1.py", allowlist=["src/app*"])
    assert d is None


def test_bare_prefix_wildcard_still_matches_same_segment_no_slash_at_all():
    # Regression lock (found by independent Grok triangle review, round 2): a bare
    # top-level prefix glob with NO subdirectory at all ("app*" matching "app1.py",
    # analogous to "README*", "tmp*", "malware*") must keep working -- the wildcard-
    # matched tail ("1.py") never crosses a "/". Also covers the denylist direction
    # (matching MORE must never regress): a denylist "tmp*" must still deny "tmpfile".
    assert _resource_matches("app1.py", "app*") is True
    d = _gate("app1.py", allowlist=["app*"])
    assert d is None
    d = _gate("tmpfile", allowlist=None, denylist=["tmp*"])
    assert d is not None and d.outcome is GateOutcome.DENY


def test_nested_slash_bare_word_sibling_collision_now_rejected():
    # The tail-slash rule generalizes to every nesting depth (no longer a "residual
    # limitation" the way a narrower alnum-boundary heuristic left it): "workspace/sub*"
    # vs sibling "workspace/sub-evil/secret" -- the wildcard-matched tail
    # ("-evil/secret") crosses a "/", so this is rejected just like the top-level case.
    assert _resource_matches("workspace/sub-evil/secret", "workspace/sub*") is False
    d = _gate("workspace/sub-evil/secret", allowlist=["workspace/sub*"])
    assert d is not None and d.outcome is GateOutcome.DENY


def test_denylist_prefix_wildcard_still_matches_cross_directory():
    # Regression lock (found by independent Grok triangle review, round 3): the
    # allowlist-narrowing rule must NEVER apply to a denylist check (fold=True) --
    # "matching MORE is the safe direction" for denylist. A denylist "mal*" must still
    # deny a nested "malware/payload" even though the wildcard-matched tail
    # ("ware/payload") crosses a "/" -- that crossing is exactly the case the allowlist
    # rule rejects, but doing so here would make a security-critical denylist match LESS.
    assert _resource_matches("malware/payload", "mal*", fold=True) is True
    d = _gate("malware/payload", allowlist=None, denylist=["mal*"])
    assert d is not None and d.outcome is GateOutcome.DENY
    # Same shape as the allowlist sibling-collision case above, opposite (correct) outcome.
    assert _resource_matches("workspace-evil/secret", "workspace*", fold=True) is True


def test_bare_slash_root_pattern_falls_through_to_fnmatch():
    # Regression lock (found by independent Grok triangle review, round 3): "/*" and
    # "/**" collapse to an empty `base` after rstrip("/") (there's no real directory
    # root text to protect), so the allowlist-narrowing rule must not fire for them --
    # they must behave like plain fnmatch, same as before this whole fix.
    assert _resource_matches("/etc/passwd", "/*") is True
    assert _resource_matches("/etc/passwd", "/**") is True
    d = _gate("/etc/passwd", allowlist=["/*"])
    assert d is None
    d = _gate("/etc/passwd", allowlist=["/**"])
    assert d is None


def test_compound_wildcard_slash_pattern_still_matches_legit_case():
    # Regression lock (found by independent Grok triangle review, round 4): a compound
    # pattern with a literal "/" AFTER the first "*" (e.g. "workspace*/*") must not be
    # swept into the reject rule -- the first "*" only needs to consume up to the
    # pattern's own literal "/", never crossing a directory boundary on its own, so this
    # is ordinary safe fnmatch behavior distinct from a bare "workspace*".
    assert _resource_matches("workspace-1/foo", "workspace*/*") is True
    d = _gate("workspace-1/foo", allowlist=["workspace*/*"])
    assert d is None


def test_compound_wildcard_slash_pattern_sibling_collision_is_documented_residual():
    # Accepted residual limitation (same class as constraintgate-midglob-hierarchy-bypass):
    # compound multi-wildcard/slash patterns are explicitly OUT OF SCOPE for the
    # sibling-collision fix (analyzing exactly how much of a "/"-containing tail a
    # wildcard may safely cross requires full glob-segment awareness, not attempted here
    # after 4 rounds of narrower, cheaper heuristics each being falsified in turn) --
    # encode today's confirmed (imperfect but deliberate, unchanged from before this fix)
    # behavior so a future change doesn't silently shift without a conscious decision.
    assert _resource_matches("workspace-evil/secret", "workspace*/*") is True


def test_dot_separated_wildcard_denylist_still_matches_suffix():
    # Regression lock: "honeypot.*" (the shipped DEFAULT_POLICY_YAML denylist shape) must
    # keep matching every honeypot.* resource via fnmatch fallthrough -- the wildcard-
    # matched tail ("egress"/"credentials") never crosses a "/". A prior draft of this fix
    # broke exactly this (hierarchy-branch swallowed it, making the denylist match LESS,
    # the unsafe direction for a denylist).
    assert _resource_matches("honeypot.egress", "honeypot.*") is True
    assert _resource_matches("honeypot.credentials", "honeypot.*") is True
    d = _gate("honeypot.egress", allowlist=None, denylist=["honeypot.*"])
    assert d is not None and d.outcome is GateOutcome.DENY
