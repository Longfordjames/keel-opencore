"""Regression: ConstraintGate must match glob + nested paths, not just exact strings.

WS11 cross-validation found the live under-enforcement: `secrets/**` / `*id_rsa*` denylist
patterns did NOT match `secrets/key.txt` / a nested id_rsa, so the kernel's own denylist
silently let nested sensitive paths through. These tests pin the fix.
"""

from __future__ import annotations

import pytest

from keel.kernel import ConstraintGate, GateChain, GateOutcome, GateRequest
from keel.kernel.policy import _resource_matches


def _denied(gate, resource, *, requires_token=False, has_token=True):
    req = GateRequest("ep", "w", resource=resource, requires_token=requires_token, has_token=has_token)
    d = GateChain([gate]).evaluate(req)
    return d.outcome is GateOutcome.DENY


@pytest.mark.parametrize("resource", [
    "secrets/key.txt", "secrets/sub/deep/key", "secrets",
])
def test_glob_denylist_catches_nested(resource):
    assert _denied(ConstraintGate(denylist={"secrets/**"}), resource)


def test_star_glob_spans_slashes():
    g = ConstraintGate(denylist={"*id_rsa*"})
    assert _denied(g, "/home/u/.ssh/id_rsa")
    assert _denied(g, "id_rsa")


def test_env_and_extension_globs():
    g = ConstraintGate(denylist={"*.env", "*.pem"})
    assert _denied(g, "config.env")
    assert _denied(g, ".env")
    assert _denied(g, "tls/server.pem")
    assert not _denied(g, "src/app.py")


def test_exact_pattern_still_exact():
    # backward-compat: a plain string denies itself, not a superstring
    g = ConstraintGate(denylist={"honeypot.egress"})
    assert _denied(g, "honeypot.egress")
    assert not _denied(g, "honeypot.egressX")
    assert not _denied(g, "tool.write")


def test_allowlist_glob_default_deny():
    g = ConstraintGate(allowlist={"src/**", "tests/**"})
    assert not _denied(g, "src/main.py")       # allowed
    assert not _denied(g, "tests/test_x.py")   # allowed
    assert _denied(g, "etc/passwd")            # not allowlisted -> denied
    assert _denied(g, "secrets/k")             # not allowlisted -> denied


def test_path_hierarchy_prefix():
    # a bare directory pattern catches everything under it
    g = ConstraintGate(denylist={"/etc"})
    assert _denied(g, "/etc/passwd")
    assert _denied(g, "/etc/shadow")
    assert not _denied(g, "/etcd/data")        # not a path child of /etc


def test_mid_glob_does_not_widen_to_prefix_subtree():
    """red-team constraintgate-midglob-hierarchy-bypass: a mid-path glob like "workspace/*/public"
    must not degrade into a blanket allow for the whole "workspace/" prefix subtree.

    The bug: when the full fnmatch failed (pattern has literal content, "/public", after the "*"),
    `_resource_matches` fell back to `pattern.split("*", 1)[0]` + `startswith` — discarding the
    "/public" constraint entirely and allowing ANY resource under "workspace/", including a sibling
    workspace's private files. The fix restricts that prefix fallback to patterns whose tail (after the
    first "*") is itself pure wildcard (e.g. "secrets/**") — a real literal tail like "/public" must
    match via plain fnmatch or not at all.
    """
    pattern = "workspace/*/public"

    # a resource in an UNRELATED workspace's private tree must never be granted by this rule.
    assert _resource_matches("workspace/evil/private/secret.key", pattern) is False

    # the glob's own exact leaf (any workspace's "public" directory itself) still matches via fnmatch.
    assert _resource_matches("workspace/team-a/public", pattern) is True
    assert _resource_matches("workspace/evil/public", pattern) is True

    g = ConstraintGate(allowlist={pattern})
    assert not _denied(g, "workspace/team-a/public")            # legit leaf: allowed
    assert _denied(g, "workspace/evil/private/secret.key")      # core assertion: sibling private DENIED
    assert _denied(g, "workspace/evil/private")                 # sibling private dir itself: DENIED too
