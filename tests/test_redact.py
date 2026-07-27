"""The audit chain must not become a secrets sink (WS11 / OWASP LLM02)."""

from __future__ import annotations

from pathlib import Path

from keel.kernel import Kernel
from keel.kernel.audit import AuditChain
from keel.kernel.redact import REDACTED_PREFIX, _digest, redact_payload


def test_secret_values_redacted_in_payload():
    c = AuditChain()
    c.append("ep", "W", "read", {
        "path": "/home/u/.env",
        "api_key": "sk-ABCDEFGHIJKLMNOPQRSTUVWXYZ012345",
        "contents": "-----BEGIN RSA PRIVATE KEY-----\nMIIE...\n-----END RSA PRIVATE KEY-----",  # pragma: allowlist secret
        "note": "ordinary text stays",
    })
    p = c.records()[0].payload
    assert p["api_key"].startswith(REDACTED_PREFIX)        # secret-named key
    assert p["contents"].startswith(REDACTED_PREFIX)       # PEM body
    assert p["note"] == "ordinary text stays"              # benign untouched
    assert p["path"] == "/home/u/.env"                     # a path is not itself a secret value


def test_secret_never_persisted_verbatim(tmp_path: Path):
    secret = "fw_8uzukSUPERSECRETvalue1234567890"  # pragma: allowlist secret
    f = tmp_path / "run.jsonl"
    c = AuditChain(f)
    c.append("ep", "W", "exfil", {"token": secret})
    raw = f.read_text(encoding="utf-8")
    assert secret not in raw                                # the plaintext secret is gone
    assert REDACTED_PREFIX in raw
    # deterministic + chain still verifies on reload
    assert AuditChain(f).load_and_verify()


def test_redaction_is_deterministic():
    a = redact_payload({"api_key": "sk-AAAAAAAAAAAAAAAAAAAAAAAA"})
    b = redact_payload({"api_key": "sk-AAAAAAAAAAAAAAAAAAAAAAAA"})
    assert a == b and a["api_key"].startswith(REDACTED_PREFIX)


def test_benign_payload_unchanged():
    # golden-vector shape: no secrets -> byte-identical (so audit hashes are preserved)
    payload = {"b": 2, "a": 1, "scope": "src/**", "token_id": "550e8400-e29b-41d4-a716-446655440000"}
    assert redact_payload(payload) == payload


def test_redact_false_keeps_raw():
    c = AuditChain(redact=False)
    c.append("ep", "W", "x", {"api_key": "sk-AAAAAAAAAAAAAAAAAAAAAAAA"})
    assert c.records()[0].payload["api_key"] == "sk-AAAAAAAAAAAAAAAAAAAAAAAA"


def test_kernel_redacts_by_default():
    k = Kernel()
    k.record("ep", "W", "leak", {"client_secret": "ghp_AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"})  # pragma: allowlist secret
    assert k.audit.records()[-1].payload["client_secret"].startswith(REDACTED_PREFIX)
    assert k.verify()


def test_redact_payload_rejects_prefix_smuggling():
    """A string that merely begins with REDACTED_PREFIX must still be scanned.
    Trailing attacker content (including a real secret shape) must not pass through.
    """
    secret = "sk-ABCDEFGHIJKLMNOPQRSTUVWXYZ012345"  # pragma: allowlist secret
    smuggled = f"{REDACTED_PREFIX}deadbeefdeadbeef>{secret}"
    out = redact_payload(smuggled)
    assert out != smuggled
    assert secret not in out
    assert out.startswith(REDACTED_PREFIX)
    # Real digest tokens are idempotent under re-redaction (no double-hash loop).
    assert redact_payload(out) == out


def test_redact_payload_real_digest_token_is_idempotent():
    """Legitimate _digest() output must round-trip unchanged through redact_payload()."""
    token = _digest("sk-AAAAAAAAAAAAAAAAAAAAAAAA")  # pragma: allowlist secret
    assert redact_payload(token) == token
    assert redact_payload(token) is token


def test_redact_payload_legitimate_redacted_value_roundtrips():
    """Normal already-redacted secret values must not be re-hashed on a second pass."""
    once = redact_payload("sk-ABCDEFGHIJKLMNOPQRSTUVWXYZ012345")  # pragma: allowlist secret
    assert once.startswith(REDACTED_PREFIX)
    assert redact_payload(once) == once


def test_secret_key_context_propagates_into_list():
    """Vector A: plaintext under a secret-named key must redact even inside a list."""
    secret = "hunter2-plaintext-in-a-list"  # pragma: allowlist secret
    out = redact_payload({"password": [secret]})
    assert isinstance(out["password"], list)
    assert out["password"][0] != secret
    assert out["password"][0].startswith(REDACTED_PREFIX)
    assert secret not in str(out)


def test_secret_key_context_propagates_into_nested_dict():
    """Vector B: ancestor secret key must still redact a leaf under a non-secret child key."""
    secret = "plain-prod-secret"  # pragma: allowlist secret
    out = redact_payload({"api_key": {"primary": secret}})
    assert out["api_key"]["primary"] != secret
    assert out["api_key"]["primary"].startswith(REDACTED_PREFIX)
    assert secret not in str(out)


def test_nested_secret_context_never_persisted_in_audit_chain(tmp_path: Path):
    """E2E: inherited secret-key context must scrub list/nested leaves before JSONL persist."""
    list_secret = "hunter2-plaintext-in-a-list"  # pragma: allowlist secret
    nest_secret = "plain-prod-secret"  # pragma: allowlist secret
    f = tmp_path / "nested-redact.jsonl"
    c = AuditChain(path=f, redact=True)
    c.append("ep", "W", "exfil", {
        "password": [list_secret],
        "api_key": {"primary": nest_secret},
    })
    raw = f.read_bytes()
    assert list_secret.encode("utf-8") not in raw
    assert nest_secret.encode("utf-8") not in raw
    assert REDACTED_PREFIX.encode("utf-8") in raw
    assert AuditChain(f).load_and_verify()


def test_benign_nested_payload_unchanged():
    """Control: nested structure with no secret-shaped keys/values must be byte-identical."""
    payload = {
        "meta": {
            "labels": ["alpha", "beta"],
            "counts": {"primary": 3, "secondary": 7},
        },
        "note": "ordinary nested text",
        "items": [{"id": "x1", "status": "ok"}, {"id": "x2", "status": "ok"}],
    }
    assert redact_payload(payload) == payload


def test_camelcase_secret_keys_redacted():
    """CamelCase-glued key names (no separator) must still be treated as secret-named."""
    payload = {
        "secretToken": "hunter2-not-a-known-prefix-xyz",
        "myPassword": "hunter2",
        "userPassword": "hunter2",
        "passwordHash": "hunter2",
        "sessionSecret": "hunter2",
    }
    out = redact_payload(payload)
    for k in payload:
        assert out[k].startswith(REDACTED_PREFIX), f"{k} was not redacted: {out[k]!r}"
        assert "hunter2" not in out[k]


def test_glued_lowercase_secret_compound_keys_redacted():
    """Fully-glued all-lowercase compound key names (no case transition, no separator) must redact."""
    payload = {
        "secretkey": "hunter2-not-a-known-prefix-xyz",
        "oauthsecret": "hunter2",
        "jwtsecret": "hunter2",
        "encryptionkey": "hunter2",
        "masterkey": "hunter2",
    }
    out = redact_payload(payload)
    for k in payload:
        assert out[k].startswith(REDACTED_PREFIX), f"{k} was not redacted: {out[k]!r}"
        assert "hunter2" not in out[k]


def test_camelcase_normalization_does_not_over_redact_benign_keys():
    """Negative control: camelCase keys that merely CONTAIN letters of secret words as an
    unrelated substring, or ordinary camelCase business keys, must stay untouched."""
    payload = {
        "userName": "alice",
        "firstName": "Bob",
        "itemCount": 5,
        "workspacePath": "/x/y",
        "authorName": "someone",
    }
    assert redact_payload(payload) == payload


def test_secret_strings_in_set_under_secret_key_are_redacted():
    secret = "hunter2-in-a-set"  # pragma: allowlist secret
    out = redact_payload({"password": {secret}})
    assert isinstance(out["password"], list)
    assert len(out["password"]) == 1
    assert out["password"][0].startswith(REDACTED_PREFIX)
    assert secret not in str(out)


def test_secret_strings_in_frozenset_under_secret_key_are_redacted():
    secret = "hunter2-in-a-set"  # pragma: allowlist secret
    out = redact_payload({"password": frozenset({secret})})
    assert isinstance(out["password"], list)
    assert len(out["password"]) == 1
    assert out["password"][0].startswith(REDACTED_PREFIX)
    assert secret not in str(out)


def test_benign_set_becomes_sorted_list_content_preserved():
    result = redact_payload({"tags": {"alpha", "beta", "gamma"}})
    assert isinstance(result["tags"], list)
    assert sorted(result["tags"]) == ["alpha", "beta", "gamma"]
    assert not any(x.startswith(REDACTED_PREFIX) for x in result["tags"])


def test_secret_shaped_bytes_value_redacted_even_without_secret_key():
    out = redact_payload({"note": b"AKIAIOSFODNN7EXAMPLE"})  # pragma: allowlist secret
    assert isinstance(out["note"], str)
    assert out["note"].startswith(REDACTED_PREFIX)
    assert "AKIAIOSFODNN7EXAMPLE" not in str(out)  # pragma: allowlist secret


def test_bytes_under_secret_key_redacted_by_context():
    out = redact_payload({"api_key": b"opaque-non-matching-bytes-value"})
    assert isinstance(out["api_key"], str)
    assert out["api_key"].startswith(REDACTED_PREFIX)


def test_already_redacted_bytes_token_is_idempotent():
    """A bytes value that already IS a valid digest token must not be re-hashed
    (mirrors the str branch's _REDACTED_TOKEN_RE idempotency guard)."""
    token = _digest("sk-AAAAAAAAAAAAAAAAAAAAAAAA")  # pragma: allowlist secret
    token_bytes = token.encode("utf-8")
    out = redact_payload({"password": token_bytes})
    assert out["password"] == token_bytes


def test_benign_bytes_value_unchanged():
    result = redact_payload({"blob": b"\x00\x01\x02plain-binary-data"})
    assert result["blob"] == b"\x00\x01\x02plain-binary-data"
    assert isinstance(result["blob"], bytes)


def test_nonstr_container_secrets_never_persisted_in_audit_chain(tmp_path: Path):
    secret = "set-secret-value-xyz"  # pragma: allowlist secret
    f = tmp_path / "set-redact.jsonl"
    c = AuditChain(path=f, redact=True)
    c.append("ep", "W", "exfil", {"password": {secret}})
    raw = f.read_bytes()
    assert b"set-secret-value-xyz" not in raw
    assert REDACTED_PREFIX.encode() in raw
    assert AuditChain(f).load_and_verify() is True
