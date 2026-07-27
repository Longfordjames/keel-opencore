"""F-09 — credential shapes under non-standard key names must be redacted.

Tests that:
1. Value-shape patterns fire regardless of key name (the value-scanner runs on ALL strings).
2. New secret-named keys (credentials, authorization, auth, passphrase, db_password,
   conn_string, connection_string) cause their values to be redacted even without a
   recognisable value prefix.
3. Newly added value shapes (ghs_, glpat-, npm_) are caught under arbitrary key names.
4. Benign golden-vector payloads (uuid, path, scope glob, sentence, small int) are
   byte-identical after redaction (no over-redaction).
5. Redaction is deterministic.
6. The full audit-chain verify() still passes after redacting a credential.
"""

from __future__ import annotations

from pathlib import Path

from keel.kernel.audit import AuditChain
from keel.kernel.redact import REDACTED_PREFIX, redact_payload


# ---------------------------------------------------------------------------
# 1. Value-shape detector fires regardless of key name
# ---------------------------------------------------------------------------


def test_aws_akia_under_arbitrary_key():
    """AKIA+16 under a non-standard key is redacted by value-shape scanner."""
    result = redact_payload({"my_thing": "AKIAIOSFODNN7EXAMPLE"})  # pragma: allowlist secret
    assert result["my_thing"].startswith(REDACTED_PREFIX), (
        "AKIA key under 'my_thing' must be redacted by value-shape pattern"
    )


def test_github_pat_under_arbitrary_key():
    """GitHub PAT (ghp_) under a non-standard key is redacted."""
    result = redact_payload({"x": "ghp_ABCDEFGHIJKLMNOPQRSTUVWXYZ012345"})  # pragma: allowlist secret
    assert result["x"].startswith(REDACTED_PREFIX)


def test_slack_token_under_arbitrary_key():
    """Slack xoxb- token under a non-standard key is redacted."""
    result = redact_payload({"my_token": "xoxb-ABC123-DEF456-GHI789-JKLMNO"})  # pragma: allowlist secret
    assert result["my_token"].startswith(REDACTED_PREFIX)


def test_google_aiza_under_arbitrary_key():
    """Google API key (AIza...) under a non-standard key is redacted."""
    result = redact_payload({"config": "AIzaSyDaGmWKa4JsXZ-HjGw7ISLn_3namBGewQE"})  # pragma: allowlist secret
    assert result["config"].startswith(REDACTED_PREFIX)


def test_openai_key_under_arbitrary_key():
    """OpenAI sk- key under a non-standard key is redacted."""
    result = redact_payload({"llm_key": "sk-AAAAAAAAAAAAAAAAAAAAAAAA"})  # pragma: allowlist secret
    assert result["llm_key"].startswith(REDACTED_PREFIX)


def test_jwt_under_arbitrary_key():
    """JWT (eyJ...) under a non-standard key is redacted."""
    jwt = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c"  # pragma: allowlist secret
    result = redact_payload({"session": jwt})
    assert result["session"].startswith(REDACTED_PREFIX)


# ---------------------------------------------------------------------------
# 2. New secret-named keys trigger redaction regardless of value shape
# ---------------------------------------------------------------------------


def test_credentials_key_redacted():
    """'credentials' key causes its value to be redacted regardless of value content."""
    result = redact_payload({"credentials": "super_secret_password"})  # pragma: allowlist secret
    assert result["credentials"].startswith(REDACTED_PREFIX)


def test_credential_singular_key_redacted():
    """'credential' (singular) key causes its value to be redacted."""
    result = redact_payload({"credential": "hunter2"})  # pragma: allowlist secret
    assert result["credential"].startswith(REDACTED_PREFIX)


def test_authorization_key_redacted():
    """'authorization' key causes its value to be redacted."""
    result = redact_payload({"authorization": "Bearer sometoken123"})  # pragma: allowlist secret
    assert result["authorization"].startswith(REDACTED_PREFIX)


def test_auth_key_redacted():
    """'auth' key causes its value to be redacted."""
    result = redact_payload({"auth": "basic_auth_value"})  # pragma: allowlist secret
    assert result["auth"].startswith(REDACTED_PREFIX)


def test_auth_token_key_redacted():
    """'auth_token' key causes its value to be redacted."""
    result = redact_payload({"auth_token": "abc123def456"})  # pragma: allowlist secret
    assert result["auth_token"].startswith(REDACTED_PREFIX)


def test_passphrase_key_redacted():
    """'passphrase' key causes its value to be redacted."""
    result = redact_payload({"passphrase": "correct horse battery staple"})  # pragma: allowlist secret
    assert result["passphrase"].startswith(REDACTED_PREFIX)


def test_db_password_key_redacted():
    """'db_password' key causes its value to be redacted."""
    result = redact_payload({"db_password": "Postgres$ecret99"})  # pragma: allowlist secret
    assert result["db_password"].startswith(REDACTED_PREFIX)


def test_conn_string_key_redacted():
    """'conn_string' key causes its value to be redacted."""
    result = redact_payload({"conn_string": "postgresql://user:pass@localhost/db"})  # pragma: allowlist secret
    assert result["conn_string"].startswith(REDACTED_PREFIX)


def test_connection_string_key_redacted():
    """'connection_string' key causes its value to be redacted."""
    result = redact_payload({"connection_string": "Server=localhost;Password=secret;"})  # pragma: allowlist secret
    assert result["connection_string"].startswith(REDACTED_PREFIX)


# ---------------------------------------------------------------------------
# 3. Newly added value shapes (ghs_, glpat-, npm_)
# ---------------------------------------------------------------------------


def test_github_server_token_ghs_under_arbitrary_key():
    """GitHub server-to-server token (ghs_) under a non-standard key is redacted."""
    token = "ghs_" + "A" * 36  # pragma: allowlist secret
    result = redact_payload({"installation": token})
    assert result["installation"].startswith(REDACTED_PREFIX)


def test_gitlab_pat_under_arbitrary_key():
    """GitLab PAT (glpat-) under a non-standard key is redacted."""
    token = "glpat-ABCDEFGHIJ1234567890"  # pragma: allowlist secret
    result = redact_payload({"vcs_token": token})
    assert result["vcs_token"].startswith(REDACTED_PREFIX)


def test_npm_token_under_arbitrary_key():
    """npm access token (npm_) under a non-standard key is redacted."""
    token = "npm_" + "B" * 36  # pragma: allowlist secret
    result = redact_payload({"registry_key": token})
    assert result["registry_key"].startswith(REDACTED_PREFIX)


# ---------------------------------------------------------------------------
# 4. Benign golden-vector payloads are byte-identical (no over-redaction)
# ---------------------------------------------------------------------------


def test_benign_uuid_unchanged():
    payload = {"token_id": "550e8400-e29b-41d4-a716-446655440000"}
    assert redact_payload(payload) == payload


def test_benign_path_unchanged():
    payload = {"path": "/home/u/.env"}
    assert redact_payload(payload) == payload


def test_benign_scope_glob_unchanged():
    payload = {"scope": "src/**"}
    assert redact_payload(payload) == payload


def test_benign_ordinary_prose_unchanged():
    payload = {"note": "This is a perfectly ordinary sentence with no secrets."}
    assert redact_payload(payload) == payload


def test_benign_small_int_unchanged():
    payload = {"retries": 3, "timeout": 30}
    assert redact_payload(payload) == payload


def test_benign_nested_unchanged():
    payload = {
        "b": 2,
        "a": 1,
        "scope": "src/**",
        "token_id": "550e8400-e29b-41d4-a716-446655440000",
        "note": "no secrets here",
    }
    assert redact_payload(payload) == payload


def test_benign_list_unchanged():
    payload = ["/tmp/foo", "ordinary text", 42]
    assert redact_payload(payload) == payload


# ---------------------------------------------------------------------------
# 5. Determinism: same input always produces same redacted token
# ---------------------------------------------------------------------------


def test_redaction_deterministic_akia():
    a = redact_payload({"my_thing": "AKIAIOSFODNN7EXAMPLE"})  # pragma: allowlist secret
    b = redact_payload({"my_thing": "AKIAIOSFODNN7EXAMPLE"})  # pragma: allowlist secret
    assert a == b


def test_redaction_deterministic_credentials():
    a = redact_payload({"credentials": "hunter2"})  # pragma: allowlist secret
    b = redact_payload({"credentials": "hunter2"})  # pragma: allowlist secret
    assert a == b
    assert a["credentials"].startswith(REDACTED_PREFIX)


# ---------------------------------------------------------------------------
# 6. Chain verify() still passes after redacting a credential payload
# ---------------------------------------------------------------------------


def test_chain_verifies_after_credential_redaction(tmp_path: Path):
    """Redaction must not break the Merkle hash-chain (hashes the redacted form)."""
    secret = "AKIAIOSFODNN7EXAMPLE"  # pragma: allowlist secret
    f = tmp_path / "audit.jsonl"
    chain = AuditChain(f)
    chain.append("ep", "W", "call_api", {"my_thing": secret})
    # Secret must not appear in the on-disk file
    raw = f.read_text(encoding="utf-8")
    assert secret not in raw
    assert REDACTED_PREFIX in raw
    # Reload and verify — chain integrity must hold
    assert AuditChain(f).load_and_verify()


def test_chain_verifies_after_new_key_redaction(tmp_path: Path):
    """Redaction via new key names (credentials) must also keep chain intact."""
    secret = "super_secret_password"  # pragma: allowlist secret
    f = tmp_path / "audit2.jsonl"
    chain = AuditChain(f)
    chain.append("ep", "W", "connect", {"credentials": secret})
    raw = f.read_text(encoding="utf-8")
    assert secret not in raw
    assert REDACTED_PREFIX in raw
    assert AuditChain(f).load_and_verify()


# ---------------------------------------------------------------------------
# 7. Already-redacted value is not double-redacted
# ---------------------------------------------------------------------------


def test_already_redacted_value_not_double_redacted():
    """A value that already starts with REDACTED_PREFIX is passed through unchanged."""
    already = REDACTED_PREFIX + "abc1234567890123>"
    result = redact_payload({"credentials": already})  # pragma: allowlist secret
    assert result["credentials"] == already
