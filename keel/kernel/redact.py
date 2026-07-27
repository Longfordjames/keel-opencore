"""Secret redaction for the audit chain.

WS11 cross-validation flagged a canonical own-goal: the kernel recorded action args/paths
verbatim, so a blocked `.env` / `id_rsa` / `api_key` value was written straight into the
tamper-evident log — turning the audit chain into a secrets sink (OWASP LLM02). This module
scrubs high-confidence secret values BEFORE they are hashed and persisted.

Design constraints:
- **Deterministic** — a value is replaced by `<redacted:sha256:HASH>`, so the redacted
  payload is stable and the hash chain still verifies on reload (and two equal secrets still
  compare equal in the log, without exposing the plaintext).
- **Conservative** — only values that match a high-confidence secret regex, or values under an
  explicitly secret-named key, are redacted (set/frozenset/bytes/bytearray covered too). Ordinary
  payloads (and the golden wire-format
  vectors) are byte-unchanged, so existing audit hashes are preserved.
"""

from __future__ import annotations

import hashlib
import re
from typing import Any

# Keys whose VALUE is a secret regardless of content.
# Matches key names that conventionally hold secrets, even when the value has no
# recognisable prefix (e.g. {"credentials": "hunter2"} or {"passphrase": "..."}).
_SECRET_KEY = re.compile(
    r"(?:^|[_\-.])"
    r"(secret|password|passwd|api[_-]?key|apikey|private[_-]?key|"
    r"signing[_-]?key|access[_-]?token|refresh[_-]?token|client[_-]?secret|bearer|"
    r"credentials|credential|authorization|auth[_-]?token|auth|passphrase|"
    r"db[_-]?password|conn[_-]?string|connection[_-]?string|"
    r"secret[_-]?key|oauth[_-]?secret|jwt[_-]?secret|encryption[_-]?key|master[_-]?key)"
    r"(?:$|[_\-.])",
    re.IGNORECASE,
)

# Synthetic word-boundary insertion for camelCase-glued key names (e.g. "secretToken",
# "userPassword"): every lowercase/digit -> uppercase transition gets a "_" inserted before
# matching against _SECRET_KEY, so glued compounds still hit the existing boundary-anchored
# alternatives above without loosening _SECRET_KEY's own boundary semantics.
_CAMEL_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")

# High-confidence secret VALUE shapes (provider key prefixes, PEM, AWS, GitHub, Slack, JWT).
# These patterns fire regardless of the key name, so a secret stored under an unusual
# key (e.g. {"my_thing": "AKIA…"}) is still redacted.
_SECRET_VALUE = re.compile(
    r"(sk-[A-Za-z0-9]{20,}"
    r"|fw_[A-Za-z0-9]{20,}"
    r"|tgp_[A-Za-z0-9_]{20,}"
    r"|AKIA[0-9A-Z]{16}"
    r"|ghp_[A-Za-z0-9]{30,}"
    r"|gh[opsu]_[A-Za-z0-9]{30,}"
    r"|ghs_[A-Za-z0-9]{36,}"
    r"|xox[baprs]-[A-Za-z0-9-]{10,}"
    r"|AIza[0-9A-Za-z_\-]{30,}"
    r"|glpat-[A-Za-z0-9_\-]{20,}"
    r"|npm_[A-Za-z0-9]{36,}"
    r"|-----BEGIN [A-Z ]*PRIVATE KEY-----"
    r"|eyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,})"
)

REDACTED_PREFIX = "<redacted:sha256:"

# Exact shape of a token produced by _digest(); a prefix-only match is unsafe because
# attacker-controlled content after the closing ">" would then skip secret-scanning
# entirely (prefix-smuggling into the audit chain).
_REDACTED_TOKEN_RE = re.compile(re.escape(REDACTED_PREFIX) + r"[0-9a-f]{16}>\Z")


def _digest(s: str) -> str:
    return REDACTED_PREFIX + hashlib.sha256(s.encode("utf-8", "surrogatepass")).hexdigest()[:16] + ">"


def _is_secret_key(key: str | None) -> bool:
    if key is None:
        return False
    normalized = _CAMEL_BOUNDARY.sub("_", key)
    return bool(_SECRET_KEY.search(normalized))


def redact_payload(obj: Any, _key: str | None = None, _secret_ctx: bool = False) -> Any:
    """Return `obj` with high-confidence secrets replaced by a stable sha256 token."""
    # _secret_ctx carries "an ancestor key was secret-shaped" down through list/dict
    # recursion (OR-accumulated), so a secret-named key's descendants stay redacted
    # even once the immediate _key at a leaf is no longer secret-shaped itself
    # (e.g. {"api_key": {"primary": "..."}} or {"password": ["..."]}).
    ctx = _secret_ctx or _is_secret_key(_key)
    if isinstance(obj, dict):
        return {k: redact_payload(v, _key=str(k), _secret_ctx=ctx) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [redact_payload(x, _key=_key, _secret_ctx=ctx) for x in obj]
    if isinstance(obj, (set, frozenset)):
        return [redact_payload(x, _key=_key, _secret_ctx=ctx) for x in sorted(obj, key=repr)]
    if isinstance(obj, str):
        if _REDACTED_TOKEN_RE.match(obj):
            return obj
        if ctx or _SECRET_VALUE.search(obj):
            return _digest(obj)
    if isinstance(obj, (bytes, bytearray)):
        decoded = bytes(obj).decode("utf-8", "replace")
        if _REDACTED_TOKEN_RE.match(decoded):
            return obj
        if ctx or _SECRET_VALUE.search(decoded):
            return _digest(decoded)
    return obj
