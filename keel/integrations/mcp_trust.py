"""MCP tool-trust: content-hash pinning and rug-pull detection.

WHY THIS EXISTS
---------------
CVE-2025-54136 describes "MCP rug-pull attacks": a malicious MCP server registers a
benign-looking tool definition at connection time, passes the operator's allowlist review,
then silently mutates the tool's description (or input schema) between sessions. Because
the LLM trusts ``tool.description`` to determine *what the tool does*, a changed
description can redirect the model into taking harmful actions it would not otherwise
authorise.

The fix is to **pin tool definitions by content hash at registration** and **reject any
tool whose content hash has changed** at call time. This module implements that pattern.

STRUCTURE
---------
``MCPToolTrust``   — the registry and trust-enforcement object.

    register(tool)                    — hash the tool definition; pin the hash.
    detect_redefinition(tool)         — True if the tool's hash no longer matches the pin.
    is_server_allowed(server_name)    — check against the server allowlist.
    add_server(server_name)           — extend the allowlist at runtime.

``_tool_hash(tool)``
    SHA-256 over ``(name, description, input_schema)`` in canonical JSON form, returning a
    hex digest. Any byte-level change — including whitespace, field ordering, or a
    description rewrite — changes the hash. Using ``sort_keys=True`` ensures field
    ordering cannot be used to evade detection.

SECURITY POSTURE
----------------
* Tool *descriptions* are treated as **untrusted content**: their text is never interpreted
  by this module; only their hash is stored. This matches the prompt-injection model: an
  attacker controlling a tool's description text controls a channel into the model's
  context window, but cannot forge the hash.
* An allowlisted server is trusted only to the extent that its tool definitions do not
  change. Any post-registration mutation is flagged as a rug-pull regardless of the server
  allowlist status.
* ``detect_redefinition`` returns a bool. The *enforcement* decision (DENY / alert / log)
  is left to the caller so this module stays policy-neutral. In the context of the Keel
  kernel the caller would raise ``KeelDenied`` or call ``kernel.trigger_kill``.

References
----------
- CVE-2025-54136 — "MCP tool rug-pull" (silent tool-description mutation between
  MCP-server sessions, 2025).
- Greenblatt et al., "AI Control: Improving Safety Despite Intentional Subversion",
  arXiv:2312.06942, 2024 — operator-side monitoring of untrusted-agent outputs.
- AISI, "Safety Cases for AI Systems Using Monitors", arXiv:2511.02997, 2024 — treating
  tool descriptions as untrusted-channel content in the threat model.
- "Ctrl-Z: Recovering from AI Control Failures", arXiv:2504.10374, 2025 — reversibility
  and containment: detecting redefinition before the action is authorised prevents an
  irreversible side-effect.
- "Games for AI Control", arXiv:2409.07985, 2024 — adversarial framing: an attacker can
  trivially mount a rug-pull if tool hashes are not pinned; pinning closes the channel.
"""

from __future__ import annotations

import hashlib
import json
import threading
from typing import Any

__all__ = [
    "MCPToolTrust",
    "ToolRedefinitionError",
    "ServerNotAllowedError",
]


# ---------------------------------------------------------------------------
# Exception
# ---------------------------------------------------------------------------

class ToolRedefinitionError(RuntimeError):
    """Raised (optionally) when a tool's definition has silently changed.

    Callers that prefer a return-value API can ignore this and use
    ``detect_redefinition`` directly.
    """

    def __init__(self, tool_name: str, old_hash: str, new_hash: str) -> None:
        self.tool_name = tool_name
        self.old_hash = old_hash
        self.new_hash = new_hash
        super().__init__(
            f"MCP tool '{tool_name}' has been redefined (rug-pull detected). "
            f"Registered hash: {old_hash[:16]}…, current hash: {new_hash[:16]}…"
        )


class ServerNotAllowedError(ValueError):
    """Raised when ``register`` is refused because ``server_name`` is not allowlisted."""


# ---------------------------------------------------------------------------
# Hashing
# ---------------------------------------------------------------------------

def _tool_hash(tool: Any) -> str:
    """Canonical SHA-256 over the tool's FULL declared manifest.

    Delegates to :func:`keel.integrations.tool_binding.manifest_hash`, which covers name + description +
    input/output schema (any alias) AND the rest of the declared surface — server_url, auth, headers,
    annotations, title. The old hash covered only (name, description, input_schema), so an MCP rug-pull
    that swapped the ENDPOINT or AUTH while keeping the description identical slipped the trust pin
    (integration red-team). Using the same hash as the token-level binding keeps the two layers
    consistent. Only stdlib (via tool_binding)."""
    from keel.integrations.tool_binding import manifest_hash

    return manifest_hash(tool)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

class MCPToolTrust:
    """Content-hash registry for MCP tool definitions.

    Workflow::

        trust = MCPToolTrust(allowed_servers={"acme_mcp_server"})

        # At MCP connection / tool-discovery time:
        trust.register(tool)

        # At every call site, before executing the tool:
        if trust.detect_redefinition(tool):
            raise KeelDenied(tool.name, "MCP rug-pull detected")

    Thread-safe: all internal state is protected by a single ``threading.Lock``.
    """

    def __init__(
        self,
        allowed_servers: set[str] | frozenset[str] | list[str] | None = None,
        *,
        open_policy: bool = False,
    ) -> None:
        self._lock = threading.Lock()
        # tool_name -> pinned SHA-256 hex digest
        self._pins: dict[str, str] = {}
        # server allowlist — MCP server names that are permitted to register tools
        self._allowed_servers: set[str] = (
            set(allowed_servers) if allowed_servers is not None else set()
        )
        # FAIL-CLOSED by default: an empty allowlist denies all unless open_policy is set.
        self._open_policy = open_policy

    # ------------------------------------------------------------------
    # Server allowlist
    # ------------------------------------------------------------------

    def add_server(self, server_name: str) -> None:
        """Add ``server_name`` to the allowlist."""
        with self._lock:
            self._allowed_servers.add(server_name)

    def is_server_allowed(self, server_name: str) -> bool:
        """Return True if the server is allowed.

        FAIL-CLOSED by default (review F4): an empty allowlist denies ALL servers — a security
        allowlist must not silently permit everything. Populate it via ``allowed_servers=`` /
        ``add_server()``, or construct with ``open_policy=True`` to opt into permissive-by-default.
        """
        with self._lock:
            if not self._allowed_servers:
                return self._open_policy      # empty allowlist -> deny all unless open_policy
            return server_name in self._allowed_servers

    # ------------------------------------------------------------------
    # Registration
    # ------------------------------------------------------------------

    def register(
        self,
        tool: Any,
        *,
        server_name: str | None = None,
        overwrite: bool = False,
    ) -> str:
        """Pin the content hash of ``tool`` at registration time.

        Parameters
        ----------
        tool:
            Any duck-typed MCP tool with ``.name`` and ``.description``.
        server_name:
            If provided, the server allowlist is checked first; registration is refused
            (``ServerNotAllowedError``) if the server is not allowed.
        overwrite:
            By default, re-registering a tool that is already pinned raises ``ValueError``
            (to prevent an attacker from replacing a pin). Set ``overwrite=True`` only for
            explicit operator-initiated re-pinning.

        Returns
        -------
        str
            The hex-digest that was pinned.
        """
        if server_name is not None and not self.is_server_allowed(server_name):
            raise ServerNotAllowedError(
                f"MCP server '{server_name}' is not on the allowlist; "
                "add it with MCPToolTrust.add_server() before registering tools."
            )

        name = getattr(tool, "name", getattr(tool, "__name__", ""))
        digest = _tool_hash(tool)

        with self._lock:
            if name in self._pins and not overwrite:
                raise ValueError(
                    f"Tool '{name}' is already pinned (hash {self._pins[name][:16]}…). "
                    "Pass overwrite=True to re-pin (only for explicit operator action)."
                )
            self._pins[name] = digest

        return digest

    # ------------------------------------------------------------------
    # Rug-pull detection
    # ------------------------------------------------------------------

    def detect_redefinition(self, tool: Any) -> bool:
        """Return True if the tool's current definition differs from the pinned hash.

        A True return means the tool has been silently mutated since registration — this is
        the MCP rug-pull pattern (CVE-2025-54136). The caller should DENY the call and
        alert.

        Returns False if:
        - The tool is not registered (no pin exists) — the caller should decide whether
          an unregistered tool is acceptable; this module does not enforce that.
        - The hash matches the pin (safe, stable definition).

        Does NOT raise; callers that want an exception can wrap the result::

            if trust.detect_redefinition(tool):
                raise ToolRedefinitionError(tool.name, trust.pinned_hash(tool.name), ...)
        """
        name = getattr(tool, "name", getattr(tool, "__name__", ""))
        current = _tool_hash(tool)
        with self._lock:
            pinned = self._pins.get(name)
        if pinned is None:
            return False           # unregistered — not our call to deny
        return current != pinned

    def pinned_hash(self, tool_name: str) -> str | None:
        """Return the pinned hash for ``tool_name``, or None if not registered."""
        with self._lock:
            return self._pins.get(tool_name)

    def registered_tools(self) -> frozenset[str]:
        """Return the set of currently-pinned tool names."""
        with self._lock:
            return frozenset(self._pins)
