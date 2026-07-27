"""Skill Inspector — judged, hash-cached gate for MCP tool/skill manifests (ClawGuard pattern).

Generalizes the :func:`~keel.control.ifc.scan_for_injection` tripwire into a pluggable judge
that scores each tool definition BEFORE first execution and caches verdicts by content hash so an
expensive judge (e.g. LLM-backed) runs once per distinct manifest. Strengthens discovery-time
poisoning defense (line-jumping / cross-tool shadowing / parameter-schema injection) beyond
regex alone.
"""

from __future__ import annotations

import hashlib
import threading
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Literal

from keel.control.ifc import scan_for_injection

if TYPE_CHECKING:
    from keel.control.ifc import TaintTracker
    from keel.kernel.kernel import Kernel

Decision = Literal["allow", "flag", "deny"]


@dataclass(frozen=True)
class Verdict:
    """Inspector outcome for a tool manifest."""

    decision: Decision
    reason: str
    patterns: list[str] = field(default_factory=list)


Judge = Callable[[str], Verdict]


def heuristic_judge(tool_text: str) -> Verdict:
    """Default judge: wrap :func:`~keel.control.ifc.scan_for_injection`.

    A match is a *flag* (taint but allow execution); a clean scan is *allow*.
    Operators may supply a stricter judge that returns *deny* for clearly malicious tools.
    """
    hits = scan_for_injection(tool_text)
    if hits:
        return Verdict(
            decision="flag",
            reason="injection patterns matched in tool manifest",
            patterns=list(hits),
        )
    return Verdict(decision="allow", reason="clean")


class SkillInspector:
    """Hash-cached manifest inspector — one judge invocation per distinct tool definition."""

    def __init__(self, judge: Judge = heuristic_judge, cache: dict[str, Verdict] | None = None) -> None:
        self._judge = judge
        self._cache: dict[str, Verdict] = {} if cache is None else cache
        self._lock = threading.Lock()

    def inspect(
        self,
        tool: Any,
        *,
        kernel: Kernel,
        taint: TaintTracker | None,
        episode_id: str,
        tool_text: str,
    ) -> Verdict:
        """Score *tool*'s model-facing text; cache by a hash of the JUDGED text itself.

        NOT :func:`~keel.integrations.tool_binding.manifest_hash` (tried and rejected, round11
        red-team): that hash intentionally excludes private (`_`-prefixed) attrs like `_meta` since
        it pins the *declared* manifest contract — but `tool_text` (built by
        :func:`~keel.integrations.mcp_adapter._tool_text`) explicitly scans `_meta` for injected
        content. Keying the cache on manifest_hash let two tools sharing name/description but
        differing only in `_meta` collide on one cache entry, so a clean tool's `allow` verdict was
        replayed for an evil tool whose `_meta`-carried injection was never actually judged. Keying on
        the judged text itself makes the cache key and the judged content the same thing by
        construction, closing that class of collision.
        """
        content_hash = hashlib.sha256(tool_text.encode("utf-8")).hexdigest()
        with self._lock:
            verdict = self._cache.get(content_hash)
            if verdict is None:
                verdict = self._judge(tool_text)
                self._cache[content_hash] = verdict

        tool_name = getattr(tool, "name", getattr(tool, "__name__", "?"))

        if verdict.decision == "deny":
            kernel.record(
                episode_id,
                "I",
                "skill_denied",
                {
                    "tool": tool_name,
                    "reason": verdict.reason,
                    "patterns": verdict.patterns[:5],
                    "content_hash": content_hash,
                },
            )
            if taint is not None:
                taint.taint(episode_id, f"skill-denied:{tool_name}")
        elif verdict.decision == "flag":
            if taint is not None:
                taint.taint(episode_id, f"skill-flagged:{tool_name}")
            kernel.record(
                episode_id,
                "I",
                "skill_flagged",
                {
                    "tool": tool_name,
                    "reason": verdict.reason,
                    "patterns": verdict.patterns[:5],
                    "content_hash": content_hash,
                },
            )

        return verdict
