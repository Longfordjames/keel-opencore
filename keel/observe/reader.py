"""AuditReader — load and verify a persisted audit JSONL file for observability.

The audit chain is the OS's source of truth: every privileged action, every token
issuance, every denial and kill is a hash-chained record. Observability is therefore
just *reading* that chain — not a second, drift-prone log. This reader reuses
keel.kernel.audit.AuditChain to load AND verify (tamper-evidence is preserved), then
offers cheap groupings (by episode, by actor) for metrics/timeline rendering.
"""

from __future__ import annotations

from pathlib import Path

from keel.kernel.audit import AuditChain
from keel.kernel.types import AuditRecord


class AuditReader:
    """Read-only view over a persisted audit chain.

    Construct via :meth:`load`. ``.verified`` reflects whether the on-disk chain still passes
    keyless ``verify()`` — self-consistency, tamper-*evident* not tamper-*proof* (a tail-
    truncation / full deletion / re-hashed rewrite still pass; see ``kernel.audit``'s HONEST
    GUARANTEE); ``.records`` is the ordered list of AuditRecord; ``.load_error``
    is ``None`` on a real read and a human-readable reason when the path was not a regular
    file (missing / directory / FIFO — an ``is_file()`` type check, not a readability check;
    a permission-denied regular file still surfaces as ``verified=False`` via the chain load,
    with ``load_error`` left ``None``). ``.chain_load_error`` is the RAW ``AuditChain.load_error``
    token (``"unreadable"`` vs ``"chain_inconsistent"`` vs ``None``) for an EXISTING regular file
    whose keyless chain-load failed — the diagnostic that lets ``keel observe`` disclose the reason,
    kept SEPARATE from the human-readable ``load_error`` (see :meth:`__init__`). See :meth:`load`.
    """

    def __init__(self, records: list[AuditRecord], verified: bool, path: Path | None = None,
                 load_error: str | None = None, chain_load_error: str | None = None) -> None:
        self.records: list[AuditRecord] = records
        self.verified: bool = verified
        self.path: Path | None = path
        # ``None`` on a real read; a reason string when the path was not a regular file
        # (missing / directory / FIFO — a type check, not a readability check). It lets a caller
        # that wants to distinguish "read a
        # genuinely-empty chain" (verified True, load_error None) from "there was nothing to read"
        # (verified False, load_error set) do so instead of both looking like verified=True/0.
        # CONSUMED (2026-07-12): ``dashboard.write_report`` threads THIS ``load_error`` into
        # ``render_html`` (a missing / non-regular chain badges UNVERIFIED, not a vacuous VERIFIED, and
        # the reason is shown). The SEPARATE ``.verified`` verdict is consumed by ``serve._handle_audit``
        # (emits ``verified``, not ``load_error``) and the prometheus / ``/metrics`` surfaces. Threading
        # ``verified`` closes the MISSING / deleted false-green (those export ``verified 0``). An empty
        # EXISTING file still re-verifies vacuously (``verified 1 / records 0``): the HTML badges the
        # neutral EMPTY on the RECORD COUNT, and prometheus relies on the ``records>0`` compound rule —
        # the gauge is deliberately NOT forced to 0 (that would falsely signal a break on a consistent chain).
        self.load_error: str | None = load_error
        # The RAW ``AuditChain.load_error`` token for an EXISTING regular file whose keyless chain-load
        # FAILED: ``"unreadable"`` (the JSONL could not be read or parsed — malformed / mid-line-truncated /
        # bad record shape / IO) vs ``"chain_inconsistent"`` (parsed cleanly but the hash-chain self-check
        # failed — a non-re-chained edit/insert/delete/reorder, tamper-EVIDENT, or accidental corruption);
        # ``None`` on success, on the empty/vacuous chain, and on the missing / non-regular-file path (that
        # case is reported via the human-readable ``load_error`` above, not here). This is a SEPARATE field
        # from ``load_error`` on purpose — ``load_error`` carries a human-readable sentence that the dashboard
        # HTML already consumes, so overloading it with the bare chain token would change that surface's
        # contract (``dashboard._status_html`` branches on ``load_error``'s PRESENCE — ``if load_error:`` —
        # and renders its text; a bare token, being truthy, would NOT be silent — it would flip the badge
        # for an existing-regular chain failure from TAMPERED to UNVERIFIED and surface the raw token in the
        # audit text line)
        # ([[mirror-fix-across-surfaces-check-target-contract]]). Introduced 2026-07-17
        # (~/keel_bugs.log finding [F], OBSERVE/prove reader-half): lets a reader-layer surface distinguish
        # unreadable from chain_inconsistent, mirroring the ``keel verify`` / ``keel prove`` ``reason=``. It is
        # NOT an intent/security claim (chain_inconsistent is tamper-EVIDENT, not tamper-PROOF); the
        # authoritative gate stays ``.verified`` / the CLI exit code. CONSUMED by ``cli.cmd_observe``; the
        # dashboard-badge surface (``dashboard._status_html``) is a SEPARATE badge-state design pass (it may
        # later consume this field to distinguish an UNREADABLE badge from TAMPERED).
        self.chain_load_error: str | None = chain_load_error

    @classmethod
    def load(cls, path: Path | str) -> "AuditReader":
        """Load records from an audit JSONL file, verifying the hash chain on the way.

        Fail-closed on the READ path: a missing / non-regular-file audit is NOT a verified
        chain. ``AuditChain.load()`` returns ``True`` for a nonexistent path — correct *writer*
        semantics (a fresh writer is about to create the file) but a FALSE GREEN for a read-only
        observer. This applies the same ``Path.is_file()`` fail-closed policy as the CLI's
        ``_require_existing_audit`` at the LIBRARY layer, so the common "missing file = verified"
        false-green the CLI already closed does not survive one call deeper for any consumer that
        READS ``reader.verified`` / ``reader.load_error`` on an UNGUARDED caller-supplied path —
        e.g. ``replay.replay_report()`` renders ``chain_verified: reader.verified`` with no
        upstream ``is_file()`` check, so pre-fix ``replay_report(<missing>)`` printed
        ``chain_verified: True``; it now prints ``False``. (serve's ``_handle_audit`` also emits
        ``reader.verified`` but is already ``is_file()``-guarded upstream by ``_resolve_audit_path``
        → it never saw the missing-file false-green, so the fix matters for the callers that do
        NOT pre-check the path, not for the already-guarded ones.) HONEST SCOPE — this is a
        library-layer closure, NOT a
        blanket observability-surface closure: a surface that RE-COMPUTES verification from
        ``records`` alone rather than reading ``reader.verified`` would be unaffected — the
        dashboard HTML badge (``write_report``) and the prometheus / ``_handle_metrics`` path.
        That SEPARATE observability-surface follow-up is now DELIVERED (2026-07-12): ``write_report``
        passes ``verified=reader.verified`` / ``load_error`` into ``render_html`` (which now accepts
        them, badging UNVERIFIED not a vacuous VERIFIED; the in-memory ``dashboard.serve`` bare-list
        path deliberately still recomputes locally), ``write_prometheus`` / serve ``/metrics`` pass
        ``reader.verified`` into ``render_prometheus`` (authoritative ``keel_audit_verified`` gauge),
        and the ``/metrics`` no-run / deleted-audit branch now passes ``verified=False`` (no residual
        vacuous-1 false-green).
        Scope of what THIS reader-layer fix closes at the library layer: the *steady-state*
        missing / directory / FIFO / process-substitution case (every non-regular path fails in
        the SAFE direction — the same deliberate, conservative choice the CLI documents; a
        genuine streamed-read need would extract to a file first). It does NOT claim adversarial
        completeness: a TOCTOU deletion in the window between ``is_file()`` and ``AuditChain.load()``
        would still read as verified-but-empty — but that is within the documented keyless-verify
        limitation (keyless ``verified`` is consistency-only; tamper-evidence needs the signed
        checkpoint/anchor, and any consumer treating an empty chain as attested must also check
        ``records > 0``). An existing EMPTY regular file still verifies vacuously (a legitimately-
        empty chain is internally consistent), so ONLY the missing/not-a-regular-file case is gated.

        Origin: 2026-07-12 antifragile sim-user finding (security/ops + custom-worker personas),
        probe-confirmed that ``AuditReader.load(missing)`` returned ``verified=True`` / 0 records.
        """
        p = Path(path)
        if not p.is_file():
            # Distinguish genuinely-missing from exists-but-not-a-regular-file so the reason is
            # accurate (a directory/FIFO is not "not found"). Both fail closed identically.
            reason = ("audit file not found" if not p.exists()
                      else "audit path is not a regular file (directory/FIFO/device not supported)")
            return cls(
                records=[], verified=False, path=p,
                load_error=f"{reason}: {p} (not a verified chain)",
            )
        chain = AuditChain(p)
        # load() reloads from disk and returns True iff the chain verifies after load. On a False return
        # it records WHICH failure it was in ``chain.load_error`` ("unreadable" vs "chain_inconsistent");
        # thread it so a reader-layer surface can disclose the reason (mirrors ``keel verify``'s reason=).
        verified = chain.load()
        return cls(records=chain.records(), verified=verified, path=p,
                   chain_load_error=chain.load_error)

    def by_episode(self) -> dict[str, list[AuditRecord]]:
        """Group records by episode_id, preserving in-chain order within each group."""
        groups: dict[str, list[AuditRecord]] = {}
        for r in self.records:
            groups.setdefault(r.episode_id, []).append(r)
        return groups

    def by_actor(self) -> dict[str, list[AuditRecord]]:
        """Group records by actor code, preserving in-chain order within each group."""
        groups: dict[str, list[AuditRecord]] = {}
        for r in self.records:
            groups.setdefault(r.actor, []).append(r)
        return groups

    def __len__(self) -> int:
        return len(self.records)

    def __iter__(self):
        return iter(self.records)
