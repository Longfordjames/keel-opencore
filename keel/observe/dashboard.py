"""Static HTML observability dashboard over an audit run.

This renders a *self-contained* HTML page (inline CSS only, no external assets/CDN) that
summarizes one persisted audit chain: a header with the keyless hash-chain integrity status
(VERIFIED / EMPTY / TAMPERED / UNVERIFIED — consistency-only, NOT signed tamper-evidence; EMPTY =
a vacuously-verified 0-record chain, never green VERIFIED; see :func:`_status_html`) and headline
counts, a metrics table (reusing :func:`keel.observe.metrics.run_metrics` so the numbers
can never drift from the rest of observability), and a timeline table with one row per
audit record.

Everything is derived from the hash-chained audit log — the OS's single source of truth —
so the page faithfully reflects what actually happened in the run.

Pure stdlib. ``serve`` lazily imports ``http.server``/``socketserver`` inside the function
so the module top level stays dependency-clean and import-cheap.
"""

from __future__ import annotations

from html import escape
from pathlib import Path

from keel.kernel.types import AuditRecord
from keel.observe.metrics import _key_field, run_metrics
from keel.observe.reader import AuditReader

# Inline stylesheet — deliberately tiny and self-contained (no CDN, no external fonts).
_CSS = """
body{font-family:-apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif;
margin:0;padding:24px;background:#0f1115;color:#e6e6e6;}
h1{font-size:20px;margin:0 0 4px;}
h2{font-size:15px;margin:24px 0 8px;color:#9aa4b2;text-transform:uppercase;
letter-spacing:.05em;}
.status{display:inline-block;padding:2px 10px;border-radius:10px;font-weight:600;
font-size:13px;}
.status.ok{background:#143d2b;color:#5ee2a0;}
.status.bad{background:#451c1c;color:#ff7a7a;}
.status.warn{background:#3d3413;color:#e2c15e;}
.counts{margin:10px 0 0;color:#c7ccd4;font-size:14px;}
.counts b{color:#fff;}
table{border-collapse:collapse;width:100%;font-size:13px;}
th,td{text-align:left;padding:6px 10px;border-bottom:1px solid #232733;
vertical-align:top;}
th{color:#9aa4b2;font-weight:600;background:#161922;position:sticky;top:0;}
tr:hover td{background:#161922;}
td.mono,th.mono{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;}
.metrics td:first-child{color:#9aa4b2;width:240px;}
.empty{color:#9aa4b2;font-style:italic;}
""".strip()


def _esc(value: object) -> str:
    return escape(str(value), quote=True)


def _status_html(verified: bool, load_error: str | None = None, record_count: int = -1) -> str:
    """Four keyless integrity states (consistency-only — NOT signed tamper-evidence):

    * VERIFIED   — the chain was READ, has ``record_count > 0``, and the keyless hash-chain
      re-links cleanly.
    * EMPTY      — ``verified=True`` but ``record_count == 0``. A genuinely-empty OR
      truncated-to-empty chain re-verifies VACUOUSLY True (there is nothing to re-link), so it is
      badged as a distinct NEUTRAL "EMPTY" state, never green VERIFIED — nothing is attested, and a
      0-record chain must not be mis-read as a healthy verified run. This is the HTML analogue of the
      prometheus ``keel_audit_verified`` "attested only alongside ``keel_audit_records_total > 0``"
      compound rule (an in-place ``truncate -s 0`` of an existing audit still passes ``is_file()`` and
      re-verifies True, so ``AuditReader.verified`` alone does NOT catch it — the record count does).
      ``record_count == -1`` (unknown, the default when a caller does not pass a count) is treated as
      VERIFIED, preserving the legacy badge for callers that do not thread the count.
    * UNVERIFIED — the chain could NOT be read at all (missing / non-regular path; ``load_error``
      set). Honest "unknown", NOT proven TAMPERED — nothing was read, so no alteration is shown.
    * TAMPERED   — ``verified=False`` with NO ``load_error`` (the fall-through). The COMMON case is
      a chain that parsed to a record list whose keyless hash-chain re-link FAILED — evidence the
      bytes were ALTERED after write (edit / insert / delete / reorder / truncation / corruption).
      Keyless proves ALTERATION, not the actor's identity or malicious intent, and cannot catch a
      wholesale re-chained forgery (that needs the signed checkpoint/anchor). NOTE (honest scope):
      this branch ALSO currently swallows a REGULAR file that could not be fully read (permission-
      denied / parse error) — ``AuditReader.load`` surfaces those as ``verified=False`` with
      ``load_error`` UNSET (a known reader-layer limitation, logged), so they land here rather than
      in UNVERIFIED. That is fail-SAFE (a red "bad" badge either way), but it means TAMPERED is not
      a proof the file was read + parsed. Two out-of-family reviewers (2026-07-12) flagged the word
      "TAMPERED" as implying proven intent; the label is kept as the conventional tamper-evidence
      alarm for a failed keyless verify, with the keyless scope stated symmetrically to UNVERIFIED.
      :func:`_status_caveat` renders the keyless scope next to the badge so the operator-facing
      surface — not just this docstring — carries it (a third out-of-family catch, 2026-07-12).
    """
    if verified:
        if record_count == 0:
            # Vacuous: nothing to attest. Distinct neutral badge, never green VERIFIED.
            return '<span class="status warn">EMPTY</span>'
        return '<span class="status ok">VERIFIED</span>'
    if load_error:
        # Fail SAFE without over-claiming tamper-evidence. A missing / non-regular-file audit
        # path could not be READ at all, so the honest status is UNVERIFIED (unknown), NOT
        # proven TAMPERED — keyless ``verified`` is consistency-only (see AuditReader.load).
        return '<span class="status bad">UNVERIFIED</span>'
    # verified=False, load_error unset: keyless hash-chain failed to re-link -> a detected integrity
    # break (alteration/truncation/corruption). Keyless attests ALTERATION, not adversarial intent.
    # (A permission-denied / parse-failed REGULAR file also lands here today — reader.py does not yet
    # set load_error for those; fail-safe to the red badge, documented in the docstring above.)
    return '<span class="status bad">TAMPERED</span>'


def _status_caveat(verified: bool, load_error: str | None, record_count: int) -> str:
    """The operator-facing keyless-scope caveat for the EMPTY / TAMPERED badges (plain text).

    Renders next to the badge so the honest scope lives on the SURFACE, not just in the
    :func:`_status_html` docstring — the UNVERIFIED case already shows its ``load_error`` reason;
    this gives EMPTY and TAMPERED the symmetric caveat two out-of-family reviewers asked for.
    Returns "" for VERIFIED (records>0) and UNVERIFIED (its reason is already shown).
    """
    if verified:
        if record_count == 0:
            return ("0 records — the chain is vacuously consistent, so NOTHING is attested "
                    "(a genuinely-empty OR truncated-away audit reads identically). Not a healthy run.")
        return ""
    if not load_error:
        return ("keyless hash-chain integrity break — consistency-only, proves ALTERATION, not "
                "signed tamper-evidence or intent; an unreadable / parse-failed regular file also "
                "lands here.")
    return ""


def _metrics_rows(metrics: dict) -> str:
    """Flatten the metrics dict into ``label / value`` table rows."""
    # Scalar headline metrics, in a stable, readable order.
    order = (
        "total_records", "distinct_episodes", "tokens_issued",
        "tokens_consumed", "denials", "kills",
    )
    rows: list[str] = []
    for key in order:
        if key in metrics:
            rows.append(f"<tr><td>{_esc(key)}</td>"
                        f"<td class='mono'>{_esc(metrics[key])}</td></tr>")
    # Episodes list (may be empty).
    episodes = metrics.get("episodes", [])
    rows.append("<tr><td>episodes</td>"
                f"<td class='mono'>{_esc(', '.join(episodes)) or '&mdash;'}</td></tr>")
    # Per-actor and per-action breakdowns, rendered as compact ``k=v`` lists.
    for label in ("per_actor", "per_action"):
        breakdown = metrics.get(label, {})
        pretty = ", ".join(f"{k}={v}" for k, v in sorted(breakdown.items()))
        rows.append(f"<tr><td>{_esc(label)}</td>"
                    f"<td class='mono'>{_esc(pretty) or '&mdash;'}</td></tr>")
    return "\n".join(rows)


def _timeline_rows(records: list[AuditRecord]) -> str:
    """One ``<tr>`` per record: relative ts, actor, action, key payload field."""
    if not records:
        return "<tr><td colspan='4' class='empty'>no records</td></tr>"
    t0 = records[0].timestamp
    rows: list[str] = []
    for r in records:
        rel = r.timestamp - t0
        key = _key_field(r.payload)
        rows.append(
            "<tr>"
            f"<td class='mono'>{rel:.3f}</td>"
            f"<td class='mono'>{_esc(r.actor)}</td>"
            f"<td class='mono'>{_esc(r.action)}</td>"
            f"<td class='mono'>{_esc(key)}</td>"
            "</tr>"
        )
    return "\n".join(rows)


def render_html(records: list[AuditRecord], *, verified: bool | None = None,
                load_error: str | None = None) -> str:
    """Render a self-contained static HTML dashboard for an audit record stream.

    The page reflects the canonical hash chain: header status + counts, a metrics table
    (via :func:`run_metrics`), and a per-record timeline table. No external assets.

    ``verified``: the hash-chain verify verdict to badge — KEYLESS consistency-only (the chain
    re-links), NOT a cryptographic tamper-proof (the signed anchor/checkpoint path is the actual
    tamper-evidence layer). When ``None`` (the default), it is
    computed locally by re-verifying ``records`` in memory (:func:`_records_verify`) — so a
    bare list of records (e.g. the in-memory :func:`serve` path) still yields a meaningful
    status. A caller with a loaded :class:`AuditReader` should pass the AUTHORITATIVE on-disk
    verdict ``verified=reader.verified`` instead: a MISSING / non-regular on-disk chain loads
    as ``records=[]``, and an empty list re-verifies VACUOUSLY True — so recomputing locally
    would false-green a missing chain as VERIFIED. ``load_error`` (from
    ``reader.load_error``) marks that the on-disk audit could not be read at all, so the badge
    reads UNVERIFIED (unknown) rather than the over-claiming TAMPERED, and the reason is shown.

    A verified chain with ZERO records (a genuinely-empty OR an existing file truncated to
    empty — both pass ``is_file()`` and re-verify vacuously, so ``verified`` alone does not catch
    them) badges the distinct neutral EMPTY state, never green VERIFIED (see :func:`_status_html`);
    :func:`_status_caveat` renders the keyless scope for the EMPTY / TAMPERED badges on the page.
    """
    metrics = run_metrics(records)
    if verified is None:
        verified = _records_verify(records)
    caveat = _status_caveat(verified, load_error, len(records))
    episodes = metrics.get("episodes", [])
    header_counts = (
        f"<span class='counts'><b>{metrics['total_records']}</b> records &middot; "
        f"<b>{metrics['distinct_episodes']}</b> episodes &middot; "
        f"<b>{metrics['tokens_issued']}</b> tokens issued &middot; "
        f"<b>{metrics['denials']}</b> denials &middot; "
        f"<b>{metrics['kills']}</b> kills</span>"
    )
    ep_label = _esc(", ".join(episodes)) if episodes else "&mdash;"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Keel Audit Dashboard</title>
<style>{_CSS}</style>
</head>
<body>
<h1>Keel Audit Dashboard {_status_html(verified, load_error, len(records))}</h1>
{f'<div class="counts">audit: <span class="mono">{_esc(load_error)}</span></div>' if load_error else ''}
{f'<div class="counts empty">{_esc(caveat)}</div>' if caveat else ''}
<div class="counts">episode(s): <span class="mono">{ep_label}</span></div>
{header_counts}

<h2>Metrics</h2>
<table class="metrics">
<thead><tr><th>metric</th><th>value</th></tr></thead>
<tbody>
{_metrics_rows(metrics)}
</tbody>
</table>

<h2>Timeline</h2>
<table class="timeline">
<thead><tr><th>ts</th><th>actor</th><th>action</th><th>payload</th></tr></thead>
<tbody>
{_timeline_rows(records)}
</tbody>
</table>
</body>
</html>
"""


def _records_verify(records: list[AuditRecord]) -> bool:
    """Re-verify a plain record list against the kernel's own chain verifier.

    Reuses :meth:`keel.kernel.audit.AuditChain.verify` (the canonical genesis-anchored,
    link-by-link check) so the dashboard's status can never disagree with the kernel's.
    This is KEYLESS consistency (the chain re-links), NOT signed tamper-evidence. A dashboard
    built from records alone reports this keyless-consistency status; an EMPTY stream is
    vacuously verified, so a caller that could be handed an empty/unreadable chain should pass
    the authoritative ``verified=reader.verified`` into :func:`render_html` rather than rely on
    this recompute (see the ``verified`` / ``load_error`` params there).
    """
    from keel.kernel.audit import AuditChain  # lazy: keep top level dependency-clean

    chain = AuditChain()
    chain._records = list(records)
    return chain.verify()


def write_report(audit_path: Path | str, out_html: Path | str) -> Path:
    """Load an audit file, render the dashboard, and write it to ``out_html``.

    Returns the path of the written HTML file.
    """
    reader = AuditReader.load(audit_path)
    # Propagate the AUTHORITATIVE on-disk verdict + read-error so a missing / non-regular
    # audit path badges UNVERIFIED, not a vacuous-empty-list VERIFIED (the false-green this
    # entry point had before: reader.load() fails closed, but the empty record list re-verifies
    # True unless the verdict is threaded through). The in-memory ``serve``/``render_html`` path
    # is unaffected (it still recomputes locally by default).
    html = render_html(reader.records, verified=reader.verified, load_error=reader.load_error)
    out = Path(out_html)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    return out


def serve(records: list[AuditRecord], host: str = "127.0.0.1", port: int = 0):
    """Serve the rendered dashboard from a background thread (best-effort, ephemeral).

    Binds an ephemeral port by default (``port=0``) so tests never collide. Returns the
    ``http.server.HTTPServer``; the caller is responsible for calling ``.shutdown()`` (and
    ``.server_close()``). The bound address is available via ``server.server_address``.
    """
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer  # lazy import

    html = render_html(records).encode("utf-8")

    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802 (http.server naming)
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)

        def log_message(self, *_args):  # silence default stderr logging
            pass

    server = HTTPServer((host, port), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server
