"""Dashboard tests: render a static HTML observability page from a real audit run.

Like test_observe, these run an actual Orchestrator (StubWorker, no API), persist the
hash-chained audit log, read it back via AuditReader, and assert the rendered HTML
faithfully reflects that canonical chain.
"""

from __future__ import annotations

from pathlib import Path
from urllib.request import urlopen

import pytest

from keel.observe import AuditReader
from keel.observe.dashboard import render_html, serve, write_report
from keel.observe.metrics import run_metrics
from keel.runtime.orchestrator import build_default


@pytest.fixture()
def audit_file(tmp_path: Path) -> Path:
    p = tmp_path / "audit.jsonl"
    orch = build_default(audit_path=p)
    report = orch.run("dashboard me")
    assert report.ok
    assert report.audit_verified
    assert p.exists()
    return p


def test_render_html_structure(audit_file: Path):
    reader = AuditReader.load(audit_file)
    html = render_html(reader.records)
    assert isinstance(html, str)
    # self-contained page markers
    assert "<html" in html
    assert "</html>" in html
    assert "<style>" in html  # inline CSS only
    # no external assets / CDN
    assert "http://" not in html
    assert "https://" not in html
    assert "<script" not in html
    # the canonical run marker appears (run_started is emitted by the orchestrator)
    assert "run_started" in html
    # a green run verifies -> the verified status is shown
    assert reader.verified is True
    assert "VERIFIED" in html


def test_render_html_reflects_metrics(audit_file: Path):
    reader = AuditReader.load(audit_file)
    m = run_metrics(reader.records)
    html = render_html(reader.records)
    # headline counts surface in the page
    assert str(m["total_records"]) in html
    assert "tokens issued" in html
    # one timeline row per record (each record contributes a <tr> in the timeline table)
    assert html.count("<tr>") >= len(reader.records)


def test_render_html_tampered_status():
    # a record whose hash doesn't chain -> not verified -> TAMPERED status
    from keel.kernel.types import AuditRecord

    bad = AuditRecord(
        episode_id="ep-x", actor="R", action="run_started",
        payload={"goal": "x"}, timestamp=1.0,
        prev_hash="deadbeef", record_hash="notahash",
    )
    html = render_html([bad])
    assert "TAMPERED" in html
    assert "VERIFIED" not in html


def test_render_html_empty():
    html = render_html([])
    assert "<html" in html
    # An empty stream re-verifies VACUOUSLY True, but 0 records attest nothing -> the honest
    # badge is the neutral EMPTY, NOT green VERIFIED (else a 0-record chain reads as a healthy run).
    assert "EMPTY" in html
    assert 'class="status ok">VERIFIED' not in html


def test_write_report_produces_html_file(audit_file: Path, tmp_path: Path):
    out = tmp_path / "report.html"
    returned = write_report(audit_file, out)
    assert returned == out
    assert out.exists()
    content = out.read_text(encoding="utf-8")
    assert content.strip() != ""
    assert "<html" in content
    assert "run_started" in content


def test_serve_returns_servable_page(audit_file: Path):
    reader = AuditReader.load(audit_file)
    server = serve(reader.records)  # ephemeral port (0), background thread
    try:
        host, port = server.server_address[0], server.server_address[1]
        assert port != 0  # an ephemeral port was actually bound
        with urlopen(f"http://{host}:{port}/", timeout=5) as resp:
            body = resp.read().decode("utf-8")
        assert "<html" in body
        assert "run_started" in body
    finally:
        server.shutdown()
        server.server_close()


def test_write_report_missing_audit_is_not_false_green(tmp_path: Path):
    """REGRESSION (antifragile deep-pass, 2026-07-12): write_report(<missing>) must NOT badge
    VERIFIED. AuditReader.load fails closed (verified=False, records=[]), but an empty list
    re-verifies VACUOUSLY True — so unless write_report threads reader.verified through, a
    missing on-disk chain false-greens as VERIFIED. It must badge UNVERIFIED (not the
    over-claiming TAMPERED) and surface the read reason. This is a governance foot-gun: an
    operator trusting the dashboard badge over the JSON reader.verified.
    """
    missing = tmp_path / "nope.jsonl"
    out = tmp_path / "report.html"
    assert not missing.exists()
    write_report(missing, out)
    html = out.read_text(encoding="utf-8")
    assert 'class="status ok">VERIFIED' not in html  # <-- the false-green that must never return
    assert "UNVERIFIED" in html                        # honest: unreadable, not proven tampered
    assert "TAMPERED" not in html                      # do not over-claim tamper-evidence
    assert "not found" in html                         # the load_error reason is shown


def test_render_html_verified_override_beats_local_recompute(tmp_path: Path):
    """An explicit ``verified=`` overrides the local re-verify. Empty records re-verify True
    locally, but passing verified=False (the authoritative on-disk verdict) must win → the
    badge is UNVERIFIED, proving the override — not the vacuous recompute — drives the status.
    """
    html = render_html([], verified=False, load_error="audit file not found: x")
    assert 'class="status ok">VERIFIED' not in html
    assert "UNVERIFIED" in html
    # And the deliberate in-memory bare-list path (no override) re-verifies vacuously — but with
    # 0 records it badges the neutral EMPTY, not green VERIFIED (never a 0-record false-green).
    bare = render_html([])
    assert "EMPTY" in bare
    assert 'class="status ok">VERIFIED' not in bare


def test_write_report_tampered_badges_tampered_not_unverified(audit_file: Path, tmp_path: Path):
    """REGRESSION (antifragile deep-pass #6, 2026-07-12): a READABLE-but-broken chain must badge
    TAMPERED — the new UNVERIFIED branch (added for unreadable/missing audits) must NOT swallow a
    genuine integrity break. Two reviewers converged that TAMPERED-vs-UNVERIFIED routing is the
    honest split: UNVERIFIED = could-not-read (load_error set), TAMPERED = read-OK-but-chain-failed
    (load_error None). This pins the load_error-None -> TAMPERED path so it can never silently
    downgrade to the softer UNVERIFIED (or false-green to VERIFIED)."""
    import json

    lines = audit_file.read_text(encoding="utf-8").splitlines()
    assert lines
    obj = json.loads(lines[0])
    obj["kind"] = str(obj.get("kind", "")) + "_TAMPER"  # break the hash-chain link, keep valid JSON
    lines[0] = json.dumps(obj)
    tampered = tmp_path / "tampered.jsonl"
    tampered.write_text("\n".join(lines) + "\n", encoding="utf-8")

    reader = AuditReader.load(tampered)
    assert reader.verified is False and reader.load_error is None  # read OK, integrity failed
    html = write_report(tampered, tmp_path / "tamp.html").read_text(encoding="utf-8")
    assert "TAMPERED" in html                             # detected integrity break
    assert "UNVERIFIED" not in html                       # must NOT downgrade to the read-error state
    assert 'class="status ok">VERIFIED' not in html       # and must NOT false-green


def test_write_report_empty_existing_audit_is_not_false_green(tmp_path: Path):
    """REGRESSION (antifragile deep-pass, 2026-07-12, out-of-family gate catch): an EXISTING but
    EMPTY on-disk audit (a genuinely-empty file, or one truncated in place via ``truncate -s 0``)
    still passes ``AuditReader.load``'s ``is_file()`` check and re-verifies VACUOUSLY True — so
    ``reader.verified`` alone does NOT catch it, and threading only ``verified`` would STILL badge
    green VERIFIED with 0 records. It must badge the neutral EMPTY (nothing attested), never green
    VERIFIED — the HTML analogue of the prometheus ``verified==1 only attested alongside records>0``
    compound rule. This closes the residual false-green two out-of-family reviewers flagged."""
    empty = tmp_path / "empty.jsonl"
    empty.write_text("", encoding="utf-8")  # existing, regular, zero records
    reader = AuditReader.load(empty)
    assert reader.verified is True and reader.load_error is None and len(reader.records) == 0
    html = write_report(empty, tmp_path / "empty.html").read_text(encoding="utf-8")
    assert "EMPTY" in html                                # honest: 0 records attest nothing
    assert 'class="status ok">VERIFIED' not in html       # <-- the vacuous false-green that must never return
    assert "TAMPERED" not in html                         # a legit-empty chain is not an integrity break
    assert "attested" in html                             # the operator-facing caveat is rendered


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
