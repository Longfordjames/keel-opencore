"""Tests for the control-plane HTTP API (keel.serve).

Every test starts a real server on an ephemeral port (``port=0``) in a background
thread, drives it with stdlib ``urllib`` only, and shuts it down cleanly. No fixed port,
no blocking. The default stub worker means none of this touches the network.
"""

from __future__ import annotations

import json
import re
import socket
import threading
import urllib.error
import urllib.request
from collections.abc import Iterator
from pathlib import Path

import pytest

import keel
from keel.serve import serve


@pytest.fixture()
def server(tmp_path: Path) -> Iterator[tuple[str, object]]:
    """Start a server on an ephemeral port with a temp audit dir; tear it down."""
    srv = serve(host="127.0.0.1", port=0, audit_dir=tmp_path / "audit")
    host, port = srv.server_address[0], srv.server_address[1]
    base = f"http://{host}:{port}"
    assert port != 0  # an ephemeral port was actually allocated
    try:
        yield base, srv
    finally:
        srv.shutdown()
        srv.server_close()


def _get(base: str, path: str) -> tuple[int, bytes, str]:
    req = urllib.request.Request(base + path, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, resp.read(), resp.headers.get("Content-Type", "")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read(), exc.headers.get("Content-Type", "")


def _post_json(base: str, path: str, payload: dict) -> tuple[int, bytes]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        base + path, data=data, method="POST",
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()


def test_healthz(server) -> None:
    base, _ = server
    status, body, ctype = _get(base, "/healthz")
    assert status == 200
    assert "application/json" in ctype
    doc = json.loads(body)
    assert doc == {"status": "ok", "keel": keel.__version__}


def test_run_stub_returns_verified_report(server) -> None:
    base, _ = server
    status, body = _post_json(base, "/run", {"goal": "build a thing"})
    assert status == 200
    doc = json.loads(body)
    # Promised JSON shape.
    for key in ("episode_id", "ok", "tasks_ok", "audit_tail", "verified"):
        assert key in doc, f"missing {key} in {doc}"
    assert doc["ok"] is True
    assert doc["verified"] is True
    assert doc["tasks_ok"] >= 1
    assert doc["tasks_ok"] == doc["tasks_total"]
    assert isinstance(doc["episode_id"], str) and doc["episode_id"]
    assert isinstance(doc["audit_tail"], str) and doc["audit_tail"]


def test_run_explicit_stub_worker(server) -> None:
    base, _ = server
    status, body = _post_json(base, "/run", {"goal": "g", "worker": "stub"})
    assert status == 200
    assert json.loads(body)["verified"] is True


def test_run_rejects_missing_goal(server) -> None:
    base, _ = server
    status, body = _post_json(base, "/run", {})
    assert status == 400
    assert "goal" in json.loads(body)["error"]


def test_run_rejects_unknown_worker(server) -> None:
    base, _ = server
    status, body = _post_json(base, "/run", {"goal": "g", "worker": "gpt-9000"})
    assert status == 400
    assert "gpt-9000" in json.loads(body)["error"]


def test_metrics_empty_before_run(server) -> None:
    base, _ = server
    status, body, ctype = _get(base, "/metrics")
    assert status == 200
    assert "text/plain" in ctype
    text = body.decode("utf-8")
    # Valid Prometheus exposition even with no run yet.
    assert "# TYPE keel_audit_records_total counter" in text
    assert re.search(r"^keel_audit_records_total 0$", text, re.MULTILINE)


def test_metrics_after_run(server) -> None:
    base, _ = server
    run_status, _ = _post_json(base, "/run", {"goal": "metrics goal"})
    assert run_status == 200

    status, body, ctype = _get(base, "/metrics")
    assert status == 200
    assert "text/plain" in ctype
    text = body.decode("utf-8")
    assert "# TYPE keel_audit_records_total counter" in text
    match = re.search(r"^keel_audit_records_total (\d+)$", text, re.MULTILINE)
    assert match is not None
    assert int(match.group(1)) > 0


def test_metrics_exposes_verified_gauge(server) -> None:
    """REGRESSION (antifragile deep-pass, 2026-07-12): /metrics must export keel_audit_verified
    so a scraper can tell a verified last-run chain from a tampered / unreadable one — the
    surface previously carried no verified signal at all."""
    base, _ = server
    assert _post_json(base, "/run", {"goal": "verified gauge goal"})[0] == 200
    status, body, _ = _get(base, "/metrics")
    assert status == 200
    text = body.decode("utf-8")
    assert "# TYPE keel_audit_verified gauge" in text
    assert re.search(r"^keel_audit_verified 1$", text, re.MULTILINE)


def test_metrics_before_run_is_not_false_green(server) -> None:
    """REGRESSION (antifragile deep-pass #6, 2026-07-12): a FRESH server (no /run yet) must NOT
    export keel_audit_verified 1. There is no verified chain, so the honest gauge is 0 — the
    bare-list default recompute would vacuously say 1 (the false-green this closes). records=0
    disambiguates, so the compound alert (verified==0 and records>0) still won't false-fire."""
    base, _ = server
    status, body, _ = _get(base, "/metrics")
    assert status == 200
    text = body.decode("utf-8")
    assert re.search(r"^keel_audit_verified 0$", text, re.MULTILINE)  # <-- not a vacuous 1
    assert re.search(r"^keel_audit_records_total 0$", text, re.MULTILINE)


def test_metrics_missing_last_audit_file_is_not_false_green(server) -> None:
    """REGRESSION (antifragile deep-pass #6, 2026-07-12): after a real run, if the last-run audit
    file is DELETED/moved, /metrics must NOT keep exporting keel_audit_verified 1. Convergently
    flagged by Composer + Gemini + an ops sim-user: the no-run/deleted branch called
    render_prometheus([]) with no verified= override -> vacuous 1. It must export 0.
    HONEST SCOPE (out-of-family gate): this guards the false-GREEN only. The export here is
    verified 0 / records_total 0 — INDISTINGUISHABLE from a fresh never-ran server, so the compound
    alert (verified==0 and records>0) deliberately does NOT fire on evidence-loss; alerting on
    "ran then vanished" needs a separate run-liveness signal (disclosed follow-up)."""
    base, srv = server
    assert _post_json(base, "/run", {"goal": "will be deleted"})[0] == 200
    audit_path = Path(srv.last_audit_path)  # type: ignore[attr-defined]
    assert audit_path.exists()
    audit_path.unlink()  # simulate evidence loss / rotated-away file
    status, body, _ = _get(base, "/metrics")
    assert status == 200
    text = body.decode("utf-8")
    assert re.search(r"^keel_audit_verified 0$", text, re.MULTILINE)  # <-- not the vacuous 1
    assert re.search(r"^keel_audit_records_total 0$", text, re.MULTILINE)


def test_metrics_tampered_chain_over_http(server) -> None:
    """REGRESSION (antifragile deep-pass #6, 2026-07-12): HTTP-level tamper coverage (sim-user #10).
    After a run, corrupt a record in the on-disk chain -> /metrics must export keel_audit_verified 0
    WITH keel_audit_records_total > 0 (so the compound alert fires). Guards the serve threading of
    reader.verified against a silent regression that unit-level prometheus tests would miss."""
    base, srv = server
    assert _post_json(base, "/run", {"goal": "tamper me"})[0] == 200
    audit_path = Path(srv.last_audit_path)  # type: ignore[attr-defined]
    lines = audit_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) >= 2, "need a valid prefix + a later record to tamper"
    # Tamper a record's ``kind`` field, keeping the line valid JSON: AuditChain.load() appends EVERY
    # record that PARSES (it does NOT stop at the broken link / return a "valid prefix"), then
    # verify() fails on the re-link -> verified=0 with records_total = the full parsed count (>0), so
    # the compound alert fires. This holds for a GENESIS tamper too (a hash break on a valid-JSON
    # line still parses -> records_total>0). records_total drops to 0 only when the FIRST line fails to
    # PARSE (non-JSON) or the file is missing/non-regular -> those export verified 0 / records 0. (An
    # existing EMPTY file is DIFFERENT: it re-verifies vacuously -> verified 1 / records 0, handled by
    # the records>0 compound rule, not by verified.) All these low-record states are indistinguishable
    # from a fresh server at the alert layer; detecting them needs a run-liveness signal, not this alert.
    obj = json.loads(lines[-1])
    obj["kind"] = str(obj.get("kind", "")) + "_TAMPER"  # break the hash-chain link
    lines[-1] = json.dumps(obj)
    audit_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    status, body, _ = _get(base, "/metrics")
    assert status == 200
    text = body.decode("utf-8")
    assert re.search(r"^keel_audit_verified 0$", text, re.MULTILINE)  # detected integrity break
    rec = re.search(r"^keel_audit_records_total (\d+)$", text, re.MULTILINE)
    assert rec is not None and int(rec.group(1)) > 0  # records present (full parsed count) -> compound alert fires


def test_audit_by_episode_id(server) -> None:
    base, _ = server
    run_status, run_body = _post_json(base, "/run", {"goal": "audit goal"})
    assert run_status == 200
    episode_id = json.loads(run_body)["episode_id"]

    status, body, ctype = _get(base, f"/audit/{episode_id}")
    assert status == 200
    assert "application/json" in ctype
    doc = json.loads(body)
    assert doc["verified"] is True
    assert doc["records"] > 0
    assert "metrics" in doc
    assert doc["metrics"]["total_records"] == doc["records"]
    assert episode_id in doc["metrics"]["episodes"]


def test_audit_empty_chain_and_lock_sidecar_not_false_green(server) -> None:
    # Regression (dirty-tree recovery of the flock arm, 2026-07-16): the advisory audit write-lock
    # sidecar ``<episode>.jsonl.lock`` is created eagerly at Kernel construction — an empty 0-byte
    # coordination artifact that now sits next to EVERY audit file. AuditReader's predicate is VACUOUSLY
    # True on an empty file, so ``/audit/<id>.jsonl.lock`` (and ANY empty audit file) would read back as
    # a false-green ``verified=True, records=0``. The /audit endpoint must report verified=False when
    # there are 0 records to attest (matching /metrics) — no empty file is served as a verified chain.
    base, srv = server
    run_status, run_body = _post_json(base, "/run", {"goal": "lock sidecar goal"})
    assert run_status == 200
    episode_id = json.loads(run_body)["episode_id"]

    # The empty .lock sidecar exists on disk (eager creation) — exactly the false-green surface.
    sidecar = Path(srv.audit_dir) / f"{episode_id}.jsonl.lock"  # type: ignore[attr-defined]
    assert sidecar.exists() and sidecar.stat().st_size == 0, "empty .lock sidecar should exist"

    # The real audit still serves as a genuine verified chain (records > 0).
    ok = json.loads(_get(base, f"/audit/{episode_id}")[1])
    assert ok["verified"] is True and ok["records"] > 0

    # The sidecar is served honestly (200) but as verified=False/records=0 — NOT a false-green.
    status, body, _ = _get(base, f"/audit/{episode_id}.jsonl.lock")
    assert status == 200, f"expected 200, got {status}: {body!r}"
    doc = json.loads(body)
    assert doc["records"] == 0 and doc["verified"] is False, "empty sidecar must NOT read as verified"

    # General root: ANY empty audit file under the dir reads verified=False (not just the sidecar).
    (Path(srv.audit_dir) / "empty.jsonl").write_bytes(b"")  # type: ignore[attr-defined]
    edoc = json.loads(_get(base, "/audit/empty")[1])
    assert edoc["records"] == 0 and edoc["verified"] is False


def test_audit_unknown_id_404(server) -> None:
    base, _ = server
    status, body, _ = _get(base, "/audit/ep-does-not-exist")
    assert status == 404
    assert "not found" in json.loads(body)["error"]


def test_unknown_route_404(server) -> None:
    base, _ = server
    status, _, _ = _get(base, "/nope")
    assert status == 404


@pytest.mark.parametrize("attack", [
    "..%2f..%2f..%2fetc%2fpasswd",          # percent-encoded ../../../etc/passwd
    "/etc/passwd",                          # bare absolute path (-> /audit//etc/passwd)
    "%2fetc%2fpasswd",                      # encoded absolute path
    "....%2f....%2f....%2fetc%2fpasswd",     # doubled-dot traversal
    "%252e%252e%2f%252e%252e%2fetc%2fpasswd",  # double-encoded ..%2f..
    "..%5c..%5cetc%5cpasswd",               # backslash traversal
])
def test_audit_traversal_and_absolute_refs_refused(server, attack) -> None:
    # R1: the /audit resolver canonicalizes the ref and CONFINES it under the audit dir. A traversal or
    # absolute ref must 404 and never read a file outside the audit dir (no /etc/passwd contents leak).
    base, _ = server
    status, body, _ = _get(base, f"/audit/{attack}")
    assert status == 404, f"{attack!r} should be refused, got {status}"
    assert b"root:" not in body, f"{attack!r} leaked file contents"


def test_audit_absolute_path_to_real_file_refused(server, tmp_path: Path) -> None:
    # R1: even an absolute path to a real, readable audit-format file OUTSIDE the audit dir is refused —
    # resolution is confined under the server's audit dir, not the whole filesystem.
    secret = tmp_path / "outside.jsonl"
    secret.write_text('{"not": "yours"}\n', encoding="utf-8")
    # urllib collapses a leading '//'; encode the absolute path so it survives to the resolver.
    import urllib.parse
    ref = urllib.parse.quote(str(secret), safe="")
    status, _, _ = _get(base=server[0], path=f"/audit/{ref}")
    assert status == 404


def test_serve_uses_ephemeral_port_and_shuts_down(tmp_path: Path) -> None:
    # Independent of the fixture: prove serve(port=0) is non-blocking and clean.
    srv = serve(host="127.0.0.1", port=0, audit_dir=tmp_path)
    try:
        host, port = srv.server_address
        assert host == "127.0.0.1"
        assert port != 0
        status, _, _ = _get(f"http://127.0.0.1:{port}", "/healthz")
        assert status == 200
    finally:
        srv.shutdown()
        srv.server_close()
    # After shutdown the serve thread must have stopped.
    srv.serve_thread.join(timeout=5)
    assert not srv.serve_thread.is_alive()


# --- audit-dir startup robustness (antifragile deep-pass #13 follow-on, ~/keel_bugs.log #7) ------
# The per-run audit directory holds the tamper-evident hash chain. Its default is CWD-relative,
# so a server launched under a non-writable or surprising cwd (systemd defaults WorkingDirectory
# to "/") used to (a) hide the real location behind a relative banner and (b) start CLEANLY and then
# crash LATE + UNHANDLED on the first POST /run — `_handle_run` mkdir'd the dir OUTSIDE its request
# try/except, so a PermissionError became a raw traceback + a broken client connection, with no hint
# that `--audit-dir <writable>` is the fix. The fix: `serve()` resolves the dir to an ABSOLUTE path
# and validates writability up front (fail-closed AuditDirError) BEFORE binding; and the redundant
# pre-write `_handle_run` mkdir is removed (the guarded audit-write path re-creates the dir INSIDE the
# request try/except, so a mid-life removal now surfaces as a clean 500). Reproduced live pre-fix.


def test_serve_resolves_audit_dir_to_absolute(tmp_path: Path) -> None:
    """A relative audit_dir is stored as an ABSOLUTE path (so the startup banner shows the real
    absolute location, not a cwd-relative name that silently lands in `/keel-audit` under systemd)."""
    import os

    cwd = os.getcwd()
    os.chdir(tmp_path)  # a writable cwd, so a relative name is legitimately usable
    try:
        srv = serve(host="127.0.0.1", port=0, audit_dir="rel-audit")
        try:
            assert srv.audit_dir.is_absolute()  # type: ignore[attr-defined]
            # Compare against os.path.abspath in the SAME cwd (exactly what the impl does) — NOT
            # tmp_path.resolve(), which would spuriously differ where tmp is a symlink (macOS /tmp).
            assert srv.audit_dir == Path(os.path.abspath("rel-audit"))  # type: ignore[attr-defined]
            assert srv.audit_dir.exists()  # eagerly created at startup  # type: ignore[attr-defined]
        finally:
            srv.shutdown()
            srv.server_close()
    finally:
        os.chdir(cwd)


def test_serve_fails_closed_before_bind_when_audit_dir_uncreatable(tmp_path: Path, monkeypatch) -> None:
    """serve() must fail closed with an actionable AuditDirError (naming the path + --audit-dir) BEFORE
    it binds a socket, when the audit directory cannot be CREATED (non-writable parent). We SPY on
    ThreadingHTTPServer to prove no socket was ever constructed (a fresh port-0 bind would succeed
    regardless, so it cannot pin 'nothing bound' — the spy can)."""
    import os

    import keel.serve as serve_mod
    from keel.serve import AuditDirError

    if os.getuid() == 0:
        pytest.skip("permission bits are not enforced for root; the fail-closed path needs a real EACCES")

    constructed: list[bool] = []
    real_server_cls = serve_mod.ThreadingHTTPServer

    def _spy(*args, **kwargs):
        constructed.append(True)
        return real_server_cls(*args, **kwargs)

    monkeypatch.setattr(serve_mod, "ThreadingHTTPServer", _spy)

    parent = tmp_path / "ro_parent"
    parent.mkdir()
    os.chmod(parent, 0o555)  # read+execute, NOT writable -> mkdir of a child must EACCES
    try:
        with pytest.raises(AuditDirError) as ei:
            serve(host="127.0.0.1", port=0, audit_dir=parent / "keel-audit")
        msg = str(ei.value)
        assert "--audit-dir" in msg and str(parent / "keel-audit") in msg
        assert isinstance(ei.value, OSError)  # `except OSError` still catches it
        assert constructed == [], "serve() constructed the HTTP server before validating the audit dir"
    finally:
        os.chmod(parent, 0o755)  # restore so tmp_path teardown can clean up


def test_serve_fails_closed_when_audit_dir_readonly_existing(tmp_path: Path) -> None:
    """mkdir(exist_ok=True) does NOT raise on an EXISTING read-only dir, so the write-probe belt must
    still fail closed — an operator pointing at a foreign-owned / read-only-mounted keel-audit."""
    import os

    from keel.serve import AuditDirError

    if os.getuid() == 0:
        pytest.skip("permission bits are not enforced for root; the write-probe path needs a real EACCES")

    ro = tmp_path / "ro_existing"
    ro.mkdir()
    os.chmod(ro, 0o555)  # exists, but not writable
    try:
        with pytest.raises(AuditDirError) as ei:
            serve(host="127.0.0.1", port=0, audit_dir=ro)
        assert "not writable" in str(ei.value) and str(ro) in str(ei.value)
    finally:
        os.chmod(ro, 0o755)


def test_cmd_serve_reports_uncreatable_audit_dir_cleanly(tmp_path: Path, capsys) -> None:
    """The `keel serve` CLI must surface an unwritable audit dir as a clean exit-2 message on stderr
    (not a raw traceback), and must NOT block on the serve-forever wait when startup fails."""
    import os

    if os.getuid() == 0:
        pytest.skip("permission bits are not enforced for root")

    from keel.cli import main

    parent = tmp_path / "ro_parent"
    parent.mkdir()
    os.chmod(parent, 0o555)
    try:
        rc = main(["serve", "--audit-dir", str(parent / "keel-audit")])
        assert rc == 2
        err = capsys.readouterr().err
        assert "keel serve:" in err and "--audit-dir" in err
        assert "Traceback" not in err  # a clean message, not a crash dump
    finally:
        os.chmod(parent, 0o755)


def test_run_returns_clean_500_when_audit_dir_removed_midlife(tmp_path: Path) -> None:
    """If the audit dir passes the startup check but is REMOVED mid-life under a now-read-only parent,
    a POST /run must surface a clean 500 JSON error, NOT a raw handler-thread traceback + reset
    connection (the pre-fix failure mode, where an unguarded pre-write `_handle_run` mkdir crashed the
    thread). Post-fix that redundant mkdir is gone: the audit-write path (AuditChain._persist mkdir/open,
    reached via orch.run INSIDE the request try/except) is what fails here, and it is caught → 500.
    Non-vacuous vs HEAD: HEAD's outside-the-try mkdir would raw-crash this same scenario."""
    import os
    import shutil

    if os.getuid() == 0:
        pytest.skip("permission bits are not enforced for root; the mid-life write failure needs a real EACCES")

    parent = tmp_path / "parent"
    audit = parent / "audit"
    srv = serve(host="127.0.0.1", port=0, audit_dir=audit)  # passes startup validation (writable)
    try:
        host, port = srv.server_address
        base = f"http://127.0.0.1:{port}"
        shutil.rmtree(audit)          # the audit dir vanishes...
        os.chmod(parent, 0o555)       # ...and its parent is now read-only -> mkdir(audit) must EACCES
        status, body = _post_json(base, "/run", {"goal": "x"})
        assert status == 500, "a mid-life-removed audit dir under a read-only parent must return a clean 500, not crash"
        assert b"run failed" in body  # the structured error, not a broken connection
    finally:
        os.chmod(parent, 0o755)
        srv.shutdown()
        srv.server_close()


def test_serve_module_main_reports_uncreatable_audit_dir_cleanly(tmp_path: Path, capsys) -> None:
    """The standalone `python -m keel.serve` entrypoint (serve.main) must ALSO surface an unwritable
    audit dir as a clean exit-2 message on stderr (not a raw traceback) and return before the blocking
    serve-forever join — the twin of the `keel serve` CLI path, exercised through the other entrypoint."""
    import os

    from keel.serve import main as serve_main

    if os.getuid() == 0:
        pytest.skip("permission bits are not enforced for root")

    parent = tmp_path / "ro_parent"
    parent.mkdir()
    os.chmod(parent, 0o555)
    try:
        rc = serve_main(["--audit-dir", str(parent / "keel-audit")])
        assert rc == 2
        err = capsys.readouterr().err
        assert "keel-serve:" in err and "--audit-dir" in err
        assert "Traceback" not in err
    finally:
        os.chmod(parent, 0o755)


# --- socket bind startup robustness (antifragile deep-pass #14, ~/keel_bugs.log ops #1) ----------
# `keel serve` / `python -m keel.serve` used to raw-crash with an OSError traceback + exit 1 when the
# control-plane socket could not bind — instead of the clean exit-2 startup contract AuditDirError
# established, which bind failures did not follow. A port already in use is the common supervisor case
# (restart before the old process exits, or a stale listener). serve() now wraps the socket startup
# and raises BindError with an actionable message naming host:port + the flag to fix it (--port, or
# --host for a non-local host); both entrypoints catch it →
# clean exit 2, no traceback — EXTENDING the AuditDirError exit-2 startup contract to bind failures.
# This is operational legibility, NOT a new security boundary: the pre-fix path already started no
# server (thread.start() is after the bind), it just crashed illegibly. Reproduced live this iteration
# on the pre-fix HEAD (BOTH entrypoints: exit 1 + traceback + "OSError: [Errno 98] Address already in
# use"). An OUT-OF-RANGE port is a distinct fail-CRASH (raw traceback + wrong exit code — NOT fail-open,
# nothing starts): socket.bind raises OverflowError (NOT an OSError), so it bypasses the OSError wrap
# and is validated up front — reproduced live pre-fix (exit 1 + raw OverflowError).


def _occupy_ephemeral_port() -> tuple[socket.socket, int]:
    """Bind+listen a socket on an ephemeral 127.0.0.1 port and return (socket, port). The caller must
    close the socket. While it is open and LISTENING, a second bind to that port EADDRINUSEs on Linux
    even with SO_REUSEADDR (which only relaxes TIME_WAIT reuse, not an active listen)."""
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    s.listen(1)
    return s, s.getsockname()[1]


def test_serve_raises_bind_error_on_port_conflict(tmp_path: Path) -> None:
    """serve() must fail closed with an actionable BindError (naming host:port + --port) when the
    socket cannot bind, instead of a bare OSError — and must start NO new serve thread (the bind is
    ThreadingHTTPServer's first act, before thread.start()). (The no-traceback CLI contract is
    asserted by the cmd_serve/serve.main tests below; serve() itself raises.)"""
    from keel.serve import BindError

    def _keel_serve_threads() -> int:
        return sum(1 for t in threading.enumerate() if t.name == "keel-serve" and t.is_alive())

    occupier, port = _occupy_ephemeral_port()
    before = _keel_serve_threads()
    try:
        with pytest.raises(BindError) as ei:
            serve(host="127.0.0.1", port=port, audit_dir=tmp_path / "audit")
        msg = str(ei.value)
        assert f"127.0.0.1:{port}" in msg and "--port" in msg
        assert isinstance(ei.value, OSError)  # `except OSError` still catches it
        # No NEW serve thread from this failed call. `<=` (not `==`) so a prior test's daemon serve
        # thread expiring mid-call can't cause a spurious failure. This is defense-in-depth: a failed
        # bind starts no thread at all (thread.start() is AFTER the bind), so a leak is not actually
        # reachable here — and a concurrent prior-thread expiry could in principle mask a would-be
        # leak, which is why the load-bearing guarantee is the "thread.start() after bind" ordering,
        # not this count assertion.
        assert _keel_serve_threads() <= before, "serve() leaked a serve thread on a failed bind"
    finally:
        occupier.close()


def test_cmd_serve_reports_bind_conflict_cleanly(tmp_path: Path, capsys) -> None:
    """The `keel serve` CLI must surface a port conflict as a clean exit-2 message on stderr (naming
    --port), not a raw traceback, and must not block on the serve-forever wait when startup fails."""
    from keel.cli import main

    occupier, port = _occupy_ephemeral_port()
    try:
        rc = main(["serve", "--host", "127.0.0.1", "--port", str(port),
                   "--audit-dir", str(tmp_path / "audit")])
        assert rc == 2
        err = capsys.readouterr().err
        assert "keel serve:" in err and "--port" in err
        assert "Traceback" not in err  # a clean message, not a crash dump
    finally:
        occupier.close()


def test_serve_module_main_reports_bind_conflict_cleanly(tmp_path: Path, capsys) -> None:
    """The standalone `python -m keel.serve` entrypoint (serve.main) must ALSO surface a port conflict
    as a clean exit-2 message (naming --port), not a raw traceback — the twin of the `keel serve`
    CLI path, exercised through the other entrypoint."""
    from keel.serve import main as serve_main

    occupier, port = _occupy_ephemeral_port()
    try:
        rc = serve_main(["--host", "127.0.0.1", "--port", str(port),
                         "--audit-dir", str(tmp_path / "audit")])
        assert rc == 2
        err = capsys.readouterr().err
        assert "keel-serve:" in err and "--port" in err
        assert "Traceback" not in err
    finally:
        occupier.close()


def test_serve_raises_bind_error_on_out_of_range_port(tmp_path: Path) -> None:
    """An out-of-range port (argparse type=int accepts it, but socket bind raises OverflowError,
    which does NOT subclass OSError) must fail closed as a BindError — not bypass the OSError wrap
    as an uncaught OverflowError. Both an over-max and a negative port are out of range."""
    from keel.serve import BindError

    for bad_port in (999999, -1):
        with pytest.raises(BindError) as ei:
            serve(host="127.0.0.1", port=bad_port, audit_dir=tmp_path / "audit")
        assert "out of range" in str(ei.value) and "--port" in str(ei.value)


def test_cmd_serve_reports_out_of_range_port_cleanly(tmp_path: Path, capsys) -> None:
    """`keel serve --port 999999` must exit 2 with a clean message (no traceback), not crash with a
    raw OverflowError (which does not subclass OSError, so it would bypass a plain bind wrap)."""
    from keel.cli import main

    rc = main(["serve", "--port", "999999", "--audit-dir", str(tmp_path / "audit")])
    assert rc == 2
    err = capsys.readouterr().err
    assert "keel serve:" in err and "out of range" in err
    assert "Traceback" not in err


def _serve_port_action(parser: object):
    """Return the ``--port`` argparse action of a parser (the last option is the winner if repeated)."""
    found = None
    for a in parser._actions:  # type: ignore[attr-defined]
        if "--port" in a.option_strings:
            found = a
    return found


def test_serve_port_defaults_diverge_and_each_help_discloses_the_other() -> None:
    """keel_bugs.log finding [E] — the two serve entrypoints DELIBERATELY keep distinct ``--port``
    defaults (standalone ``python -m keel.serve`` = 8080; ``keel serve`` CLI + shipped dashboard =
    8770; split documented in DEPLOYMENT.md / GETTING_STARTED.md / the claims_ledger carve-out and
    NOT unified in code per the iter-#265 design triangle). This read-through pins BOTH sides:

      (i) the deliberate split is intact — a future edit that UNIFIES the defaults trips this test,
          forcing the change back through the design gate rather than silently churning the docs +
          the ledger stale; and
      (ii) each entrypoint's ``--help`` DISCLOSES the divergence at the point of use (the argparse
          ``--help`` was the launch surface still silent on the split — the prose docs + the ledger
          already documented it), so a ``--help`` reader on either path learns the other's port and
          is not caught by a dead-port dashboard/proxy mismatch.

    It reads the LIVE parsers (``serve._build_serve_parser`` and ``keel.cli.build_parser``), not a
    frozen echo, so a change to a ``default=`` or a dropped disclosure moves the asserted value."""
    import argparse

    from keel.cli import build_parser
    from keel.serve import _build_serve_parser

    # (a) standalone `python -m keel.serve`: default 8080, help discloses 8770.
    standalone = _serve_port_action(_build_serve_parser())
    assert standalone is not None
    assert standalone.default == 8080  # deliberate split intact (standalone side)
    assert "8770" in (standalone.help or "")  # discloses the canonical keel-serve/dashboard port
    assert "--port" in (standalone.help or "")

    # (b) `keel serve` CLI: default 8770, help discloses the standalone 8080.
    cli = build_parser()
    serve_sub = None
    for act in cli._actions:
        if isinstance(act, argparse._SubParsersAction):
            serve_sub = act.choices.get("serve")
    assert serve_sub is not None
    cli_port = _serve_port_action(serve_sub)
    assert cli_port is not None
    assert cli_port.default == 8770  # deliberate split intact (CLI side)
    assert "8080" in (cli_port.help or "")  # discloses the standalone divergence


def test_bind_error_message_covers_each_errno_branch() -> None:
    """_bind_error_message tailors the hint per errno (deterministic, socket-free) — pins ALL FOUR
    branches, INCLUDING EACCES (privileged port) and EADDRNOTAVAIL (non-local host) which the live
    socket tests above never reach (they'd need a real privileged/non-local bind). Every message
    still names host:port. A future edit that drops a branch, mislabels an errno, or stops naming
    host:port fails here."""
    import errno as _errno
    import os

    from keel.serve import _bind_error_message

    def msg(err: int) -> str:
        return _bind_error_message("127.0.0.1", 8770, OSError(err, os.strerror(err)))

    inuse = msg(_errno.EADDRINUSE)
    assert "already listening on 127.0.0.1:8770" in inuse and "--port" in inuse

    acc = msg(_errno.EACCES)  # privileged-port branch — untested by the live socket tests
    assert "127.0.0.1:8770" in acc and "1024" in acc and "--port" in acc

    notavail = msg(_errno.EADDRNOTAVAIL)  # non-local-host branch — untested by the live socket tests
    assert "127.0.0.1:8770" in notavail and "not a local address" in notavail and "--host" in notavail

    generic = msg(_errno.ENOBUFS)  # no tailored branch → generic hint, NOT mislabeled as a port issue
    assert "127.0.0.1:8770" in generic and "system resource limits" in generic
    assert "already listening" not in generic and "out of range" not in generic


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
