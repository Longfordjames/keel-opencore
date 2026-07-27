"""keel.serve — a minimal, stdlib-only control-plane HTTP API.

This is the thin productization seam over the core orchestrator + audit chain: it
exposes the same end-to-end run loop and observability that the CLI does, but over
HTTP so an operator (or a fleet controller) can drive Keel as a service.

Design constraints (kept deliberately small):

  - Pure stdlib only: ``http.server`` + ``json`` + ``urllib`` on the client side. No
    third-party server, no framework. ``keel.observe.prometheus`` is reused verbatim so
    the exported numbers can never drift from the rest of observability.
  - Default worker is the deterministic ``StubWorker`` (no network, no API keys) so the
    server runs in CI and on an airgapped box out of the box.
  - The server runs in a background thread on an ephemeral port by default
    (``port=0``); :func:`serve` returns the live ``HTTPServer`` and the caller owns its
    lifecycle (``server.shutdown()``).

Endpoints:

  POST /run            {goal, worker?}        -> RunReport summary JSON
  GET  /audit/<id>     (episode id or path)   -> verify + run_metrics for a saved audit
  GET  /metrics                               -> Prometheus exposition of the last run
  GET  /healthz                               -> {status, keel}

Every run is persisted to a per-server audit directory so /audit and /metrics can read
the hash-chained truth back off disk, exactly like the offline observability tools.
"""

from __future__ import annotations

import errno
import json
import os
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

from keel.kernel.policy import _is_traversal, _normalize_resource

import keel

# Default location for per-run audit files when the caller does not supply one.
DEFAULT_AUDIT_DIR = Path("keel-audit")
_MAX_BODY_BYTES = 1 << 20  # 1 MiB cap on POST bodies — this is a control plane, not an uploader.


def _run_report_summary(report) -> dict:
    """Project a RunReport onto the small JSON shape the API promises.

    Kept intentionally flat (no nested WorkerResult objects) so the response is stable
    and trivially assertable by clients.
    """
    return {
        "episode_id": report.episode_id,
        "goal": report.goal,
        "ok": report.ok,
        "tasks_ok": report.tasks_ok,
        "tasks_total": report.tasks_total,
        "tasks_denied": report.tasks_denied,
        "audit_tail": report.audit_tail,
        "audit_records": report.audit_records,
        "verified": report.audit_verified,
    }


def _build_worker(name: str | None):
    """Resolve a worker name to a worker instance.

    Only ``stub`` (the default) is wired here: it is the no-network, no-credentials
    backend, which is the whole point of a server that must start unattended. Real
    provider workers are a keel-pro concern and are injected, not selected by string.
    """
    name = (name or "stub").lower()
    if name == "stub":
        from keel.workers.local_stub import StubWorker

        return StubWorker()
    raise ValueError(f"unknown worker {name!r}; only 'stub' is available in keel-core")


class KeelControlHandler(BaseHTTPRequestHandler):
    """Request handler for the control-plane API.

    The audit directory and the "last run" pointer live on the server instance
    (``self.server``) so concurrent handler threads share one source of truth. A lock
    guards the last-run pointer because ``ThreadingHTTPServer`` dispatches each request
    on its own thread.
    """

    server_version = f"keel/{keel.__version__}"
    # Silence the default stderr access log; the audit chain is the real record.
    protocol_version = "HTTP/1.1"

    # ---- response helpers -------------------------------------------------

    def _send_json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_text(self, status: int, text: str, content_type: str) -> None:
        body = text.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt: str, *args) -> None:  # noqa: A002 - signature fixed by base class
        # Suppress noisy default access logging; failures surface via responses/tests.
        return

    # ---- audit path resolution -------------------------------------------

    def _resolve_audit_path(self, ref: str) -> Path | None:
        """Map an /audit/<ref> reference to an on-disk audit file, CONFINED to the audit dir.

        ``ref`` is an episode id (resolved inside the server's audit dir as ``<dir>/<id>.jsonl``)
        or a relative path UNDER the audit dir. It is canonicalized with the SAME normalizer the
        policy layer uses (full percent-decode to a fixed point, NFKC-fold, ``.``/``..`` resolution)
        and then any of the following is REFUSED (returns None -> 404): an undecodable ref, a ``..``
        traversal, an absolute path, or a resolved path that escapes the audit directory. This closes
        the resolver hole where ``/audit/..%2f..%2f..%2fetc%2fpasswd`` or ``/audit//etc/passwd`` read
        arbitrary files: the old code did a single ``unquote`` then read ``Path(ref)`` directly off the
        filesystem with no containment. Returns None if nothing readable resolves under the dir.
        """
        ref = unquote(ref).strip()
        if not ref:
            return None
        # Canonicalize with the policy normalizer; reject anything that does not stay in scope.
        norm = _normalize_resource(ref)
        # Absolute paths and traversal are out of scope for an /audit/<id> reference. _is_traversal
        # also rejects the undecodable sentinel (it normalizes to a leading "..").
        if norm.startswith("/") or norm.startswith("\\") or _is_traversal(ref) or Path(norm).is_absolute():
            return None
        audit_dir: Path = self.server.audit_dir  # type: ignore[attr-defined]
        try:
            base = audit_dir.resolve()
        except (OSError, RuntimeError):
            return None
        # Episode-id form: <audit_dir>/<id>.jsonl (the layout POST /run writes). Also accept a bare
        # relative path UNDER the audit dir (e.g. a nested run file). Every candidate is resolved and
        # CONFINED under `base` — a path that resolves outside the audit dir is refused.
        for candidate in (audit_dir / f"{norm}.jsonl", audit_dir / norm):
            try:
                resolved = candidate.resolve()
            except (OSError, RuntimeError):
                continue
            if resolved == base or base not in resolved.parents:
                # Must be strictly BELOW the audit dir (not the dir itself, not an escape).
                continue
            if resolved.is_file():
                return resolved
        return None

    # ---- routing ----------------------------------------------------------

    def do_GET(self) -> None:  # noqa: N802 - http.server naming
        path = self.path.split("?", 1)[0].rstrip("/") or "/"
        if path == "/healthz":
            self._handle_healthz()
        elif path == "/metrics":
            self._handle_metrics()
        elif path.startswith("/audit/"):
            self._handle_audit(path[len("/audit/"):])
        else:
            self._send_json(404, {"error": "not found", "path": self.path})

    def do_POST(self) -> None:  # noqa: N802 - http.server naming
        path = self.path.split("?", 1)[0].rstrip("/") or "/"
        if path == "/run":
            self._handle_run()
        else:
            self._send_json(404, {"error": "not found", "path": self.path})

    # ---- handlers ---------------------------------------------------------

    def _handle_healthz(self) -> None:
        self._send_json(200, {"status": "ok", "keel": keel.__version__})

    def _handle_run(self) -> None:
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except (TypeError, ValueError):
            self._send_json(400, {"error": "invalid Content-Length"})
            return
        if length < 0 or length > _MAX_BODY_BYTES:
            self._send_json(413, {"error": "request body too large"})
            return
        raw = self.rfile.read(length) if length else b""
        try:
            body = json.loads(raw or b"{}")
        except (ValueError, UnicodeDecodeError):
            self._send_json(400, {"error": "invalid JSON body"})
            return
        if not isinstance(body, dict):
            self._send_json(400, {"error": "body must be a JSON object"})
            return
        goal = body.get("goal")
        if not isinstance(goal, str) or not goal.strip():
            self._send_json(400, {"error": "missing or empty 'goal'"})
            return

        try:
            worker = _build_worker(body.get("worker"))
        except ValueError as exc:
            self._send_json(400, {"error": str(exc)})
            return

        from keel.runtime.orchestrator import build_default

        # Persist each run under a stable, episode-keyed filename so /audit and /metrics
        # can read the chain back. We pre-generate the episode id to name the file.
        import uuid

        episode_id = f"ep-{uuid.uuid4().hex[:12]}"
        audit_dir: Path = self.server.audit_dir  # type: ignore[attr-defined]
        audit_path = audit_dir / f"{episode_id}.jsonl"

        # NOTE: we do NOT mkdir the audit dir here. serve() already created+validated it at startup, and
        # the audit-write path itself re-mkdir's the parent — INSIDE this try/except (Kernel lock-acquire
        # mkdir soft-fails on OSError, then AuditChain._persist's own mkdir/open, reached via orch.run
        # below, raises into this `except`). So an audit dir removed mid-life is transparently re-created
        # if its parent is still writable (the run succeeds); only if it is NOT recreatable (parent
        # read-only) does the request fail — and then as a clean 500, never an unhandled handler-thread
        # traceback + reset connection. A pre-write mkdir here would be redundant with that guarded write
        # path (and, if placed outside the try, would reintroduce exactly that raw-crash failure mode).
        orch = None
        try:
            orch = build_default(audit_path=audit_path, worker=worker)
            report = orch.run(goal, episode_id=episode_id)
        except Exception as exc:  # pragma: no cover - defensive; surface as 500 not a hang
            self._send_json(500, {"error": "run failed", "detail": str(exc)})
            return
        finally:
            # Release the advisory audit write lock fd promptly. serve is long-lived and uses a
            # UNIQUE episode-keyed path per run (no contention), but we don't want to hold a lock fd
            # until cyclic GC. The audit file + its .lock sidecar persist for later /audit reads.
            if orch is not None:
                orch.close()

        # Record this as the "last run" so GET /metrics has something to export.
        with self.server.last_run_lock:  # type: ignore[attr-defined]
            self.server.last_audit_path = audit_path  # type: ignore[attr-defined]

        self._send_json(200, _run_report_summary(report))

    def _handle_audit(self, ref: str) -> None:
        audit_path = self._resolve_audit_path(ref)
        if audit_path is None:
            self._send_json(404, {"error": "audit not found", "ref": unquote(ref)})
            return
        from keel.observe import AuditReader, run_metrics

        try:
            reader = AuditReader.load(audit_path)
        except Exception as exc:  # pragma: no cover - malformed file -> 400 not a crash
            self._send_json(400, {"error": "cannot read audit", "detail": str(exc)})
            return
        # An EMPTY chain (0 records) makes AuditReader's predicate VACUOUSLY True — but there is no
        # chain to attest, so an operator/scraper must NOT read verified=True off an empty file. Report
        # verified=False for the no-records case. This matters because the advisory audit write-lock
        # SIDECAR (``<audit>.lock``, an empty 0-byte file created eagerly at Kernel construction) now
        # sits next to EVERY audit file, so ``/audit/<id>.jsonl.lock`` would otherwise be an always-
        # present false-green ``verified=True, records=0`` surface. (The library predicate itself stays
        # vacuously True by design; the fail-closed refusal on an empty chain is a CLI gate —
        # ``--allow-empty``; the HTTP read-side applies the same honesty here.) INTENTIONAL DIVERGENCE
        # from /metrics — do NOT "mirror" this ``and len(records) > 0`` into ``_handle_metrics``
        # (re-diagnosed 2026-07-16, deep-pass #12; was mislabeled a keel_bugs.log follow-on "gap"). The
        # two surfaces differ only in whether ``verified`` is PRE-COMPOUNDED: /audit folds the record
        # count into its boolean (``reader.verified and len(records) > 0`` -> empty reads false) while
        # still returning ``records`` alongside. /metrics follows the Prometheus idiom instead — keep
        # ``keel_audit_verified`` as the RAW keyless-consistency verdict (an empty chain verifies
        # vacuously -> 1) and expose the orthogonal ``keel_audit_records_total`` counter, so the compound
        # reading (``verified==1 and records>0``, documented in the gauge HELP) lives in the scraper's
        # alert rule rather than folded into the gauge. Both surfaces expose the record count. Keeping
        # /metrics at the raw ``reader.verified`` (a) stays consistent with the offline
        # ``observe/prometheus.write_prometheus``, which renders the SAME existing-empty file as
        # ``verified 1``, and (b) preserves the deliberate design at ``observe/reader.py`` ("the gauge is
        # deliberately NOT forced to 0 … that would falsely signal a break on a consistent chain"). So
        # /metrics keeps vacuous-1 (aligned with its prometheus sibling) while /audit pre-compounds to 0.
        # This IS still a real
        # operator inconsistency (the SAME existing-empty file reads false on /audit but 1 on /metrics);
        # it is resolved by DOCUMENTING the per-contract difference, not by forcing the gauge — a stronger
        # operator signal, if ever wanted, is a SEPARATE run-liveness gauge, not a consistency override.
        # (The genuinely DELETED/missing last-run does surface as not-verified: /metrics hardcodes
        # ``verified=0`` on its no-last-run branch and /audit returns 404 — so the divergence is
        # specifically the EXISTING-but-empty file, not evidence loss.)
        verified = reader.verified and len(reader.records) > 0
        metrics = run_metrics(reader.records)
        self._send_json(200, {
            "audit_path": str(audit_path),
            "verified": verified,
            "records": len(reader.records),
            "metrics": metrics,
        })

    def _handle_metrics(self) -> None:
        with self.server.last_run_lock:  # type: ignore[attr-defined]
            audit_path = self.server.last_audit_path  # type: ignore[attr-defined]
        if audit_path is None or not Path(audit_path).exists():
            # No run yet, OR the last-run audit file was deleted/moved: emit a valid (empty)
            # exposition rather than an error, so a scraper polling a fresh server still gets 200
            # with zero counters. Pass ``verified=False`` EXPLICITLY (NOT the bare-list default,
            # which recomputes locally and vacuously reports ``keel_audit_verified 1`` for empty
            # records): there is no verified chain to attest here, so the honest gauge is 0. This
            # closes the /metrics false-green that the offline write_report/write_prometheus paths
            # already avoid — a fresh server or a deleted last-run audit must NOT read as verified.
            # ``keel_audit_records_total 0`` disambiguates "no chain" from a real 1-record chain,
            # so the compound alert ``keel_audit_verified == 0 and keel_audit_records_total > 0``
            # still does not false-fire on a fresh server.
            # HONEST SCOPE (out-of-family gate catch, 2026-07-12): this closes the false-GREEN only.
            # A DELETED last-run audit lands here too, exporting ``verified 0 / records_total 0`` —
            # BYTE-INDISTINGUISHABLE from a fresh never-ran server at the metrics layer. So the
            # compound alert deliberately does NOT fire on evidence-loss (records dropped to 0); it is
            # NOT an evidence-loss alarm. Detecting "ran, then the chain vanished" needs a SEPARATE
            # run-liveness signal (e.g. a monotonic run counter or a last-run-timestamp gauge), a
            # disclosed follow-up — not something the ``verified`` gauge alone can or claims to catch.
            from keel.observe.prometheus import render_prometheus

            self._send_text(200, render_prometheus([], verified=False),
                            "text/plain; version=0.0.4")
            return
        from keel.observe import AuditReader
        from keel.observe.prometheus import render_prometheus

        reader = AuditReader.load(audit_path)
        # Export the authoritative on-disk verdict as keel_audit_verified so a scraper can
        # distinguish a verified last-run chain from a tampered / unreadable one (previously
        # /metrics surfaced no verified signal at all). DELIBERATELY passes the raw
        # ``reader.verified`` (NOT ``and len(records) > 0`` like /audit): for an EXISTING 0-byte
        # last-run audit this keeps the documented Prometheus-gauge vacuous-1 (raw consistency verdict
        # + the orthogonal ``keel_audit_records_total`` counter for the compound reading + parity with
        # the offline write_prometheus on the same file).
        # See the INTENTIONAL DIVERGENCE note in ``_handle_audit`` for why /metrics is NOT force-0'd
        # here. The DELETED/missing last-run case is instead 0 via the no-last-run branch above, which
        # hardcodes ``verified=False`` (it does not load ``reader.verified``).
        text = render_prometheus(reader.records, verified=reader.verified)
        self._send_text(200, text, "text/plain; version=0.0.4")


class AuditDirError(OSError):
    """The per-run audit directory cannot be created or written to.

    Raised by :func:`serve` at startup (fail-closed) so an operator gets a clear,
    actionable message naming the path AT STARTUP, instead of discovering the
    misconfiguration only when the first ``POST /run`` fails. Subclasses :class:`OSError`
    so ``except OSError`` still catches it; the CLI (:func:`keel.cli.cmd_serve`) catches it
    by name → clean exit 2. (Separately, the request path itself no longer raw-crashes on an
    unwritable dir — the redundant pre-write mkdir was removed, so the guarded audit-write
    path turns any residual mid-request failure into a clean 500.)
    """


class BindError(OSError):
    """The control-plane server cannot start its listening socket for the requested host/port.

    Raised by :func:`serve` at startup so an operator running under a supervisor gets a clear,
    actionable message — naming host:port for a socket-startup failure (most commonly a port
    already in use, but also a privileged port without root or a non-local host), or the offending
    port for an out-of-range value — instead of a raw traceback with a non-contract exit code.
    Subclasses :class:`OSError` (so ``except OSError`` still catches it) and is caught BY NAME in
    :func:`main` and :func:`keel.cli.cmd_serve` → clean exit 2: the same clean startup-failure
    contract (exit 2, no traceback) as :class:`AuditDirError`. This is operational legibility, NOT a
    new security boundary — on a bind/activate failure ``socketserver``'s ``TCPServer.__init__``
    closes its own socket before re-raising (and a socket-*create* failure never assigned one to
    leak), and the serve thread starts only AFTER a successful bind, so a failed startup already left
    nothing running BEFORE this handler existed; what the handler adds is the legible message and the
    exit-2 contract, not the "nothing left running" property.
    """


def _bind_error_message(host: str, port: int, exc: OSError) -> str:
    """Build an actionable one-line message for a control-plane socket-STARTUP failure (the
    ThreadingHTTPServer constructor creates the socket, binds it, then listens — any of those can
    raise). Tailored to the errno for the common, actionable cases (port-in-use / privileged-port /
    non-local-host); a socket-create (e.g. EMFILE) or listen failure falls through to a generic hint
    rather than being mislabeled as a port problem."""
    detail = exc.strerror or str(exc)
    if exc.errno == errno.EADDRINUSE:
        hint = (f"another process is already listening on {host}:{port} — stop it or pass "
                f"--port <free-port>")
    elif exc.errno == errno.EACCES:
        hint = (f"permission denied binding {host}:{port} — a port below 1024 needs root or "
                f"CAP_NET_BIND_SERVICE (pass --port <port >= 1024>); if the port is already >= 1024 "
                f"the denial is from a security policy (e.g. a sandbox / SELinux / AppArmor rule), "
                f"not a privileged port")
    elif exc.errno == errno.EADDRNOTAVAIL:
        hint = (f"host {host!r} is not a local address on this machine — pass --host to a local "
                f"interface IP (e.g. 127.0.0.1), or 0.0.0.0 to bind all interfaces")
    else:
        hint = "check the host/port and system resource limits (e.g. open-file limit)"
    return f"cannot start control-plane server on {host}:{port} ({detail}); {hint}"


def _prepare_audit_dir(audit_dir: str | Path | None) -> Path:
    """Resolve the per-run audit directory to an ABSOLUTE path and verify it is writable at
    STARTUP, creating it if needed. Returns the absolute :class:`~pathlib.Path`; raises
    :class:`AuditDirError` (with an actionable message) if it cannot be created or written.

    Why this exists (a real operational footgun on the tamper-evidence path): the audit
    chain is the hash-chained record of every run, and the default
    (:data:`DEFAULT_AUDIT_DIR`) is CWD-relative. A server launched under a non-writable or
    surprising working directory — systemd defaults ``WorkingDirectory`` to ``/`` — would
    otherwise (a) hide the real location behind a relative banner (the chain silently lands
    in ``/keel-audit``) and (b) start cleanly and then crash LATE on the first ``POST /run``.
    (Pre-fix, ``_handle_run`` mkdir'd the dir OUTSIDE its request try/except, so a
    ``PermissionError`` there became a raw traceback + a broken client connection; that
    redundant pre-write mkdir is now removed — the guarded audit-write path creates the dir
    inside the request try/except.) Validating up front here gives the operator a clear
    STARTUP error naming the path, with the ``--audit-dir <writable-dir>`` fix, instead of a
    surprising first-run 500. We resolve to an absolute path (so the location is visible in
    the startup banner) and validate it up front, once, at startup. This is a POINT-IN-TIME
    snapshot, not a runtime guarantee — a dir removed mid-life is transparently re-created by
    the guarded audit-write path if its parent is still writable (the run succeeds); only if it
    is NOT recreatable (parent read-only / RO mount) does that request fail, and then cleanly as
    a 500, not here.
    """
    base = audit_dir if audit_dir is not None else DEFAULT_AUDIT_DIR
    # abspath (not resolve): make the path ABSOLUTE for a legible banner WITHOUT collapsing symlinks
    # to their canonical target (the operator sees the path they configured, made absolute). Storing a
    # non-symlink-canonical absolute path is safe: POST /run WRITES use server-generated
    # `ep-<uuid>.jsonl` filenames (no user-controlled path component), and GET /audit READ containment
    # is enforced separately in _resolve_audit_path (which .resolve()s both the base and each candidate).
    resolved = Path(os.path.abspath(base))
    try:
        resolved.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise AuditDirError(
            f"cannot create audit directory {resolved} ({exc.strerror or exc}); pass "
            f"--audit-dir <writable-dir> — the audit chain holds the tamper-evident record "
            f"of every run and must be writable"
        ) from exc
    # mkdir(exist_ok=True) does NOT raise on an EXISTING but read-only directory, so probe a real
    # write: a freshly created keel-audit is writable, but a pre-existing one (foreign owner /
    # read-only mount) may not be. NamedTemporaryFile creates+opens the probe (O_EXCL + unpredictable
    # name — resists a file-symlink clobber of the probe NAME; a directory symlink at `dir=` is
    # followed like any write there) and unlinks it on close; a best-effort, non-atomic startup check
    # (a hard kill mid-probe could leave a stray .keel-writable-probe-* behind — non-secret, harmless).
    try:
        with tempfile.NamedTemporaryFile(dir=resolved, prefix=".keel-writable-probe-"):
            pass
    except OSError as exc:
        raise AuditDirError(
            f"audit directory {resolved} is not writable ({exc.strerror or exc}); pass "
            f"--audit-dir <writable-dir> — the audit chain must be writable"
        ) from exc
    return resolved


def serve(host: str = "127.0.0.1", port: int = 0,
          audit_dir: str | Path | None = None) -> ThreadingHTTPServer:
    """Start the control-plane API in a background thread and return the server.

    The server binds immediately (so ``server.server_address[1]`` is the real port even
    when ``port=0``), then ``serve_forever`` runs on a daemon thread. The caller owns
    shutdown::

        server = serve()
        host, port = server.server_address
        ...                       # talk to it over HTTP
        server.shutdown()         # stops serve_forever, joins cleanly

    ``audit_dir`` configures where per-run audit files are written and read; it defaults
    to :data:`DEFAULT_AUDIT_DIR`. It is resolved to an ABSOLUTE path and validated for
    writability BEFORE the socket binds — an unwritable audit directory raises
    :class:`AuditDirError` at startup (fail-closed) rather than surfacing only when the first
    run fails. A socket that cannot start (port already in use, privileged port without root, or a
    non-local host) — or an out-of-range port number — raises :class:`BindError` with an actionable
    message (naming host:port for a bind failure, or the offending port for an out-of-range value)
    rather than a raw traceback. Each call returns an independent server.
    """
    # Fail closed NOW (before binding, so a failure leaves no bound socket / running thread)
    # if the audit chain's directory is not writable at startup. See :func:`_prepare_audit_dir`.
    resolved_audit_dir = _prepare_audit_dir(audit_dir)

    # Fail closed on a port OUT of range up front: argparse type=int accepts any integer, but
    # socket.bind raises OverflowError (which is NOT an OSError) for a port outside 0-65535, so it
    # would bypass the OSError wrap below and escape as a raw traceback. Validate here for a legible
    # BindError. (port=0 is valid — it means "pick an ephemeral port".)
    if not (0 <= port <= 65535):
        raise BindError(f"port {port} is out of range — a TCP port must be 0-65535; pass "
                        f"--port <0-65535>")
    # Fail closed with an actionable BindError (naming host:port + the flag to fix it) if the socket
    # cannot start — a port already in use (the common case), a privileged port without root, a
    # non-local host — instead of a raw OSError traceback with a non-contract exit code. The
    # ThreadingHTTPServer constructor creates the socket, binds it, then listens; on any failure
    # socketserver.TCPServer.__init__ closes its own socket before re-raising, and thread.start() is
    # below, so a failed startup leaves nothing running. See :func:`_bind_error_message`.
    try:
        server = ThreadingHTTPServer((host, port), KeelControlHandler)
    except OSError as exc:
        raise BindError(_bind_error_message(host, port, exc)) from exc
    # Attach per-server state the handler reads. ThreadingHTTPServer dispatches each
    # request on its own thread, so last_audit_path is guarded by a lock.
    server.audit_dir = resolved_audit_dir  # type: ignore[attr-defined]
    server.last_audit_path = None  # type: ignore[attr-defined]
    server.last_run_lock = threading.Lock()  # type: ignore[attr-defined]

    thread = threading.Thread(
        target=server.serve_forever,
        name="keel-serve",
        daemon=True,
    )
    thread.start()
    server.serve_thread = thread  # type: ignore[attr-defined]
    return server


def _build_serve_parser() -> "argparse.ArgumentParser":
    """Build the standalone ``python -m keel.serve`` argument parser.

    Extracted from :func:`main` so the ``--port`` default + help are introspectable by a
    read-through regression test (mirroring ``keel.eval.claims_ledger.cli_serve_port_oracle``,
    which reads the ``keel serve`` CLI default from the live parser). The standalone default is
    8080, DELIBERATELY distinct from the ``keel serve`` CLI + shipped dashboard default of 8770
    (the split is documented in docs/DEPLOYMENT.md, docs/GETTING_STARTED.md, and the
    ``claims_ledger`` ``serve_default_port`` carve-out; NOT unified in code per the iter-#265
    design triangle). The ``--port`` help discloses the divergence at the point of use so a
    ``python -m keel.serve --help`` reader is not caught by it.
    """
    import argparse

    parser = argparse.ArgumentParser(prog="keel-serve",
                                     description="Keel control-plane HTTP API")
    parser.add_argument("--host", default="127.0.0.1", help="bind host")
    parser.add_argument("--port", type=int, default=8080,
                        help="bind port (0 = ephemeral); default 8080. NB the 'keel serve' CLI and "
                             "the shipped dashboard default to 8770 — pass --port 8770 to match them.")
    parser.add_argument("--audit-dir", default=None,
                        help=f"directory for per-run audit files (default: {DEFAULT_AUDIT_DIR})")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Console entrypoint: block serving the control-plane API until interrupted.

    The CLI is intentionally NOT wired here (cli.py is owned elsewhere); this ``main``
    exists so the server can be launched standalone (``python -m keel.serve``) or wired
    by the main thread. It blocks on the server thread and shuts down cleanly on Ctrl-C.
    """
    parser = _build_serve_parser()
    args = parser.parse_args(argv)

    try:
        server = serve(host=args.host, port=args.port, audit_dir=args.audit_dir)
    except (AuditDirError, BindError) as exc:
        import sys
        print(f"keel-serve: {exc}", file=sys.stderr)
        return 2
    host, port = server.server_address[0], server.server_address[1]
    print(f"keel control-plane listening on http://{host}:{port}  "
          f"(audit_dir={server.audit_dir})")  # type: ignore[attr-defined]
    try:
        server.serve_thread.join()  # type: ignore[attr-defined]
    except KeyboardInterrupt:
        print("\nshutting down...")
    finally:
        server.shutdown()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
