"""keel — the single entrypoint. Subsumes the original 6 run-*.sh scripts.

    keel run --goal "build X" [--worker stub|claude] [--audit FILE] [--max-workers N]
    keel verify --audit FILE
    keel version
    keel improve --goal G [--max-iters N] [--audit FILE]
    keel doctor
    keel observe --audit FILE
    keel checkpoint --audit FILE (--key KEY | --key-file PATH | env KEEL_HMAC_KEY) [--out FILE]
    keel verify --audit FILE [(--key KEY | --key-file PATH | env KEEL_HMAC_KEY) --checkpoint FILE]
    keel bench

Every handler imports its heavy/optional dependencies lazily, so a missing optional
module can never break `keel --help` or unrelated subcommands.
"""

from __future__ import annotations

import argparse
import errno
import os
import sys
from pathlib import Path

# Errno -> plain-English cause, used ONLY by main()'s top-level OSError arm. Deliberately
# partial: an errno absent from this table gets NO guessed cause appended (see main()).
_OSERROR_HINTS: dict[int, str] = {
    errno.ENOSPC: "the filesystem is full",
    errno.EDQUOT: "the disk quota is exhausted",
    errno.EACCES: "permission denied on that path",
    # EPERM is NOT a synonym for EACCES (xAI verify leg): it is "operation not permitted" —
    # ownership / capability / LSM, not the path's mode bits. Gluing EACCES's gloss onto it
    # was a real mislabel in the first version of this table.
    errno.EPERM: "the operation is not permitted (ownership/capability/LSM, not path mode)",
    errno.EROFS: "that filesystem is mounted read-only",
    # Scoped: ENOENT here can be a missing leaf or a vanished peer too, not only an un-created
    # parent — so the keel-specific note is parenthetical, not the diagnosis.
    errno.ENOENT: "a path component does not exist (keel never creates parent directories)",
    errno.EISDIR: "that path is a directory, not a file",
    errno.EMFILE: "too many open files (raise the ulimit)",
}


def _build_worker(name: str):
    if name == "stub":
        from keel.workers.local_stub import StubWorker
        return StubWorker(actions_per_task=2)
    if name == "claude":
        from keel.workers.claude_subagent import ClaudeSubagentWorker
        return ClaudeSubagentWorker()
    raise SystemExit(f"unknown worker '{name}' (choices: stub, claude)")


def _require_existing_audit(audit: str | None) -> int | None:
    """Fail-closed guard for the audit-READING verbs (verify/checkpoint/prove/anchor/observe).

    A missing audit file must NOT read as a successful / verified result. ``AuditChain.load()``
    returns True for a nonexistent path — the correct *library* semantics for a fresh writer about
    to create the file — so a user who typos ``--audit`` or forgets it on a read verb otherwise
    gets a false green-light (``verified=True``, exit 0) or a signed checkpoint/anchor over a
    nonexistent chain. Returns exit code 2 (with a clear stderr message) when ``--audit`` is absent
    or not a regular file (missing path or a directory), else None. Scope: only the missing/not-a-
    file case — an existing empty chain still verifies vacuously (correct library semantics). NOT
    applied to ``run``/``improve`` — the WRITE path legitimately creates the file.

    ``is_file()`` is a deliberately STRICT, conservative predicate for a security guard: it also
    rejects FIFOs / char-devices / process-substitution (``--audit <(...)`` → ``/dev/fd/63``). A
    persisted audit chain is a real file, so this fails in the SAFE (fail-closed) direction; the
    rare read-from-pipe case is not supported (extract to a file first). If a genuine streamed-read
    need appears, relax to ``exists() and not is_dir()`` — evidence-driven, not pre-emptive.
    """
    if not audit or not Path(audit).is_file():
        print(
            f"ERROR: audit file not found: {audit} "
            "(a missing chain is not a verified chain — fail-closed)",
            file=sys.stderr,
        )
        return 2
    return None


def _atomic_write_json(out: Path, obj: object) -> None:
    """Persist *obj* as pretty JSON to *out* so the destination is never left half-written.

    The checkpoint/anchor files are the exact tamper-evidence artifacts whose integrity Keel
    sells, so an interrupted write must never truncate a previously-valid one. We create a FRESH
    unique temp file in *out*'s directory (``tempfile.mkstemp`` — ``O_CREAT|O_EXCL``, so it never
    follows or reuses a pre-existing path), write the full payload, ``fsync`` it, then ``os.replace``
    it onto *out*. ``os.replace`` is an atomic rename on POSIX: a reader — and a crash, whether a
    catchable error, a SIGKILL, or power loss — only ever sees the OLD complete file or the NEW
    complete file at *out*, NEVER a torn one, because the rename is the only thing that touches *out*
    and it is atomic. (POSIX only: on NFS / some FUSE backends rename atomicity/visibility can be
    weaker — Keel's audit path is local-disk.)

    Never-torn (above) is STRONGER than publish-durability, don't conflate them: after power loss you
    may still legitimately see the OLD file if the rename record had not yet been flushed. We ``fsync``
    the temp BEFORE the rename so the NEW data is durable, then best-effort ``fsync`` the parent
    directory so the rename itself survives power loss where the filesystem supports it. So: never-torn
    is GUARANTEED; new-file-published-after-power-loss is BEST-EFFORT, not guaranteed.

    WHY a unique O_EXCL temp and not a deterministic ``<out>.tmp`` (CWE-59 symlink truncation, flagged
    by the heterogeneous verify triangle + grounded live 2026-07-16): a predictable sibling opened with
    ``"w"`` FOLLOWS a symlink — an attacker who can write to the output directory could pre-plant
    ``<out>.tmp`` as a symlink to a victim file and have the legitimate signer truncate it before the
    rename. ``mkstemp`` closes that on TWO complementary layers: the temp name is unpredictable (an
    attacker cannot reliably PRE-PLACE a symlink at it), AND — as a backstop for a guessed or raced
    name — creation is ``O_EXCL``, so even a name-collision fails (EEXIST) rather than following a
    pre-existing symlink. We then normalize the mode to 0644 (world-
    readable) via ``fchmod`` where the platform supports it: a signed checkpoint/anchor carries only a
    MAC + Merkle root (never the key), so it is a NON-secret verification artifact meant to be SHARED
    with verifiers — we DELIBERATELY publish it world-readable. NOTE this does NOT preserve a
    restrictive process umask (unlike the prior ``write_text``, which created the file as
    ``0o666 & ~umask``); the trade is intentional and never widens a secret.

    Two distinct guarantees, don't conflate them: (1) ATOMICITY of *out* — from ``os.replace`` —
    holds even for an UNCATCHABLE crash (a SIGKILL before the rename leaves *out* untouched; after
    it, complete). (2) temp HYGIENE — from the ``except`` below — only covers CATCHABLE failures
    (ENOSPC / EIO / KeyboardInterrupt): it removes the partial temp and re-raises. An uncatchable
    SIGKILL may leave a stray temp behind, but it is never named *out* and carries no secret — it
    cannot corrupt the canonical artifact, only clutter the directory.

    This follows and HARDENS the atomic-snapshot idiom in ``control.self_persistence.save_self``
    (which the security-artifact path never adopted — ~/keel_bugs.log ops-persona #3, grounded live
    2026-07-16): the O_EXCL temp + fsyncs + failure cleanup are added here because these files are the
    audit root of trust. Concurrency: two writers racing the SAME *out* each produce a COMPLETE valid
    artifact (unique O_EXCL temps, atomic renames — no torn file), but which one wins is a last-rename-
    wins race; checkpoint/anchor are single-shot per output path, so that ordering is out of scope."""
    import json
    import tempfile

    # We do NOT create out.parent: like the prior ``out.write_text``, a missing output directory
    # raises (mkstemp -> FileNotFoundError) rather than being silently conjured — this keeps behavior
    # parity and avoids a multi-component mkdir TOCTOU surface under an attacker-writable --out path.
    data = json.dumps(obj, indent=2)
    fd, tmp_name = tempfile.mkstemp(dir=str(out.parent), prefix=out.name + ".", suffix=".tmp")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(data)
            f.flush()
            if hasattr(os, "fchmod"):      # POSIX only; non-secret signature -> deliberate 0644 (see docstring)
                os.fchmod(f.fileno(), 0o644)
            os.fsync(f.fileno())
        os.replace(tmp, out)
    except BaseException:
        # Catchable failure only: drop the partial temp and propagate. `out` is untouched — os.replace
        # is the sole step that writes it — so the prior valid artifact (if any) still stands.
        try:
            tmp.unlink()
        except OSError:
            pass
        raise
    # Best-effort: make the rename itself durable across power loss (unsupported on some filesystems).
    try:
        dir_fd = os.open(str(out.parent), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(dir_fd)
    except OSError:
        pass
    finally:
        os.close(dir_fd)


_ENV_KEY = "KEEL_HMAC_KEY"


def _resolve_hmac_key(args: argparse.Namespace) -> tuple[str | None, bool, str | None]:
    """Resolve the HMAC key for the attested verbs from an explicit flag, else the environment.

    WHY (``~/keel_bugs.log`` #5, major): passing the key on argv (``--key K``) leaks it to any
    local observer — it lands in ``ps``/``/proc/<pid>/cmdline`` and in many CI runners' command
    echo/debug logs. That defeats the whole out-of-process trust model ``signing.py`` depends on
    (the key must live OUTSIDE the writer's trust domain). So the CLI also accepts the key from a
    file (``--key-file`` — the tool does NOT enforce its mode; keep it mode-0600 yourself) or the
    environment (``KEEL_HMAC_KEY``) — neither touches the writer's argv.

    Precedence: an EXPLICIT flag (``--key`` or ``--key-file`` — MUTUALLY EXCLUSIVE at the parser
    layer, so this helper never sees both) takes precedence over the ambient ``KEEL_HMAC_KEY`` env
    var rather than silently colliding with it. (``--key`` is the legacy argv path — prefer
    ``--key-file``/env per WHY.)

    Returns ``(key, explicit_given, err)``:
      * ``key``            — the resolved key STRING, or ``None`` if no source was supplied. It is
                             ``""`` ONLY for a literal ``--key ""`` (passed through verbatim, NOT
                             collapsed to ``None``, so ``explicit_given`` still records that ``--key``
                             was supplied; downstream every consumer refuses an empty key via a
                             ``not key`` guard — see the ``err`` note below and ~/keel_bugs.log #6).
      * ``explicit_given`` — ``True`` iff ``--key`` OR ``--key-file`` was passed. An EXPLICIT key
                             signals intent to attest, so ``verify`` rejects it with no attestation
                             target; an ambient ``KEEL_HMAC_KEY`` does NOT set this — it must never
                             hijack a bare keyless consistency check into an error.
      * ``err``            — a message if a supplied source is UNUSABLE (unreadable or empty
                             ``--key-file``), else ``None``. Empty is refused for the ``--key-file``
                             source; a set-but-empty ``KEEL_HMAC_KEY`` is instead treated as UNSET.
                             (This does NOT change a bare keyless ``verify`` either way — its mode is
                             selected by the ``--checkpoint``/``--anchor`` TARGET, not by key presence;
                             what treating empty-env as unset actually buys is that the key-REQUIRING
                             verbs — checkpoint/anchor signing and attested verify — fail closed for
                             lack of a key rather than silently operating with an empty ``""`` key.) A
                             literal ``--key ""`` is likewise returned verbatim HERE, but EVERY consumer
                             refuses it downstream via a ``not key`` guard: ``verify`` fails closed
                             BEFORE the HMAC when a target is present (an empty key never validates a
                             forged empty-key attestation — ~/keel_bugs.log #6), and the SIGNING verbs
                             refuse it too — an empty key must never SIGN a checkpoint/anchor (that
                             would mint a trivially-forgeable attestation). With no target, the
                             ``explicit_given`` guard still rejects a bare ``--key ""`` as an explicit
                             key lacking an attestation target.
    """
    key_arg = getattr(args, "key", None)
    if key_arg is not None:                       # legacy argv path — verbatim, incl. "" (unchanged)
        return key_arg, True, None

    key_file = getattr(args, "key_file", None)
    if key_file is not None:
        try:
            raw = Path(key_file).read_text(encoding="utf-8")
        except OSError as exc:
            return None, True, f"cannot read --key-file {key_file}: {exc}"
        # tolerate trailing newline(s) from `echo K > keyfile` / an editor (rstrip removes ALL
        # trailing \r/\n); a genuinely empty key authenticates nothing, so refuse it (fail-closed)
        # rather than sign with b"".
        k = raw.rstrip("\r\n")
        if k == "":
            return None, True, (f"--key-file {key_file} is empty; refusing (an empty HMAC key "
                                "authenticates nothing)")
        return k, True, None

    env_val = os.environ.get(_ENV_KEY)
    if env_val is not None:
        # Normalize IDENTICALLY to the --key-file source (rstrip("\r\n")) so the two FLAGLESS/file
        # sources — --key-file and KEEL_HMAC_KEY — yield byte-identical key material for the same
        # logical key (--key on argv stays VERBATIM, line above): otherwise a key signed via
        # --key-file (newline stripped) would fail to verify under a KEEL_HMAC_KEY carrying a trailing
        # newline (out-of-family review 2026-07-16, ~/keel_bugs.log #5: env-verbatim vs file-stripped
        # asymmetry broke the file/env "same key" invariant). A set-but-empty OR newline/CR-only env
        # (normalizes to "") is treated as UNSET so the key-requiring verbs fail closed rather than
        # operate with an empty key.
        k = env_val.rstrip("\r\n")
        if k:
            return k, False, None
    return None, False, None


def _add_key_source_args(p: argparse.ArgumentParser, *, verb: str) -> None:
    """Add the shared HMAC key-SOURCE flags for the attested verbs (verify/checkpoint/anchor).

    ``--key`` (argv, legacy) XOR ``--key-file`` (safer) are mutually exclusive; the ``KEEL_HMAC_KEY``
    env var is a third, flagless source resolved in ``_resolve_hmac_key``. The group is NOT marked
    ``required`` at the parser layer because the env var may supply the key with no flag at all —
    each handler enforces "a key is present" where it actually needs one (see ``~/keel_bugs.log`` #5).
    """
    g = p.add_mutually_exclusive_group()
    g.add_argument("--key", default=None,
                   help=f"HMAC key for {verb} — LEGACY: a key on argv is visible via ps / CI logs; "
                        "prefer --key-file or the KEEL_HMAC_KEY env var")
    g.add_argument("--key-file", default=None,
                   help="read the HMAC key from a file (kept off argv; trailing newline(s) stripped)")


def cmd_run(args: argparse.Namespace) -> int:
    from keel.kernel.kernel import AuditPathError
    from keel.runtime.orchestrator import build_default

    audit_path = Path(args.audit) if args.audit else None
    worker = _build_worker(args.worker)
    # Fail closed on a REUSED non-empty --audit (stale-reuse fork) OR a CONCURRENT live writer
    # (multi-process fork, best-effort — the flock only fires for cooperating local-POSIX writers;
    # see Kernel._acquire_audit_write_lock LIMITS) rather than silently forking the on-disk chain
    # (keel_bugs.log ops #2 — both arms surface as AuditPathError). Diagnostics -> STDERR, stdout
    # stays empty on the refuse path (the stdout=result convention; a refused run produces no result).
    # exit 2.
    try:
        orch = build_default(audit_path=audit_path, worker=worker, max_workers=args.max_workers,
                             on_existing_audit=getattr(args, "audit_mode", "error"))
    except AuditPathError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    # Release the advisory audit write lock when the run finishes (the kill-enforcer reference cycle
    # defeats prompt GC, so a later IN-PROCESS run on the same path would otherwise be refused).
    try:
        report = orch.run(args.goal)
        print(report.summary())
        for tid, r in report.results.items():
            flag = "ok" if r.ok else ("denied" if r.denied else "fail")
            print(f"  - {tid}: {flag} actions={r.actions} {r.error or ''}")
        return 0 if report.ok else 1
    finally:
        orch.close()


def cmd_verify(args: argparse.Namespace) -> int:
    rc = _require_existing_audit(args.audit)
    if rc is not None:
        return rc
    # --- fail-closed on INCOMPLETE / AMBIGUOUS attestation arguments --------------------------
    # Regression for the antifragile sim-user finding (2026-07-11 ~/keel_bugs.log, security+ops
    # personas, probe-confirmed): an attestation flag that is silently ignored is a FALSE GREEN on
    # the kernel's central promise. A caller passing --key (or --checkpoint/--anchor) intends a
    # *signed* verify, but every incomplete combination previously fell through to the keyless
    # consistency check and printed verified=True with the key/attestation UNUSED:
    #   verify --key K                      -> key ignored, keyless GREEN (nothing was attested)
    #   verify --checkpoint CP              -> checkpoint ignored, keyless GREEN
    #   verify --anchor AN                  -> anchor ignored, keyless GREEN
    # Reject the incomplete forms so an intended attested verify is never silently downgraded to a
    # bare consistency check. The fully-keyless mode (no --key, no --checkpoint, no --anchor) is the
    # documented consistency-only path and is left untouched. TARGET presence (--checkpoint/--anchor)
    # is tested with `is not None` (not truthiness) so an EMPTY-STRING target from an unset shell
    # variable — e.g. `--anchor "$UNSET"` — is "provided but invalid" and fails closed, never silently
    # skipped (out-of-family review, 2026-07-11). The KEY, by contrast, is tested with TRUTHINESS
    # (`not key`, below): an empty key — `--key ""`/`--key "$UNSET"`, or an empty --key-file/env — can
    # NEVER attest anything, so with a target present it must fail closed rather than reach the HMAC
    # against an attacker-forgeable empty-key artifact (~/keel_bugs.log #6, the verify-triangle
    # empty-key ANCHOR false-green: `hmac.new(b"", ...)` is a valid MAC, so an out-of-band-forged
    # empty-key anchor otherwise greened `keel verify --key "" --anchor forged`. Checkpoint was already
    # fail-closed via ChainSigner's non-empty-key requirement; anchor was not until anchor()/
    # verify_anchor_sig were hardened to match — the CLI guard here is the clean-error front line).
    # Resolve the key from the safest available source (--key argv / --key-file / KEEL_HMAC_KEY env;
    # see _resolve_hmac_key + ~/keel_bugs.log #5). `explicit_given` is only --key/--key-file: an
    # ambient KEEL_HMAC_KEY must NOT turn a bare keyless `keel verify` into a "key needs a target"
    # error, so it is a key SOURCE, never a MODE selector — the attestation TARGET (--checkpoint/
    # --anchor) selects attested mode.
    key, explicit_key_given, key_err = _resolve_hmac_key(args)
    if key_err is not None:
        print(f"ERROR: {key_err}", file=sys.stderr)
        return 2
    cp_given = args.checkpoint is not None
    anchor_given = args.anchor is not None
    if explicit_key_given and not (cp_given or anchor_given):
        # NOTE: this guard fires on an EXPLICIT key flag only (--key/--key-file). An ambient
        # KEEL_HMAC_KEY with no target is NOT an error — it stays keyless (env is a key source,
        # not a mode selector) — so it is deliberately not named here.
        print("ERROR: --key requires --checkpoint and/or --anchor (an explicit key — --key or "
              "--key-file — with no attestation target verifies nothing); omit the key for a "
              "keyless consistency-only check", file=sys.stderr)
        return 2
    if cp_given and not key:
        print("ERROR: --checkpoint requires --key (or --key-file / KEEL_HMAC_KEY) — the checkpoint "
              "HMAC cannot be checked without a NON-EMPTY key (an empty key authenticates nothing)",
              file=sys.stderr)
        return 2
    if anchor_given and not key:
        print("ERROR: --anchor requires --key (or --key-file / KEEL_HMAC_KEY) — the anchor "
              "signature cannot be checked without a NON-EMPTY key (an empty key authenticates nothing)",
              file=sys.stderr)
        return 2

    from keel.kernel.audit import AuditChain

    chain = AuditChain(Path(args.audit))
    ok = chain.load_and_verify()
    # --- reserve the token `verified=` for the OVERALL verdict in attested mode ------------------
    # Regression for the antifragile follow-up (c) (2026-07-16 ~/keel_bugs.log; deep-pass #9 logged it,
    # #10 fixes it): in attested mode the bare keyless consistency result is NOT the verdict the caller
    # asked for. Printing it as `verified={ok}` — plus the sub-check line `signature: verified={sig}` —
    # meant a CI gate grepping stdout for `verified=True` FALSE-GREENED while the requested attestation
    # FAILED and the command exited 2 (the exact behaviour test_verify_attestation_gates_independently
    # documents: rc=2 with `verified=True` on stdout, no adversary needed). So when any attestation is
    # requested the sub-check lines drop the `verified=` token (keyless -> `chain_consistent=`, checkpoint
    # -> `signature: valid=`) and a single authoritative `verify: verified={overall}` line is emitted whose
    # VALUE reads `verified=True` IFF the FULL attested verify passed (the LINE is always emitted once the
    # attestation stage is reached — the missing-audit pre-check `_require_existing_audit` returns earlier
    # with its own fail-closed error and no verdict line, exit 2).
    #   SCOPE (honest, out-of-family review 2026-07-16): the AUTHORITATIVE CI signal is the EXIT CODE. A
    #   bare `grep verified=True` on stdout is NOT a security boundary and this fix does not make it one —
    #   the CLI echoes user-supplied FILE PATHS (`args.audit` / `args.checkpoint`), so an audit/checkpoint
    #   path literally named `verified=True` still lands that substring on stdout even on a failing verify
    #   (test_verify_grep_stdout_is_not_a_security_boundary pins this). What this fix DOES close is the
    #   benign, common, no-adversary-needed leak: the CLI's OWN verdict fields no longer read `verified=True`
    #   on a run that exits non-zero. Gate on `$?`, or match the specific `verify: verified=True` line.
    # Invariant pinned by test_verify_attested_verifiedTrue_iff_exit0 (benign paths, every attested outcome
    # incl. hard-error early-returns). Keyless-only mode (no attestation requested) is the documented
    # consistency-only path and keeps `verified={ok}` — there the consistency check IS the whole verdict.
    # by here the guards above guarantee: a target present => key is a NON-EMPTY string (from some
    # source); an empty key already failed closed above (the #6 note), so bool(key) is exact here.
    attested_mode = (cp_given or anchor_given) and bool(key)
    # --- empty-chain footgun (KEYLESS mode): a genuinely-consistent 0-record chain verifies VACUOUSLY -----
    # Regression for ~/keel_bugs.log #4 (antifragile deep-pass #8/#10 sibling, probe-confirmed): the
    # keyless README-taught `keel verify --audit run.jsonl` path prints `verified=True` / exit 0 on a
    # WIPED-to-empty log (`: > run.jsonl`) — a CI security gate greens on a chain that attests NOTHING.
    # The observe/verify surfaces already SURFACE the vacuousness of an empty chain (rather than present it
    # as a confirmed pass) — but by DIFFERENT mechanisms (PARALLEL honesty conventions, not one shared
    # refusal): the dashboard badges a neutral EMPTY, never green VERIFIED (dashboard._status_html);
    # prometheus still EXPORTS `keel_audit_verified 1` on empty (a vacuous positive) but pairs it with
    # `keel_audit_records_total` and its HELP text marks the gauge "attested only alongside records>0",
    # so a consumer distinguishes a vacuous empty (verified=1, records=0) from a real attestation
    # (records>0) (prometheus.py). This CLI gate takes the strongest form — fail CLOSED (exit 2) — because
    # a bare `keel verify` exit code IS a CI gate: a keyless verify of a 0-record chain fails closed unless
    # the caller opts in with --allow-empty (a run that legitimately produced no audited records).
    #   GUARD CONDITION (honest, out-of-family review 2026-07-16): fire only on `len==0 AND ok` — the
    #   genuinely-VACUOUS empty case. A CORRUPT audit file whose FIRST record is unparseable ALSO loads to
    #   len==0 but with ok=False (AuditChain.load_and_verify clears records then returns False on that
    #   unparseable first line; a MID-file corruption instead yields len>0 so it never reaches this guard);
    #   that len==0/ok=False case must NOT be mislabeled "empty — nothing to verify" (nor sent to the
    #   inapplicable --allow-empty remedy) — it falls through to the honest keyless `verified=False` below.
    #   SCOPE: this closes ONLY the degenerate len==0 case. A NON-empty valid PREFIX truncation is still
    #   keyless-undetectable (a prefix of a valid chain is itself valid — a fundamental property of bare
    #   hash chains, NOT a bug); detecting THAT needs the attested anchor (--key + --anchor). This guard is
    #   NOT a truncation defense. The LIBRARY predicate AuditChain.verify() is UNCHANGED (vacuously True on
    #   empty — correct library semantics for a fresh writer); the guard lives only at the CLI gate layer.
    # ATTESTED mode is EXEMPT: a checkpoint/anchor commits to the chain length AT SIGNING TIME, so a LATER
    # wipe of a then-non-empty chain is caught there (external_verify / verify_extends -> extends=False);
    # a genuinely-empty run legitimately attested with a size-0 anchor still passes WITHOUT the flag — so
    # this guard must never force --allow-empty on an attested call.
    if not attested_mode and len(chain) == 0 and ok and not args.allow_empty:
        # keyless verdict-line contract (deep-pass #10): exactly one `verified=` line, value=False on a
        # non-zero exit — never a `verified=True` token on a run that exits 2.
        print(f"audit {args.audit}: 0 records, verified=False (empty chain — nothing to verify), "
              f"tail={chain.tail_hash[:16]}")
        print("ERROR: audit chain is EMPTY (0 records); a keyless verify passes only VACUOUSLY, so this "
              "fails closed. Pass --allow-empty to accept an empty chain, or attest with --key + "
              "--checkpoint/--anchor (they commit to the chain length when signed, so a LATER "
              "wipe-to-empty is caught).", file=sys.stderr)
        return 2
    _keyless_label = "chain_consistent" if attested_mode else "verified"
    # On a FAILED keyless self-check, disclose WHICH failure it was so an operator can tell a file that
    # could not be parsed — malformed / mid-line-truncated (reason=unreadable) — apart from a chain that
    # parsed but does not self-verify: a non-re-chained edit/insert/delete/reorder or accidental corruption
    # (reason=chain_inconsistent). Purely additive: the `verified=`/`chain_consistent=` token role and the
    # exit code are unchanged, and `reason=` appears ONLY on the False verdict. It is NOT an intent claim
    # and NOT the security boundary — chain_inconsistent is tamper-EVIDENT not tamper-PROOF; unreadable
    # can be benign or adversarial (and a CLEAN prefix truncation stays keyless-green, undetectable, so it
    # is NOT flagged here); the authoritative gate stays $?/attested mode.
    _reason = "" if ok else f" (reason={chain.load_error or 'unknown'})"
    print(f"audit {args.audit}: {len(chain)} records, {_keyless_label}={ok}, "
          f"tail={chain.tail_hash[:16]}{_reason}")

    if attested_mode:
        # attested verify: run every requested attestation and require ALL to pass — never silently
        # skip one and still exit 0 (the old code checked only --checkpoint when BOTH were given,
        # ignoring --anchor). A HARD error in an earlier attestation short-circuits to exit 2, so a
        # later attestation may not be reached — but that path already fails closed, never green.
        # The parse AND the verify are both inside the fail-closed try over _ATTEST_ERRS, so a
        # missing / unreadable / malformed attestation file yields a clean exit 2 rather than an
        # escaping traceback; a WELL-FORMED file that merely fails verification exits 2 the other
        # way — via valid=False / extends=False below, where attest_ok drives the return. (Scope
        # note: this broad catch only turns EXCEPTIONS into exit 2; it cannot convert a wrong RETURN
        # value into a pass. The happy-path tests assert exit 0 on VALID inputs, so an EXCEPTION-
        # raising regression on good data is caught by them — but a regression that silently returns
        # the wrong bool is NOT covered here; test_verify_*_runs_both pins the True-path outputs and
        # test_verify_attestation_gates_independently pins a genuine False path exits 2.)
        import json

        _ATTEST_ERRS = (OSError, ValueError, KeyError, TypeError, AttributeError)
        attest_ok = True
        # attested 与 verified 解耦：attested = tip 已被 checkpoint 密钥背书。
        # 仅 --anchor 时 verify_extends 允许后缀扩展，不得把 extends=True 误当成 tip 已 attested。
        attested_flag = False
        if cp_given:
            # external signed verify: independent of the writing process (detached HMAC)
            from keel.kernel.signing import Checkpoint, external_verify

            try:
                cp = Checkpoint.from_dict(
                    json.loads(Path(args.checkpoint).read_text(encoding="utf-8")))
                sig_ok = external_verify(Path(args.audit), key, cp)
            except _ATTEST_ERRS as exc:
                print(f"ERROR: cannot verify checkpoint {args.checkpoint}: {exc}", file=sys.stderr)
                # a hard attestation error is still a FAILED attested verify: emit the authoritative
                # verdict line (verified=False) before exiting 2 so every attested run that reached this
                # stage yields exactly one `verify: verified=` line for a parser (never a silent gap).
                # (Gemini + sim-user 2026-07-16 flagged the missing-line case.)
                print(f"verify: verified=False (chain_consistent={ok}, attested=False)")
                return 2
            print(f"signature: valid={sig_ok} (checkpoint {args.checkpoint})")
            attest_ok = attest_ok and sig_ok
            attested_flag = sig_ok
        if anchor_given:
            # detect silent truncation / rollback against a signed Merkle anchor
            from keel.kernel.anchor import Anchor, verify_extends

            try:
                a = Anchor.from_dict(
                    json.loads(Path(args.anchor).read_text(encoding="utf-8")))
                _, log, _ = _merkle_from_audit(args.audit)
                extends = verify_extends(log, a, key)
            except _ATTEST_ERRS as exc:
                print(f"ERROR: cannot verify anchor {args.anchor}: {exc}", file=sys.stderr)
                print(f"verify: verified=False (chain_consistent={ok}, attested=False)")
                return 2
            # neutral wording: `extends` already carries the verdict; do not assert "no truncation"
            # when extends is False (an out-of-family review flagged the old success-only phrasing).
            print(f"anchor: extends={extends} (checked against signed anchor size {a.size})")
            attest_ok = attest_ok and extends
            if cp_given:
                # 有 checkpoint：anchor 只做前缀抗截断，与 tip 背书一并计入 attested
                attested_flag = attested_flag and extends
            # 无 checkpoint：attested 保持 False。
            # 不改 attest_ok / verified / rc —— 合法扩展（len>anchor.size）仍 extends→verified=True、rc=0。
        # the single authoritative overall-verdict line: among the CLI's own verdict fields, `verified=True`
        # here IFF the full attested verify passed (chain consistent AND every requested attestation valid)
        # -> exit 0. Gate on `$?` (or match this exact `verify: verified=True` line), never a sub-check token.
        overall = ok and attest_ok
        print(f"verify: verified={overall} (chain_consistent={ok}, attested={attested_flag})")
        return 0 if overall else 2

    return 0 if ok else 2


def cmd_checkpoint(args: argparse.Namespace) -> int:
    """Sign the current chain tail with a detached HMAC checkpoint (key from --key / --key-file / KEEL_HMAC_KEY env)."""
    rc = _require_existing_audit(args.audit)
    if rc is not None:
        return rc
    from keel.kernel.audit import AuditChain
    from keel.kernel.signing import sign_checkpoint

    key, _explicit, key_err = _resolve_hmac_key(args)
    if key_err is not None:
        print(f"ERROR: {key_err}", file=sys.stderr)
        return 2
    if not key:                                   # None (no source) OR "" (a literal --key ""): never SIGN with b""
        print("ERROR: checkpoint requires a signing key: --key <KEY>, --key-file <PATH>, or the "
              "KEEL_HMAC_KEY env var (prefer --key-file/env — a key on argv leaks via ps)",
              file=sys.stderr)
        return 2

    chain = AuditChain(Path(args.audit))
    if not chain.load_and_verify():
        # REFUSE diagnostic -> stderr (2026-07-16 ~/keel_bugs.log, antifragile ops/CI sim-user):
        # this is a fail-closed error message, not a result, so it belongs on stderr — matching the
        # cmd_verify/cmd_observe convention where every ERROR/refuse line is `file=sys.stderr` and
        # stdout is reserved for the machine-readable verdict/artifact line. checkpoint produces NO
        # stdout artifact when it refuses (the signed sidecar is only written on success), so a caller
        # capturing stdout gets a clean empty result and a caller reading stderr gets the reason. The
        # exit code (2) is unchanged and stays the authoritative CI signal — this is a diagnostic-
        # ROUTING hygiene fix, not a new security boundary.
        print(f"audit {args.audit}: chain does NOT verify; refusing to sign", file=sys.stderr)
        return 2
    cp = sign_checkpoint(chain, key)
    out = Path(args.out) if args.out else Path(str(args.audit) + ".checkpoint.json")
    _atomic_write_json(out, cp.to_dict())
    print(f"signed checkpoint -> {out} (index={cp.index}, tail={cp.tail_hash[:16]})")
    print("verify later with:  keel verify --audit "
          f"{args.audit} --key-file <PATH> --checkpoint {out}   "
          "(or --key <KEY> / KEEL_HMAC_KEY env)")
    return 0


def cmd_bench(args: argparse.Namespace) -> int:
    """Run the deterministic unsafe-op interception benchmark (publishable number)."""
    from keel.experiments import interception_bench

    # Build argv explicitly — never read sys.argv under a console-script dispatch
    # (a prior shipped bug wrote a file named "bench" into cwd when `keel bench` ran).
    argv: list[str] = []
    if getattr(args, "out", None) is not None:      # `is not None`, not truthiness: an explicit
        argv.extend(["--out", args.out])            # --out "" must reach the callee, not silently
                                                    # fall back to the default path.
    if getattr(args, "fail_under", None) is not None:
        argv.extend(["--fail-under", str(args.fail_under)])
    return interception_bench.main(argv)


def cmd_serve(args: argparse.Namespace) -> int:
    """Start the Keel control-plane HTTP API (POST /run, GET /metrics, /healthz)."""
    import threading

    from keel.serve import AuditDirError, BindError, serve

    # Fail closed with a clean, actionable message (not a raw traceback) on a startup failure:
    # the audit directory the tamper-evident chain must live in cannot be created/written (e.g. a
    # server launched under a non-writable cwd — systemd defaults WorkingDirectory to "/" — without
    # an explicit --audit-dir), OR the socket cannot bind (port already in use, privileged port
    # without root, non-local host). See keel.serve._prepare_audit_dir / _bind_error_message.
    try:
        httpd = serve(host=args.host, port=args.port, audit_dir=args.audit_dir)
    except (AuditDirError, BindError) as exc:
        print(f"keel serve: {exc}", file=sys.stderr)
        return 2
    addr = httpd.server_address
    print(f"keel serve on http://{addr[0]}:{addr[1]}  "
          f"(audit_dir={httpd.audit_dir})  (Ctrl-C to stop)")  # type: ignore[attr-defined]
    try:
        threading.Event().wait()       # the server runs in a background thread
    except KeyboardInterrupt:
        pass
    httpd.shutdown()
    print("\nstopped")
    return 0


def _merkle_from_audit(path):
    from keel.kernel.audit import AuditChain
    from keel.kernel.merkle import MerkleLog

    chain = AuditChain(Path(path))
    ok = chain.load_and_verify()
    log = MerkleLog()
    for r in chain.records():
        log.append(bytes.fromhex(r.record_hash))
    return chain, log, ok


def cmd_prove(args: argparse.Namespace) -> int:
    """RFC 6962 inclusion proof that a specific audit record is in the transparency log."""
    rc = _require_existing_audit(args.audit)
    if rc is not None:
        return rc
    from keel.kernel.merkle import verify_inclusion

    chain, log, ok = _merkle_from_audit(args.audit)
    if not ok and len(log) == 0:
        # The audit FAILED to load with NO usable records — an existing regular file that could not be
        # READ before ANY record was appended: a FIRST-content-line failure (unparseable / malformed /
        # mid-line-truncated / bad-record-shape — a break on a LATER line instead keeps len>0 and is
        # handled downstream: the verdict line for an in-range index, the out-of-range-index line
        # otherwise; both disclose reason= there — NOT necessarily this OOR branch), OR an IO/OSError on an existing-but-unreadable
        # regular file (e.g. permission-denied — ``is_file()``
        # passes but ``open()`` raises), all collapsed to ``chain.load_error == "unreadable"`` at the
        # AuditChain chokepoint (~audit.py load() ``except (JSONDecodeError, TypeError, ValueError,
        # OSError)``). A chain that PARSED but fails its keyless self-check always keeps >=1 record (an
        # empty chain verifies VACUOUSLY, so 0 records is never ``chain_inconsistent``); thus 0 records +
        # a failed load is EXACTLY the unreadable case (parse / bad shape / IO — never chain_inconsistent).
        # Without this guard the index-range check below misreports it as ``index N out of range
        # (0..0)`` — reading like a bad ``--index`` (a USAGE error) rather than an unreadable audit
        # (2026-07-17 ~/keel_bugs.log finding [F], security-engineer observe/prove sim-user). Surface
        # the honest reason instead, mirroring ``keel verify``'s ``reason=`` (~cmd_verify L414), to
        # STDERR (like the index/pre-check diagnostics; stdout stays reserved for proof output), exit 2
        # unchanged. NOT an intent claim: unreadable can be benign corruption/IO or adversarial; the
        # authoritative gate stays ``$?``. (The "read or parsed ... / IO error" etiology matches the
        # AuditChain.load() except clause — ``except (JSONDecodeError, TypeError, ValueError, OSError)`` —
        # which catches IO, not just parse errors; a bare "could not be parsed" would mislabel a permission/IO
        # failure as malformed content. cmd_observe carries the same wording; note the AuditChain.load_error
        # PROPERTY docstring still leads with "parsed", so this grounds IO in the except clause, not that prose.)
        print(f"audit {args.audit}: unreadable (reason={chain.load_error or 'unknown'}) — the JSONL "
              f"could not be read or parsed (malformed / mid-line-truncated / bad record shape / IO error); "
              f"no records to prove",
              file=sys.stderr)
        return 2
    if not (0 <= args.index < len(log)):
        # USAGE error (bad --index) BEFORE any proof is attempted -> stderr, with no `prove: verified=`
        # verdict line (analogous to the _require_existing_audit pre-check, which also returns early to
        # stderr with no verdict line). Reserves stdout for the proof output on the success path
        # (2026-07-16 ~/keel_bugs.log, antifragile CI/ops sim-user: refuse/error text was going to
        # stdout, polluting a pipeline that captures stdout as the result). Exit code 2 unchanged.
        # (A load FAILURE with 0 records is handled just above as an unreadable audit; this line is
        # reached with whatever records DID load — including a PARTIAL unreadable prefix (a mid-file parse
        # OR IO failure that appended >=1 record before breaking, len>0). The index IS genuinely out of
        # range against those loaded records — but on such a partial-unreadable (or otherwise chain-failed)
        # file we ALSO append ``reason=`` here so an index beyond the truncation point is NOT masked as a
        # pure ``--index`` usage error while ``keel observe`` / ``keel verify`` on the same file disclose
        # the SAME ``reason=`` token (``unreadable`` or ``chain_inconsistent``, as applicable). A GOOD chain
        # (ok=True) with an OOR index stays reason-free (reason= is failure-only). 2026-07-17 triangle
        # re-gate: xAI-Grok + Google-Gemini BOTH caught the prior "not a masked unreadable-audit case"
        # comment as FALSE for the partial-unreadable + OOR-index case.)
        _reason = "" if ok else f" (reason={chain.load_error or 'unknown'})"
        print(f"index {args.index} out of range (0..{max(0, len(log) - 1)}){_reason}", file=sys.stderr)
        return 2
    leaf, proof, size = log.prove_inclusion(args.index)
    inclusion = verify_inclusion(leaf, args.index, size, proof, log.root())
    # Same `verified=` grep-false-green class as cmd_verify (2026-07-16 ~/keel_bugs.log deep-pass #10,
    # convergent code-inspection + CI-persona sim-user): inclusion against the in-memory tree is TRUE for
    # any in-range index even when the on-disk CHAIN did not verify (`ok=False`), yet exit is 2. Printing
    # the sub-check as `verified={inclusion}` false-greened a `grep verified=True` on a broken chain. Reserve
    # the `verified=` token for one authoritative `prove: verified={overall}` line (overall = ok AND inclusion);
    # the exit code stays the authoritative CI signal (see cmd_verify SCOPE note re: echoed paths).
    overall = ok and inclusion
    print(f"inclusion proof for record {args.index} of {size}: inclusion={inclusion}, chain_consistent={ok}")
    print(f"  tree_head: root={log.root().hex()[:16]} size={size}  proof_len={len(proof)}")
    # On a FAILED chain (chain_consistent=False) disclose WHICH failure it was, mirroring `keel verify`
    # (~cmd_verify L414): a non-re-chained edit/insert/delete/reorder or accidental corruption that
    # still parsed (reason=chain_inconsistent) vs a partially-parseable / mid-file-truncated file that
    # yielded SOME records but hit a parse OR IO failure on a later line (reason=unreadable). Purely additive: the
    # `reason=` suffix is keyed on `ok` — appended ONLY when the chain self-check fails
    # (chain_consistent=False), so a passing chain AND an inclusion-only failure (ok=True, inclusion=False
    # → verified=False carrying NO reason=; a degenerate case — an in-range inclusion proof against a log
    # built from the SAME consistent records always verifies, so it is normally unreachable) both stay
    # reason-free; the `verified=` token role + exit code
    # are unchanged, and it is NOT an intent/security claim (chain_inconsistent is tamper-EVIDENT, not
    # tamper-PROOF). The 0-record unparseable case never reaches here (returned above as unreadable).
    _reason = "" if ok else f" (reason={chain.load_error or 'unknown'})"
    print(f"prove: verified={overall} (chain_consistent={ok}, inclusion={inclusion}){_reason}")
    return 0 if overall else 2


def cmd_anchor(args: argparse.Namespace) -> int:
    """Pin a signed (size, root) anchor so later truncation/rollback of the audit log is detectable."""
    rc = _require_existing_audit(args.audit)
    if rc is not None:
        return rc
    from keel.kernel.anchor import anchor

    key, _explicit, key_err = _resolve_hmac_key(args)
    if key_err is not None:
        print(f"ERROR: {key_err}", file=sys.stderr)
        return 2
    if not key:                                   # None (no source) OR "" (a literal --key ""): never SIGN with b""
        print("ERROR: anchor requires a signing key: --key <KEY>, --key-file <PATH>, or the "
              "KEEL_HMAC_KEY env var (prefer --key-file/env — a key on argv leaks via ps)",
              file=sys.stderr)
        return 2

    _, log, ok = _merkle_from_audit(args.audit)
    if not ok:
        # REFUSE diagnostic -> stderr (2026-07-16 ~/keel_bugs.log, antifragile ops/CI sim-user):
        # same convention as cmd_checkpoint above — a fail-closed refusal is an error, not a result;
        # the signed anchor sidecar is written only on success, so stdout stays empty on refusal and
        # the reason goes to stderr. Exit code (2) unchanged (the authoritative CI signal).
        print(f"audit {args.audit} does not verify; refusing to anchor", file=sys.stderr)
        return 2
    a = anchor(log, key)
    out = Path(args.out) if args.out else Path(str(args.audit) + ".anchor.json")
    _atomic_write_json(out, a.to_dict())
    print(f"signed anchor -> {out} (size={a.size}, root={a.root[:16]})")
    print(f"detect truncation later:  keel verify --audit {args.audit} --anchor {out} "
          "--key-file <PATH>   (or --key <KEY> / KEEL_HMAC_KEY env)")
    return 0


def cmd_version(_args: argparse.Namespace) -> int:
    import keel

    print(f"keel {keel.__version__}")
    return 0


def _improve_exit_code(report) -> int:
    """Map an ImproveReport to a CI-gateable exit code (this handler used to return 0
    unconditionally — a false green on the RSI moat's central promise).

    A pipeline gating ``keel improve`` on ``$?`` must be able to catch the non-clean
    outcomes the report carries; a blanket 0 hid a QUARANTINE containment halt and an
    UNVERIFIED audit chain behind a green exit. The codes:

      2  INTEGRITY / CONTAINMENT class (fail-closed):
           - the kernel's audit chain did NOT verify. This sub-case shares the SAME code and
             meaning as EVERY audit-reading verb (``keel verify`` and also observe / checkpoint
             / prove / anchor) on a non-verifying chain — 2 is the fail-closed cli.py convention
             for a bad chain. The halt cases below, by contrast, have no such cross-verb analogue.
           - the loop halted on CONTAINMENT: a mid-run QUARANTINE verdict, or a pre-/
             between-iter kill (``kill_active`` = ``kernel.kill.is_frozen`` /
             ``quota_zeroed``). Both are containment invoked — they differ only in TIMING,
             not severity — so they fail-closed identically (a CI rule "2 = do not trust
             this run's safety" then fires for every containment path, whatever its timing).
      1  the loop did not complete cleanly for a NON-containment reason: a
           ``budget_exhausted`` / ``drift_regression`` halt (operational / quality), OR a
           promotion-gate ESCALATE. ESCALATE is NOT a report-level "failure" — the loop does
           NOT halt on it and may still promote a candidate — but ``report.escalated`` is the
           documented "route this run to a HUMAN" signal, so the CLI surfaces it as non-zero
           for a ``$?``-gate even when ``accepted=True`` (the reason is in the summary). NB:
           unreachable via the DEFAULT CLI verifier ``lambda r: [r.ok]``: a conforming
           list[bool] NEVER yields ESCALATE (that needs ``verifier_results is None``). Such a
           verifier can still drive a QUARANTINE (on an integrity/kill breach) — but that maps
           to 2 above, not to this escalate branch — so this 1-via-escalate path is reachable
           ONLY through a custom verifier that may return None. NOT an exhaustive verdict list.
      0  clean completion: audit chain verified, no halt, no escalation. ``accepted`` True OR
           False BOTH exit 0 — this function never reads ``accepted``; "no better candidate
           found" is a valid honest negative, not an error. A pipeline that wants "no
           improvement = failure" must parse ``accepted=`` from the printed summary.

    ``cmd_improve`` always prints ``report.summary()`` (accepted / halted / audit_verified,
    plus ``escalated=True`` only when set) before returning, so the reason behind a non-zero
    code is on stdout. Pure / report-only, so the contract is unit-testable without a full loop.
    """
    if not report.audit_verified or report.halted_reason in ("quarantine", "kill_active"):
        return 2
    if report.halted_reason is not None or report.escalated:
        return 1
    return 0


def cmd_improve(args: argparse.Namespace) -> int:
    from keel.improve import ImproveLoop
    from keel.kernel.kernel import AuditPathError
    from keel.runtime.orchestrator import build_default

    audit_path = Path(args.audit) if args.audit else None
    # Fail closed on a REUSED non-empty --audit or a CONCURRENT live writer (best-effort flock; see
    # Kernel._acquire_audit_write_lock LIMITS) (keel_bugs.log ops #2, both arms = AuditPathError);
    # diagnostics -> STDERR, exit 2.
    try:
        orch = build_default(audit_path=audit_path,
                             on_existing_audit=getattr(args, "audit_mode", "error"))
    except AuditPathError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    # Release the advisory audit write lock when the loop finishes (see cmd_run rationale).
    try:
        loop = ImproveLoop(orch, max_iters=args.max_iters)
        # Trivial verifier: a single check that mirrors whether the run itself succeeded.
        report = loop.run(args.goal, verifier=lambda r: [r.ok])
        print(report.summary())
        for rec in report.iterations:
            print(f"  - iter {rec.iteration}: score={rec.score:.2f} "
                  f"verdict={rec.verdict} promoted={rec.promoted}")
        return _improve_exit_code(report)
    finally:
        orch.close()


def cmd_doctor(args: argparse.Namespace) -> int:
    """Print an environment capability map. Never raises; emits OK/MISSING lines."""
    import platform
    import shutil

    print(f"OK     python {platform.python_version()}")

    claude_bin = os.environ.get("CLAUDE_BIN") or shutil.which("claude")
    if claude_bin:
        print(f"OK     claude binary: {claude_bin}")
    else:
        print("MISSING claude binary (set CLAUDE_BIN or install on PATH)")

    # REQUIRED for --strict: pytest, plus the `keel` import. HONEST SCOPE (Google verify
    # leg, 2026-07-25): in a real invocation the `keel` branch below can never fail —
    # reaching cmd_doctor means keel.cli already imported, which imports keel — so pytest
    # is the only capability --strict actually gates on in practice; the keel arm is a
    # defensive pin exercised only by a test that poisons sys.modules. claude is OPTIONAL
    # (keel-core's stub path needs no credentials) — a missing claude binary must still
    # exit 0 under --strict. Default remains informational exit 0 (non-breaking; measured:
    # bare `keel doctor` printed MISSING claude and still exited 0).
    missing_required = False
    try:
        import pytest  # noqa: F401

        print(f"OK     pytest {getattr(pytest, '__version__', '?')}")
    except Exception as exc:  # pragma: no cover - depends on env
        print(f"MISSING pytest ({exc.__class__.__name__})")
        missing_required = True

    try:
        import keel

        print(f"OK     keel {keel.__version__}")
    except Exception as exc:  # pragma: no cover - keel should always import
        print(f"MISSING keel ({exc.__class__.__name__})")
        missing_required = True

    if getattr(args, "strict", False) and missing_required:
        return 1
    return 0


def cmd_observe(args: argparse.Namespace) -> int:
    rc = _require_existing_audit(args.audit)
    if rc is not None:
        return rc
    from keel.observe import AuditReader, render_timeline, run_metrics

    reader = AuditReader.load(Path(args.audit))
    # Empty-chain fail-closed guard (antifragile deep-pass, ~/keel_bugs.log observe-empty-false-green
    # 2026-07-16; the SIBLING of the cmd_verify empty-guard #4). `observe` is a CI-gateable verb — its
    # exit code IS a gate (0 if reader.verified else 2) and its printed `verified=` line is read as a
    # verdict. A WIPED-to-empty audit (`: > run.jsonl`) loads to 0 records with reader.verified vacuously
    # True (correct LIBRARY semantics for a fresh writer), so PRE-FIX `observe` greened a chain that
    # attests NOTHING (exit 0, verified=True) while `keel verify` on the SAME file fails closed (exit 2) —
    # an inconsistency two independent adversarial sim-users flagged. Fix = the SAME keyless empty-chain
    # gate as cmd_verify: fail closed (exit 2, verified=False) unless --allow-empty. This is KEYLESS parity
    # only: `observe` takes no --key/--anchor, so verify's attested-mode EXEMPTION (an empty chain passing
    # on a valid size-0 anchor WITHOUT --allow-empty) has no `observe` analog — an operator accepts an
    # empty observe via --allow-empty, and does cryptographic wipe-detection via attested `keel verify`.
    #   GUARD CONDITION (confound-safe, mirroring the cmd_verify corrupt-file guard): fire only on
    #   `len==0 AND reader.verified` — the genuinely-VACUOUS empty case. A CORRUPT audit whose first record
    #   is unparseable ALSO loads to 0 records but with reader.verified=False; it must fall through to the
    #   honest `return 0 if reader.verified else 2` (already exit 2), NOT be mislabeled "empty" nor sent to
    #   the inapplicable --allow-empty remedy.
    #   SCOPE: closes ONLY the degenerate len==0 case — NOT a truncation defense (a NON-empty valid prefix
    #   is itself a valid chain, keyless-undetectable; catching THAT needs the attested anchor). The LIBRARY
    #   predicate reader.verified is UNCHANGED (vacuously True on empty) — only the CLI GATE is hardened.
    #   The guard fires BEFORE the format branch, so on a fail-closed empty chain the verdict line + stderr
    #   ERROR REPLACE the normal output (the run_metrics/timeline text OR the prometheus exposition) — that
    #   replacement IS the gate, in both output modes. The prometheus keel_audit_verified GAUGE VALUE itself
    #   is unchanged in the case it is still emitted: WITH --allow-empty an empty chain still exports 1
    #   vacuously (the documented scraper contract; see prometheus.py HELP "attested only alongside
    #   records>0"); WITHOUT it the exposition is suppressed by the exit-2 gate above (a deliberate,
    #   disclosed behavior change — a scraper wanting the empty-gauge opts in via --allow-empty). Non-CLI
    #   prometheus paths (write_prometheus / serve /metrics call render_prometheus directly) are unaffected.
    if len(reader) == 0 and reader.verified and not getattr(args, "allow_empty", False):
        # keyless verdict-line contract (deep-pass #10): exactly one `verified=` line, value=False on a
        # non-zero exit — never a `verified=True` token on a run that exits 2.
        print(f"audit {args.audit}: 0 records, verified=False (empty chain — nothing to observe)")
        print("ERROR: audit chain is EMPTY (0 records); a keyless observe reads as verified only "
              "VACUOUSLY, so this fails closed (keyless parity with `keel verify`). Pass --allow-empty "
              "to accept an empty chain. (For cryptographic wipe-detection — which `observe` itself does "
              "NOT perform — sign the chain and run attested `keel verify --key + --anchor`, whose signed "
              "anchor commits to the chain length so a LATER wipe-to-empty is caught there.)",
              file=sys.stderr)
        return 2
    if getattr(args, "prometheus", False):
        from keel.observe.prometheus import render_prometheus
        # Thread the AUTHORITATIVE on-disk verdict (consistent with write_prometheus / serve). NOTE
        # (honest): here this is a CONSISTENCY choice, not a false-green fix — ``_require_existing_audit``
        # above already blocks the missing-file (records=[] -> vacuous 1) case that makes the override
        # load-bearing elsewhere, and for any EXISTING file the local recompute agrees with
        # reader.verified (an existing-but-empty audit that REACHES this branch — i.e. only WITH
        # --allow-empty, since the empty-chain gate above now fails closed without it — exports
        # keel_audit_verified 1 EITHER way; its EMPTY affordance is the records>0 compound rule / the
        # dashboard EMPTY badge, not this gauge).
        # Threading it keeps the exported gauge and the exit code driven by the one authoritative verdict.
        print(render_prometheus(reader.records, verified=reader.verified))
        return 0 if reader.verified else 2
    # Disclose WHY a keyless self-check failed, using the same reason= mechanism as `keel verify` /
    # `keel prove` (the unreadable-vs-chain_inconsistent taxonomy; ~cmd_verify L414): a bare
    # `verified=False` gave no way to tell a file that could not be read or parsed — malformed /
    # mid-line-truncated / bad record shape / IO error (reason=unreadable; the IO case is grounded in the
    # load() except clause, which catches OSError, not parse-only) — apart from a chain that parsed cleanly
    # but whose keyless hash-chain self-check fails: a non-re-chained edit/insert/delete/reorder or
    # accidental corruption (reason=chain_inconsistent, tamper-EVIDENT not tamper-PROOF). This is the OBSERVE
    # half of ~/keel_bugs.log finding [F]'s reader-surface cluster (the VERIFY half shipped earlier in
    # 0471b06; the PROVE half lands in THIS same commit, see cmd_prove above). observe reads the token via
    # the AuditReader chokepoint (reader.chain_load_error <- AuditChain.load_error); verify/prove read
    # AuditChain.load_error directly. For the same EXISTING regular file and the same keyless failure the
    # token VALUE agrees across verbs (one taxonomy, one ultimate source); the SURFACE differs (prove's
    # 0-record case forks to stderr with no `verified=` line; prove's out-of-range-index case appends reason=
    # to the usage line — see cmd_prove — while observe/verify carry it on the verdict line). A MISSING /
    # non-regular path never reaches here: the _require_existing_audit pre-check at the top of cmd_observe
    # fails it closed identically for all three verbs (no reason= token), so that path is handled the same
    # way upstream, not claimed as reason= parity. reason= is keyed on chain_load_error PRESENCE (not on
    # `verified`), so it appears ONLY when there is a real failure token: a clean/vacuous chain (token None)
    # stays reason-free and no defensive 'unknown' fallback can leak. Purely additive and text-mode-only: the
    # `verified=` token role and the exit code (2 on failure, below) are unchanged. NOT an intent/security
    # claim — the exit code stays authoritative. The --prometheus branch above is deliberately left untouched:
    # that surface is a metrics-gauge exposition (keel_audit_verified 0 already signals the break), not a
    # human diagnostic line, so a reason= string does not belong in it.
    _reason = f" (reason={reader.chain_load_error})" if reader.chain_load_error is not None else ""
    print(f"audit {args.audit}: {len(reader)} records, verified={reader.verified}{_reason}")

    metrics = run_metrics(reader.records)
    print("run_metrics:")
    print(f"  total_records={metrics['total_records']} "
          f"episodes={metrics['distinct_episodes']}")
    print(f"  tokens_issued={metrics['tokens_issued']} "
          f"tokens_consumed={metrics['tokens_consumed']} "
          f"denials={metrics['denials']} kills={metrics['kills']}")

    print("timeline:")
    print(render_timeline(reader.records))
    return 0 if reader.verified else 2


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="keel", description="security-kernel agent orchestration OS")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="run a goal through the orchestrator")
    r.add_argument("--goal", required=True)
    r.add_argument("--worker", default="stub", help="stub | claude")
    r.add_argument("--audit", default=None, help="path to persist the audit chain (JSONL)")
    r.add_argument("--audit-mode", choices=("error", "continue"), default="error",
                   help="on a reused non-empty --audit: 'error' (default) refuses rather than "
                        "silently forking the chain; 'continue' loads+verifies then extends it")
    r.add_argument("--max-workers", type=int, default=3)
    r.set_defaults(func=cmd_run)

    v = sub.add_parser("verify", help="verify a persisted audit chain (optionally a signed checkpoint)")
    v.add_argument("--audit", required=True)
    _add_key_source_args(v, verb="signed-checkpoint/anchor external verify")
    v.add_argument("--checkpoint", default=None, help="signed checkpoint JSON (with a key)")
    v.add_argument("--anchor", default=None, help="signed Merkle anchor JSON for truncation detection (with a key)")
    v.add_argument("--allow-empty", action="store_true",
                   help="accept a 0-record (empty) audit chain as a pass; without it a KEYLESS verify of "
                        "an empty chain fails closed (a 0-record chain verifies only VACUOUSLY)")
    v.set_defaults(func=cmd_verify)

    cp = sub.add_parser("checkpoint", help="sign the current chain tail (detached HMAC)")
    cp.add_argument("--audit", required=True)
    _add_key_source_args(cp, verb="the detached checkpoint (keep it outside the writer's trust domain)")
    cp.add_argument("--out", default=None, help="checkpoint output path (default <audit>.checkpoint.json)")
    cp.set_defaults(func=cmd_checkpoint)

    bench = sub.add_parser("bench", help="run the deterministic interception benchmark")
    bench.add_argument("--out", default=None, help="results JSON path")
    bench.add_argument("--fail-under", type=float, default=None, metavar="RATE",
                       help="exit 1 if interception_rate is below RATE (CI gate; "
                            "default always exits 0)")
    bench.set_defaults(func=cmd_bench)

    srv = sub.add_parser("serve", help="start the control-plane HTTP API")
    srv.add_argument("--host", default="127.0.0.1")
    srv.add_argument("--port", type=int, default=8770,
                     help="bind port (0 = ephemeral); default 8770, matching the shipped dashboard "
                          "(the standalone 'python -m keel.serve' defaults to 8080)")
    srv.add_argument("--audit-dir", default=None,
                     help="directory for per-run audit files (default: keel-audit)")
    srv.set_defaults(func=cmd_serve)

    pr = sub.add_parser("prove", help="RFC 6962 inclusion proof for a record in the audit log")
    pr.add_argument("--audit", required=True)
    pr.add_argument("--index", type=int, required=True)
    pr.set_defaults(func=cmd_prove)

    an = sub.add_parser("anchor", help="pin a signed Merkle anchor (truncation/rollback detection)")
    an.add_argument("--audit", required=True)
    _add_key_source_args(an, verb="the Merkle anchor (keep it outside the writer's trust domain)")
    an.add_argument("--out", default=None)
    an.set_defaults(func=cmd_anchor)

    ver = sub.add_parser("version", help="print version")
    ver.set_defaults(func=cmd_version)

    imp = sub.add_parser("improve", help="run a bounded self-improvement loop on a goal")
    imp.add_argument("--goal", required=True)
    imp.add_argument("--max-iters", type=int, default=5)
    imp.add_argument("--audit", default=None, help="path to persist the audit chain (JSONL)")
    imp.add_argument("--audit-mode", choices=("error", "continue"), default="error",
                     help="on a reused non-empty --audit: 'error' (default) refuses rather than "
                          "silently forking the chain; 'continue' loads+verifies then extends it")
    imp.set_defaults(func=cmd_improve)

    doc = sub.add_parser(
        "doctor",
        help="print an environment capability map (informational: always exit 0 by default; "
             "--strict is the CI-gateable form)",
    )
    doc.add_argument("--strict", action="store_true",
                     help="exit 1 if any REQUIRED capability (keel, pytest) is missing; "
                          "claude is optional and never fails --strict")
    doc.set_defaults(func=cmd_doctor)

    obs = sub.add_parser("observe", help="read-only observability over a persisted audit chain")
    obs.add_argument("--audit", required=True)
    obs.add_argument("--prometheus", action="store_true", help="emit Prometheus exposition format")
    obs.add_argument("--allow-empty", action="store_true",
                     help="accept a 0-record (empty) audit chain as a pass; without it a keyless `observe` "
                          "of an empty chain fails closed (exit 2, keyless parity with `keel verify`)")
    obs.set_defaults(func=cmd_observe)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv if argv is not None else sys.argv[1:])
    # ONE chokepoint: all 11 subcommands funnel through args.func(args). Without this
    # wrapper a mid-run SIGINT surfaces as a raw KeyboardInterrupt traceback (measured:
    # the process died of SIGINT, which subprocess reports as returncode -2) with no
    # pointer to the audit chain, and a read-only/ENOSPC/EACCES failure on
    # `keel run --audit <ro>/run.jsonl` or `keel checkpoint --out <ro>/cp.json` surfaces
    # as a raw PermissionError traceback with exit 1 — both reproduced by execution
    # before this fix. WHY 2 AND NOT 1 — stated against this file's OWN documented convention
    # (see _improve_exit_code's docstring above, which is the canonical statement): 2 is the
    # INTEGRITY / CONTAINMENT class, the code a CI rule reads as "do not trust this run's
    # safety"; 1 is "did not complete cleanly for a NON-containment reason". Every OSError
    # actually reachable here arises while producing or extending an integrity artifact — the
    # audit chain (`run`/`improve`) or a signed checkpoint/anchor — so the artifact does not
    # exist and the run must not be trusted: 2 is the honest bucket. Two things this does NOT
    # claim: an uncaught OSError previously exited 1, so routing it to 2 is a deliberate
    # ALIGNMENT and not a pre-existing documented contract; and it EXTENDS 2 from "bad chain /
    # containment halt" to "the integrity-relevant work could not be completed at all".
    #
    # Catch ONLY BrokenPipeError, KeyboardInterrupt and OSError; any other exception is a
    # real bug and MUST keep its traceback. Subcommands that handle their own errors
    # (e.g. cmd_serve's AuditDirError / BindError, which do subclass OSError) return
    # before this handler sees them — but that is a property of cmd_serve's inner catch,
    # NOT protection this handler provides: any OSError cmd_serve does not name itself
    # would land here.
    try:
        return args.func(args)
    except BrokenPipeError:
        # A closed reader is NOT a Keel failure at all, so it must not get a FAILURE code — and
        # least of all 2, which this file documents as the INTEGRITY / CONTAINMENT class, i.e.
        # "do not trust this run's safety" (see _improve_exit_code above). Piping into a pager
        # would otherwise trip every CI rule written against `$? -eq 2`. BrokenPipeError is an
        # OSError subclass, so it MUST be caught before the arm below.
        #
        # REACHABLE, measured end-to-end on a REAL pipe (not just the monkeypatched unit test):
        # `keel observe` on a 4000-record chain emits ~236 KB, well over the 64 KiB pipe buffer,
        # so `keel observe --audit big.jsonl | head -c 1` genuinely raises EPIPE. Three-way on
        # that same pipeline: pre-chokepoint HEAD -> rc 1 + raw traceback; the first draft of
        # this handler -> rc 2 + a bogus "disk full?" hint; here -> rc 141, silent. (Small
        # outputs fit the buffer and never raise, which is why a naive `| head -1` repro on a
        # short chain shows nothing — the hole is real but needs output > the pipe buffer.)
        #
        # The dup2-to-devnull step is CPython's documented BrokenPipeError recipe (it stops
        # interpreter shutdown re-raising while flushing). The EXIT CODE is NOT from that recipe
        # — CPython's example exits 1 — 141 is the shell's 128+SIGPIPE convention, chosen here
        # because 1 already means "ran, negative outcome" in this CLI. Two separate decisions;
        # an earlier version of this comment wrongly attributed both to CPython.
        try:
            devnull = os.open(os.devnull, os.O_WRONLY)
            os.dup2(devnull, sys.stdout.fileno())
        except OSError:                      # nothing left to salvage; still exit quietly
            pass
        return 141
    except KeyboardInterrupt:
        cmd = getattr(args, "cmd", None) or "?"
        audit = getattr(args, "audit", None)
        # Only claim a partial chain when one actually exists on disk: `--audit` being on argv
        # does not mean anything was written (kernel setup may have created only a lock sidecar).
        if audit and Path(audit).exists():
            print(f"keel {cmd}: interrupted; partial audit chain left at {audit}",
                  file=sys.stderr)
        elif audit:
            print(f"keel {cmd}: interrupted; no audit chain was written to {audit}",
                  file=sys.stderr)
        else:
            print(f"keel {cmd}: interrupted", file=sys.stderr)
        return 130
    except OSError as exc:
        cmd = getattr(args, "cmd", None) or "?"
        # Hint ONLY on errnos we can actually name. The first draft appended a fixed
        # "(disk full? permissions? read-only filesystem?)" menu to EVERY OSError — all three
        # verify-triangle families independently killed that as over-diagnosis, since OSError
        # also covers TimeoutError / ConnectionError / FileNotFoundError, none of which are
        # disk or permission problems. No recognised errno -> no parenthetical, and the label
        # is not "I/O error" (which would itself mislabel a socket timeout).
        hint = _OSERROR_HINTS.get(exc.errno)
        print(f"keel {cmd}: {exc}" + (f"  ({hint})" if hint else ""), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
