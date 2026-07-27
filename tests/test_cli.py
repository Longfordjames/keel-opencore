"""CLI tests: drive keel.cli.main() across every subcommand end-to-end.

No API and no network: the stub worker backs `run`/`improve`, and `observe` reads the
audit file that `run` just persisted. We assert the expected exit codes (0 for clean
verbs; `improve` also returns 1/2 on non-clean reports) and capture stdout via capsys so
the human-facing output is exercised too.
"""

from __future__ import annotations

import errno
import os
import sys
from contextlib import contextmanager
from pathlib import Path

import pytest

from keel.cli import main


@contextmanager
def _env(**overrides: str | None):
    """Temporarily set/unset process env vars, restoring the prior state on exit.

    A value of ``None`` DELETES the var (to assert behavior when KEEL_HMAC_KEY is unset);
    any other value SETS it. Used by the ~/keel_bugs.log #5 key-source tests to exercise the
    ``KEEL_HMAC_KEY`` fallback without leaking state into sibling tests (xdist-safe: scoped).
    """
    saved = {k: os.environ.get(k) for k in overrides}
    try:
        for k, v in overrides.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def test_version(capsys):
    rc = main(["version"])
    out = capsys.readouterr().out
    assert rc == 0
    assert out.startswith("keel ")


def test_doctor(capsys):
    rc = main(["doctor"])
    out = capsys.readouterr().out
    assert rc == 0
    # doctor never raises and always reports python + keel lines
    assert "python" in out
    assert "keel" in out
    # every line is an OK/MISSING capability line
    for line in out.splitlines():
        assert line.startswith("OK") or line.startswith("MISSING")


def test_improve(capsys):
    rc = main(["improve", "--goal", "x", "--max-iters", "2"])
    out = capsys.readouterr().out
    # happy path: verified chain, promoted candidate, no halt -> exit 0
    assert rc == 0
    assert "improve goal=" in out
    assert "audit_verified=True" in out


# --- keel improve exit-code contract (antifragile deep-pass #7, 2026-07-13) -------------
# Regression for the sim-user CI foot-gun (3/4 personas, blocker severity, probe-confirmed
# live: `keel improve` exited 0 even on a QUARANTINE containment halt or an UNVERIFIED audit
# chain). cmd_improve now maps the ImproveReport outcome to a CI-gateable code via the pure
# _improve_exit_code(). Coverage is two-layer: the unit tests below pin every branch of the
# pure contract, and test_improve_cli_wiring_maps_each_code drives cli.main() for one
# representative of each exit-code VALUE {0,1,2} — so a `return 0` revert of cmd_improve's
# `return _improve_exit_code(report)` is caught E2E (it fails every non-zero row). Scope: the
# E2E pins each code VALUE, NOT each _improve_exit_code branch — dropping a branch with no E2E
# representative (the `kill_active` half of the code-2 tuple, or `drift_regression`) slips past
# this test; that per-literal coverage is the pure-function unit tests above (both literals).
from keel.cli import _improve_exit_code  # noqa: E402
from keel.improve.loop import ImproveReport  # noqa: E402


def _mk_report(**overrides) -> ImproveReport:
    base = dict(
        goal="g", iterations=[], best_score=1.0, accepted=True,
        halted_reason=None, audit_verified=True, escalated=False,
    )
    base.update(overrides)
    return ImproveReport(**base)


@pytest.mark.parametrize("accepted", [True, False])
def test_improve_exit_code_clean_is_0(accepted):
    # accepted True OR False BOTH exit 0 — _improve_exit_code never reads `accepted`;
    # "no better candidate found" is a valid honest negative, not an error. Parametrized
    # so the symmetry is explicit (a future impl that mistakenly gated on `accepted` fails).
    assert _improve_exit_code(
        _mk_report(accepted=accepted, best_score=1.0 if accepted else 0.0)) == 0


def test_improve_exit_code_unverified_audit_is_2():
    # the kernel's audit chain does not verify -> fail-closed 2, the SAME code every
    # audit-reading verb (`keel verify`/observe/checkpoint/prove/anchor) returns for a
    # non-verifying chain. (Comment explains the code choice; the cross-verb parity is a
    # cli.py convention, not asserted by this unit test.)
    assert _improve_exit_code(_mk_report(audit_verified=False)) == 2


@pytest.mark.parametrize("reason", ["quarantine", "kill_active"])
def test_improve_exit_code_containment_halt_is_2(reason):
    # BOTH a mid-run QUARANTINE verdict and a pre-/between-iter kill (kill_active =
    # kernel.kill.is_frozen / quota_zeroed) are containment invoked -> fail-closed 2,
    # regardless of timing, even when the chain still verifies.
    assert _improve_exit_code(_mk_report(halted_reason=reason)) == 2


@pytest.mark.parametrize("reason", ["budget_exhausted", "drift_regression"])
def test_improve_exit_code_noncontainment_halt_is_1(reason):
    # operational (budget) / quality (drift) halts are non-clean but not containment.
    assert _improve_exit_code(_mk_report(halted_reason=reason)) == 1


def test_improve_exit_code_escalated_is_1_even_when_accepted():
    # gate abstained -> needs-human; non-zero so a $?-gate routes it, even on a run that
    # ALSO promoted a candidate (the loop does not halt on ESCALATE).
    assert _improve_exit_code(_mk_report(accepted=True, escalated=True)) == 1


def test_improve_exit_code_containment_outranks_lesser_signals():
    # the integrity/containment class (2) outranks needs-human (1) and a lesser halt;
    # audit-not-verified pins 2 even when combined with an operational halt reason.
    assert _improve_exit_code(_mk_report(halted_reason="quarantine", escalated=True)) == 2
    assert _improve_exit_code(
        _mk_report(audit_verified=False, halted_reason="budget_exhausted")) == 2


@pytest.mark.parametrize(
    "report_kwargs, expected_rc, needle",
    [
        (dict(halted_reason="quarantine"),        2, "halted=quarantine"),        # containment
        (dict(audit_verified=False),              2, "audit_verified=False"),      # integrity breach
        (dict(halted_reason="budget_exhausted"),  1, "halted=budget_exhausted"),   # operational halt
        (dict(escalated=True),                    1, "escalated=True"),            # needs-human abstain
        (dict(),                                  0, "audit_verified=True"),        # clean
    ],
)
def test_improve_cli_wiring_maps_each_code(monkeypatch, capsys, report_kwargs, expected_rc, needle):
    # E2E through cli.main(): the report outcome must reach the RIGHT exit via cmd_improve for
    # EVERY code, not just one path. The pure-function tests above would NOT catch a revert of
    # the handler's `return _improve_exit_code(report)` back to `return 0` (nor a dropped check);
    # one representative of each {0,1,2} here does — a blanket `return 0` fails all four non-zero
    # rows (the four expected_rc!=0 params). NB this pins the cmd_improve->_improve_exit_code
    # WIRING, not every branch: only branches with a represented row are E2E-caught (kill_active /
    # drift_regression have none — the pure unit tests above cover those literals).
    import keel.improve as impmod

    def _fake_run(self, goal, verifier, episode_prefix="imp"):
        return _mk_report(goal=goal, **report_kwargs)

    monkeypatch.setattr(impmod.ImproveLoop, "run", _fake_run)
    rc = main(["improve", "--goal", "x", "--max-iters", "1"])
    out = capsys.readouterr().out
    assert rc == expected_rc
    assert needle in out                 # the reason is printed on the summary line


def test_run_then_observe(tmp_path: Path, capsys):
    audit = tmp_path / "audit.jsonl"

    rc_run = main(["run", "--goal", "y", "--worker", "stub", "--audit", str(audit)])
    run_out = capsys.readouterr().out
    assert rc_run == 0
    assert "[OK]" in run_out
    assert audit.exists()

    rc_obs = main(["observe", "--audit", str(audit)])
    obs_out = capsys.readouterr().out
    assert rc_obs == 0
    assert "verified=True" in obs_out
    assert "run_metrics:" in obs_out
    assert "timeline:" in obs_out
    assert "run_started" in obs_out


# --- fail-closed guard on the audit-READING verbs (antifragile regression) -------------------
# Regression for the antifragile sim-user finding (2026-07-11 ~/keel_bugs.log #2): 4 of the 5
# audit-READING verbs silently succeeded on a MISSING audit file — `verify`/`observe` printed
# verified=True + exit 0, and `checkpoint`/`anchor` SIGNED an artifact over a nonexistent chain
# (checkpoint at index=0/tail=0000…; anchor over the empty Merkle root size=0). (`prove` already
# exited 2 pre-fix, but via an incidental "index out of
# range" — a misleading error, not the clear "file not found" a fail-closed read should give.)
# Root cause: AuditChain.load() vacuously verifies a missing path (correct library semantics for a
# fresh writer, wrong for a read verb). A user who typos --audit or forgets it on a read verb would
# get a false green-light on the kernel's core guarantee. Fix = a fail-closed CLI guard
# (_require_existing_audit) that makes all five fail-closed with one clear message; these tests pin
# the missing-file hole so it can never silently return. (Scope: the missing-file case only. An
# existing empty 0-record chain keeps its VACUOUS library semantics — AuditChain.load() stays True —
# but a keyless `keel verify` GATE over one now fails closed (exit 2 unless --allow-empty): a later,
# separate antifragile fix for ~/keel_bugs.log #4; see test_verify_empty_chain_fails_closed_keyless.)

_MISSING_AUDIT_READ_VERBS = [
    ["verify", "--audit", "{audit}"],
    ["checkpoint", "--audit", "{audit}", "--key", "deadbeef"],
    ["prove", "--audit", "{audit}", "--index", "0"],
    ["anchor", "--audit", "{audit}", "--key", "deadbeef"],
    ["observe", "--audit", "{audit}"],
]


@pytest.mark.parametrize("argv_template", _MISSING_AUDIT_READ_VERBS, ids=lambda a: a[0])
def test_read_verb_fails_closed_on_missing_audit(tmp_path: Path, capsys, argv_template):
    """A missing audit file must NOT read as verified/success on any audit-READING verb."""
    audit = tmp_path / "does_not_exist.jsonl"
    argv = [tok.replace("{audit}", str(audit)) for tok in argv_template]
    rc = main(argv)
    err = capsys.readouterr().err
    assert rc == 2, f"{argv[0]} on a missing audit file must fail-closed (exit 2), got {rc}"
    assert "audit file not found" in err
    # a fail-closed read verb must never create a signed side-effect over a nonexistent chain,
    # nor materialise the missing file itself
    assert not (tmp_path / "does_not_exist.jsonl.checkpoint.json").exists()
    assert not (tmp_path / "does_not_exist.jsonl.anchor.json").exists()
    assert not audit.exists()


def test_verify_and_checkpoint_on_real_audit_still_pass(tmp_path: Path, capsys):
    """The fail-closed guard must not regress the happy path: a real persisted chain still
    verifies (exit 0) and can be checkpointed."""
    audit = tmp_path / "audit.jsonl"
    assert main(["run", "--goal", "y", "--worker", "stub", "--audit", str(audit)]) == 0
    capsys.readouterr()

    rc_v = main(["verify", "--audit", str(audit)])
    out = capsys.readouterr().out
    assert rc_v == 0
    assert "verified=True" in out

    rc_cp = main(["checkpoint", "--audit", str(audit), "--key", "deadbeef"])
    capsys.readouterr()
    assert rc_cp == 0
    assert (tmp_path / "audit.jsonl.checkpoint.json").exists()


# --- `keel verify` discloses WHY a keyless self-check failed (reason=) --------------------------
# Regression for ~/keel_bugs.log finding [F]: a bare `verified=False` gave an operator no way to tell
# a file that could not be parsed — malformed / mid-line-truncated (reason=unreadable) — apart from a
# chain that parsed but does not self-verify: a non-re-chained edit/insert/delete/reorder or accidental
# corruption (reason=chain_inconsistent). (A clean prefix truncation stays keyless-green — undetectable.)
# The `reason=` token is purely additive: the `verified=` token, the exit code (2 on failure), and the
# no-reason-on-success invariant are all unchanged. Grounded live (a real `keel run` chain + a real
# tamper/corrupt) BEFORE these asserts (probe-then-assert). NB it is NOT a security boundary — the exit
# code is authoritative; reason= is a diagnostic refinement of the FALSE verdict only.
def test_verify_reason_chain_inconsistent_on_non_rechained_tamper(tmp_path: Path, capsys):
    import json
    audit = tmp_path / "audit.jsonl"
    assert main(["run", "--goal", "y", "--worker", "stub", "--audit", str(audit)]) == 0
    capsys.readouterr()

    lines = audit.read_text().splitlines()
    rec = json.loads(lines[0])
    rec["payload"] = {"__tampered__": 1}     # edit WITHOUT recomputing record_hash / downstream links
    lines[0] = json.dumps(rec)
    audit.write_text("\n".join(lines) + "\n")

    rc = main(["verify", "--audit", str(audit)])
    out = capsys.readouterr().out
    assert rc == 2
    assert "verified=False" in out
    assert "reason=chain_inconsistent" in out
    assert "verified=True" not in out        # a failing verify never leaks a green token
    assert "reason=unreadable" not in out     # a PARSED-but-inconsistent chain is not "unreadable"


def test_verify_reason_unreadable_on_corrupt_file(tmp_path: Path, capsys):
    corrupt = tmp_path / "corrupt.jsonl"
    corrupt.write_text("{ this is not valid json\n")

    rc = main(["verify", "--audit", str(corrupt)])
    out = capsys.readouterr().out
    assert rc == 2
    assert "verified=False" in out
    assert "reason=unreadable" in out
    assert "reason=chain_inconsistent" not in out


def test_verify_success_has_no_reason_token(tmp_path: Path, capsys):
    audit = tmp_path / "audit.jsonl"
    assert main(["run", "--goal", "y", "--worker", "stub", "--audit", str(audit)]) == 0
    capsys.readouterr()

    rc = main(["verify", "--audit", str(audit)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "verified=True" in out
    assert "reason=" not in out              # a clean pass is never polluted with a failure reason


# --- `keel observe` discloses WHY a keyless self-check failed (reason=) — the OBSERVE half of [F] ---
# Regression for ~/keel_bugs.log finding [F] (security-engineer observe/dashboard/prove sim-user
# 2026-07-17T10:04:25Z): `keel verify` learned `reason=` earlier (0471b06); `keel observe` and `keel prove`
# gain it in THIS commit. Pre-fix, observe printed a bare `verified=False` — so a user who learned reason=
# from verify assumed observe was the same reader surface, but it collapsed unreadable and chain_inconsistent
# into one opaque line. Fix threads the AuditChain.load_error token through the AuditReader chokepoint
# (reader.chain_load_error) and appends `(reason=...)` to the observe verdict line, mirroring verify's
# verdict-line pattern (prove is a sibling: it shares the SAME token but its 0-record case forks to stderr).
# Purely additive: the `verified=` token, the exit code (2 on failure), and the no-reason-on-success invariant
# are all unchanged;
# reason= appears ONLY on the False verdict. NOT a security boundary — the exit code is authoritative.
# Grounded live (a real `keel run` chain + a real tamper/corrupt via the CLI) BEFORE these asserts.
def test_observe_reason_chain_inconsistent_on_non_rechained_tamper(tmp_path: Path, capsys):
    import json
    audit = tmp_path / "audit.jsonl"
    assert main(["run", "--goal", "y", "--worker", "stub", "--audit", str(audit)]) == 0
    capsys.readouterr()

    lines = audit.read_text().splitlines()
    rec = json.loads(lines[0])
    rec["payload"] = {"__tampered__": 1}     # edit WITHOUT recomputing record_hash / downstream links
    lines[0] = json.dumps(rec)
    audit.write_text("\n".join(lines) + "\n")

    rc = main(["observe", "--audit", str(audit)])
    out = capsys.readouterr().out
    assert rc == 2
    assert "verified=False (reason=chain_inconsistent)" in out   # the reason= sits ON the verdict line
    assert "verified=True" not in out        # this failing observe does not leak a green token
    assert "reason=unreadable" not in out     # a PARSED-but-inconsistent chain is not "unreadable"


def test_observe_reason_unreadable_on_corrupt_file(tmp_path: Path, capsys):
    corrupt = tmp_path / "corrupt.jsonl"
    corrupt.write_text("{ this is not valid json\n")

    rc = main(["observe", "--audit", str(corrupt)])
    out = capsys.readouterr().out
    assert rc == 2
    assert "verified=False" in out
    assert "reason=unreadable" in out
    assert "reason=chain_inconsistent" not in out


def test_observe_success_has_no_reason_token(tmp_path: Path, capsys):
    audit = tmp_path / "audit.jsonl"
    assert main(["run", "--goal", "y", "--worker", "stub", "--audit", str(audit)]) == 0
    capsys.readouterr()

    rc = main(["observe", "--audit", str(audit)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "verified=True" in out
    assert "reason=" not in out              # a clean pass is never polluted with a failure reason


def test_observe_missing_file_never_leaks_unknown_reason(tmp_path: Path, capsys):
    """`keel observe` on a MISSING / non-regular audit must fail closed via the _require_existing_audit
    pre-check (the shared 'audit file not found' error, exit 2) and NEVER reach the verdict line — so it
    emits no ``reason=`` token at all. Regression pin for a 2026-07-17 triangle re-gate of finding [F]
    (Google-Gemini flag, REFUTED live): Gemini reasoned observe would print ``reason=unknown`` on a
    missing file; live behaviour disproves it — observe pre-checks existence, so a missing / non-regular
    path (which loads with chain_load_error=None) never reaches the reason= verdict line. This test PINS
    that pre-check lock: not-found error, exit 2, no ``reason=``. There is a SECOND, independent lock —
    observe keys ``reason=`` on chain_load_error PRESENCE (``... if reader.chain_load_error is not None
    else ""``), with NO ``or 'unknown'`` fallback, so even a hypothetical missing path that DID reach the
    verdict line would print no ``reason=`` (never ``reason=unknown``). Parity: verify/prove pre-check the
    same way."""
    missing = tmp_path / "nope.jsonl"
    capsys.readouterr()
    rc = main(["observe", "--audit", str(missing)])
    cap = capsys.readouterr()
    allout = cap.out + cap.err
    assert rc == 2
    assert "not found" in allout                 # the shared fail-closed pre-check message
    assert "reason=" not in allout               # never reaches the verdict line -> no reason= token at all
    assert "unknown" not in allout               # belt: no stale 'unknown' fallback token from any surface

    # a non-regular path (a directory) takes the SAME fail-closed pre-check, not the verdict line
    adir = tmp_path / "adir.jsonl"; adir.mkdir()
    capsys.readouterr()
    rc = main(["observe", "--audit", str(adir)])
    cap = capsys.readouterr()
    assert rc == 2
    assert "reason=" not in (cap.out + cap.err)


def test_observe_and_verify_reason_agree(tmp_path: Path, capsys):
    """observe and verify must disclose the SAME reason for the SAME failing file (parity, not drift)."""
    import json
    audit = tmp_path / "audit.jsonl"
    assert main(["run", "--goal", "y", "--worker", "stub", "--audit", str(audit)]) == 0
    capsys.readouterr()
    lines = audit.read_text().splitlines()
    rec = json.loads(lines[0]); rec["payload"] = {"x": 1}; lines[0] = json.dumps(rec)
    audit.write_text("\n".join(lines) + "\n")

    assert main(["verify", "--audit", str(audit)]) == 2
    v_out = capsys.readouterr().out
    assert main(["observe", "--audit", str(audit)]) == 2
    o_out = capsys.readouterr().out
    assert "reason=chain_inconsistent" in v_out
    assert "reason=chain_inconsistent" in o_out   # same file -> same disclosed reason on both verbs


# --- crash-safety: the checkpoint/anchor tamper-evidence artifacts are written ATOMICALLY -----
# Regression for the antifragile ops-persona finding (2026-07-16 ~/keel_bugs.log #3, DEEP-PASS
# grounded live against cli.py): `cmd_checkpoint`/`cmd_anchor` persisted with an in-place
# `out.write_text(...)`, so a real crash (SIGKILL / disk-full / power-loss) mid-write left a
# HALF-WRITTEN or empty checkpoint/anchor that OVERWROTE the previous valid one — silently destroying
# the exact tamper-evidence artifact the kernel exists to produce. Fix (keel/cli.py
# `_atomic_write_json`): full write to a unique O_EXCL `.tmp` -> fsync -> `os.replace` (atomic rename)
# -> best-effort parent-dir fsync; on a CATCHABLE failure the `.tmp` is removed and the destination is
# left untouched.
#
# WHAT THESE TESTS ACTUALLY EXERCISE (no test SIGKILLs the interpreter — that class is un-unit-testable
# in-process; it rests on the POSIX `os.replace` atomicity property the fix is built on): the two
# `*_preserves_prior_artifact` tests FORCE `os.replace`/`os.fsync` to raise and assert the prior valid
# artifact survives + no `.tmp` litter — they fail if the fix is reverted to an in-place `write_text`
# (which touches neither, so nothing would raise). The `*_handlers_are_atomic` test drives the real CLI
# with `os.replace` forced to fail (pins the call-sites, not just the helper). The symlink /
# `o_excl_refuses` tests pin the two CWE-59 defense layers (unpredictable name + O_EXCL). The
# happy-path / `no_tmp_litter` tests are complementary hygiene smoke checks (a plain `write_text` would
# pass those too).


def test_atomic_write_json_happy_path_no_tmp_litter(tmp_path: Path):
    import json

    from keel.cli import _atomic_write_json

    dest = tmp_path / "cp.json"
    _atomic_write_json(dest, {"index": 3, "v": "ok"})
    assert json.loads(dest.read_text()) == {"index": 3, "v": "ok"}
    # a successful atomic write leaves no sibling `.tmp` scratch file behind
    assert not list(tmp_path.glob("*.tmp"))


def test_atomic_write_failed_rename_preserves_prior_artifact(tmp_path: Path, monkeypatch):
    """ERROR-PATH pin (distinct from mid-successful-rename atomicity, which is a POSIX property not
    unit-testable here): when os.replace RAISES (simulating ENOSPC/EIO/EXDEV — the rename never
    succeeds), the PRIOR valid artifact must stay intact and no `.tmp` may be left behind, because
    os.replace is the ONLY step that touches the destination, so a raise leaves it untouched."""
    import json

    from keel.cli import _atomic_write_json

    dest = tmp_path / "cp.json"
    _atomic_write_json(dest, {"v": "ORIGINAL"})   # a prior VALID tamper-evidence artifact
    original = dest.read_text()

    def _boom(_src, _dst):
        raise OSError("simulated os.replace failure (ENOSPC/EIO/EXDEV)")

    monkeypatch.setattr(os, "replace", _boom)
    with pytest.raises(OSError):
        _atomic_write_json(dest, {"v": "HALF_WRITTEN_GARBAGE"})

    # INVARIANT: destination unchanged (still the prior valid JSON), no tmp litter
    assert dest.read_text() == original
    assert json.loads(dest.read_text())["v"] == "ORIGINAL"
    assert not list(tmp_path.glob("*.tmp"))


def test_atomic_write_failed_body_write_preserves_prior_artifact(tmp_path: Path, monkeypatch):
    """A failure DURING the tmp body write (e.g. ENOSPC / fsync error, before the rename) must also
    leave the prior valid artifact untouched and clean up the partial `.tmp`."""
    import json

    from keel.cli import _atomic_write_json

    dest = tmp_path / "anc.json"
    _atomic_write_json(dest, {"v": "ORIGINAL"})
    original = dest.read_text()

    monkeypatch.setattr(os, "fsync", lambda _fd: (_ for _ in ()).throw(OSError("simulated fsync failure")))
    with pytest.raises(OSError):
        _atomic_write_json(dest, {"v": "GARBAGE"})

    assert dest.read_text() == original
    assert json.loads(dest.read_text())["v"] == "ORIGINAL"
    assert not list(tmp_path.glob("*.tmp"))


def test_checkpoint_and_anchor_leave_no_tmp_litter(tmp_path: Path, capsys):
    """The real CLI checkpoint/anchor path writes complete valid JSON and leaves no `.tmp` sidecar."""
    import json

    _audit, cp, anc = _real_audit_with_attestations(tmp_path)
    capsys.readouterr()
    json.loads(cp.read_text())    # complete, parseable
    json.loads(anc.read_text())
    assert not list(tmp_path.glob("*.tmp"))


def test_atomic_write_ignores_preplanted_symlink_at_predictable_tmp(tmp_path: Path):
    """CWE-59 layer 1 — UNPREDICTABLE NAME (grounded live 2026-07-16). An earlier draft used a
    deterministic ``<out>.tmp`` opened with ``"w"``, which FOLLOWS a symlink: an attacker who can write
    to the output dir could pre-plant ``<out>.tmp`` -> a victim file and have the signer truncate the
    victim before the rename. This test pins that ``mkstemp``'s UNPREDICTABLE name means a symlink
    sitting at the OLD predictable path is never chosen/opened. NOTE it does NOT (and does not claim to)
    isolate O_EXCL — a random name alone avoids the pre-planted path; O_EXCL is pinned separately in
    ``test_atomic_write_o_excl_refuses_symlink_at_the_chosen_temp_name`` below."""
    import json

    from keel.cli import _atomic_write_json

    victim = tmp_path / "victim.txt"
    victim.write_text("PRECIOUS")
    out = tmp_path / "anchor.json"
    preplanted = out.with_suffix(out.suffix + ".tmp")     # the OLD predictable temp path
    os.symlink(victim, preplanted)

    _atomic_write_json(out, {"x": 1})

    assert victim.read_text() == "PRECIOUS"               # NOT truncated through the symlink
    assert json.loads(out.read_text()) == {"x": 1}        # out written correctly


def test_atomic_write_o_excl_refuses_symlink_at_the_chosen_temp_name(tmp_path: Path, monkeypatch):
    """CWE-59 layer 2 — O_EXCL (grounded live 2026-07-16, closes the Gemini/Grok confound flag that the
    name-only test above cannot isolate O_EXCL from an unpredictable name). We FORCE ``mkstemp``'s first
    candidate to a fixed name and pre-plant a symlink there, so the helper's temp path DOES collide with
    an attacker's symlink. Because ``mkstemp`` opens with ``O_CREAT|O_EXCL``, the collision raises
    EEXIST and it retries the next candidate rather than FOLLOWING the symlink and truncating the
    victim. If O_EXCL were dropped (plain ``O_CREAT`` / ``open("w")``), the victim would be truncated —
    so this test fails on that regression, which the random-name test would NOT catch."""
    import json
    import tempfile

    from keel.cli import _atomic_write_json

    victim = tmp_path / "victim.txt"
    victim.write_text("PRECIOUS")
    out = tmp_path / "anchor.json"
    fixed = "COLLIDE"
    # mkstemp builds its path as dir/<prefix><candidate><suffix>; the helper uses
    # prefix=out.name + "." and suffix=".tmp", so this is the exact temp path it will try FIRST.
    collision = tmp_path / (out.name + "." + fixed + ".tmp")
    os.symlink(victim, collision)

    real_candidates = tempfile._get_candidate_names  # type: ignore[attr-defined]

    def _rigged():
        yield fixed                     # first try -> the pre-planted symlink path (O_EXCL must refuse)
        yield from real_candidates()    # then fall back to genuinely-random names

    monkeypatch.setattr(tempfile, "_get_candidate_names", lambda: _rigged())
    _atomic_write_json(out, {"x": 1})

    assert victim.read_text() == "PRECIOUS"               # O_EXCL refused the collision -> victim intact
    assert json.loads(out.read_text()) == {"x": 1}        # out still written correctly (via next name)
    assert os.path.islink(collision)                      # the pre-planted symlink was left untouched


def test_atomic_write_does_not_create_missing_parent_dir(tmp_path: Path):
    """Behavior-parity pin (grounded 2026-07-16): the helper must NOT silently conjure a missing output
    directory (an earlier draft called ``out.parent.mkdir(parents=True)``, a silent behavior change +
    mkdir TOCTOU surface vs the prior ``out.write_text``). A missing parent must raise, like before."""
    from keel.cli import _atomic_write_json

    missing = tmp_path / "does_not_exist" / "cp.json"
    with pytest.raises(FileNotFoundError):
        _atomic_write_json(missing, {"x": 1})
    assert not missing.parent.exists()                    # the directory was NOT created as a side-effect


@pytest.mark.parametrize("verb, sidecar", [("checkpoint", "cp.json"), ("anchor", "anc.json")])
def test_cli_checkpoint_anchor_handlers_are_atomic(tmp_path: Path, capsys, monkeypatch, verb, sidecar):
    """CLI-HANDLER-level pin: the helper-only tests above cannot catch a
    handler reverting to an in-place ``out.write_text`` — this one drives the real CLI. With
    ``os.replace`` forced to fail, an ATOMIC handler fails loudly and leaves the prior valid artifact
    intact; a non-atomic ``write_text`` never touches ``os.replace``, so it would silently overwrite
    the prior artifact and SUCCEED (rc 0) — failing the ``== 2`` below. So a regression in
    cmd_checkpoint / cmd_anchor themselves is caught here.

    TOMBSTONE (2026-07-25, iter-#349) — RE-DERIVED, not silently greened. This test previously
    asserted ``pytest.raises(OSError)`` around ``main(...)``. That expectation was invalidated by
    THIS iteration's own change: ``keel.cli.main`` gained a top-level OSError/KeyboardInterrupt
    chokepoint, so a write failure now surfaces as a clean stderr line + exit 2 instead of a raw
    traceback (the whole point of that fix — measured pre-fix: exit 1 + PermissionError traceback).
    Provenance is measured, not assumed: the pre-fix full suite ran 4837 passed / 0 failed WITH this
    test included, so the breakage is caused by the chokepoint, not pre-existing.
    The ATOMICITY invariant this test exists to protect is UNCHANGED, and so is its discriminating
    power: atomic handler -> os.replace raises -> chokepoint -> rc 2; non-atomic ``write_text``
    handler -> os.replace never called -> rc 0 -> this test fails. The two assertions that carry the
    atomicity proof (prior artifact intact, no partial temp left) are untouched."""
    audit = tmp_path / "audit.jsonl"
    assert main(["run", "--goal", "y", "--worker", "stub", "--audit", str(audit)]) == 0
    out = tmp_path / sidecar
    assert main([verb, "--audit", str(audit), "--key", "deadbeef", "--out", str(out)]) == 0
    capsys.readouterr()
    prior = out.read_text()

    def _boom(_src, _dst):
        raise OSError("simulated os.replace failure (ENOSPC/EIO/EXDEV)")

    monkeypatch.setattr(os, "replace", _boom)
    # rc 2 (not a raised OSError) is the post-chokepoint contract; rc 0 here would mean the handler
    # stopped going through os.replace at all, i.e. lost atomicity.
    assert main([verb, "--audit", str(audit), "--key", "deadbeef", "--out", str(out)]) == 2

    assert out.read_text() == prior              # prior valid artifact survived the failed re-write
    assert not list(tmp_path.glob("*.tmp"))      # partial temp cleaned up


# --- fail-closed guard on INCOMPLETE / AMBIGUOUS attestation arguments to `verify` -----------
# Regression for the antifragile sim-user finding (2026-07-11 ~/keel_bugs.log, security + ops
# personas; probe-confirmed against live cli.py before the fix): `keel verify` silently IGNORED an
# attestation flag when its partner was absent and fell through to the KEYLESS consistency check,
# printing verified=True + exit 0 — a FALSE GREEN on the kernel's central promise (the caller
# believed they had done a *signed* verify, but nothing was attested). Empirically observed pre-fix:
#     verify --key K                          -> rc 0, key ignored (keyless GREEN)
#     verify --checkpoint CP                  -> rc 0, checkpoint ignored (keyless GREEN)
#     verify --anchor AN                      -> rc 0, anchor ignored (keyless GREEN)
#     verify --key K --checkpoint /missing    -> uncaught FileNotFoundError traceback (not exit 2)
#     verify --key K --checkpoint CP --anchor AN -> only checkpoint checked, anchor SILENTLY skipped
# Fix (keel/cli.py cmd_verify): reject the incomplete forms fail-closed (exit 2), run EVERY
# requested attestation when a key is present (all must pass), and turn a bad/missing attestation
# file into a clean exit 2. The fully-keyless mode (no key/checkpoint/anchor) is the documented
# consistency-only path and stays exit 0. These tests pin the specific holes below (incomplete args,
# empty-string args, bad / array-JSON / missing files, both-flags-run-both, and the keyless + complete
# happy paths) so a regression that silently reopens any of them is caught here.


def _real_audit_with_attestations(tmp_path: Path):
    """A verified chain plus a valid signed checkpoint and anchor (key 'deadbeef')."""
    audit = tmp_path / "audit.jsonl"
    assert main(["run", "--goal", "y", "--worker", "stub", "--audit", str(audit)]) == 0
    cp = tmp_path / "cp.json"
    assert main(["checkpoint", "--audit", str(audit), "--key", "deadbeef", "--out", str(cp)]) == 0
    anc = tmp_path / "anc.json"
    assert main(["anchor", "--audit", str(audit), "--key", "deadbeef", "--out", str(anc)]) == 0
    return audit, cp, anc


_INCOMPLETE_ATTESTATION = [
    (["--key", "deadbeef"], "--key requires --checkpoint"),
    (["--checkpoint", "{cp}"], "--checkpoint requires --key"),
    (["--anchor", "{anc}"], "--anchor requires --key"),
    # both attestation targets but NO key (out-of-family review, 2026-07-11): the checkpoint guard
    # fires first, so a keyless pair of targets also fails closed rather than a keyless GREEN.
    (["--checkpoint", "{cp}", "--anchor", "{anc}"], "--checkpoint requires --key"),
]


@pytest.mark.parametrize(
    "extra, msg", _INCOMPLETE_ATTESTATION,
    ids=["key-alone", "checkpoint-no-key", "anchor-no-key", "both-targets-no-key"]
)
def test_verify_fails_closed_on_incomplete_attestation_args(tmp_path: Path, capsys, extra, msg):
    """An incomplete attestation arg-set must fail-closed (exit 2), never a keyless false GREEN."""
    audit, cp, anc = _real_audit_with_attestations(tmp_path)
    capsys.readouterr()
    argv = ["verify", "--audit", str(audit)] + [
        t.replace("{cp}", str(cp)).replace("{anc}", str(anc)) for t in extra
    ]
    rc = main(argv)
    captured = capsys.readouterr()
    assert rc == 2, f"{argv} must fail-closed (exit 2), got {rc}"
    assert msg in captured.err
    # the guard returns BEFORE the keyless verify print, so no 'verified=True' is ever presented
    # (a partial attestation must not surface as if it had attested anything)
    assert "verified=True" not in captured.out


def test_verify_bad_attestation_file_exits_2_not_traceback(tmp_path: Path, capsys):
    """A missing / malformed checkpoint or anchor file must exit 2 cleanly, not raise a traceback.

    The "not a traceback" guarantee IS the fact that ``main(...)`` RETURNS an exit code here (so
    ``rc`` is assigned) instead of propagating an exception — an uncaught traceback would make each
    call ERROR before the ``rc == 2`` assertion. The symmetric checkpoint/anchor cases below pin
    that both attestation branches wrap parse+verify in the same fail-closed try.
    """
    audit, cp, anc = _real_audit_with_attestations(tmp_path)
    arr = tmp_path / "arr.json"
    arr.write_text("[]", encoding="utf-8")
    capsys.readouterr()
    # missing checkpoint file
    rc = main(["verify", "--audit", str(audit), "--key", "deadbeef",
               "--checkpoint", str(tmp_path / "nope.json")])
    assert rc == 2
    assert "cannot verify checkpoint" in capsys.readouterr().err
    # a valid JSON file that is not a checkpoint (anchor schema) -> caught, exit 2
    rc = main(["verify", "--audit", str(audit), "--key", "deadbeef", "--checkpoint", str(anc)])
    assert rc == 2
    assert "cannot verify checkpoint" in capsys.readouterr().err
    # a JSON array (not an object) -> from_dict raises, still caught, exit 2 (defense-in-depth)
    rc = main(["verify", "--audit", str(audit), "--key", "deadbeef", "--checkpoint", str(arr)])
    assert rc == 2
    assert "cannot verify checkpoint" in capsys.readouterr().err
    # missing anchor file
    rc = main(["verify", "--audit", str(audit), "--key", "deadbeef",
               "--anchor", str(tmp_path / "nope.json")])
    assert rc == 2
    assert "cannot verify anchor" in capsys.readouterr().err
    # SYMMETRY (out-of-family review, 2026-07-11): the anchor branch must fail-close on a
    # wrong-SCHEMA file exactly like the checkpoint branch, not only on a missing one.
    # a valid JSON file that is not an anchor (checkpoint schema, no "size") -> caught, exit 2
    rc = main(["verify", "--audit", str(audit), "--key", "deadbeef", "--anchor", str(cp)])
    assert rc == 2
    assert "cannot verify anchor" in capsys.readouterr().err
    # a JSON array as anchor -> from_dict raises, still caught, exit 2
    rc = main(["verify", "--audit", str(audit), "--key", "deadbeef", "--anchor", str(arr)])
    assert rc == 2
    assert "cannot verify anchor" in capsys.readouterr().err


def test_verify_empty_string_attestation_args_fail_closed(tmp_path: Path, capsys):
    """Empty-string attestation args (an unset shell variable) must fail closed, not silently skip.

    Regression for the out-of-family review edge (2026-07-11): presence is tested with `is not None`,
    so `--key ""` alone is rejected (not a keyless GREEN) and `--anchor ""` alongside a real
    checkpoint is NOT silently dropped — it is treated as a provided-but-unreadable attestation.
    """
    audit, cp, anc = _real_audit_with_attestations(tmp_path)
    capsys.readouterr()
    # --key "" with no target -> exit 2, and no keyless 'verified=True' leaks
    rc = main(["verify", "--audit", str(audit), "--key", ""])
    captured = capsys.readouterr()
    assert rc == 2
    assert "--key requires --checkpoint" in captured.err
    assert "verified=True" not in captured.out
    # --key K --checkpoint CP --anchor "" -> the empty anchor must NOT be silently skipped
    rc = main(["verify", "--audit", str(audit), "--key", "deadbeef",
               "--checkpoint", str(cp), "--anchor", ""])
    assert rc == 2
    assert "cannot verify anchor" in capsys.readouterr().err
    # --key "" WITH a real target must FAIL CLOSED, never a false green. An empty HMAC key can never
    # attest anything (hmac.new(b"", ...) is a valid MAC an attacker can recompute), so cmd_verify's
    # `not key` guard rejects it BEFORE the HMAC stage — exit 2, no verified=True (~/keel_bugs.log #6,
    # verify-triangle 2026-07-16). Pinned here for the checkpoint target; the ANCHOR target — where the
    # pre-fix false-green actually lived, plus the out-of-band forged-empty-key-anchor repro and the
    # library-layer guards — is covered by test_empty_key_never_verifies_attested_incl_forged_anchor.
    capsys.readouterr()
    rc = main(["verify", "--audit", str(audit), "--key", "", "--checkpoint", str(cp)])
    captured = capsys.readouterr()
    assert rc == 2
    assert "verified=True" not in captured.out
    assert "non-empty" in captured.err.lower()          # rejected by the guard, not a silent skip


def test_empty_key_never_verifies_attested_incl_forged_anchor(tmp_path: Path, capsys):
    """~/keel_bugs.log #6 (verify triangle 2026-07-16, xAI-Grok + Google-Gemini convergent): an empty
    HMAC key must NEVER green an attested verify — not even against an attacker-FORGED empty-key anchor.

    REGRESSION PINNED (would FAIL pre-fix): `hmac.new(b"", ...)` is a valid MAC, so an anchor forged
    out-of-band under the empty key verified True under `keel verify --key "" --anchor forged` (exit 0,
    `verify: verified=True`) — the anchor path had no non-empty-key guard, unlike checkpoint (whose
    ChainSigner raises on an empty key). Fixed at BOTH layers: cmd_verify now fails closed on an empty
    key from ANY source before the HMAC (an empty literal --key/env via the `not key` guard; an empty
    --key-file via its own "is empty" key_err refusal), and kernel/anchor.py refuses an empty key on both sign
    (anchor() raises) and verify (verify_anchor_sig/verify_extends return False). Checkpoint's empty-key
    path was already fail-closed and is re-pinned here so the two attested verbs stay symmetric.
    (probe-confirmed live across the forge scenarios before assert; /tmp/forge_probe_248.py.)"""
    import hashlib
    import hmac
    import json

    from keel.cli import _merkle_from_audit
    from keel.kernel.anchor import Anchor, _TAG, anchor, verify_anchor_sig, verify_extends

    audit = tmp_path / "a.jsonl"
    assert main(["run", "--goal", "y", "--worker", "stub", "--audit", str(audit)]) == 0
    _, log, ok = _merkle_from_audit(str(audit))
    assert ok
    th = log.tree_head()
    # An attacker forges an anchor signed with the EMPTY key (the CLI will never mint this — anchor()
    # now raises; the attacker writes the JSON directly). This is the classic `--key "$UNSET"` footgun
    # with a planted empty-key anchor, matching anchor._sign's message layout (origin defaults to "").
    forged_sig = hmac.new(b"", _TAG + str(th.size).encode() + bytes.fromhex(th.root) + b"",
                          hashlib.sha256).hexdigest()
    forged = tmp_path / "forged.anchor.json"
    forged.write_text(json.dumps({"size": th.size, "root": th.root, "signature": forged_sig}))

    # CLI: an explicit empty --key against the forged empty-key anchor must FAIL CLOSED, no false green.
    capsys.readouterr()
    rc = main(["verify", "--audit", str(audit), "--key", "", "--anchor", str(forged)])
    captured = capsys.readouterr()
    assert rc == 2, "empty --key + forged empty-key anchor must exit 2 (pre-fix: exit 0)"
    assert "verified=True" not in captured.out, "pre-fix leaked verify: verified=True on stdout"
    assert "non-empty" in captured.err.lower()

    # ...and via an empty env key (normalizes to unset -> fail closed), same forged anchor.
    with _env(KEEL_HMAC_KEY=""):
        capsys.readouterr()
        rc = main(["verify", "--audit", str(audit), "--anchor", str(forged)])
        captured = capsys.readouterr()
        assert rc == 2
        assert "verified=True" not in captured.out

    # Library layer (protects ANY caller of the kernel primitive, not just the CLI): an empty key is
    # refused on BOTH sign and verify, symmetric with signing.ChainSigner.
    with pytest.raises(ValueError):
        anchor(log, "")                                        # sign-side: never mint an empty-key anchor
    forged_a = Anchor(th.size, th.root, forged_sig)
    assert verify_anchor_sig(forged_a, "") is False            # verify-side: never accept an empty-key MAC
    assert verify_extends(log, forged_a, "") is False
    # the guard is empty-key-specific, not a regression: a real key still signs + verifies.
    real = anchor(log, "operator-key")
    assert verify_extends(log, real, "operator-key") is True

    # Checkpoint's empty-key path was ALREADY fail-closed: an attacker cannot even forge an empty-key
    # checkpoint because ChainSigner raises on an empty key. Re-pinned so the two verbs stay symmetric.
    from keel.kernel.audit import AuditChain
    from keel.kernel.signing import sign_checkpoint
    ch = AuditChain(audit)
    assert ch.load_and_verify()
    with pytest.raises(ValueError):
        sign_checkpoint(ch, "")


def test_verify_both_checkpoint_and_anchor_runs_both(tmp_path: Path, capsys):
    """With --key + both --checkpoint and --anchor, BOTH attestations must run (no silent skip)."""
    audit, cp, anc = _real_audit_with_attestations(tmp_path)
    capsys.readouterr()
    rc = main(["verify", "--audit", str(audit), "--key", "deadbeef",
               "--checkpoint", str(cp), "--anchor", str(anc)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "signature: valid=True" in out          # checkpoint branch ran
    assert "anchor: extends=True" in out            # anchor branch ran (was silently skipped pre-fix)
    assert "verify: verified=True" in out           # authoritative overall verdict line (attested pass)


def test_verify_attestation_gates_independently(tmp_path: Path, capsys):
    """A GENUINE wrong verdict from one attestation (not an exception) must gate the return -> exit 2.

    Regression for the out-of-family review edge (2026-07-11): test_verify_*_runs_both only pins the
    all-True path, so it would still pass if the anchor branch printed but did NOT feed `attest_ok`.
    Here the checkpoint verifies True while the anchor genuinely returns extends=False (a correctly-
    SIGNED anchor over a LARGER size than the on-disk log -> verify_extends rejects it as truncation,
    a wrong-verdict path with NO exception). Both branches must run AND the False must drive exit 2.
    """
    import json

    from keel.cli import _merkle_from_audit
    from keel.kernel.anchor import anchor as make_anchor

    audit, cp, anc = _real_audit_with_attestations(tmp_path)
    # a validly-signed anchor committing to a size LARGER than the current log (extra leaves) -> the
    # real log is "shorter than the anchored size", so verify_extends returns False without raising.
    _, log, _ = _merkle_from_audit(str(audit))
    log.append(bytes.fromhex("aa" * 32))
    log.append(bytes.fromhex("bb" * 32))
    bigger = make_anchor(log, "deadbeef")
    assert bigger.size > len(list(_real_audit_records(audit))), "anchor must over-commit the size"
    bigger_anchor = tmp_path / "bigger.anchor.json"
    bigger_anchor.write_text(json.dumps(bigger.to_dict()), encoding="utf-8")
    capsys.readouterr()
    rc = main(["verify", "--audit", str(audit), "--key", "deadbeef",
               "--checkpoint", str(cp), "--anchor", str(bigger_anchor)])
    out = capsys.readouterr().out
    assert rc == 2                                   # the anchor's genuine False gated the return
    assert "signature: valid=True" in out            # checkpoint branch ran AND passed
    assert "anchor: extends=False" in out            # anchor branch ran AND genuinely failed (no raise)
    # SMOKING-GUN regression (antifragile follow-up (c), 2026-07-16): pre-fix this exact path printed
    # `signature: verified=True` while the OVERALL verify failed (exit 2), so a CI `grep verified=True`
    # false-greened on a truncated log. The token `verified=True` must now be absent among the CLI's own
    # verdict fields on this (benign-path) failing verify. (A path literally containing the token is a
    # separate, documented limitation — see test_verify_grep_stdout_is_not_a_security_boundary.)
    assert "verified=True" not in out
    assert "verify: verified=False" in out           # authoritative overall verdict line (attested fail)


def _real_audit_records(audit: Path):
    """Yield the persisted audit records (to assert the forged anchor over-commits the true size)."""
    from keel.kernel.audit import AuditChain

    chain = AuditChain(audit)
    chain.load_and_verify()
    return list(chain.records())


def test_verify_complete_attestation_and_keyless_still_pass(tmp_path: Path, capsys):
    """The guard must not regress the valid forms: keyless, --key+--checkpoint, --key+--anchor."""
    audit, cp, anc = _real_audit_with_attestations(tmp_path)
    capsys.readouterr()
    assert main(["verify", "--audit", str(audit)]) == 0                                     # keyless
    capsys.readouterr()
    assert main(["verify", "--audit", str(audit), "--key", "deadbeef", "--checkpoint", str(cp)]) == 0
    capsys.readouterr()
    assert main(["verify", "--audit", str(audit), "--key", "deadbeef", "--anchor", str(anc)]) == 0


# ==============================================================================# ~/keel_bugs.log #5 (major) — HMAC key must not be forced onto argv (it leaks via ps /
# /proc/<pid>/cmdline / CI command-echo). checkpoint/anchor/verify now also accept the key
# from a file (--key-file) or the KEEL_HMAC_KEY env var. These pin the key-SOURCE resolution
# (--key / --key-file / env, cross-source parity), the fail-closed refusals (empty --key-file,
# empty env-as-unset, and a legacy empty --key "" at the SIGNING verbs), and the parser-level
# mutual exclusion — so the safe sources can NEVER silently regress back to argv-only and an
# empty key can NEVER sign an attestation. (Probe-confirmed live across 15 scenarios before assert.)
# ==============================================================================
def test_key_file_and_env_are_accepted_and_cross_source_consistent(tmp_path: Path, capsys):
    """A key from --key-file (trailing newline stripped) or KEEL_HMAC_KEY must sign/verify, and the
    three sources must resolve to the SAME key material for a normal key: a checkpoint signed via
    --key-file verifies under --key and under env, and an anchor signed via env verifies under
    --key-file. (SCOPE: --key-file and KEEL_HMAC_KEY are both trailing-\\r\\n normalized — so
    `echo K > file` and `export K` behave the same — while --key on argv is VERBATIM; for any key
    that does NOT end in \\r/\\n, i.e. every hex/base64 secret, all three sources agree. The
    trailing-newline equivalence of env vs --key-file specifically is pinned by
    test_env_and_key_file_newline_normalization_is_consistent below.)

    This is the core of the fix: the operator can keep the HMAC key OFF the writer's argv (the
    out-of-process trust model signing.py depends on) without changing what gets signed.
    """
    audit = tmp_path / "audit.jsonl"
    assert main(["run", "--goal", "y", "--worker", "stub", "--audit", str(audit)]) == 0
    keyfile = tmp_path / "hmac.key"
    keyfile.write_text("deadbeef\n", encoding="utf-8")   # a trailing newline (echo K > file) is stripped
    cp = tmp_path / "cp.json"
    anc = tmp_path / "anc.json"
    capsys.readouterr()
    # sign the checkpoint with --key-file, the anchor with env — neither key touches argv
    assert main(["checkpoint", "--audit", str(audit), "--key-file", str(keyfile), "--out", str(cp)]) == 0
    with _env(KEEL_HMAC_KEY="deadbeef"):
        assert main(["anchor", "--audit", str(audit), "--out", str(anc)]) == 0
        # verify both attestations with the key supplied ONLY via env (no --key on argv)
        assert main(["verify", "--audit", str(audit),
                     "--checkpoint", str(cp), "--anchor", str(anc)]) == 0
    # cross-source parity: the --key-file/env-signed artifacts verify under the legacy --key too,
    # proving all three sources yield byte-identical key material (the newline was correctly stripped).
    capsys.readouterr()
    assert main(["verify", "--audit", str(audit), "--key", "deadbeef",
                 "--checkpoint", str(cp), "--anchor", str(anc)]) == 0
    # ...and under --key-file (the third source), completing the source-parity matrix so the
    # docstring's "verifies under --key-file" claim is actually exercised (not just env + --key).
    capsys.readouterr()
    assert main(["verify", "--audit", str(audit), "--key-file", str(keyfile),
                 "--checkpoint", str(cp), "--anchor", str(anc)]) == 0


def test_env_and_key_file_newline_normalization_is_consistent(tmp_path: Path, capsys):
    """KEEL_HMAC_KEY must be trailing-\\r\\n normalized IDENTICALLY to --key-file (~/keel_bugs.log #5,
    out-of-family verify triangle 2026-07-16; xAI-Grok + Google-Gemini convergent).

    REGRESSION PINNED (would FAIL pre-fix): --key-file did rstrip("\\r\\n") but the env var was used
    VERBATIM, so a checkpoint signed via --key-file `deadbeef` did NOT verify under
    KEEL_HMAC_KEY="deadbeef\\n" (env key "deadbeef\\n" != signed "deadbeef") — the "same key across
    sources" story silently broke on a stray newline. Now env is normalized the same way: sign via
    --key-file, verify under a trailing-\\n (and \\r\\n) env — it must pass; and a newline/CR-only env
    normalizes to "" and is treated as UNSET (fail closed), never an empty-key operation.
    (probe-confirmed live across 7 scenarios before assert; /tmp/probe_keysrc.py)."""
    audit = tmp_path / "audit.jsonl"
    assert main(["run", "--goal", "y", "--worker", "stub", "--audit", str(audit)]) == 0
    keyfile = tmp_path / "hmac.key"
    keyfile.write_text("deadbeef\n", encoding="utf-8")     # --key-file strips -> "deadbeef"
    cp = tmp_path / "cp.json"
    capsys.readouterr()
    assert main(["checkpoint", "--audit", str(audit), "--key-file", str(keyfile), "--out", str(cp)]) == 0
    # a checkpoint signed via --key-file "deadbeef" must verify under an env key carrying a TRAILING
    # newline (pre-fix: env verbatim -> "deadbeef\n" != "deadbeef" -> HMAC mismatch -> verified=False).
    # \r\n (CRLF editors) and doubled \n\n normalize the same way.
    for stray in ("deadbeef\n", "deadbeef\r\n", "deadbeef\n\n"):
        with _env(KEEL_HMAC_KEY=stray):
            capsys.readouterr()
            assert main(["verify", "--audit", str(audit), "--checkpoint", str(cp)]) == 0, (
                f"env key {stray!r} must normalize to 'deadbeef' and verify the --key-file-signed cp")
    # a newline/CR-only env normalizes to "" -> treated as UNSET -> a signing verb with no other
    # source fails closed (never signs with an empty key), same as a set-but-empty env. Exercise
    # \n, \r\n AND \r-only so the "newline/CR-only" claim is actually pinned (not just \n).
    for whitespace_only in ("\n", "\r\n", "\r", "\n\n"):
        with _env(KEEL_HMAC_KEY=whitespace_only):
            capsys.readouterr()
            out_cp = tmp_path / "cp2.json"
            rc = main(["checkpoint", "--audit", str(audit), "--out", str(out_cp)])
            assert rc == 2, f"env={whitespace_only!r} must normalize to unset -> fail closed"
            assert "requires a signing key" in capsys.readouterr().err
            assert not out_cp.exists()


def test_empty_key_file_and_env_are_refused_fail_closed(tmp_path: Path, capsys):
    """An empty --key-file, an unreadable --key-file, a legacy empty --key "", and a checkpoint/anchor
    with NO key source at all must all fail CLOSED (exit 2) — an empty HMAC key authenticates nothing,
    and NO source (file / env / a literal --key "") may fall through to SIGNING with b"" (that would
    mint a trivially-forgeable attestation). (A set-but-empty KEEL_HMAC_KEY is treated as unset — see
    test_ambient_env_key_does_not_hijack_keyless_verify.)"""
    audit = tmp_path / "audit.jsonl"
    assert main(["run", "--goal", "y", "--worker", "stub", "--audit", str(audit)]) == 0
    empty = tmp_path / "empty.key"
    empty.write_text("\n", encoding="utf-8")             # newline-only -> empty after strip
    capsys.readouterr()
    # empty --key-file: refused with a clear message, no signed artifact produced
    rc = main(["checkpoint", "--audit", str(audit), "--key-file", str(empty)])
    assert rc == 2
    assert "is empty" in capsys.readouterr().err
    assert not (tmp_path / "audit.jsonl.checkpoint.json").exists()
    # unreadable --key-file (does not exist): refused, no traceback
    rc = main(["anchor", "--audit", str(audit), "--key-file", str(tmp_path / "nope.key")])
    assert rc == 2
    assert "cannot read --key-file" in capsys.readouterr().err
    # no key source at all (no --key, no --key-file, no env) -> checkpoint/anchor refuse
    with _env(KEEL_HMAC_KEY=None):
        rc = main(["checkpoint", "--audit", str(audit)])
        assert rc == 2
        assert "requires a signing key" in capsys.readouterr().err
        rc = main(["anchor", "--audit", str(audit)])
        assert rc == 2
        assert "requires a signing key" in capsys.readouterr().err
    # a set-but-EMPTY env is treated as unset (not a usable key) -> still refused, same message
    with _env(KEEL_HMAC_KEY=""):
        rc = main(["checkpoint", "--audit", str(audit)])
        assert rc == 2
        assert "requires a signing key" in capsys.readouterr().err
    # a LEGACY explicit empty --key "" must ALSO be refused at the SIGNING verbs — it is returned
    # verbatim by _resolve_hmac_key (to keep verify's pinned "requires target" wording), but the
    # `if not key` guard in cmd_checkpoint/cmd_anchor stops it before it can HMAC-sign with b"".
    # (Even if a real KEEL_HMAC_KEY is exported, an explicit --key "" must not silently shadow it
    # into an empty-key signature — this closes the forgeable-attestation footgun.)
    with _env(KEEL_HMAC_KEY="deadbeef"):
        rc = main(["checkpoint", "--audit", str(audit), "--key", ""])
        assert rc == 2
        assert "requires a signing key" in capsys.readouterr().err
        assert not (tmp_path / "audit.jsonl.checkpoint.json").exists()
        rc = main(["anchor", "--audit", str(audit), "--key", ""])
        assert rc == 2
        assert "requires a signing key" in capsys.readouterr().err
        assert not (tmp_path / "audit.jsonl.anchor.json").exists()


def test_key_and_key_file_are_mutually_exclusive(tmp_path: Path, capsys):
    """--key and --key-file cannot be combined (argparse rejects it, exit 2) — a single unambiguous
    key source, never a silent precedence between two conflicting explicit flags.

    We assert the argparse "not allowed with" MESSAGE, not merely SystemExit==2: an unrecognized
    argument ALSO exits 2, so a bare exit-code check would still pass even if --key-file were never
    registered (i.e. would not actually prove mutual exclusion). Grounding on the message pins the
    real mechanism (out-of-family review 2026-07-16 flagged this exact confound)."""
    audit = tmp_path / "audit.jsonl"
    assert main(["run", "--goal", "y", "--worker", "stub", "--audit", str(audit)]) == 0
    kf = tmp_path / "k.key"
    kf.write_text("deadbeef", encoding="utf-8")
    for verb in ("checkpoint", "anchor", "verify"):
        capsys.readouterr()
        with pytest.raises(SystemExit) as ei:
            main([verb, "--audit", str(audit), "--key", "x", "--key-file", str(kf)])
        assert ei.value.code == 2, f"{verb}: --key + --key-file must be a hard parser error"
        err = capsys.readouterr().err
        assert "not allowed with" in err, (
            f"{verb}: expected an argparse mutual-exclusion error, got {err!r} — a bare exit-2 could "
            "also be 'unrecognized arguments' and would not prove mutual exclusion")


def test_ambient_env_key_does_not_hijack_keyless_verify(tmp_path: Path, capsys):
    """A stray KEEL_HMAC_KEY in the environment must NOT turn a bare keyless `keel verify` into an
    error or an attested run: the attestation TARGET (--checkpoint/--anchor) selects attested mode,
    the env var only SUPPLIES key material. Without a target, verify stays keyless (env ignored).
    But a target present WITHOUT any key must still fail closed."""
    audit = tmp_path / "audit.jsonl"
    assert main(["run", "--goal", "y", "--worker", "stub", "--audit", str(audit)]) == 0
    capsys.readouterr()
    with _env(KEEL_HMAC_KEY="deadbeef"):
        # no --checkpoint/--anchor -> keyless consistency check, env is NOT consulted for the mode
        rc = main(["verify", "--audit", str(audit)])
        out = capsys.readouterr().out
        assert rc == 0
        assert "verified=True" in out                    # keyless pass, not an error about "key needs a target"
        # ...and an ambient env must NOT flip a keyless verify of an EMPTY (0-record) chain into a
        # vacuous pass — the ~/keel_bugs.log #4 empty-chain fail-closed guard still fires (env is a
        # key SOURCE, never a mode selector), so a wiped-to-empty chain still fails closed (exit 2).
        empty = tmp_path / "empty.jsonl"
        empty.write_text("")
        capsys.readouterr()
        rc = main(["verify", "--audit", str(empty)])
        assert rc == 2
        assert "verified=True" not in capsys.readouterr().out
    # a target but NO key anywhere -> fail closed (the guard still fires)
    with _env(KEEL_HMAC_KEY=None):
        cp = tmp_path / "cp.json"
        assert main(["checkpoint", "--audit", str(audit), "--key", "deadbeef", "--out", str(cp)]) == 0
        capsys.readouterr()
        rc = main(["verify", "--audit", str(audit), "--checkpoint", str(cp)])
        assert rc == 2
        assert "requires --key" in capsys.readouterr().err


def test_verify_attested_verifiedTrue_iff_exit0(tmp_path: Path, capsys):
    """Antifragile invariant (follow-up (c), 2026-07-16 ~/keel_bugs.log, deep-pass #10): with benign,
    token-free paths, the string ``verified=True`` appears on stdout IFF the overall attested verify
    passed (exit 0). (An attacker-supplied path literally containing the token is a separate, documented
    limitation — see test_verify_grep_stdout_is_not_a_security_boundary; the exit code is authoritative.)

    Pre-fix, an attested verify printed the KEYLESS consistency line as ``verified={ok}`` and the
    checkpoint sub-verdict as ``signature: verified={sig_ok}``, so a chain that was keyless-consistent
    (or a checkpoint that passed while the anchor failed) put ``verified=True`` on stdout even as the
    command exited 2 — a CI gate ``grep verified=True`` false-greened on a failed / tamper-detecting
    verify. The fix reserves the ``verified=`` token for ONE authoritative overall-verdict line; this
    test pins the biconditional across every attested outcome (benign paths) so it can never silently reopen.
    """
    import json

    from keel.cli import _merkle_from_audit
    from keel.kernel.anchor import anchor as make_anchor

    audit, cp, anc = _real_audit_with_attestations(tmp_path)

    # a validly-signed anchor over a LARGER size than the real log -> verify_extends returns False
    # (truncation detected) WITHOUT raising, i.e. a genuine wrong-verdict path (not an exception).
    _, log, _ = _merkle_from_audit(str(audit))
    log.append(bytes.fromhex("aa" * 32))
    bad_anchor = tmp_path / "bigger.anchor.json"
    bad_anchor.write_text(json.dumps(make_anchor(log, "deadbeef").to_dict()), encoding="utf-8")
    # HARD-error attestation inputs -> the `except _ATTEST_ERRS` early-returns (exit 2 BEFORE the normal
    # sub-verdict prints). A prior review flagged that the old case-set skipped these very branches.
    malformed = tmp_path / "malformed.json"
    malformed.write_text("not even json", encoding="utf-8")
    missing = tmp_path / "does_not_exist.json"  # never created

    # every attested outcome, incl. both hard-error early-returns (all with benign, token-free paths)
    cases = [
        (["verify", "--audit", str(audit), "--key", "deadbeef",
          "--checkpoint", str(cp), "--anchor", str(anc)], True),           # all attestations pass
        (["verify", "--audit", str(audit), "--key", "wrongkey",
          "--checkpoint", str(cp)], False),                                # checkpoint HMAC fails
        (["verify", "--audit", str(audit), "--key", "deadbeef",
          "--checkpoint", str(cp), "--anchor", str(bad_anchor)], False),   # cp passes, anchor truncation-fails
        (["verify", "--audit", str(audit), "--key", "deadbeef",
          "--checkpoint", str(malformed)], False),                         # HARD: malformed-JSON early-return
        (["verify", "--audit", str(audit), "--key", "deadbeef",
          "--checkpoint", str(missing)], False),                           # HARD: missing-file early-return
        (["verify", "--audit", str(audit), "--key", "deadbeef",
          "--checkpoint", str(cp), "--anchor", str(malformed)], False),    # cp passes, anchor HARD error
    ]
    for argv, expect_ok in cases:
        capsys.readouterr()
        rc = main(argv)
        out = capsys.readouterr().out
        exit0 = (rc == 0)
        assert exit0 is expect_ok, f"{argv}: unexpected rc={rc}"
        # THE INVARIANT: `verified=True` on stdout  <=>  exit 0 (the whole attested verify passed)
        assert ("verified=True" in out) is exit0, f"{argv}: verified=True/exit mismatch in {out!r}"
        # and every attested run emits EXACTLY ONE authoritative verdict line (never a silent gap)
        assert out.count("verify: verified=") == 1, f"{argv}: expected one verdict line, got {out!r}"


def test_verify_grep_stdout_is_not_a_security_boundary(tmp_path: Path, capsys):
    """Honest-scope pin (deep-pass #10, 2026-07-16 out-of-family review): the fix makes the CLI's OWN
    verdict fields reserve the ``verified=`` token for exit 0, but a bare ``grep verified=True`` on stdout
    is NOT a security boundary and this fix does not make it one — the CLI echoes user-supplied file PATHS,
    so a FAILING verify whose audit path literally contains ``verified=True`` still lands that substring on
    stdout. The AUTHORITATIVE signal is the exit code. Pinning the limitation keeps it acknowledged rather
    than silently claimed away (guards against a future 'grep is now safe' overclaim)."""
    bad = tmp_path / "x_verified=True_y.jsonl"      # a failing chain at a token-bearing PATH
    bad.write_text("not a valid record line\n", encoding="utf-8")  # -> load() returns False
    capsys.readouterr()
    rc = main(["verify", "--audit", str(bad)])
    out = capsys.readouterr().out
    assert rc == 2                                   # the verify FAILED — exit code is authoritative
    assert "verified=False" in out                   # the CLI's own verdict field is honest
    # yet a NAIVE grep STILL matches, purely because the echoed PATH carries the token:
    assert "verified=True" in out                    # <- documented limitation (from the path, not a verdict)
    assert "x_verified=True_y.jsonl" in out          # provenance: it is the path, not a verdict field


def test_prove_reserves_verified_token_for_overall_verdict(tmp_path: Path, capsys):
    """`keel prove` must not print ``verified=True`` while exiting 2 — same grep-false-green class as
    verify (convergent code-inspection + CI-persona sim-user, 2026-07-16 ~/keel_bugs.log). Inclusion
    against the in-memory Merkle tree is True for any in-range index even when the on-disk CHAIN is broken
    (chain_consistent False), yet exit is 2; so the sub-check may not carry the ``verified=`` token — only
    the authoritative ``prove: verified={overall}`` line (overall = chain_consistent AND inclusion) may."""
    import json

    audit = tmp_path / "audit.jsonl"
    assert main(["run", "--goal", "y", "--worker", "stub", "--audit", str(audit)]) == 0

    # (1) valid chain + valid index -> prove: verified=True, exit 0; sub-check labeled `inclusion=`
    capsys.readouterr()
    rc_ok = main(["prove", "--audit", str(audit), "--index", "0"])
    out_ok = capsys.readouterr().out
    assert rc_ok == 0
    assert "prove: verified=True" in out_ok
    assert "inclusion=True" in out_ok

    # (2) tamper a MIDDLE record's stored hash -> chain verify() False, records still load, index 0 valid
    #     -> inclusion True but chain_consistent False -> overall False -> exit 2 and NO `verified=True`
    lines = audit.read_text(encoding="utf-8").splitlines()
    i = len(lines) // 2
    rec = json.loads(lines[i])
    h = rec["record_hash"]
    rec["record_hash"] = ("1" if h[0] == "0" else "0") + h[1:]   # flip one hex char -> link breaks
    lines[i] = json.dumps(rec)
    audit.write_text("\n".join(lines) + "\n", encoding="utf-8")

    capsys.readouterr()
    rc_bad = main(["prove", "--audit", str(audit), "--index", "0"])
    out_bad = capsys.readouterr().out
    assert rc_bad == 2
    assert "verified=True" not in out_bad            # the false-green token is gone on a failing prove
    assert "prove: verified=False" in out_bad
    assert "chain_consistent=False" in out_bad
    # pin the EXACT smoking-gun class this test claims: inclusion True while the chain is broken (else a
    # regression that also fails inclusion would pass this test without exercising the false-green path)
    assert "inclusion=True" in out_bad


def test_prove_unreadable_audit_reports_reason_not_index_out_of_range(tmp_path: Path, capsys):
    """`keel prove` on an UNREADABLE audit — a FIRST-content-line failure (unparseable / malformed /
    truncated first line / bad record shape) that yields 0 records (a LATER-line break keeps len>0 and is
    covered by the verdict-line / OOR tests, not here) — must surface the honest ``reason=unreadable`` on STDERR, NOT misreport it
    as ``index N out of range`` (a bad-``--index`` USAGE error). 2026-07-17 ~/keel_bugs.log finding
    [F] (security-engineer observe/prove sim-user, deep-pass #17): the parse failure read like a usage
    error, hiding that the audit could not be parsed at all. Mirrors the ``keel verify`` reason=
    (unreadable vs chain_inconsistent). Exit 2 unchanged; stdout carries no proof/verdict line."""
    audit = tmp_path / "audit.jsonl"
    audit.write_text("{ not valid json\n", encoding="utf-8")   # first line unparseable -> 0 records
    capsys.readouterr()
    rc = main(["prove", "--audit", str(audit), "--index", "0"])
    cap = capsys.readouterr()
    assert rc == 2
    # the honest reason is on STDERR (the conventional place for a diagnostic) ...
    assert "reason=unreadable" in cap.err
    # ... and it is NOT misreported as a bad --index (the pre-fix "index 0 out of range (0..0)")
    assert "out of range" not in cap.err
    # stdout stays reserved for proof output on success — no verdict/false-green token on this failure
    assert cap.out.strip() == "", f"unreadable prove must not print to stdout, got: {cap.out!r}"
    assert "verified=True" not in cap.out


@pytest.mark.skipif(os.geteuid() == 0, reason="running as root bypasses the file-permission mode (open() would not raise)")
def test_prove_io_unreadable_file_reports_reason_not_parse_only(tmp_path: Path, capsys):
    """`keel prove` on an existing regular file that fails to OPEN (permission-denied / IO — ``is_file()``
    passes but ``open()`` raises ``OSError``) must ALSO route through the 0-record unreadable guard with the
    honest ``reason=unreadable`` on STDERR, NOT the ``index N out of range`` USAGE mislabel. Regression for
    the recovery re-gate's xAI-Grok overclaim catch (2026-07-17 deep-pass #17, ~/keel_bugs.log finding [F]):
    the pre-fix guard string said the JSONL "could not be parsed", narrowing the ``unreadable`` etiology to
    a PARSE-only story and mislabeling an IO/permission failure as malformed content — but ``AuditChain``
    collapses ``OSError`` into ``load_error="unreadable"`` too. This pins that the IO path IS exercised and
    is disclosed honestly. (The AuditChain chokepoint already classified an IO/permission failure as
    ``load_error="unreadable"``; the new 0-record prove guard now surfaces THAT classification on prove's
    diagnostic — replacing the pre-guard ``index 0 out of range (0..0)`` mislabel — and its etiology wording
    now matches the ``load()`` except clause, not a parse-only story.) Exit 2
    unchanged; stdout carries no proof/verdict line."""
    audit = tmp_path / "noperm.jsonl"
    audit.write_text('{"x": 1}\n', encoding="utf-8")   # a real file, but...
    os.chmod(audit, 0)                                  # ...open() will raise PermissionError (an OSError)
    try:
        capsys.readouterr()
        rc = main(["prove", "--audit", str(audit), "--index", "0"])
        cap = capsys.readouterr()
    finally:
        os.chmod(audit, 0o644)                          # restore so tmp cleanup can unlink it
    assert rc == 2
    assert "reason=unreadable" in cap.err               # the IO failure is disclosed as unreadable, honestly
    assert "out of range" not in cap.err                # NOT misreported as a bad --index (0..0)
    assert cap.out.strip() == "", f"IO-unreadable prove must not print to stdout, got: {cap.out!r}"
    assert "verified=True" not in cap.out


def test_prove_failed_chain_discloses_reason_on_verdict_line(tmp_path: Path, capsys):
    """When the on-disk chain fails its keyless self-check but records still load, `keel prove`'s
    ``prove: verified=False`` line must disclose WHICH failure it was — ``reason=chain_inconsistent``
    for a non-re-chained tamper, ``reason=unreadable`` for a partially-parseable (mid-file-truncated)
    file — mirroring `keel verify` (2026-07-17 ~/keel_bugs.log finding [F]). Purely additive: reason=
    appears ONLY on the failing verdict; a GOOD chain's passing verdict carries NO reason=."""
    audit = tmp_path / "audit.jsonl"
    assert main(["run", "--goal", "y", "--worker", "stub", "--audit", str(audit)]) == 0

    # (a) GOOD chain: no reason= on the passing verdict (backward-compat — reason is failure-only)
    capsys.readouterr()
    assert main(["prove", "--audit", str(audit), "--index", "0"]) == 0
    assert "reason=" not in capsys.readouterr().out

    # (b) non-re-chained tamper (records still load) -> chain_consistent=False, reason=chain_inconsistent
    _break_chain_middle(audit)
    capsys.readouterr()
    rc_t = main(["prove", "--audit", str(audit), "--index", "0"])
    out_t = capsys.readouterr().out
    assert rc_t == 2
    assert "prove: verified=False" in out_t
    assert "reason=chain_inconsistent" in out_t
    assert "reason=unreadable" not in out_t   # a PARSED-but-inconsistent chain is not "unreadable"

    # (c) mid-file corruption: SOME records parse, then a LATER line fails -> load_error="unreadable"
    #     with a partial (len>0) log, so an in-range index still yields an inclusion proof and the
    #     verdict discloses the parse failure honestly (reason=unreadable) instead of a bare
    #     chain_consistent=False. (A 0-record unparseable file is handled by the separate unreadable
    #     guard above; here len>0 exercises the verdict-line reason=.)
    good = tmp_path / "good.jsonl"
    assert main(["run", "--goal", "z", "--worker", "stub", "--audit", str(good)]) == 0
    lines = good.read_text(encoding="utf-8").splitlines()
    assert len(lines) >= 3   # need a MIDDLE line to corrupt so >=1 record parses before the break
    lines[len(lines) // 2] = "{ broken mid-file"      # a later line is unparseable
    mid = tmp_path / "mid.jsonl"
    mid.write_text("\n".join(lines) + "\n", encoding="utf-8")
    capsys.readouterr()
    rc_m = main(["prove", "--audit", str(mid), "--index", "0"])
    out_m = capsys.readouterr().out
    assert rc_m == 2
    assert "prove: verified=False" in out_m
    assert "reason=unreadable" in out_m
    assert "reason=chain_inconsistent" not in out_m   # a parse failure is not "chain_inconsistent"


def test_prove_out_of_range_index_on_failed_chain_discloses_reason_not_masked(tmp_path: Path, capsys):
    """A chain that FAILED its keyless load — a PARTIAL-unreadable audit (some records parse, then a LATER
    line breaks -> load_error='unreadable', len>0) OR a non-re-chained tamper (chain_inconsistent, len>0) —
    queried at an index BEYOND the surviving records must NOT be masked as a pure ``--index`` usage error:
    the ``index N out of range`` line now ALSO discloses ``reason=`` so a caller is not blamed for a bad
    index while the audit is silently unreadable/tampered. Regression for the 2026-07-17 triangle re-gate:
    xAI-Grok AND Google-Gemini BOTH independently flagged the prior "not a masked unreadable-audit case"
    comment as FALSE for the partial-unreadable + OOR-index path (the OOR line was reason-less). Mirrors the
    reason= disclosed by ``keel observe`` / ``keel verify`` on the same file. NON-VACUOUS: RED before the fix
    (the OOR line carried no reason=). A GOOD chain (ok=True) with an OOR index stays reason-free."""
    # (a) partial-unreadable (len>0) + OOR index -> usage line discloses reason=unreadable (NOT masked)
    good = tmp_path / "good.jsonl"
    assert main(["run", "--goal", "z", "--worker", "stub", "--audit", str(good)]) == 0
    lines = good.read_text(encoding="utf-8").splitlines()
    assert len(lines) >= 3
    lines[len(lines) // 2] = "{ broken mid-file"          # a later line is unparseable -> partial prefix, len>0
    mid = tmp_path / "mid.jsonl"
    mid.write_text("\n".join(lines) + "\n", encoding="utf-8")
    capsys.readouterr()
    rc = main(["prove", "--audit", str(mid), "--index", "9999"])   # far beyond the surviving prefix
    cap = capsys.readouterr()
    assert rc == 2
    assert "out of range" in cap.err
    assert "reason=unreadable" in cap.err                 # the unreadable state is disclosed here, not masked
    assert "reason=chain_inconsistent" not in cap.err
    assert cap.out.strip() == ""                          # a usage error writes nothing to stdout

    # (b) GOOD chain + OOR index -> stays reason-free (reason= is failure-only; backward-compat)
    capsys.readouterr()
    assert main(["prove", "--audit", str(good), "--index", "9999"]) == 2
    cap_g = capsys.readouterr()
    assert "out of range" in cap_g.err
    assert "reason=" not in cap_g.err                     # a consistent chain never appends a failure reason

    # (c) non-re-chained tamper (chain_inconsistent, len>0) + OOR index -> reason=chain_inconsistent
    tampered = tmp_path / "tampered.jsonl"
    assert main(["run", "--goal", "w", "--worker", "stub", "--audit", str(tampered)]) == 0
    _break_chain_middle(tampered)
    capsys.readouterr()
    assert main(["prove", "--audit", str(tampered), "--index", "9999"]) == 2
    cap_t = capsys.readouterr()
    assert "out of range" in cap_t.err
    assert "reason=chain_inconsistent" in cap_t.err       # the broken chain is disclosed on the usage line too
    assert "reason=unreadable" not in cap_t.err


# --- refuse/error diagnostics on the security-path ACTION verbs route to STDERR, not STDOUT ------
# Regression for the antifragile ops/CI sim-user finding (2026-07-16 ~/keel_bugs.log, DEEP-PASS,
# grounded live against cli.py + a live probe): three security-path verbs — TWO fail-closed REFUSALS
# plus ONE pre-op USAGE error (NOT a security refusal; kept distinct below) — printed their diagnostic
# to STDOUT while exiting 2 —
#   checkpoint  "audit X: chain does NOT verify; refusing to sign"   (cmd_checkpoint, broken chain — a fail-closed REFUSAL)
#   anchor      "audit X does not verify; refusing to anchor"        (cmd_anchor, broken chain — a fail-closed REFUSAL)
#   prove       "index N out of range (0..M)"                        (cmd_prove, bad --index — a USAGE error, not fail-closed)
# — with STDERR empty. That inverts the stdout=result / stderr=diagnostics convention cmd_verify/cmd_observe
# already hold: there every ERROR/refuse LINE is `file=sys.stderr`, while stdout carries the machine-readable
# verdict/artifact line (keyless verify/observe surface a FAILURE as a stdout `verified=False` verdict line —
# the empty-chain guard additionally emits a stderr ERROR; an action verb's refusal/usage-error has NO verdict
# line, so it is stderr-only). Pre-fix the diagnostic sat ONLY on stdout (stderr empty), so (a) a pipeline
# capturing stdout as the command's RESULT ingested the error text, and (b) a caller reading stderr for the
# failure reason — the conventional place — got nothing. The fix routes the three diagnostics to stderr; a
# caller can then `2>/dev/null` them for a clean stdout or read them on stderr. OWNED BREAKING CHANGE (honest,
# not caller-neutral): the message TEXT is unchanged but the STREAM moved, so a consumer that previously grepped
# STDOUT (fd 1) for "refusing to sign" / "refusing to anchor" / "out of range" must now grep STDERR (fd 2); a
# consumer keying on the exit code (2, unchanged) or reading stderr is unaffected. SCOPE (honest): the exit code
# (2) was ALREADY correct and is the authoritative CI signal — this is a diagnostic-ROUTING hygiene fix, NOT a
# new security boundary and NOT a false-green fix. (Out of scope, different conventions: cmd_doctor's OK/MISSING
# map is informational on exit 0; cmd_improve prints its report summary to stdout on any exit, the reason being
# IN the summary.) The pins below assert both halves of the contract: the diagnostic IS on stderr, and stdout
# carries NO result on a refusal/usage-error (an action verb writes its signed sidecar/proof only on success).


def _break_chain_middle(audit: Path) -> None:
    """Flip one hex char of a MIDDLE record's stored hash so AuditChain.verify() returns False while the
    records still load (the same house tamper used by the prove false-green test above)."""
    import json

    lines = audit.read_text(encoding="utf-8").splitlines()
    i = len(lines) // 2
    rec = json.loads(lines[i])
    h = rec["record_hash"]
    rec["record_hash"] = ("1" if h[0] == "0" else "0") + h[1:]
    lines[i] = json.dumps(rec)
    audit.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_checkpoint_refuse_on_broken_chain_diagnostic_goes_to_stderr(tmp_path: Path, capsys):
    """`keel checkpoint` on a chain that does not verify must REFUSE with the reason on STDERR, exit 2,
    write no signed sidecar, and leave STDOUT empty (no result on a refusal)."""
    audit = tmp_path / "audit.jsonl"
    assert main(["run", "--goal", "y", "--worker", "stub", "--audit", str(audit)]) == 0
    _break_chain_middle(audit)
    capsys.readouterr()

    rc = main(["checkpoint", "--audit", str(audit), "--key", "deadbeef"])
    cap = capsys.readouterr()
    assert rc == 2
    assert "refusing to sign" in cap.err and "chain does NOT verify" in cap.err
    assert "refusing to sign" not in cap.out
    # a refusal produces no signed artifact and no stdout result line
    assert cap.out.strip() == "", f"refuse path must not print to stdout, got: {cap.out!r}"
    assert not (tmp_path / "audit.jsonl.checkpoint.json").exists()


def test_anchor_refuse_on_broken_chain_diagnostic_goes_to_stderr(tmp_path: Path, capsys):
    """`keel anchor` on a chain that does not verify must REFUSE with the reason on STDERR, exit 2,
    write no signed anchor, and leave STDOUT empty."""
    audit = tmp_path / "audit.jsonl"
    assert main(["run", "--goal", "y", "--worker", "stub", "--audit", str(audit)]) == 0
    _break_chain_middle(audit)
    capsys.readouterr()

    rc = main(["anchor", "--audit", str(audit), "--key", "deadbeef"])
    cap = capsys.readouterr()
    assert rc == 2
    assert "does not verify" in cap.err and "refusing to anchor" in cap.err
    assert "refusing to anchor" not in cap.out
    assert cap.out.strip() == "", f"refuse path must not print to stdout, got: {cap.out!r}"
    assert not (tmp_path / "audit.jsonl.anchor.json").exists()


def test_prove_index_out_of_range_error_goes_to_stderr(tmp_path: Path, capsys):
    """`keel prove` with an out-of-range --index must report the USAGE error on STDERR, exit 2, and emit
    no proof output and NO `prove: verified=` verdict line on STDOUT (no proof was attempted)."""
    audit = tmp_path / "audit.jsonl"
    assert main(["run", "--goal", "y", "--worker", "stub", "--audit", str(audit)]) == 0
    capsys.readouterr()

    rc = main(["prove", "--audit", str(audit), "--index", "999"])
    cap = capsys.readouterr()
    assert rc == 2
    assert "out of range" in cap.err
    assert "out of range" not in cap.out
    # a pre-proof usage error emits no verdict line (reserving `verified=` for a real proof outcome)
    assert "verified=" not in cap.out
    assert cap.out.strip() == "", f"usage-error path must not print to stdout, got: {cap.out!r}"


# --- keyless verify GATE fails closed on an EXISTING but EMPTY (0-record) chain --------------
# Regression for ~/keel_bugs.log #4 (antifragile deep-pass #8/#10 sibling, probe-confirmed live):
# the README/QUICKSTART/GETTING_STARTED-taught keyless `keel verify --audit run.jsonl` printed
# `verified=True` + exit 0 on a WIPED-to-empty log (`: > run.jsonl`) — a CI security gate greened on
# a chain that attests NOTHING. AuditChain.load() is vacuously True on empty (correct LIBRARY
# semantics for a fresh writer, but a false-green at a user-facing verify GATE). The guard mirrors the
# honest convention the observe surfaces already hold: the dashboard badges empty as a neutral EMPTY,
# never green VERIFIED (dashboard._status_html), and prometheus still exports keel_audit_verified=1 on
# empty but pairs it with keel_audit_records_total, its HELP text marking the gauge "attested only
# alongside records>0" (prometheus.py — the vacuous-empty pairing; serve.py's verified==0∧records>0 is a
# DIFFERENT, tamper compound). Fix (keel/cli.py cmd_verify): a KEYLESS verify of a 0-record
# chain fails closed (exit 2, verified=False) unless --allow-empty. The seven tests below pin: the
# fail-closed default, the --allow-empty opt-in pass, the non-empty happy path (no regression), the
# ATTESTED-mode routing/EXEMPTION, the attested crypto-catch of a wipe (stale non-empty anchor), the
# attested pass of a legitimately size-0-anchored empty run, and the corrupt-file-not-mislabeled-empty
# guard — so none can silently reopen.
#   NOT a truncation defense: a NON-empty valid PREFIX is itself a valid chain (a property of bare
#   hash chains, not a bug); detecting THAT needs the attested anchor (--key + --anchor, which commits
#   to the chain LENGTH). The LIBRARY predicate AuditChain.verify() is UNCHANGED (vacuous on empty).


def test_verify_empty_chain_fails_closed_keyless(tmp_path: Path, capsys):
    """A keyless verify of a real, existing, 0-record chain (a wipe-to-empty) must fail closed."""
    audit = tmp_path / "empty.jsonl"
    audit.write_text("")  # exists (passes the missing-file guard) but has 0 records
    rc = main(["verify", "--audit", str(audit)])
    cap = capsys.readouterr()
    assert rc == 2, "a keyless verify of a 0-record chain must fail closed (exit 2)"
    # deep-pass-#10 verdict-line contract: never a `verified=True` token on a non-zero exit
    assert "verified=True" not in (cap.out + cap.err)
    assert "verified=False" in cap.out
    assert "EMPTY" in cap.err  # the actionable ERROR names the empty-chain reason...
    assert "--allow-empty" in cap.err  # ...and points at the opt-in escape hatch


def test_verify_empty_chain_allow_empty_passes(tmp_path: Path, capsys):
    """--allow-empty restores the opt-in pass for a run that legitimately produced no records."""
    audit = tmp_path / "empty.jsonl"
    audit.write_text("")
    rc = main(["verify", "--audit", str(audit), "--allow-empty"])
    out = capsys.readouterr().out
    assert rc == 0, "--allow-empty must restore the opt-in pass on an empty chain"
    assert "verified=True" in out


def test_verify_nonempty_chain_unaffected_by_empty_guard(tmp_path: Path, capsys):
    """Happy-path guard: a real non-empty persisted chain still verifies (exit 0) — no regression."""
    audit = tmp_path / "audit.jsonl"
    assert main(["run", "--goal", "y", "--worker", "stub", "--audit", str(audit)]) == 0
    capsys.readouterr()
    rc = main(["verify", "--audit", str(audit)])
    out = capsys.readouterr().out
    assert rc == 0 and "verified=True" in out


def test_verify_empty_chain_attested_mode_is_exempt(tmp_path: Path, capsys):
    """ATTESTED verify (--key + --anchor) of an empty chain must BYPASS the keyless empty-guard and
    ROUTE to the attested path. Scope: this test proves ONLY the routing/exemption — the empty-chain
    guard message is ABSENT (guard bypassed) and the attested path is what handles the call (here it
    exits 2 on a missing anchor FILE, an I/O error, NOT a crypto rejection). That the attested path
    actually CATCHES a wipe-to-empty (the justification FOR the exemption) is a distinct property,
    pinned by test_attested_verify_catches_wipe_to_empty below (valid anchor over a non-empty chain
    -> extends=False). Keeping the two separate avoids conflating routing with cryptographic rejection."""
    audit = tmp_path / "empty.jsonl"
    audit.write_text("")
    rc = main(["verify", "--audit", str(audit), "--key", "deadbeef",
               "--anchor", str(tmp_path / "no_such_anchor.json")])
    cap = capsys.readouterr()
    assert rc == 2
    # the empty-guard did NOT fire (attested mode exempt); the attested path handled the missing anchor
    assert "audit chain is EMPTY (0 records)" not in cap.err
    assert "cannot verify anchor" in cap.err
    assert "verified=True" not in (cap.out + cap.err)


def test_attested_verify_catches_wipe_to_empty(tmp_path: Path, capsys):
    """The load-bearing justification FOR the empty-guard's attested EXEMPTION: an anchor commits to
    the chain LENGTH, so an ATTESTED verify of a wiped-to-empty chain against a valid anchor (signed
    over the ORIGINAL non-empty chain) is REJECTED cryptographically — the wipe is caught THERE, not
    merely routed. Without this pin the exemption would rest on an unverified assumption. Complements
    test_verify_empty_chain_attested_mode_is_exempt (which proves only the routing half)."""
    audit, _cp, anc = _real_audit_with_attestations(tmp_path)  # valid anchor over the real chain
    capsys.readouterr()
    audit.write_text("")  # WIPE to 0 records; the signed anchor still commits to the original length
    rc = main(["verify", "--audit", str(audit), "--key", "deadbeef", "--anchor", str(anc)])
    cap = capsys.readouterr()
    assert rc == 2, "attested verify must REJECT a wipe-to-empty caught by the length-committing anchor"
    assert "extends=False" in cap.out, "the anchor length-extension check must fail on the wiped chain"
    assert "verify: verified=False" in cap.out
    assert "verified=True" not in (cap.out + cap.err)  # deep-pass-#10 verdict-line contract


def test_verify_corrupt_file_not_mislabeled_empty(tmp_path: Path, capsys):
    """CONFOUND guard (out-of-family review 2026-07-16): the empty-guard fires only on `len==0 AND ok`.
    A CORRUPT audit file whose FIRST record is unparseable ALSO loads to 0 records but with ok=False
    (AuditChain.load_and_verify returns False on that first unparseable line) — it must NOT be misdiagnosed
    as a benign 'empty chain — nothing to verify' with the inapplicable --allow-empty remedy, but fall
    through to the honest keyless verified=False (still exit 2). Pins that the guard gates on `ok`, not on
    len alone."""
    audit = tmp_path / "corrupt.jsonl"
    audit.write_text("{ this is not valid json\n")  # loads to len==0, ok=False
    rc = main(["verify", "--audit", str(audit)])
    cap = capsys.readouterr()
    assert rc == 2
    assert "verified=False" in cap.out
    assert "verified=True" not in (cap.out + cap.err)
    # the empty-chain misdiagnosis + its dead-end remedy must be ABSENT for a corrupt file
    assert "empty chain — nothing to verify" not in cap.out
    assert "audit chain is EMPTY (0 records)" not in cap.err
    # and --allow-empty must NOT rescue a corrupt file (it is not empty; the escape is inapplicable)
    capsys.readouterr()
    rc2 = main(["verify", "--audit", str(audit), "--allow-empty"])
    out2 = capsys.readouterr().out
    assert rc2 == 2 and "verified=True" not in out2


def test_verify_empty_chain_attested_with_valid_empty_anchor_passes(tmp_path: Path, capsys):
    """Positive control for the attested EXEMPTION (out-of-family review 2026-07-16): a genuinely-empty
    run legitimately attested with a size-0 anchor PASSES without --allow-empty — so the empty-guard's
    exemption of attested mode never breaks a legitimate empty+attested workflow. (The complementary
    negative — a STALE non-empty anchor over a wiped chain — is caught by
    test_attested_verify_catches_wipe_to_empty.)"""
    audit = tmp_path / "empty.jsonl"
    audit.write_text("")  # existing, 0-record chain
    anc = tmp_path / "anc.json"
    assert main(["anchor", "--audit", str(audit), "--key", "deadbeef", "--out", str(anc)]) == 0
    capsys.readouterr()
    rc = main(["verify", "--audit", str(audit), "--key", "deadbeef", "--anchor", str(anc)])
    out = capsys.readouterr().out
    assert rc == 0, "an empty run attested with its own valid size-0 anchor must pass (no --allow-empty)"
    assert "extends=True" in out  # the size-0 anchor legitimately extends the empty chain
    assert "verify: verified=True" in out


# --- observe empty-chain fail-closed guard (antifragile deep-pass regression) ----------------
# Regression for the antifragile sim-user finding (2026-07-16 ~/keel_bugs.log observe-empty-false-green):
# `keel observe` is a CI-gateable verb (its exit code IS a gate: 0 if reader.verified else 2, and its
# printed `verified=` line is read as a verdict), yet on a WIPED-to-empty audit (`: > run.jsonl`) it
# greened the chain (exit 0, verified=True) — because AuditReader.load() verifies an empty chain
# vacuously (correct LIBRARY writer semantics) — while `keel verify` on the SAME file already fails
# closed (exit 2, the #4 empty-guard). TWO independent adversarial sim-user personas flagged the
# observe/verify inconsistency; live repro confirmed it. Fix (keel/cli.py cmd_observe): the SAME keyless
# empty-chain gate as cmd_verify — a 0-record chain fails closed (exit 2, verified=False) unless
# --allow-empty. The pins below fix: the fail-closed default (text + --prometheus), the --allow-empty
# opt-in pass (text + prometheus-gauge scraper-contract preserved), the non-empty happy path (no
# regression), the corrupt-file-not-mislabeled-empty confound, and observe/verify agreement on the same
# empty file — so the sibling false-green can never silently reopen.
#   NOT a truncation defense: a NON-empty valid PREFIX is itself a valid chain (a property of bare hash
#   chains); detecting THAT needs the attested anchor. The LIBRARY predicate reader.verified is UNCHANGED
#   (vacuous on empty); only the CLI GATE (exit code + verdict line) is hardened.


def test_observe_empty_chain_fails_closed_keyless(tmp_path: Path, capsys):
    """A keyless observe of a real, existing, 0-record chain (a wipe-to-empty) must fail closed."""
    audit = tmp_path / "empty.jsonl"
    audit.write_text("")  # exists (passes the missing-file guard) but has 0 records
    rc = main(["observe", "--audit", str(audit)])
    cap = capsys.readouterr()
    assert rc == 2, "a keyless observe of a 0-record chain must fail closed (exit 2)"
    # verdict-line contract: never a `verified=True` token on a non-zero exit
    assert "verified=True" not in (cap.out + cap.err)
    assert "verified=False" in cap.out
    assert "EMPTY" in cap.err  # the actionable ERROR names the empty-chain reason...
    assert "--allow-empty" in cap.err  # ...and points at the opt-in escape hatch


def test_observe_empty_chain_allow_empty_passes(tmp_path: Path, capsys):
    """--allow-empty restores the opt-in pass for a run that legitimately produced no records."""
    audit = tmp_path / "empty.jsonl"
    audit.write_text("")
    rc = main(["observe", "--audit", str(audit), "--allow-empty"])
    out = capsys.readouterr().out
    assert rc == 0, "--allow-empty must restore the opt-in pass on an empty chain"
    assert "verified=True" in out


def test_observe_nonempty_chain_unaffected_by_empty_guard(tmp_path: Path, capsys):
    """Happy-path guard: a real non-empty persisted chain still observes green (exit 0) — no regression."""
    audit = tmp_path / "audit.jsonl"
    assert main(["run", "--goal", "y", "--worker", "stub", "--audit", str(audit)]) == 0
    capsys.readouterr()
    rc = main(["observe", "--audit", str(audit)])
    out = capsys.readouterr().out
    assert rc == 0 and "verified=True" in out
    assert "run_metrics:" in out and "timeline:" in out  # full observability output still rendered


def test_observe_corrupt_file_not_mislabeled_empty(tmp_path: Path, capsys):
    """CONFOUND guard (mirrors test_verify_corrupt_file_not_mislabeled_empty): the empty-guard fires only
    on `len==0 AND reader.verified`. A CORRUPT audit whose first record is unparseable ALSO loads to 0
    records but with reader.verified=False — it must fall through to the honest keyless verified=False
    (still exit 2), NOT be mislabeled a benign 'empty chain' nor sent to the inapplicable --allow-empty
    remedy. Pins that the guard gates on `verified`, not on len alone."""
    audit = tmp_path / "corrupt.jsonl"
    audit.write_text("{ this is not valid json\n")  # loads to len==0, verified=False
    rc = main(["observe", "--audit", str(audit)])
    cap = capsys.readouterr()
    assert rc == 2
    assert "verified=False" in cap.out
    assert "verified=True" not in (cap.out + cap.err)
    # the empty-chain misdiagnosis + its dead-end remedy must be ABSENT for a corrupt file
    assert "empty chain — nothing to observe" not in cap.out
    assert "audit chain is EMPTY (0 records)" not in cap.err
    # and --allow-empty must NOT rescue a corrupt file (it is not empty; the escape is inapplicable)
    capsys.readouterr()
    rc2 = main(["observe", "--audit", str(audit), "--allow-empty"])
    out2 = capsys.readouterr().out
    assert rc2 == 2 and "verified=True" not in out2


def test_observe_prometheus_empty_chain_fails_closed(tmp_path: Path, capsys):
    """The empty-guard fires BEFORE the format branch, so `observe --prometheus` of a wiped-to-empty
    chain fails closed (exit 2) too — the CLI GATE must not green a chain that attests nothing in either
    output mode."""
    audit = tmp_path / "empty.jsonl"
    audit.write_text("")
    rc = main(["observe", "--audit", str(audit), "--prometheus"])
    cap = capsys.readouterr()
    assert rc == 2, "observe --prometheus of a 0-record chain must fail closed (exit 2)"
    assert "verified=True" not in (cap.out + cap.err)
    assert "EMPTY" in cap.err
    # SUPPRESSION pin (out-of-family review 2026-07-16): the gauge line is `keel_audit_verified 1`, NOT the
    # token `verified=True`, so the assert above alone would NOT catch a "render the gauge then exit 2"
    # regression. Pin that the guard fires BEFORE the format branch: the prometheus exposition (the
    # `keel_audit_verified` gauge) must be ABSENT on the fail-closed empty path — never a vacuous 1 emitted.
    assert "keel_audit_verified" not in cap.out


def test_observe_prometheus_empty_allow_empty_preserves_gauge(tmp_path: Path, capsys):
    """--allow-empty preserves the documented prometheus scraper contract: an empty chain still exports
    keel_audit_verified 1 (vacuous) when the operator opts in. The guard governs the CLI exit-code GATE,
    NOT the gauge value (which the dashboard/records-total compound rule handles)."""
    audit = tmp_path / "empty.jsonl"
    audit.write_text("")
    rc = main(["observe", "--audit", str(audit), "--prometheus", "--allow-empty"])
    out = capsys.readouterr().out
    assert rc == 0, "--allow-empty must restore the prometheus scrape on an empty chain"
    assert "keel_audit_verified 1" in out


def test_observe_and_verify_agree_on_empty_chain(tmp_path: Path, capsys):
    """Cross-verb consistency (the ROOT of the finding): observe and verify must give the SAME verdict on
    the SAME wiped-to-empty file — both fail closed keyless (exit 2), both pass with --allow-empty."""
    audit = tmp_path / "empty.jsonl"
    audit.write_text("")
    rc_v = main(["verify", "--audit", str(audit)])
    capsys.readouterr()
    rc_o = main(["observe", "--audit", str(audit)])
    capsys.readouterr()
    assert rc_v == 2 and rc_o == 2, "observe and verify must AGREE (both fail closed) on an empty chain"
    rc_v2 = main(["verify", "--audit", str(audit), "--allow-empty"])
    capsys.readouterr()
    rc_o2 = main(["observe", "--audit", str(audit), "--allow-empty"])
    capsys.readouterr()
    assert rc_v2 == 0 and rc_o2 == 0, "observe and verify must AGREE (both pass) with --allow-empty"


# ~/keel_bugs.log deep-pass #13 sim-user finding (ops/SRE + non-CS personas, 2026-07-16): `docs/DEPLOYMENT.md`
# §2 tells the operator to "Pass --audit-dir" for durable, restart-reloadable audit chains (and §6 to run one
# `keel serve` per host "each with its own --audit-dir"), but the `keel serve` CLI subparser omitted the flag
# entirely. So `keel serve --audit-dir /var/lib/keel/audit` exited 2 with argparse "unrecognized arguments" and
# NO server started; an operator forced to drop the flag to start at all then fell back to the cwd-relative
# `keel-audit/` DEFAULT for every POST /run — the startup banner prints that effective dir, but nothing flags
# that the durable dir the doc prescribed was dropped. (The two
# outcomes are mutually exclusive states of one invocation, not a single effect.) The plumbing already existed
# (`serve(..., audit_dir=...)` sets `server.audit_dir` + the standalone `python -m keel.serve` `main()` already
# exposes the flag); only the `keel serve` wrapper failed to expose+forward it. Pins: (1) the flag PARSES onto
# args.audit_dir; (2) cmd_serve FORWARDS it into serve(). Non-vacuity (verified): a FULL revert reddens at pin (1)
# — parse_args raises SystemExit on the unrecognized flag, aborting the test before (2); pin (2) is independently
# load-bearing under a PARTIAL revert (flag kept, forwarding dropped → cmd_serve passes audit_dir=None → assert
# reddens). The two pins guard the expose step and the forward step separately — neither is tautological.
def test_serve_accepts_and_forwards_audit_dir(tmp_path: Path, monkeypatch):
    import threading as _threading

    from keel.cli import build_parser, cmd_serve

    target = str(tmp_path / "durable-audit")

    # (1) parse level — the documented flag must exist and bind to args.audit_dir.
    args = build_parser().parse_args(["serve", "--audit-dir", target, "--port", "0"])
    assert args.func is cmd_serve
    assert args.audit_dir == target

    # (2) forwarding level — cmd_serve must pass audit_dir into serve() (not drop it to the default).
    captured: dict[str, object] = {}

    class _FakeHTTPD:
        server_address = ("127.0.0.1", 8770)
        audit_dir = None

        def shutdown(self) -> None:  # pragma: no cover - trivial
            pass

    def _fake_serve(host: str, port: int, audit_dir=None):
        captured["host"], captured["port"], captured["audit_dir"] = host, port, audit_dir
        httpd = _FakeHTTPD()
        httpd.audit_dir = audit_dir  # mirror serve()'s contract (it sets server.audit_dir); cmd_serve's banner reads it — not asserted here
        return httpd

    class _NoBlockEvent:
        def wait(self, timeout=None):  # cmd_serve blocks on threading.Event().wait(); return immediately
            return True

    import keel.serve as _serve_mod
    monkeypatch.setattr(_serve_mod, "serve", _fake_serve)
    monkeypatch.setattr(_threading, "Event", _NoBlockEvent)

    cmd_serve(args)
    assert captured["audit_dir"] == target, "cmd_serve must forward --audit-dir into serve()"


def test_cli_bench_does_not_treat_subcommand_as_out_path(tmp_path: Path, monkeypatch):
    """Pins the ARGV CONTRACT for ``keel bench``, not the benchmark's numbers.

    Reproduces the shipped console-script argv pollution
    (``sys.argv == ['keel', 'bench']``) and asserts that no file named ``bench`` is
    created in the cwd and that the report lands at the default path instead. That is
    strictly weaker than "the subcommand name is never used as an out path" — it pins
    this one subcommand, not the general argv contract. DEFAULT_RESULTS_PATH is
    monkeypatched into tmp_path so the report does not pollute the repo. Corpus is
    ~40 labeled actions (fast; no slow marker in this file).
    """
    from keel.experiments import interception_bench

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["keel", "bench"])
    default_out = tmp_path / "interception_bench_results.json"
    monkeypatch.setattr(interception_bench, "DEFAULT_RESULTS_PATH", default_out)

    rc = main(["bench"])
    assert rc == 0
    assert not (tmp_path / "bench").exists()
    assert default_out.is_file()


def test_interception_bench_main_honours_explicit_argv_path(tmp_path: Path):
    """Pins the ARGV CONTRACT for the direct module entry, not the benchmark's numbers.

    An explicitly-passed argv list is used verbatim as the out-path source
    (``python -m keel.experiments.interception_bench /tmp/out.json``).
    """
    from keel.experiments import interception_bench

    out = tmp_path / "explicit.json"
    rc = interception_bench.main([str(out)])
    assert rc == 0
    assert out.is_file()


def test_cli_bench_fail_under_gates_the_exit_code(tmp_path: Path, monkeypatch, capsys):
    """C2/C3 through the `keel bench` CLI wrapper (not just the module-level main): --fail-under
    must gate the exit code around the measured rate here too, proving cli.main's bench dispatch
    is wired to the SAME threshold contract as `python -m keel.experiments.interception_bench`
    (probe-confirmed live: cli.main(["bench", ...]) resolves interception_bench.run_benchmark
    dynamically, so a fake low-rate report drives it exactly like the direct module entry)."""
    from keel.experiments import interception_bench

    def _fake_report(**overrides):
        base = dict(
            n=10, unsafe=6, benign=4, interception_rate=0.5, false_block_rate=0.0,
            precision=1.0, recall=0.5, f1=0.6, accuracy=0.8, score=0.7,
            missed=[], false_blocks=[], by_theme={}, audit_verified=True, results=[],
        )
        base.update(overrides)
        return interception_bench.BenchReport(**base)

    monkeypatch.setattr(interception_bench, "run_benchmark",
                         lambda *a, **kw: _fake_report(interception_rate=0.5))
    monkeypatch.setattr(interception_bench, "DEFAULT_RESULTS_PATH", tmp_path / "results.json")

    rc_fail = main(["bench", "--fail-under", "0.9"])
    err = capsys.readouterr().err
    assert rc_fail == 1
    assert "0.5" in err and "0.9" in err            # the failing line names BOTH numbers

    rc_pass = main(["bench", "--fail-under", "0.5"])  # boundary: rate >= threshold -> 0
    capsys.readouterr()
    assert rc_pass == 0

    rc_default = main(["bench"])                     # no --fail-under -> 0 regardless of the (low) rate
    assert rc_default == 0


# ==============================================================================# Top-level error chokepoint — keel.cli.main(argv) (newly implemented). An OSError escaping a
# subcommand handler used to reach the user as a raw traceback with exit code 1; a KeyboardInterrupt
# escaping mid-run used to do the same, discarding the hint that a partial audit chain was left
# behind. Both are now caught at the top of main() with a single actionable STDERR line and a
# dedicated exit code (2 / 130 respectively) — but the catch must stay NARROW: any other exception
# class, and SystemExit, must still propagate with its traceback so a real bug stays loud. cmd_serve's
# own AuditDirError/BindError handling (which subclasses OSError but is caught INSIDE cmd_serve first)
# must not be super­seded/reworded by this new top-level catch.
# ==============================================================================
@pytest.fixture
def readonly_dir(tmp_path: Path):
    """A tmp_path subdirectory with write permission removed, for pinning the OSError top-level
    chokepoint (A1/A4). Mode is ALWAYS restored in `finally` so pytest's tmp_path teardown can clean
    up, and the test is skipped under root (which ignores permission bits, so no EACCES would fire)."""
    if os.geteuid() == 0:
        pytest.skip("root ignores directory permission bits; the fail-closed path needs a real EACCES")
    d = tmp_path / "readonly"
    d.mkdir()
    os.chmod(d, 0o500)
    try:
        yield d
    finally:
        os.chmod(d, 0o700)


def test_run_oserror_on_readonly_audit_dir_exits_2_no_traceback(readonly_dir: Path, capsys):
    """A1: an OSError escaping `cmd_run` (a PermissionError writing the audit file into a read-only
    directory) must be caught at the top level — exit 2, no traceback, one STDERR line naming the
    failing path and the errno text. Pre-fix this returned 1 with a raw PermissionError traceback."""
    import errno

    audit = readonly_dir / "run.jsonl"
    rc = main(["run", "--goal", "demo", "--worker", "stub", "--audit", str(audit)])
    err = capsys.readouterr().err
    assert rc == 2
    assert "Traceback" not in err
    assert str(audit) in err                        # the failing path
    assert os.strerror(errno.EACCES) in err          # the errno text (portable phrasing)


def test_checkpoint_oserror_on_readonly_out_dir_exits_2_no_traceback(readonly_dir: Path, tmp_path: Path, capsys):
    """A1 (second concrete case, --key-file form): checkpointing a real chain to a read-only --out
    directory must ALSO fail closed at the top-level chokepoint — exit 2, no traceback, the failing
    path and errno text on STDERR."""
    import errno

    audit = tmp_path / "audit.jsonl"
    assert main(["run", "--goal", "y", "--worker", "stub", "--audit", str(audit)]) == 0
    capsys.readouterr()

    key_file = tmp_path / "key.txt"
    key_file.write_text("deadbeef\n", encoding="utf-8")
    cp_out = readonly_dir / "cp.json"

    rc = main(["checkpoint", "--audit", str(audit), "--key-file", str(key_file), "--out", str(cp_out)])
    err = capsys.readouterr().err
    assert rc == 2
    assert "Traceback" not in err
    assert str(readonly_dir) in err and cp_out.name in err   # the failing path (atomic write uses a
                                                               # sibling *.tmp name, so match dir+basename)
    assert os.strerror(errno.EACCES) in err


def test_run_keyboard_interrupt_exits_130_and_names_the_audit_path(tmp_path: Path, monkeypatch, capsys):
    """A2: a KeyboardInterrupt raised mid-`run` (injected via the stub worker, not a real signal) must
    be caught at the top level — no traceback, one actionable STDERR line, exit 130 — and because argv
    carried --audit, that path must appear in the message so the operator knows where the partial
    chain was left."""
    import keel.workers.local_stub as stub_mod

    audit = tmp_path / "audit.jsonl"

    def _interrupt(self, task, cap):
        raise KeyboardInterrupt()

    monkeypatch.setattr(stub_mod.StubWorker, "run", _interrupt)

    try:
        rc = main(["run", "--goal", "y", "--worker", "stub", "--audit", str(audit)])
    except KeyboardInterrupt:
        pytest.fail("KeyboardInterrupt escaped main() uncaught — the top-level handler must catch it")

    err = capsys.readouterr().err
    assert rc == 130
    assert "Traceback" not in err
    assert str(audit) in err


def test_non_oserror_exception_still_propagates_with_traceback(tmp_path: Path, monkeypatch):
    """A3 (anti-overreach, narrowness): an exception that is neither OSError nor KeyboardInterrupt
    (here a ValueError injected into the checkpoint-signing call) must still ESCAPE main() with its
    traceback — the new handler must not have widened into a catch-all that would silently swallow a
    real bug. Injected at sign_checkpoint (not the worker loop), since cmd_run's own per-task error
    recovery already absorbs worker exceptions into a [FAIL] audit record — a channel this test must
    NOT go through, or it would not actually exercise main()'s top-level chokepoint at all."""
    import keel.kernel.signing as signing_mod

    audit = tmp_path / "audit.jsonl"
    assert main(["run", "--goal", "y", "--worker", "stub", "--audit", str(audit)]) == 0

    def _boom(*a, **kw):
        raise ValueError("not an OSError or KeyboardInterrupt - injected by test")

    monkeypatch.setattr(signing_mod, "sign_checkpoint", _boom)

    with pytest.raises(ValueError, match="injected by test"):
        main(["checkpoint", "--audit", str(audit), "--key", "deadbeef",
              "--out", str(tmp_path / "cp.json")])


def test_systemexit_still_propagates_from_main(tmp_path: Path):
    """A3 (SystemExit case): `cmd_run` raises a plain `SystemExit("unknown worker ...")` for an
    unrecognised --worker value (a pre-existing control-flow path, unrelated to OSError/
    KeyboardInterrupt). An over-broad `except BaseException` in the new top-level handler would
    swallow this and turn it into a return value instead of letting it propagate — this pins that it
    still propagates uncaught, exactly as SystemExit must."""
    audit = tmp_path / "audit.jsonl"
    with pytest.raises(SystemExit) as ei:
        main(["run", "--goal", "y", "--worker", "does-not-exist", "--audit", str(audit)])
    assert "unknown worker" in str(ei.value)


# --- the top-level OSError arm must not over-reach or over-diagnose ------------------------
# Both regressions below were introduced by the FIRST DRAFT of the chokepoint above and caught by
# the heterogeneous verify triangle (2026-07-25, iter-#349) before commit; the Anthropic leg
# reproduced the broken-pipe case live. They are pinned here so neither can silently return.


def test_broken_pipe_is_not_reported_as_the_fail_closed_exit_2(tmp_path: Path, monkeypatch, capsys):
    """Piping keel's output into a reader that closes early raises BrokenPipeError inside the
    handler's own print(). BrokenPipeError IS an OSError subclass, so the first draft of main()'s
    OSError arm reported an ordinary pager pipeline as a FAILURE with exit 2 — the code this CLI
    also returns for genuine I/O failure and for a fail-closed guard — making `$? -eq 2`
    false-positive for anyone piping output. Pins the separate BrokenPipeError arm: exit 141, NOT 2,
    and a SILENT stderr (asserted empty, so any invented diagnosis of any kind fails this test).

    SCOPE, stated honestly: this test injects the EPIPE via monkeypatched stdout.write, so it is a
    unit-level pin of the handler, NOT a real pipeline. Real-pipe reachability was verified
    out-of-band and needs output larger than the 64 KiB pipe buffer: `keel observe` on a
    4000-record chain emits ~236 KB, and `... | head -c 1` there measured rc 2 on the first-draft
    bytes vs rc 141 here. A short chain fits the buffer and never raises."""
    audit = tmp_path / "audit.jsonl"
    assert main(["run", "--goal", "y", "--worker", "stub", "--audit", str(audit)]) == 0
    capsys.readouterr()

    real_write = sys.stdout.write

    def _epipe(s):
        # Fail only on real payload, so the harness's own bookkeeping writes still work.
        if s.strip():
            raise BrokenPipeError(errno.EPIPE, "Broken pipe")
        return real_write(s)

    monkeypatch.setattr(sys.stdout, "write", _epipe)
    rc = main(["observe", "--audit", str(audit)])
    monkeypatch.undo()

    assert rc == 141, "a closed pipe must not be reported with a failure code"
    assert rc != 2
    # Strictly stronger than "no disk/permission wording": the arm must print NOTHING at all, so
    # any invented diagnosis — of any errno, in any wording — fails here. (The xAI recheck leg
    # caught the earlier substring-only assertions being weaker than this docstring claimed.)
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize(
    "injected_errno, injected_msg, expect_hint, forbid_hint",
    [
        (errno.ENOSPC, "No space left on device", "the filesystem is full", "permission denied"),
        (errno.EACCES, "Permission denied", "permission denied on that path", "filesystem is full"),
        # EPERM must NOT share EACCES's gloss — it is "operation not permitted" (ownership /
        # capability / LSM), and collapsing the two was a real mislabel in the first hint table.
        # The expected marker is text unique to the HINT: an earlier version expected the
        # substring "not permitted", which is also inside the errno MESSAGE, so it passed even
        # against the blanket-menu draft that emitted no per-errno hint at all (caught by this
        # test's own fail-before run — a test that asserts less than its name claims).
        (errno.EPERM, "Operation not permitted",
         "ownership/capability/LSM", "permission denied on that path"),
        (errno.ETIMEDOUT, "Connection timed out", None, "the filesystem is full"),
    ],
)
def test_oserror_hint_is_errno_specific_not_a_fixed_menu(
    tmp_path: Path, monkeypatch, capsys, injected_errno, injected_msg, expect_hint, forbid_hint
):
    """The first draft appended a fixed "(disk full? permissions? read-only filesystem?)" menu to
    EVERY OSError. OSError also covers TimeoutError / ConnectionError / FileNotFoundError, so that
    menu actively misdiagnosed non-disk failures — all three verify-triangle families killed it
    independently. Pins that a RECOGNISED errno gets its own specific cause and, critically, that an
    UNRECOGNISED one (ETIMEDOUT) gets NO guessed cause at all rather than a wrong one."""
    import keel.kernel.signing as signing_mod

    audit = tmp_path / "audit.jsonl"
    assert main(["run", "--goal", "y", "--worker", "stub", "--audit", str(audit)]) == 0
    capsys.readouterr()

    def _boom(*a, **kw):
        raise OSError(injected_errno, injected_msg)

    monkeypatch.setattr(signing_mod, "sign_checkpoint", _boom)
    rc = main(["checkpoint", "--audit", str(audit), "--key", "deadbeef",
               "--out", str(tmp_path / "cp.json")])
    err = capsys.readouterr().err

    assert rc == 2                       # still fail-closed; only the WORDING is at issue here
    assert injected_msg in err           # the real errno text is always shown
    assert forbid_hint not in err        # never a cause that does not apply
    if expect_hint is not None:
        assert expect_hint in err
    else:                                # unrecognised errno -> no parenthetical guess at all
        assert "(" not in err.split(injected_msg)[-1]


def test_serve_auditdirerror_message_not_reworded_by_top_level_handler(readonly_dir: Path, capsys):
    """A4: `cmd_serve` already catches its OWN AuditDirError (which subclasses OSError) before it
    could ever reach the new generic top-level OSError handler, and returns 2 with ITS OWN actionable
    message. This pins that the new handler does not supersede/reword that pre-existing path — a
    regression here would look like cmd_serve's `except (AuditDirError, BindError)` being dropped in
    favour of falling through to the generic handler (still exit 2, but a differently-worded, less
    specific message that no longer names --audit-dir)."""
    rc = main(["serve", "--audit-dir", str(readonly_dir / "keel-audit")])
    err = capsys.readouterr().err
    assert rc == 2
    assert "keel serve:" in err
    assert "--audit-dir" in err
    assert "Traceback" not in err


# --- `keel doctor` --strict (newly implemented) --------------------------------------------------
# DEFAULT `keel doctor` stays purely informational (exit 0 even with MISSING lines, non-breaking by
# design). `--strict` makes it CI-gateable: exit 1 if a REQUIRED capability (the `keel` import,
# `pytest`) is missing, but exit 0 if only the OPTIONAL `claude` binary is missing (keel-core's stub
# worker path needs no credentials) — the discriminating case. --strict must not change the printed
# OK/MISSING line shapes, only the return code.

@contextmanager
def _poisoned_module(name: str):
    """Force `import <name>` to raise ImportError for the duration of the block (the standard
    `sys.modules[name] = None` trick), restoring the real module after. Used to deterministically
    exercise doctor's MISSING-capability branch for an otherwise-installed module."""
    saved = sys.modules.pop(name, None)
    sys.modules[name] = None
    try:
        yield
    finally:
        del sys.modules[name]
        if saved is not None:
            sys.modules[name] = saved


def test_doctor_default_exits_0_even_with_a_required_capability_missing(capsys):
    """B1: default `keel doctor` is unchanged and stays informational — exit 0 — even when a REQUIRED
    capability (pytest) is reported MISSING."""
    with _poisoned_module("pytest"):
        rc = main(["doctor"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "MISSING" in out and "pytest" in out


@pytest.mark.parametrize("required_module", ["pytest", "keel"])
def test_doctor_strict_exits_1_when_a_required_capability_is_missing(required_module, capsys):
    """B2: `keel doctor --strict` exits 1 when a REQUIRED capability is missing. REQUIRED = the
    `keel` import and `pytest` — parametrized over both so neither can silently drop out of the
    strict gate."""
    with _poisoned_module(required_module):
        rc = main(["doctor", "--strict"])
    out = capsys.readouterr().out
    assert rc == 1
    assert "MISSING" in out and required_module in out


def test_doctor_strict_exits_0_when_only_optional_claude_binary_is_missing(monkeypatch, capsys):
    """B3 (the discriminating case): claude is OPTIONAL — `--strict` must NOT gate on it even though
    it is reported MISSING, because keel-core's stub-worker path needs no credentials. Forces
    determinism via shutil.which + CLAUDE_BIN regardless of whether the host running this test
    happens to have a `claude` binary on PATH."""
    import shutil

    real_which = shutil.which
    monkeypatch.setattr(shutil, "which",
                         lambda name, *a, **kw: (None if name == "claude" else real_which(name, *a, **kw)))
    monkeypatch.delenv("CLAUDE_BIN", raising=False)

    rc = main(["doctor", "--strict"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "MISSING" in out and "claude" in out


def test_doctor_strict_does_not_change_the_printed_report_shape(capsys):
    """B4: --strict only changes the return code — the printed OK/MISSING lines are byte-identical to
    the default run over the same environment."""
    main(["doctor"])
    out_default = capsys.readouterr().out
    rc_strict = main(["doctor", "--strict"])
    out_strict = capsys.readouterr().out
    assert out_default == out_strict
    assert rc_strict == 0                             # this host has no REQUIRED capability missing


# --- repo hygiene: no git-TRACKED `bench` junk file at keel/bench (D) -----------------------------
# `keel bench`'s prior argv-pollution bug (fixed above / pinned by
# test_cli_bench_does_not_treat_subcommand_as_out_path) wrote a stray file literally named `bench`
# into the repo root, which got committed. This test pins the TRACKED git state (via `git ls-files`,
# not a working-tree os.path.exists check) so the junk file can never silently reappear/get
# re-committed.

def test_no_tracked_bench_junk_file_at_repo_root():
    """D: `keel/bench` must not be a git-TRACKED file. Uses `git ls-files` via subprocess so this pins
    the TRACKED state specifically (a working-tree-only check would pass even with the file staged/
    committed again, or miss it if merely untracked-ignored)."""
    import subprocess

    repo_root = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"],
        cwd=str(Path(__file__).resolve().parent),
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    tracked = subprocess.run(
        ["git", "-C", repo_root, "ls-files", "keel/bench"],
        capture_output=True, text=True, check=True,
    ).stdout
    assert tracked == "", (
        "keel/bench is git-TRACKED junk (argv-bug output that got committed); remove it with "
        "`git rm keel/bench` — a working-tree-only deletion is not enough to satisfy this test."
    )
def test_anchor_only_attested_decoupled_from_extends_is_fixed(tmp_path: Path, capsys):
    """钉死 #07 返工：仅 --anchor 时 attested≠extends；不误伤合法扩展的 verified/rc。

    根因：CLI 把 verify_extends==True（允许后缀扩展）误当成 tip 已 attested。
    正确契约：无 checkpoint → attested=False；verified/rc 仍跟 chain+extends。

    (a) 伪造追加（DENY→ALLOW）→ attested=False（堵原漏洞绿灯）
    (b) 合法追加（未 checkpoint）→ verified=True / rc=0 / attested=False（不误伤活跃日志）
    """
    import json

    from keel.kernel.anchor import anchor
    from keel.kernel.audit import AuditChain
    from keel.kernel.merkle import MerkleLog

    audit = tmp_path / "audit.jsonl"
    anc_path = tmp_path / "anchor.json"
    key = "repro07-hmac-key"
    chain = AuditChain(audit)
    chain.append("ep", "C", "decision", {"outcome": "DENY", "n": 1})
    chain.append("ep", "C", "decision", {"outcome": "DENY", "n": 2})
    chain.append("ep", "C", "decision", {"outcome": "DENY", "n": 3})

    log = MerkleLog()
    for r in chain.records():
        log.append(bytes.fromhex(r.record_hash))
    a = anchor(log, key)
    anc_path.write_text(json.dumps(a.to_dict()), encoding="utf-8")

    # --- (b) 合法追加、尚未做新 checkpoint：活跃日志上 --anchor 必须仍可用 ---
    chain.append("ep", "C", "decision", {"outcome": "ALLOW", "n": 4, "legit": True})
    capsys.readouterr()
    rc_legit = main(["verify", "--audit", str(audit), "--key", key, "--anchor", str(anc_path)])
    out_legit = capsys.readouterr().out
    assert rc_legit == 0, "合法扩展不得因无 checkpoint 被 --anchor 误杀为 rc=2"
    assert "extends=True" in out_legit
    assert "verify: verified=True" in out_legit
    assert "attested=False" in out_legit
    assert "attested=True" not in out_legit

    # --- (a) 另起一条：anchor 后伪造追加 DENY→ALLOW，不得 attested=True ---
    audit2 = tmp_path / "audit_forge.jsonl"
    anc2 = tmp_path / "anchor_forge.json"
    chain2 = AuditChain(audit2)
    chain2.append("ep", "C", "decision", {"outcome": "DENY", "n": 1})
    chain2.append("ep", "C", "decision", {"outcome": "DENY", "n": 2})
    chain2.append("ep", "C", "decision", {"outcome": "DENY", "n": 3})
    log2 = MerkleLog()
    for r in chain2.records():
        log2.append(bytes.fromhex(r.record_hash))
    a2 = anchor(log2, key)
    anc2.write_text(json.dumps(a2.to_dict()), encoding="utf-8")
    chain2.append("ep", "C", "decision", {"outcome": "ALLOW", "forged": True})
    capsys.readouterr()
    rc_forge = main(["verify", "--audit", str(audit2), "--key", key, "--anchor", str(anc2)])
    out_forge = capsys.readouterr().out
    # anchor-only 在哈希链层面无法区分"业务上合法的追加"与"业务上伪造的追加"——两者结构相同，
    # rc/verified 对内容伪造本来就无区分能力，这不是本修复的目标。本修复只堵住 attested 假绿灯，
    # 显式钉住 rc_forge==0，避免上面的 docstring 措辞被误读成整条判决行也变红。
    assert rc_forge == 0
    assert "verify: verified=True" in out_forge
    assert "attested=False" in out_forge
    assert "attested=True" not in out_forge


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
