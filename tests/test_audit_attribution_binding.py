"""Pins that a spend-path audit record is attributed to the episode the AUTHORITY committed, not to
the episode a caller-supplied token object reports.

Measurement that motivated the fix: ``research_kb/probes/d230_audit_attribution_and_quota_threshold.py``
(Part B, run at the pre-fix revision) — an ordinary ``dataclasses.replace(tok, episode_id=...)`` copy
carrying a real ``token_id`` and a real signature produced a SUCCESSFUL spend, quota really deducted,
recorded under an attacker-chosen episode; the string overload attributed every honest spend to ``""``;
and a self-mutated token filed its own ``signature_invalid`` TCB alarm in the attacker's episode. Part C
of the same probe holds the two constructions that three model families raised against the FIRST draft
of this fix (an empty-episode mint and a never-issued phantom token_id), which that draft reopened.

WHY THIS MATTERS OPERATIONALLY, grounded rather than asserted: ``episode_id`` is the partition key of
five shipped read surfaces — ``keel/observe/episode_filter.py`` (``by_episode``), ``observe/reader.py``,
``observe/metrics.py``, ``observe/episode_summary.py`` and ``observe/replay.py``.

HOW MUCH OF THIS FILE ACTUALLY DISCRIMINATES, measured by running it against the pre-fix revision:
**12 failed / 1 passed**, and the failures are FOUR different kinds of evidence, not one. The split is
quoted from the printed per-test failure lines, because a first draft of this paragraph asserted a
"nine behavioural" split that a verify leg showed was wrong:
  * **7** fail on a wrong RECORDED episode — the closure pins (``'ep-ATTACKER-CHOSEN' != 'ep-HONEST'``
    x2, ``'' != 'ep-HONEST'``, ``'ep-VICTIM' != ''`` x2, ``'ep-HONEST' != ''``, and the scoped-kernel
    one).
  * **3** fail with ``AttributeError`` because the accessor/helper did not exist yet
    (``test_a_hostile_authority_degrades_to_unattributed_and_never_raises``,
    ``test_post_revoke_denial_is_still_attributable``,
    ``test_attribution_episode_distinguishes_unknown_from_empty``). These pin the NEW code's own
    contracts and prove nothing about the old defect, so they are labelled, not counted as closures.
  * **1** fails by PROPAGATING ``RuntimeError: hostile episode_id`` out of the scheduler's refusal
    path (``test_scoped_kernel_refusal_never_raises_on_a_hostile_episode_field``). Worth separating,
    because it is the most severe pre-fix behaviour in this file and not an attribution bug at all: a
    refusal path that RAISES writes no record, so the refusal itself became invisible.
  * **1** fails on the AST tripwire (``found 1 such read(s)``).
The ONE that passes pre-fix is ``test_foreign_authority_without_the_accessor_keeps_the_old_caller_
read``, which pins a deliberate limit and is expected to pass at both revisions. A blanket "every test
here fails pre-fix" would have been false.

WHAT THIS FILE DOES **NOT** CLAIM.
* Chain integrity is not a compensating control: a forged-attribution record is chain-LEGAL and
  ``audit.verify()`` returns True over it (measured, d230 B4). Nothing here changes that.
* The forgery was never an AUTHORIZATION bypass. The authority always re-looked-up its own object, so
  the allow/deny verdict was correct pre-fix; what was forgeable is the record's provenance.
* Recoverability differs by case, and the difference is the reason ``test_phantom_*`` exists. For a
  REAL issued token the truth was already recoverable by joining the chain on ``token_id`` against the
  honest ``token_issued`` record — so "the operator cannot see it" would be an overclaim. For a
  NEVER-ISSUED ``token_id`` there is no ``token_issued`` row to join against, so that mis-attribution
  was not recoverable from the chain at all.
* ``test_foreign_authority_*`` pins a DELIBERATE, ACCEPTED LIMIT, not a desired property: an authority
  exposing no ``attribution_episode`` at all still gets the old caller-object read. Do not "fix" that
  test by tightening the source without re-reading ``Kernel._attribution_episode``'s docstring, which
  states why substituting ``""`` there was considered and rejected.
* The AST pin's scope is stated at its own test.

Every test is deterministic and needs no network, sleep, or filesystem.
"""

from __future__ import annotations

import ast
import dataclasses
import inspect

from keel.kernel.kernel import Kernel
from keel.kernel.tokens import TokenAuthority
from keel.kernel.types import ExecutionContext, ExecutionToken, ScopeKind

FORGED = "ep-ATTACKER-CHOSEN"


def _mint(k: Kernel, *, ep: str = "ep-HONEST", quota: int = 5, scope: str = "src/**"):
    ctx = ExecutionContext(ep, "w", scope, risk_snapshot=0.1)
    tok = k.authorize(ctx, quota=quota)
    assert tok is not None, "mint failed — test setup is wrong, not a finding"
    assert tok.episode_id == ep
    return tok


def _spend_records(k: Kernel, n_before: int):
    return [r for r in k.audit.records()[n_before:]
            if r.action in ("token_quota_consumed", "token_quota_denied")]


# ---------------------------------------------------------------------------------------
# T1-T3 — the three measured pre-fix forgeries
# ---------------------------------------------------------------------------------------

def test_decoy_copy_cannot_choose_the_episode_of_a_successful_spend():
    """A decoy ``ExecutionToken`` with a real token_id + real signature and a forged ``episode_id``
    spends successfully (authorization was never the defect) but is attributed to the COMMITTED
    episode.

    FAILS PRE-FIX: pre-fix ``ep`` came straight off the caller's object, so the record carried
    ``FORGED`` (measured, d230 B1: ``episode_id(s)=['ep-ATTACKER-CHOSEN']``).
    """
    k = Kernel()
    tok = _mint(k)
    before = k.remaining_quota(tok.token_id)
    n = len(k.audit.records())

    decoy = dataclasses.replace(tok, episode_id=FORGED)
    assert type(decoy) is ExecutionToken and decoy.token_id == tok.token_id
    assert decoy.signature == tok.signature

    assert k.consume(decoy, "src/**", amount=1) is True
    assert k.remaining_quota(tok.token_id) == before - 1, "the spend must really have happened"

    recs = _spend_records(k, n)
    assert [r.action for r in recs] == ["token_quota_consumed"]
    assert recs[0].episode_id == "ep-HONEST"
    assert recs[0].episode_id != FORGED
    # the authority's own object was never mutated — the forgery needed no mutation at all
    assert tok.episode_id == "ep-HONEST"


def test_string_overload_is_attributed_to_the_committed_episode_not_empty():
    """The ``token_id``-string overload must attribute to the commitment.

    FAILS PRE-FIX: the ``else ""`` branch attributed every string-path spend to the empty episode
    (measured, d230 B2: ``episode_id(s)=['']``). This half of the change repairs an HONEST-caller
    attribution gap, independent of any attack.
    """
    k = Kernel()
    tok = _mint(k)
    n = len(k.audit.records())
    assert k.consume(tok.token_id, "src/**", amount=1) is True
    recs = _spend_records(k, n)
    assert [r.episode_id for r in recs] == ["ep-HONEST"]


def test_self_mutated_episode_files_its_tamper_alarm_in_the_victims_episode():
    """Mutating the real token's ``episode_id`` breaks the HMAC, so the spend is denied — and the
    ``signature_invalid`` alarm must land under the COMMITTED episode, not the attacker's.

    FAILS PRE-FIX: measured d230 B3 — ``episode_id='ep-ATTACKER-CHOSEN' reason='signature_invalid'``.
    """
    k = Kernel()
    tok = _mint(k)
    n = len(k.audit.records())
    tok.episode_id = FORGED
    assert k.consume(tok, "src/**", amount=1) is False
    recs = _spend_records(k, n)
    assert [r.action for r in recs] == ["token_quota_denied"]
    assert recs[0].payload["reason"] == "signature_invalid"
    assert recs[0].episode_id == "ep-HONEST"


# ---------------------------------------------------------------------------------------
# T4-T5 — the two constructions that killed the FIRST draft of this fix
# ---------------------------------------------------------------------------------------

def test_empty_episode_mint_does_not_let_the_caller_supply_the_episode():
    """A token honestly minted with ``episode_id=""`` must stay attributed ``""``.

    THE MOST IMPORTANT TEST IN THIS FILE. It fails pre-fix, and it ALSO failed against the first
    draft of the fix, which fell back to the caller's object on any FALSY committed value: ``""`` was
    then indistinguishable from "no commitment", so the attacker's value won. All three review
    families constructed this independently; the ``None``-vs-``""`` distinction in
    ``TokenAuthority.attribution_episode``'s return is what closes it. ``issue``/``authorize`` accept
    an empty ``episode_id`` with no validation, so this is reachable, not theoretical.
    """
    k = Kernel()
    tok = _mint(k, ep="")
    assert tok.episode_id == ""
    n = len(k.audit.records())
    decoy = dataclasses.replace(tok, episode_id="ep-VICTIM")
    assert k.consume(decoy, "src/**", amount=1) is True
    recs = _spend_records(k, n)
    assert [r.episode_id for r in recs] == [""], "an empty COMMITMENT must beat a supplied value"


def test_phantom_token_id_cannot_aim_a_denial_at_any_episode():
    """A never-issued ``token_id`` must produce an UNATTRIBUTED denial, not one aimed wherever the
    caller points.

    THE MOST SEVERE CASE, and the one that is not recoverable from the chain: there is no
    ``token_issued`` record for a phantom id, so unlike ``test_decoy_copy_*`` an auditor cannot join
    on ``token_id`` to discover the lie. FAILS PRE-FIX (the caller-object read carried
    ``ep-VICTIM``); it also failed against the first draft, for the same falsy-fallback reason as the
    empty-mint case above.
    """
    k = Kernel()
    n = len(k.audit.records())
    phantom = ExecutionToken(
        token_id="phantom-never-issued", episode_id="ep-VICTIM", agent_id="a",
        scope="src/**", quota=5, ttl_sec=3600, issued_at=0.0, signature="x")
    assert k.consume(phantom, "src/**", amount=1) is False
    recs = _spend_records(k, n)
    assert [r.payload["reason"] for r in recs] == ["token_unknown"]
    assert [r.episode_id for r in recs] == [""]


# ---------------------------------------------------------------------------------------
# T6-T8 — the fallback's documented limit, and the fail-safe shapes
# ---------------------------------------------------------------------------------------

class _AuthorityWithoutAttribution:
    """A duck-typed authority exposing ``consume`` but NO ``attribution_episode`` — the shape a
    genuinely third-party stand-in has, since it never saw a method added after it was written."""

    def consume(self, token_id, scope, amount=1, action="", args_digest="", episode_id=None,
                agent_id=None, kill_check=None, expected_kind=ScopeKind.RESOURCE):
        return True


def test_foreign_authority_without_the_accessor_keeps_the_old_caller_read():
    """PINS AN ACCEPTED LIMIT, NOT A DESIRED PROPERTY (see the module docstring).

    When the authority exposes no ``attribution_episode`` at all there is no commitment to obtain, so
    the kernel keeps the pre-existing caller-object read — which means a foreign authority remains as
    forgeable as it was. Substituting ``""`` here was considered and REJECTED, because it would
    delete honest attribution for every legitimate custom authority in order to harden a case that
    needs BOTH a custom authority AND a hostile caller. A future reader who wants to change this must
    argue with ``Kernel._attribution_episode``'s docstring, not silently retune this assertion.

    PASSES PRE-FIX BY DESIGN: this scenario is exactly the old behaviour, so it does not discriminate
    old from new. It is here as a regression pin on a deliberate trade.
    """
    k = Kernel()
    tok = _mint(k)
    k.tokens = _AuthorityWithoutAttribution()
    n = len(k.audit.records())
    decoy = dataclasses.replace(tok, episode_id=FORGED)
    assert k.consume(decoy, "src/**", amount=1) is True
    assert [r.episode_id for r in _spend_records(k, n)] == [FORGED]


class _RaisingAttributionAuthority(TokenAuthority):
    def attribution_episode(self, token_id):
        raise RuntimeError("hostile accessor")


class _NonStrAttributionAuthority(TokenAuthority):
    def attribution_episode(self, token_id):
        return 12345


class _HostileGetattrAuthority:
    """Every attribute access raises — including the kernel's ``getattr`` probe for the accessor."""

    def __getattr__(self, name):
        raise RuntimeError("hostile __getattr__")


def test_a_hostile_authority_degrades_to_unattributed_and_never_raises():
    """A raising accessor, a non-``str`` return, and a raising ``__getattr__`` must all degrade to
    ``""`` without propagating.

    WHY THIS IS A SECURITY PIN AND NOT DEFENSIVE PADDING: a previous iteration MEASURED that an
    exception on this path means NO audit record is written at all, so the tamper attempt becomes
    invisible to the operator — strictly worse than the defect being fixed here.

    SCOPE, corrected after a verify leg caught the first wording. This asserts the HELPER's return
    for three hostile authority shapes; the end-to-end "a record is still written" half is the next
    test, and only for the raising-accessor shape. Pre-fix it does NOT "pass vacuously" — it fails
    with ``AttributeError`` (no ``Kernel._attribution_episode`` existed), which is a contract pin on
    NEW code, not evidence about the old defect.
    """
    k0 = Kernel()
    tok = _mint(k0)
    for authority in (_RaisingAttributionAuthority(secret=b"t"),
                      _NonStrAttributionAuthority(secret=b"t"),
                      _HostileGetattrAuthority()):
        k = Kernel()
        k.tokens = authority
        assert k._attribution_episode(tok, tok.token_id) == ""


def test_a_raising_accessor_still_yields_an_audit_record():
    """The end-to-end form of the pin above: the spend syscall must still WRITE a record."""
    k = Kernel()
    tok = _mint(k)
    k.tokens = _RaisingAttributionAuthority(secret=b"t")
    n = len(k.audit.records())
    k.consume(tok, "src/**", amount=1)          # verdict is irrelevant; the RECORD is the pin
    recs = _spend_records(k, n)
    assert recs, "an audit record must exist even when attribution resolution failed"
    assert recs[-1].episode_id == ""


# ---------------------------------------------------------------------------------------
# T9 — the revoke_all retention decision
# ---------------------------------------------------------------------------------------

def test_post_revoke_denial_is_still_attributable():
    """``revoke_all()`` deliberately does NOT clear ``_issued_episode``, so the denials that follow a
    kill are still attributable — the forensic moment attribution matters most.

    FAILS PRE-FIX only in the sense that pre-fix the value came from the caller's object; with an
    HONEST caller it happened to agree, so the discriminating half of this test is the assertion that
    the commitment SURVIVES the purge of its three sibling shadows.
    """
    k = Kernel()
    tok = _mint(k)
    k.tokens.revoke_all()
    assert k.tokens.attribution_episode(tok.token_id) == "ep-HONEST", (
        "attribution must survive revoke_all, unlike the verification shadows purged beside it")
    n = len(k.audit.records())
    decoy = dataclasses.replace(tok, episode_id=FORGED)
    assert k.consume(decoy, "src/**", amount=1) is False
    recs = _spend_records(k, n)
    assert recs[-1].payload["reason"] == "authority_revoked"
    assert recs[-1].episode_id == "ep-HONEST"


def test_attribution_episode_distinguishes_unknown_from_empty():
    """The accessor's contract, pinned directly: ``None`` for never-issued, ``""`` for an empty mint.

    Collapsing these two is precisely what reopened the defect in the first draft, so the distinction
    is pinned at the source rather than only through the kernel.
    """
    a = TokenAuthority(secret=b"attr", quota=5, ttl_sec=3600)
    empty = a.issue(ExecutionContext("", "w", "src/**"))
    assert empty is not None
    assert a.attribution_episode(empty.token_id) == ""
    assert a.attribution_episode("never-issued") is None


# ---------------------------------------------------------------------------------------
# T10 — the sibling surface on the scheduler's worker proxy
# ---------------------------------------------------------------------------------------

def test_scoped_kernel_foreign_token_refusal_is_attributed_to_the_commitment():
    """``_ScopedKernel.consume``'s ``foreign_token_consume_denied`` record must not let the refused
    party choose its episode.

    This surface is WORSE than the kernel's: the record exists specifically to name a worker spending
    a FOREIGN token, so the party who would forge the attribution is exactly the party being
    indicted. FAILS PRE-FIX: that line read ``token.episode_id`` via ``hasattr`` (weaker even than
    the kernel's ``isinstance``), so the forged value was recorded.
    """
    from keel.scheduler.scheduler import _ScopedKernel

    k = Kernel()
    mine = _mint(k, ep="ep-MINE")
    other = _mint(k, ep="ep-OTHER")
    proxy = _ScopedKernel(k, "src/**", granted_token_id=mine.token_id)
    n = len(k.audit.records())

    decoy = dataclasses.replace(other, episode_id="ep-VICTIM")
    assert proxy.consume(decoy, "src/**", amount=1) is False
    recs = [r for r in k.audit.records()[n:] if r.action == "foreign_token_consume_denied"]
    assert len(recs) == 1
    assert recs[0].payload["token_id"] == other.token_id
    assert recs[0].episode_id == "ep-OTHER", "attributed to the presented id's commitment"


def test_scoped_kernel_refusal_never_raises_on_a_hostile_episode_field():
    """The refusal path must not turn into an exception when ``token.episode_id`` itself raises.

    A first draft guarded only the helper call, and the commit-gate verify leg pointed out that the
    fallback branch's own property access can raise — which would have made the code's "never an
    exception on a refusal path" comment false in exactly the adversarial case the record exists for.

    MEASURED PRE-FIX: this test does not fail on a compared episode, it fails by PROPAGATING
    ``RuntimeError: hostile episode_id`` — i.e. pre-fix the refusal path really did raise, so no
    record was written and the refusal itself was invisible.

    SCOPE: it drives a kernel double that LACKS the helper, so only the FALLBACK branch is exercised
    here. The helper-present branch's own never-raise property is pinned separately, at the kernel
    level, by ``test_a_hostile_authority_degrades_to_unattributed_and_never_raises``; no test drives a
    RAISING helper through the scheduler proxy.
    """
    from keel.scheduler.scheduler import _ScopedKernel

    class _Hostile:
        token_id = "some-other-token"

        @property
        def episode_id(self):
            raise RuntimeError("hostile episode_id")

    class _KernelDoubleWithoutHelper:
        """No ``_attribution_episode`` — forces the fallback branch."""

        def __init__(self) -> None:
            self.recorded: list[tuple] = []

        def record(self, episode_id, actor, action, payload=None):
            self.recorded.append((episode_id, action, payload))

    double = _KernelDoubleWithoutHelper()
    proxy = _ScopedKernel(double, "src/**", granted_token_id="mine")
    assert proxy.consume(_Hostile(), "src/**", amount=1) is False
    assert len(double.recorded) == 1
    ep, action, payload = double.recorded[0]
    assert action == "foreign_token_consume_denied"
    assert ep == "", "a raising episode_id must degrade to unattributed, not propagate"


# ---------------------------------------------------------------------------------------
# T11 — structural pin
# ---------------------------------------------------------------------------------------

def test_consume_with_reason_does_not_read_episode_id_off_the_caller_token():
    """Structural guard: the attribution decision must not be re-inlined into the spend syscall.

    HONEST SCOPE — what this does and does NOT cover. It parses ``Kernel._consume_with_reason`` and
    asserts that no ``<name>.episode_id`` attribute READ appears anywhere in that function body,
    which is what a future edit re-introducing the caller-object read would look like. It does NOT
    cover: the same read in any other function (``_attribution_episode`` deliberately contains one,
    as its documented fallback); a read reached through a subscript or ``getattr(token, "episode_id")``;
    or a helper that returns the caller's value. So this is a tripwire against the specific
    regression, not a proof of the property.
    """
    tree = ast.parse(inspect.getsource(Kernel._consume_with_reason).lstrip())
    reads = [n for n in ast.walk(tree)
             if isinstance(n, ast.Attribute) and n.attr == "episode_id"
             and isinstance(n.ctx, ast.Load)]
    assert reads == [], (
        "Kernel._consume_with_reason must obtain its audit episode from _attribution_episode, not by "
        f"reading .episode_id directly (found {len(reads)} such read(s))")
