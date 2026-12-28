"""The shared counting rules: which recorded votes count, and why not."""

from __future__ import annotations

from types import SimpleNamespace

from bigstuff.convergence.counting import (
    current_records,
    opinion_uncounted_reason,
    seat_counts_in,
    vote_uncounted_reason,
)

PANEL = ("anthropic", "google", "openai")


def _vote(**over) -> str:
    kw = dict(
        family="google", uncounted_from=0, round_number=2, panel_families=PANEL, author_family="",
        context="finding", value="dispute",
    )
    kw.update(over)
    return vote_uncounted_reason(**kw)


def test_seat_counts_in() -> None:
    assert seat_counts_in("google", 0, 2)
    assert not seat_counts_in("unknown", 0, 1)
    assert seat_counts_in("google", 2, 1) and not seat_counts_in("google", 2, 2)


def test_each_reason_a_vote_isnt_counted() -> None:
    assert _vote() == ""
    assert _vote(own_member=True) == "own_member"
    assert _vote(family="unknown") == "unknown_family"
    assert _vote(family="meta") == "outside_panel"
    assert _vote(uncounted_from=2) == "family_changed"
    assert _vote(author_family="google") == "author_rule"  # disputing a finding against its own work
    assert _vote(author_family="google", value="endorse") == ""  # a vote against its own work counts
    assert _vote(author_family="google", context="verdict", value="APPROVE") == "author_rule"
    assert _vote(author_family="google", context="verdict", value="REVISE") == ""


def test_severity_opinions() -> None:
    kw = dict(opinion="minor", stated="major", raiser_families=["openai"], author_family="")
    assert opinion_uncounted_reason(family="google", **kw) == ""
    assert opinion_uncounted_reason(family="openai", **kw) == "raiser_family"
    assert opinion_uncounted_reason(family="google", **{**kw, "author_family": "google"}) == "author_rule"
    # The author family's higher opinion counts: it speaks against its own work.
    assert opinion_uncounted_reason(family="google", **{**kw, "author_family": "google", "opinion": "blocker"}) == ""


def test_current_records_keeps_a_counted_vote_over_a_later_uncounted_one() -> None:
    r1 = SimpleNamespace(seat="A", target_id="B-1", round_number=2, stance="endorse")
    r2 = SimpleNamespace(seat="A", target_id="B-1", round_number=3, stance="dispute")
    other = SimpleNamespace(seat="C", target_id="B-1", round_number=2, stance="dispute")

    def counted_until_3(seat: str, rnd: int) -> bool:
        return seat != "A" or rnd < 3

    assert current_records([r1, r2, other], counted_until_3) == [r1, other]
    assert current_records([r1, r2], lambda seat, rnd: True) == [r2]  # a later counted vote supersedes
    assert current_records([r1, r2], lambda seat, rnd: False) == [r2]  # neither counts: the latest
