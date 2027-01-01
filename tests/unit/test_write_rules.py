"""Stage 2: an LLM writes rules, and the program keeps only those that normal matches follow."""

from pathlib import Path

import pandas as pd
import pytest
from fakes import AverageRunsModel, FakeChat, make_matches

from whyfail.adapters.settings import load_own_check_settings
from whyfail.application.leagues import make_leagues
from whyfail.application.ports import FunctionCall, Reply
from whyfail.application.write_rules import (
    FULL,
    REPEATED,
    Counts,
    Rule,
    WritingSettings,
    choose_normal_matches,
    join_sessions,
    show_examples,
    write_rules,
)
from whyfail.application.write_rules import TestedRule as OneTested
from whyfail.domain.causes import Bug
from whyfail.domain.measures import MEANINGS, Measure

CONFIG = load_own_check_settings(Path("configs/own_checks/write.yaml"))
INNINGS = pd.DataFrame({"match": [f"Match_{number:02}" for number in range(10)]})


class FakeRunner:
    """The code of a fake rule is the number of matches that break it, or an error."""

    def count(self, rules, innings, balls):
        table, errors = {}, {}
        for rule in rules:
            number = rule.code.split(" #")[0]
            if number.isdigit():
                table[rule.name] = [int(at < int(number)) for at in range(len(innings))]
            else:
                errors[rule.name] = rule.code
        return Counts(pd.DataFrame(table, index=innings["match"]), errors)


def rule(name, code, **changes):
    """A number as code gets its name behind it, because the same code must not come twice."""
    code = f"{code} # {name}" if code[:1].isdigit() else code
    values = {"name": name, "group": "one", "rule": "A rule.", "counts": "something", "code": code}
    return Reply(calls=(FunctionCall("c1", "submit_rule", values | changes),))


def write(*replies, wanted=2, most_tries=5, groups=("one",), columns=()):
    chat = FakeChat([replies])
    settings = WritingSettings(
        wanted=wanted,
        groups=dict.fromkeys(groups, "a group"),
        compare_groups=groups[-1:],
        columns=columns,
        most_tries=most_tries,
        largest_share=0.10,
        texts=CONFIG.writing.texts,
    )
    tested, stats = write_rules(chat, settings, FakeRunner(), INNINGS, INNINGS)
    heard = [one[0].content for kind, one in chat.received if kind == "results"]
    assert chat.received[-1] == ("close", None)
    assert stats.input_tokens == 100
    return tested, heard


def test_a_rule_stays_if_normal_matches_follow_it():
    tested, heard = write(rule("rare", "1"), rule("often", "2"), rule("never", "0"))
    assert [(one.rule.name, one.kept, one.share) for one in tested] == [
        ("rare", True, 0.1),
        ("often", False, 0.2),
        ("never", True, 0.0),
    ]
    assert "10.0% of the old matches break it. Good rules until now: one 1 of 2." in heard[0]
    assert "You have 4 tries left" in heard[0]
    assert "20.0% of the old matches break it, and their data is right" in heard[1]


def test_an_error_goes_back_to_the_llm():
    tested, heard = write(
        rule("bad", "NameError"), rule("empty", ""), rule("a", "0"), rule("b", "0")
    )
    assert [one.problem for one in tested] == ["NameError", "missing: code", "", ""]
    assert "does not work:\nNameError\nGood rules until now: one 0 of 2" in heard[0]


def test_the_same_code_is_not_tested_twice():
    tested, heard = write(rule("a", "NameError"), rule("b", "NameError"), rule("c", "0"), wanted=1)
    assert [one.problem for one in tested] == ["NameError", REPEATED, ""]
    assert "sent the same code before" in heard[1]


def test_it_stops_after_all_tries_or_if_nothing_comes():
    tested, _ = write(*[rule("often", "9")] * 3, most_tries=3)
    assert len(tested) == 3
    tested, heard = write(*[Reply(text="Hello")] * 5)
    assert tested == []
    assert heard == []


def test_some_replies_without_a_rule_do_not_end_the_session():
    silent = [Reply(text="Hm")] * 3
    tested, _ = write(*silent, rule("a", "0"), *silent, rule("b", "0"))
    assert [one.rule.name for one in tested] == ["a", "b"]


def test_a_full_group_takes_no_more_rules():
    tested, heard = write(
        rule("a", "0"),
        rule("b", "0"),
        rule("c", "0", group="two"),
        rule("d", "0", group="three"),
        rule("e", "0", group="two"),
        wanted=1,
        groups=("one", "two"),
    )
    assert [one.rule.name for one in tested if one.kept] == ["a", "c"]
    assert tested[1].problem == FULL
    assert "enough good rules from the group one" in heard[1]


def test_every_column_must_be_in_a_comparing_rule():
    """A rule about one value does not count, and a full group still takes a new column."""
    tested, heard = write(
        rule("value", "0 # balls['batter']"),
        rule("other", "0", group="two"),
        rule("again", "0", group="two"),
        rule("batter", "0 # balls.batter", group="two"),
        rule("late", "0", group="two"),
        wanted=1,
        groups=("one", "two"),
        columns=("batter",),
    )
    assert [(one.rule.name, one.kept) for one in tested] == [
        ("value", True),
        ("other", True),
        ("again", False),
        ("batter", True),
    ]
    assert "no rule about several balls uses yet: batter" in heard[0]


def test_every_name_is_new_and_simple():
    tested, _ = write(
        rule("Legal Balls!", "0"), rule("legal_balls", "0"), rule("total", "0"), wanted=3
    )
    assert [one.rule.name for one in tested] == ["legal_balls", "legal_balls_2", "total_2"]


def test_the_prompt_gives_no_hint():
    """It may name the columns, but none of our checks, faults or cases."""
    words = str(vars(CONFIG.writing.texts)) + CONFIG.writing.task([]) + str(CONFIG.writing.function)
    columns = {Measure.TOTAL, Measure.PREDICTED, Measure.RUNS, Measure.WICKETS}
    for measure in set(Measure) - columns:
        assert measure.value not in words
        assert MEANINGS[measure] not in words
    for hint in (*Bug, "period", "alert", "swap", "repeat", "missing", "lost", "IPL", "BPL"):
        assert str(hint) not in words
    assert "{" not in CONFIG.writing.task([])


def test_the_normal_matches_come_from_the_training_years_and_are_hidden():
    matches = make_matches({2011: 80, 2012: 80, 2013: 80}, matches=20)
    leagues = make_leagues(
        matches.innings, matches.balls, AverageRunsModel(), {"IPL": (2011, 2012)}
    )
    innings, balls = choose_normal_matches(leagues, {"IPL": (2011, 2012)}, each=15, seed=1)
    assert len(innings) == 15
    assert set(balls["match"]) == set(innings["match"])
    assert {"predicted", "period", "season", "date"}.isdisjoint(innings)
    assert innings["venue"].str.startswith("Venue_").all()
    again, _ = choose_normal_matches(leagues, {"IPL": (2011, 2012)}, each=15, seed=1)
    pd.testing.assert_frame_equal(again, innings)
    with pytest.raises(KeyError):
        choose_normal_matches(leagues, {}, each=15, seed=1)


def test_every_session_shows_other_matches():
    matches = make_matches({2011: 10}, matches=10)
    innings, balls = matches.innings[["match", "total"]], matches.balls
    shown = [show_examples(innings, balls, 2, session, seed=1) for session in (1, 2, 1)]
    assert shown[0] == shown[2]
    assert len({*shown[0], *shown[1]}) == 4
    first = shown[0][0]
    name = first.split(", ")[0].removeprefix("match = match: ")
    assert first.count("\n") == 2 + (balls["match"] == name).sum()
    task = CONFIG.writing.task(shown[0])
    assert "Here are 2 old matches" in task
    assert first in task


def test_the_rules_of_all_sessions_are_put_together():
    def one(name, code, kept=True):
        return OneTested(Rule(name, "one", "A rule.", "something", code), kept, 0.0)

    rules = join_sessions(
        [[one("a", "1"), one("bad", "2", kept=False)], [one("b", "1"), one("a", "3")]]
    )
    assert [(rule.name, rule.code) for rule in rules] == [("a", "1"), ("a_2", "3")]
