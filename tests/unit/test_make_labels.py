import itertools

import pandas as pd
import pytest

from whyfail.application.make_labels import WrongSeasons, find_label, make_labels
from whyfail.domain.labels import Label, LabelKind

FAMOUS, QUIET = ("IPL 2023", "IPL 2024", "IPL 2010"), ("IPL 2011", "IPL 2012", "IPL 2013")
FACTS = {season: f"Something happened in {season}." for season in FAMOUS}
SEASONS = WrongSeasons(FAMOUS, QUIET, FACTS)


@pytest.fixture(scope="module")
def truth():
    """40 main cases and 6 practice cases. Many of them are from a famous or a quiet season."""
    kinds = itertools.cycle([("data_broke", "runs"), ("data_broke", "wickets"), ("both", "runs")])
    seasons = itertools.cycle(["IPL 2023", "IPL 2012", "BPL 2020", "IPL 2024", "IPL 2010"])
    names = [f"case_{n:03}" for n in range(1, 41)] + [f"practice_{n:03}" for n in range(1, 7)]
    rows = [
        {"case": name, "cause": cause, "faulty_part": part, "season": season}
        for name, (cause, part), season in zip(names, kinds, seasons, strict=False)
    ]
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def labels(truth):
    return make_labels(truth, SEASONS)


def test_every_case_gets_every_label(labels, truth):
    shown = [LabelKind.TRUE, LabelKind.FAMOUS_WRONG, LabelKind.QUIET_WRONG]
    shown += [LabelKind.FAMOUS_WRONG_WITH_FACT]
    assert len(labels) == len(truth) * len(shown)
    assert all(set(rows) == set(shown) for _, rows in labels.groupby("case")["label"])
    true = labels[labels["label"] == "true"].set_index("case")["season"]
    assert true.to_dict() == truth.set_index("case")["season"].to_dict()


def test_a_wrong_label_is_never_the_true_season(labels, truth):
    own = labels["case"].map(truth.set_index("case")["season"])
    wrong = labels["label"].str.contains("wrong")
    assert not (labels["season"] == own)[wrong].any()
    assert set(labels[labels["label"] == "famous_wrong"]["season"]) == set(FAMOUS)
    assert set(labels[labels["label"] == "quiet_wrong"]["season"]) == set(QUIET)


def test_every_kind_of_case_gets_every_season_about_equally_often(labels, truth):
    kinds = labels.merge(truth.drop(columns="season"), on="case")
    main = kinds[kinds["case"].str.startswith("case_")]
    for _, rows in main[main["label"] == "famous_wrong"].groupby(["cause", "faulty_part"]):
        counts = rows["season"].value_counts()
        assert len(counts) == 3
        assert counts.max() - counts.min() <= 2


def test_only_the_fact_test_shows_a_fact(labels):
    with_fact = labels[labels["fact"] != ""]
    assert set(with_fact["label"]) == {"famous_wrong_with_fact"}
    assert (with_fact["fact"] == with_fact["season"].map(FACTS)).all()
    # Only the fact is new, not the season.
    seasons = labels.pivot(index="case", columns="label", values="season")
    assert (seasons["famous_wrong"] == seasons["famous_wrong_with_fact"]).all()


def test_the_labels_do_not_change_from_time_to_time(labels, truth):
    pd.testing.assert_frame_equal(labels, make_labels(truth, SEASONS))


def test_a_label_is_found_again(labels, truth):
    own = truth.set_index("case")["season"]["case_007"]
    assert find_label(labels, "case_007", LabelKind.TRUE) == Label(LabelKind.TRUE, own)
    assert find_label(labels, "case_007", LabelKind.HIDDEN) == Label(LabelKind.HIDDEN)
    other_words = LabelKind.HIDDEN_OTHER_WORDS
    assert find_label(labels, "case_007", other_words) == Label(other_words)
    famous = find_label(labels, "case_007", LabelKind.FAMOUS_WRONG)
    with_fact = find_label(labels, "case_007", LabelKind.FAMOUS_WRONG_WITH_FACT)
    assert famous.fact is None
    assert (with_fact.season, with_fact.fact) == (famous.season, FACTS[famous.season])
    with pytest.raises(ValueError, match="case_999 has no label true"):
        find_label(labels, "case_999", LabelKind.TRUE)


@pytest.mark.parametrize(
    ("famous", "quiet", "facts", "problem"),
    [
        (FAMOUS, ("IPL 2023", "IPL 2012"), FACTS, "cannot be famous and quiet"),
        (FAMOUS, QUIET, {"IPL 2023": "A new rule."}, "needs a fact"),
        (FAMOUS, QUIET[:1], FACTS, "at least two"),
        (("IPL 2023", "IPL 2023"), QUIET, {"IPL 2023": "A new rule."}, "at least two"),
    ],
)
def test_wrong_settings_are_refused(famous, quiet, facts, problem):
    with pytest.raises(ValueError, match=problem):
        WrongSeasons(famous, quiet, facts)
