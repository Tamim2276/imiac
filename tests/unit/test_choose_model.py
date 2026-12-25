import pytest
from fakes import AverageRunsModel, FakeTracker, make_seasons

from whyfail.application.choose_model import (
    OldSeasons,
    Try,
    all_combinations,
    compare_tries,
    input_importance,
)

OLD = OldSeasons("IPL", first_season=2012, test_seasons=[2014, 2015])
MATCHES = make_seasons(dict.fromkeys(range(2011, 2018), 80))


class BadModel(AverageRunsModel):
    name = "bad"

    def train(self, inputs, totals):
        good = super().train(inputs, totals)
        return lambda matches: good(matches) + 50


def test_all_combinations():
    assert all_combinations({"a": [1, 2], "b": [3]}) == [{"a": 1, "b": 3}, {"a": 2, "b": 3}]


def test_every_season_is_predicted_from_the_seasons_before_it():
    model = AverageRunsModel()
    compare_tries(MATCHES, OLD, [Try(model)], FakeTracker())
    assert model.trained_on == [[2012, 2013], [2012, 2013, 2014]]


def test_the_best_try_comes_first_and_every_try_is_tracked():
    tracker = FakeTracker()
    tries = [Try(BadModel(), settings={"size": 3}), Try(AverageRunsModel(), inputs="match only")]
    table = compare_tries(MATCHES, OLD, tries, tracker)
    assert table["model"].tolist() == ["average runs", "bad"]
    assert table["average_error"].tolist() == pytest.approx([7.9, 50], abs=0.1)
    assert [run["settings"] for run in tracker.runs] == [
        {"model": "bad", "inputs": "all", "size": 3},
        {"model": "average runs", "inputs": "match only"},
    ]


def test_a_try_gets_only_its_inputs():
    seen = []

    class Watcher(AverageRunsModel):
        def train(self, inputs, totals):
            seen.append(list(inputs.columns))
            return super().train(inputs, totals)

    compare_tries(MATCHES, OLD, [Try(Watcher(), inputs="match only")], FakeTracker())
    assert seen == [["runs_10", "wickets_10", "runs_6_to_10"]] * 2


def test_only_inputs_that_the_model_uses_are_important():
    tracker = FakeTracker()
    table = input_importance(MATCHES, OLD, AverageRunsModel(), shuffles=5, seed=1, tracker=tracker)
    worse_by = table.set_index("input")["worse_by"]
    assert worse_by["runs_10"] > 5
    assert worse_by["all from this match"] > 5
    assert worse_by[["venue_average", "all averages"]].tolist() == pytest.approx([0, 0])
    assert tracker.runs[0]["numbers"] == worse_by.to_dict()
