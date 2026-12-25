"""Try every fix on made-up matches where we know what is wrong."""

import numpy as np
import pytest
from fakes import AverageRunsModel, make_matches

from whyfail.application.check_fix import check_fix
from whyfail.domain.bugs import add_bug
from whyfail.domain.causes import Action, Bug
from whyfail.domain.innings import Matches


def old_model(matches):
    """It learned that 80 more runs come after 10 overs."""
    return (matches["runs_10"] + 80).to_numpy()


def works(received, clean):
    """The fixes that really work."""
    return {
        action
        for action in Action
        if check_fix(action, received, clean, old_model, AverageRunsModel(), seed=1).works
    }


@pytest.fixture
def normal():
    """The old model is right. In single matches there are 10 runs of luck."""
    return make_matches({2020: 80}, matches=30, luck=10)


@pytest.fixture
def changed():
    """20 more runs than the old model expects."""
    return make_matches({2023: 100}, matches=30, luck=10)


def lose_runs(matches):
    return Matches(matches.innings, add_bug(matches.balls, Bug.LOST_RUNS, 0.3, seed=1))


def test_after_a_change_the_model_must_be_retrained(changed):
    """There is nothing to repair, so "repair, then retrain" does the same as "retrain"."""
    assert works(changed, changed) == {Action.RETRAIN, Action.REPAIR_THEN_RETRAIN}


def test_broken_data_must_be_repaired(normal):
    """A retraining is not needed, and it makes the predictions a little worse."""
    assert works(lose_runs(normal), normal) == {Action.REPAIR}


def test_both_problems_need_both_fixes(changed):
    assert works(lose_runs(changed), changed) == {Action.REPAIR_THEN_RETRAIN}


def test_retraining_on_broken_data_makes_the_model_worse(normal):
    """The model learns that few runs lead to a high total. On clean data that is wrong."""
    received = lose_runs(normal)
    before = check_fix(Action.DO_NOTHING, received, normal, old_model, AverageRunsModel(), seed=1)
    after = check_fix(Action.RETRAIN, received, normal, old_model, AverageRunsModel(), seed=1)
    assert before.alert.direction == pytest.approx(0)
    assert after.alert.direction > 10
    assert after.alert.average_error > before.alert.average_error
    assert not after.data_is_clean


def test_a_repair_brings_the_clean_records_back(normal):
    received = lose_runs(normal)
    fixes = {
        action: check_fix(action, received, normal, old_model, AverageRunsModel(), seed=1)
        for action in Action
    }
    assert {action for action, fix in fixes.items() if fix.data_is_clean} == {
        Action.REPAIR,
        Action.REPAIR_THEN_RETRAIN,
    }


def test_no_model_is_tested_on_a_match_that_it_learned_from(changed):
    class Recorder:
        name = "recorder"

        def __init__(self):
            self.pairs = []

        def train(self, inputs, totals):
            def predict(matches):
                self.pairs.append((set(totals.index), set(matches.index)))
                return np.zeros(len(matches))

            return predict

    model = Recorder()
    check_fix(Action.RETRAIN, changed, changed, old_model, model, seed=1)
    assert len(model.pairs) == 30
    everything = set(changed.innings.index)
    for learned, tested in model.pairs:
        assert len(tested) == 1
        assert learned == everything - tested
