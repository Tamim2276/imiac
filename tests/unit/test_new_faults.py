"""The list of new faults has every error type of Jenga on every part of the data."""

from collections import Counter
from itertools import combinations, product
from pathlib import Path

import pytest
import yaml

from whyfail.domain.causes import Bug, FaultyPart

REASONS = {"used_before", "not_possible"}


@pytest.fixture(scope="module")
def plan():
    path = Path(__file__).parents[2] / "configs/new_faults/faults.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def swaps_in(plan):
    """All pairs of columns with the same table and type, if the score model uses one of them."""
    columns = {**plan["parts"], **plan["other_columns"]}
    return {
        frozenset(pair)
        for pair in combinations(columns, 2)
        if columns[pair[0]] == columns[pair[1]] and set(pair) & set(plan["parts"])
    }


def test_every_combination_is_there_exactly_once(plan):
    listed = list(plan["faults"].values()) + [
        {**one, "part": part} for one in plan["left_out"] for part in one["parts"]
    ]
    swapped = [one for one in listed if one["error"] == "SwappedValues"]
    pairs = Counter(frozenset((one["part"], one["swap_with"])) for one in swapped)
    assert pairs == Counter(swaps_in(plan))

    others = Counter((one["error"], one["part"]) for one in listed if "swap_with" not in one)
    types = set(plan["error_types"]) - {"SwappedValues"}
    assert others == Counter(product(types, plan["parts"]))


def test_everything_that_is_left_out_has_a_reason(plan):
    for one in plan["left_out"]:
        assert one["reason"] in REASONS
        assert one["why"]


def test_the_new_faults_are_new_and_have_an_answer(plan):
    assert not set(plan["faults"]) & set(Bug)
    for fault in plan["faults"].values():
        assert fault["faulty_part"]
        assert set(fault["faulty_part"]) <= set(FaultyPart) - {FaultyPart.NONE}
