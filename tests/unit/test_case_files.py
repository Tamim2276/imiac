from dataclasses import replace

import pandas as pd
import pytest

from whyfail.adapters.case_files import CaseFiles, CasesExistError
from whyfail.domain.cases import Case

CASE = Case(
    "case_001",
    pd.DataFrame({"match": ["Match_01"], "total": [170]}),
    pd.DataFrame({"match": ["Match_01"], "legal": [True]}),
)
TRUTH = pd.DataFrame({"case": ["case_001"], "cause": ["game_changed"], "bug": [""]})


def test_a_saved_case_comes_back(tmp_path):
    files = CaseFiles(tmp_path / "cases")
    files.save([CASE], TRUTH)
    loaded = files.load("case_001")
    assert loaded.innings.to_dict() == CASE.innings.to_dict()
    assert loaded.balls.to_dict() == CASE.balls.to_dict()
    assert files.load_truth().to_dict("records") == TRUTH.to_dict("records")


def test_the_truth_is_not_in_the_folder_of_the_case(tmp_path):
    CaseFiles(tmp_path).save([CASE], TRUTH)
    names = sorted(path.relative_to(tmp_path).as_posix() for path in tmp_path.rglob("*.*"))
    assert names == ["case_001/balls.parquet", "case_001/innings.parquet", "truth.csv"]


def test_the_names_of_the_cases_do_not_need_the_truth(tmp_path):
    files = CaseFiles(tmp_path / "cases")
    names = ("practice_002", "case_001", "practice_001")
    files.save([replace(CASE, case_id=name) for name in names], TRUTH)
    (tmp_path / "cases/truth.csv").unlink()
    assert files.names("practice") == ["practice_001", "practice_002"]
    assert files.names("case") == ["case_001"]


def test_old_cases_are_never_mixed_with_new_ones(tmp_path):
    files = CaseFiles(tmp_path)
    files.save([CASE], TRUTH)
    with pytest.raises(CasesExistError, match="uv run dvc repro"):
        files.save([CASE], TRUTH)
