"""The closed box: it runs pandas, and nothing gets in or out."""

from pathlib import Path

import pandas as pd
import pytest

from whyfail.adapters.python_box import BoxError, CodeStoppedError, PythonBox

ROOT = Path(__file__).parents[2]
FOLDER = ROOT / "tools/python_box"
TABLE = pd.DataFrame(
    {"match": ["Match_01", "Match_02"], "runs": [3, 4], "legal": [True, False], "error": [0.5, 1.1]}
)
needs_box = pytest.mark.skipif(
    not (FOLDER / "node_modules").exists(), reason="the box is not installed"
)


@pytest.fixture(scope="module")
def box():
    box = PythonBox(FOLDER, seconds=20)
    box.open({"balls": TABLE})
    yield box
    box.close()


@needs_box
def test_the_tables_arrive_with_their_types(box):
    reply = box.run("print(balls.runs.sum(), balls.legal.sum())\nballs.dtypes.astype(str).tolist()")
    assert reply.logs == "7 1\n"
    assert reply.output == str([str(kind) for kind in TABLE.dtypes])
    assert reply.error is None and not reply.final


@needs_box
def test_variables_stay_and_scipy_works(box):
    box.run("import scipy.stats as st\nresult = st.ttest_ind([1, 2, 3], [2, 3, 5]).pvalue")
    assert box.run("round(result, 3)").output == "0.275"


@needs_box
def test_wide_tables_show_every_column(box):
    reply = box.run("import pandas as pd\nprint(pd.DataFrame([range(100000, 100016)]))")
    assert "..." not in reply.logs


@needs_box
def test_the_final_answer_ends_the_code(box):
    code = (
        "try:\n    final_answer({'cause': 'both', 'n': balls.runs.max()})\nexcept Exception:\n    1"
    )
    reply = box.run(code)
    assert reply.final
    assert reply.output == {"cause": "both", "n": "4"}


@needs_box
def test_an_error_shows_the_line_and_what_was_printed_before(box):
    reply = box.run("print('before')\nballs['nothing']")
    assert reply.logs == "before\n"
    assert reply.error.startswith("line 2, in <module>")
    assert "KeyError: 'nothing'" in reply.error


TRUTH = (ROOT / "data/cases/truth.csv").as_posix()
KEY = (ROOT / ".env").as_posix()


@needs_box
@pytest.mark.parametrize(
    ("code", "reason"),
    [
        (f"open({TRUTH!r}).read()", "FileNotFoundError"),
        (f"import js\njs.Deno.readTextFileSync({TRUTH!r})", "Requires read access"),
        (f"import js\njs.Deno.statSync({KEY!r})", "Requires read access"),
        ("import js\njs.Deno.readTextFileSync('../../README.md')", "Requires read access"),
        ("import js\njs.Deno.writeTextFileSync('new.txt', 'x')", "Requires write access"),
        ("import js\njs.Deno.env.toObject()", "Requires env access"),
        (
            "import js\njs.Deno.Command.new('C:/Windows/System32/cmd.exe').outputSync()",
            "Requires run access",
        ),
        (
            "import urllib.request\nurllib.request.urlopen('http://127.0.0.1:11434')",
            "URLError",
        ),
    ],
)
def test_the_code_cannot_leave_the_box(box, code, reason):
    assert reason in box.run(code).error


@needs_box
def test_endless_code_is_stopped_and_the_box_goes_on():
    box = PythonBox(FOLDER, seconds=1)
    box.open({"balls": TABLE})
    try:
        box.run("mine = 5")
        with pytest.raises(CodeStoppedError, match="more than 1 s"):
            box.run("while True: pass")
        assert box.run("len(balls)").output == "2"
        assert "NameError" in box.run("mine").error
    finally:
        box.close()


def test_a_missing_box_says_how_to_install_it(tmp_path):
    with pytest.raises(BoxError, match="npm ci"):
        PythonBox(tmp_path, seconds=1).open({})
