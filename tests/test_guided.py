"""The notebooks for beginners: comments, practice, and exercises that work."""
import contextlib
import io
import re
import warnings

import pytest

from notebook_runner import GUIDED, cells, run_notebook, skipped
from test_tutorials import raw, says, texts

MARK = "  # <- change this"
# What a student changes under "Your turn": (notebook, old, new, printed).
# The text after the cell gives the same numbers.
TURNS = [
    (
        "1-substitution",
        '["gc_air", "gc_train", "gc_bus", "gc_car"]',
        '["ttme_air", "ttme_train", "ttme_bus", "ttme_car"]',
        ["69", "34", "35", "0"],
        "69, 34, 35 and 0 minutes",
    ),
    (
        "1-substitution",
        "rise = 10",
        "rise = 50",
        ["21.3"],
        "fall to about 21%",
    ),
    (
        "1-substitution",
        '"gc_train"',
        '"gc_air"',
        ["30.1", "15.2", "54.7"],
        "about 30 for the train, 15 for the bus and 55 for the car",
    ),
    (
        "2-nested-logit",
        '"gc_train"',
        '"gc_bus"',
        ["21.6", "17.1"],
        "about 22 should fly in the logit model, and about 17 in the nested",
    ),
    (
        "3-decisions",
        "rise = 0",
        "rise = 10",
        ["1787", "1539"],
        "1787 in the logit model and 1539 in the nested model",
    ),
]
BY_TRAIN = '"a_train + b_cost*invc_train + b_time*invt_train + b_wait*ttme_train"'
BY_BUS = '"a_bus + b_cost*invc_bus + b_time*invt_bus + b_wait*ttme_bus"'
BY_CAR = '"b_cost*invc_car + b_time*invt_car + b_wait*ttme_car"'
# (notebook, number of the exercise): what goes in the blanks, and answers
# that run but are wrong
BLANKS = {
    ("1-substitution", 2): (
        ["10", "2", "2"],
        [["-10", "2", "2"], ["10", "1", "1"], ["10", "1", "2"]],
    ),
    ("1-substitution", 3): (
        ["5", 'gc_train=data["gc_train"] - 30'],
        [
            ["30", 'gc_train=data["gc_train"] - 30'],
            ["5", 'gc_train=data["gc_train"] + 30'],
        ],
    ),
    ("2-nested-logit", 2): (
        ['"train"', '"bus"'],
        [['"train"', '"car"']],
    ),
    ("2-nested-logit", 3): (
        [BY_TRAIN, BY_BUS, BY_CAR],
        [
            [BY_TRAIN, BY_BUS, BY_CAR.replace("b_time", "b_car_time")],
            [BY_TRAIN, BY_BUS, BY_CAR.replace(" + b_time*invt_car", "")],
        ],
    ),
    ("3-decisions", 2): (["40"], [["20"], ["60"]]),
    ("3-decisions", 3): (
        ['"bus"', "from_train + from_bus"],
        [['"bus"', "from_train"], ['"train"', "from_train + from_bus"]],
    ),
    ("3-decisions", 4): (["0"], [["1"]]),
}


@pytest.fixture(params=GUIDED)
def name(request):
    return request.param


def code_of(name):
    return [code for code, _ in cells(name)]


def run(code, names):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        exec(code, names)
    return out.getvalue()


def fill(code, answers):
    assert code.count("____") == len(answers)
    for answer in answers:
        code = code.replace("____", answer, 1)
    return code


def exercise(name, number):
    """The cell with the blanks, and the one that checks it."""
    codes = code_of(name)
    for cell, check in zip(codes, codes[1:]):
        if f"to check exercise {number}." in check:
            return cell, check
    raise AssertionError("no such exercise")


def test_every_block_of_code_has_a_comment(name):
    for code in code_of(name):
        for block in re.split(r"\n\n+", code):
            assert block.startswith("# "), block


def test_code_fits_on_the_screen(name):
    for code in code_of(name):
        for line in code.splitlines():
            assert len(line) <= 76 or line.startswith("%pip"), line


def test_steps_are_numbered(name):
    headings = re.findall(r"^## (.*)$", "\n".join(texts(name)), re.M)
    steps = [h for h in headings if h.startswith("Step")]
    assert len(steps) >= 5
    for number, step in enumerate(steps, 1):
        assert step.startswith(f"Step {number}. ")
    assert headings[-2:] == ["What to remember", "Try it yourself"]


def test_exercises(name):
    parts = re.split(r"### Exercise ", "\n".join(texts(name)))[1:]
    assert [part[0] for part in parts] == list("1234")
    for part in parts:
        assert "<b>Hint</b>" in part and "**Your answer.**" in part
        assert part.count("<details>") == part.count("</details>") == 1
    # alone in a cell, so that a double-click opens nothing else
    answers = [t for t in texts(name) if "**Your answer.**" in t]
    assert len(answers) == 4
    assert all(t.startswith("**Your answer.**") for t in answers)


def test_every_exercise_with_blanks_is_tested():
    found = {
        (name, int(number))
        for name in GUIDED
        for code in code_of(name)
        for number in re.findall(r"to check exercise (\d)", code)
    }
    assert found == set(BLANKS)
    with_blanks = sum("____" in code for n in GUIDED for code in code_of(n))
    assert with_blanks == len(BLANKS)


def test_every_turn_is_tested():
    marked = sum(MARK in code for name in GUIDED for code in code_of(name))
    asked = sum("**Your turn.**" in t for n in GUIDED for t in texts(n))
    assert marked == asked == len(TURNS)


@pytest.mark.parametrize("name, old, new, printed, text", TURNS)
def test_your_turn(name, old, new, printed, text):
    names = dict(run_notebook(name)[0])
    cell = [c for c in code_of(name) if MARK in c and old + MARK in c]
    assert len(cell) == 1
    before = run(cell[0], names)
    after = run(cell[0].replace(old + MARK, new), names)
    assert before != after
    for number in printed:
        assert re.search(rf"(?<![\d.]){re.escape(number)}(?![\d.])", after)
    says(name, text)


@pytest.mark.parametrize("name, number", BLANKS)
def test_blanks(name, number):
    cell, check = exercise(name, number)
    names = dict(run_notebook(name)[0])
    with pytest.raises(NameError, match="name '____' is not defined"):
        run(cell, names)

    right, wrong = BLANKS[name, number]
    for answers in wrong:
        names = dict(run_notebook(name)[0])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # the package may object too
            run(fill(cell, answers), names)
        assert run(check, names).startswith("Not yet: "), answers
    names = dict(run_notebook(name)[0])
    run(fill(cell, right), names)
    assert run(check, names).startswith("Correct. ")


def test_exercises_leave_the_rest_alone(name):
    """Doing one exercise must not change what the next one starts from."""
    names = dict(run_notebook(name)[0])
    data = names["data"].copy()
    first = {k for k in names if not k.startswith("_")}
    for (book, number), (right, _) in BLANKS.items():
        if book == name:
            cell, _ = exercise(name, number)
            run(fill(cell, right), names)
    assert names["data"].equals(data)
    # a loop may use these names again; no later cell reads them
    again = {"name", "result", "table", "rise"}
    start = run_notebook(name)[0]
    for key in first - again:
        assert names[key] is start[key], key


def test_only_exercises_are_skipped(name):
    done = [code for code in code_of(name) if skipped(code)]
    asked = sum(book == name for book, _ in BLANKS)
    assert len(done) == 1 + 2 * asked  # %pip, and two cells for each
