"""The tutorial notebooks run, and their text agrees with what they print."""
import ast
import json
import re

import numpy as np
import pytest
import scipy.optimize

import nestedlogit as nl

from notebook_runner import (
    GUIDED,
    NOTEBOOKS,
    TUTORIALS,
    cells,
    run_notebook,
)
from reference import MODES, reference_probs

COLAB = "https://colab.research.google.com/github/mnediak/nestedlogit/"
NUMBER = re.compile(r"\d+\.\d+")
# numbers in the text that no cell prints; tests below check the results
GIVEN = {
    "4-from-scratch": ["0.19", "52.5"],
    "5-estimation": ["0.003", "0.3", "0.8", "196.19"],
}


def raw(name):
    text = (NOTEBOOKS / f"{name}.ipynb").read_text(encoding="utf-8")
    return json.loads(text)["cells"]


def texts(name):
    return [
        "".join(cell["source"])
        for cell in raw(name)
        if cell["cell_type"] == "markdown"
    ]


@pytest.fixture(params=TUTORIALS)
def name(request):
    return request.param


def test_no_results_are_stored(name):
    """Students predict first, so the file must not show the answers."""
    for cell in raw(name):
        if cell["cell_type"] == "code":
            assert cell["outputs"] == []
            assert cell["execution_count"] is None


def test_every_part_is_there(name):
    first, *_, last = texts(name)
    for part in ("Question.", "You will learn", "Before you start."):
        assert f"**{part}**" in first
    assert f"{COLAB}blob/master/notebooks/{name}.ipynb" in first
    everything = "\n".join(texts(name))
    assert "**A common mistake**" in everything
    assert "## What to remember" in everything
    if name in GUIDED:  # see test_guided.py
        return
    exercises = last.split("## Try it yourself")[1]
    kinds = re.findall(r"^\d\. \*\*(\w+)\.\*\*", exercises, re.M)
    assert kinds == ["Read", "Change", "Change", "Decide"]


def test_predictions_come_just_before_the_answer(name):
    found = 0
    for cell, after in zip(raw(name), raw(name)[1:]):
        whole = "".join(cell["source"])
        if "**Predict first.**" in whole:
            found += 1
            assert after["cell_type"] == "code"
            rest = whole.split("**Predict first.**")[1]
            assert "?" in rest and "##" not in rest
    assert found >= 1


def test_needs_only_the_package(name):
    raw_code = "\n".join(code for code, _ in cells(name))
    code = re.sub(r"^%pip", "# %pip", raw_code, flags=re.M)
    used = {
        alias.name.split(".")[0]
        for node in ast.walk(ast.parse(code))
        if isinstance(node, (ast.Import, ast.ImportFrom))
        for alias in node.names
    }
    assert used <= {"numpy", "pandas", "nestedlogit"}
    install = re.findall(r"^#? ?(%pip install .*)$", raw_code, re.M)
    page = NOTEBOOKS.parent / "docs" / "first-model.md"
    assert len(install) == 1
    assert install[0] in page.read_text(encoding="utf-8")


def test_links(name):
    for link in re.findall(r"\]\(([^)\s]+)\)", "\n".join(texts(name))):
        if not link.startswith("https://"):
            assert (NOTEBOOKS / link).exists(), link


def test_numbers_in_the_text_were_printed(name):
    """Every decimal in the text is a printed number, perhaps rounded."""
    _, printed = run_notebook(name)
    printed, so_far = iter(printed), []
    for cell in raw(name):
        if cell["cell_type"] == "code":
            so_far += NUMBER.findall(next(printed))
            continue
        text = "".join(cell["source"])
        for number in NUMBER.findall(text):
            if number in GIVEN.get(name, ["2.7"]):  # 2.7 is e
                continue
            digits = len(number.split(".")[1])
            assert any(
                abs(float(p) - float(number)) <= 0.500001 * 10**-digits
                for p in so_far
            ), number


# What the text says in whole numbers and in words


def says(name, *phrases):
    text = " ".join("\n".join(texts(name)).split())
    for phrase in phrases:
        assert phrase in text, phrase


def test_substitution():
    names, _ = run_notebook("1-substitution")
    logit, data, table = names["logit"], names["data"], names["table"]
    assert np.allclose(names["chance"], logit.predict(data).loc[1])
    assert names["chance"].idxmax() == "car"
    rivals = table["change in %"].drop("train")
    assert np.ptp(rivals) < 1e-9 and rivals.min() > 0
    numbers = data.columns.drop("choice")
    change = (names["higher_fare"][numbers] - data[numbers]).sum()
    assert change.drop("gc_train").eq(0).all()
    assert change["gc_train"] == 10 * len(data)

    # diversion of logit for the same rise for everyone, by hand
    P = logit.predict(data)
    lost = (P["train"] * (1 - P["train"])).sum()
    by_hand = {m: 100 * (P["train"] * P[m]).sum() / lost for m in MODES}
    air, bus, car = (round(by_hand[m]) for m in ("air", "bus", "car"))
    says(
        "1-substitution",
        f"About {air} fly, {bus} take the bus and {car} drive",
    )
    shown = 100 * logit.diversion("gc_train").loc["train"]
    assert np.allclose(shown["air"], by_hand["air"], atol=1e-4)

    wait = logit.willingness_to_pay("b_cost").loc["b_wait"]
    low, high = round(-wait["upper"]), round(-wait["lower"])
    says("1-substitution", f"from about {low} to {high} dollars")
    assert logit.estimates.loc["b_income", "p_value"] > 0.05
    # who is likely to take the train is more likely to drive or take the bus
    together = {m: np.average(P["train"], weights=P[m]) for m in MODES}
    assert together["air"] < min(together["bus"], together["car"])


def test_nested_logit():
    names, _ = run_notebook("2-nested-logit")
    lost, both = names["lost"], names["both"]
    fly = (100 * lost.loc["air"]).round().astype(int)
    p_value = names["nested"].compare(names["logit"]).p_value
    says(
        "2-nested-logit",
        f"predicted that about {fly['logit']} of every 100",
        f"The logit model sent {fly['logit']} of every 100",
        f"about {fly['nested']} instead of {fly['logit']}",
        f"about {1000 * p_value:.0f} in 1,000",
    )
    assert (lost["nested"] > lost["logit"])[["bus", "car"]].all()
    assert np.ptp(both["logit"].drop("train")) < 1e-4
    assert abs(both.loc["bus", "nested"] - both.loc["car", "nested"]) < 1e-4
    assert both.loc["air", "nested"] < both.loc["bus", "nested"]


def by_formula(result, table):
    """Chances from the independent formula in reference.py."""
    p = result.estimates["value"]
    V = {
        m: p.get(f"a_{m}", 0)
        + p["b_cost"] * table[f"gc_{m}"]
        + p["b_wait"] * table[f"ttme_{m}"]
        for m in MODES
    }
    V["air"] = V["air"] + p["b_income"] * table["hinc"]
    nests = {"ground": ["train", "bus", "car"]} if "ground" in p else {}
    lam = {"ground": p["ground"]} if nests else {}
    return reference_probs(V, nests, lam, {"bus": table["bus_runs"]})


def test_fare():
    """An optimizer with its own formula finds the same fares."""
    names, _ = run_notebook("3-decisions")
    data, profits = names["data"], names["profits"]
    found = profits.idxmax()
    says(
        "3-decisions",
        f"raising the fare by {found['logit']} dollars, "
        f"and the nested model by {found['nested']}.",
        f"charge {found['nested']} dollars more?",
        f"almost as much as a rise of {found['nested']},",
    )
    for name, result in names["models"].items():

        def loss(rise):
            table = data.assign(gc_train=data["gc_train"] + rise)
            chances = by_formula(result, table)["train"]
            return -(chances * (data["invc_train"] + rise - 20)).sum()

        best = scipy.optimize.minimize_scalar(
            loss, bounds=(0, 200), method="bounded"
        )
        assert best.success
        assert abs(best.x - found[name]) <= 5
        assert np.allclose(profits[name], [-loss(r) for r in profits.index])
    nested = profits["nested"]
    lost = 100 * (1 - nested[found["logit"]] / nested.max())
    fare = data["invc_train"].mean()
    says(
        "3-decisions",
        f"would cost {lost:.0f}% of the profit",
        f"it was worth {lost:.0f}% of the profit",
        f"The average fare is about {fare:.0f} dollars",
    )
    assert found["nested"] > fare
    assert nested[50] > 0.99 * nested[60]
    assert -names["loss"] > 2 * names["gain"] > 0


def test_bus():
    names, _ = run_notebook("3-decisions")
    data, bus = names["data"], names["bus"]
    for name, result in names["models"].items():
        keep, stop = data, data.assign(bus_runs=0)
        earned = [
            sum(
                (by_formula(result, t)[m] * (data[f"invc_{m}"] - 20)).sum()
                for m in ("train", "bus")
            )
            for t in (keep, stop)
        ]
        assert np.isclose(bus.loc["lost if it stops", name], -np.diff(earned))
    lost = bus.loc["lost if it stops"].round().astype(int)
    says(
        "3-decisions",
        f"only {lost['logit']} dollars in the logit model, "
        f"and {lost['nested']} in the nested model",
        f"between {lost['nested']} and {lost['logit']} dollars",
        f"about {bus.loc['bus earns'].mean().round(-1):.0f} dollars",
    )
    assert 30 < lost.min() and lost.max() < 200


def test_from_scratch():
    names, printed = run_notebook("4-from-scratch")
    result, data = names["result"], names["data"]
    ours = result.estimates.loc[names["names"]]
    np.testing.assert_allclose(names["b"], ours["value"], atol=1e-6)
    np.testing.assert_allclose(names["std_err"], ours["std_err"], rtol=1e-5)
    assert names["loglike"](names["b"]) == pytest.approx(-199.1283687, abs=1e-6)

    # the slope is right for every coefficient, away from the top too
    for start in (np.zeros(6), np.array([1, 1, 1, 0.01, 0.01, 0.01])):
        by_steps = scipy.optimize.approx_fprime(start, names["loglike"], 1e-6)
        slope = names["slope"](start)
        np.testing.assert_allclose(slope, by_steps, rtol=1e-3, atol=0.05)
        by_steps = scipy.optimize.approx_fprime(start, names["slope"], 1e-6)
        curvature = names["curvature"](start)
        np.testing.assert_allclose(-by_steps, curvature, rtol=1e-3, atol=0.05)
    took_train = (data["choice"] == "train").sum()
    says(
        "4-from-scratch",
        f"{took_train} took the train",
        f"{took_train} − {len(data) / 4} = {took_train - len(data) / 4}",
    )
    expected = names["totals"]
    np.testing.assert_allclose(expected["chosen"], expected["expected"])


def test_from_scratch_exercises():
    names, _ = run_notebook("4-from-scratch")
    b = np.array([1, 1, 1, 0.01, 0.01, 0.01])
    for _ in range(7):
        b = b + np.linalg.solve(names["curvature"](b), names["slope"](b))
    np.testing.assert_allclose(b, names["b"], atol=1e-6)

    shorter = {**names["utilities"], "air": names["utilities"]["bus"]}
    shorter["air"] = shorter["air"].replace("bus", "air")
    without = nl.ChoiceModel(shorter, choice="choice").fit(names["data"])
    p_value = names["result"].compare(without).p_value
    says("4-from-scratch", f"a p-value of about {p_value:.2f}")


def test_estimation():
    names, _ = run_notebook("5-estimation")
    nested, logit = names["nested"], names["logit"]
    assert nested.converged and not nested.undetermined and not nested.at_bound
    assert not names["early"].converged
    for row in names["rows"].values():
        assert row["log-likelihood"] == pytest.approx(nested.llf, abs=1e-6)
        assert row["ground"] == pytest.approx(
            nested.estimates.loc["ground", "value"], abs=1e-5
        )

    # cents: only the cost coefficient changes
    ratio = names["in_cents"].estimates["value"] / nested.estimates["value"]
    assert ratio["b_cost"] == pytest.approx(0.01, rel=1e-5)
    np.testing.assert_allclose(ratio.drop("b_cost"), 1, rtol=1e-4)
    assert names["in_cents"].llf == pytest.approx(nested.llf, abs=1e-7)

    # one constant too many
    too_many = names["too_many"]
    assert too_many.converged
    assert set(too_many.undetermined) == {f"a_{m}" for m in MODES}
    assert too_many.llf == pytest.approx(logit.llf, abs=1e-7)
    assert names["gap"] < 1e-6

    # the odd nest
    held, free = names["held"], names["free"]
    assert held.at_bound == {"terminal": 1.0}
    assert held.llf == pytest.approx(logit.llf, abs=1e-6)
    assert logit.llf + 3 < free.llf < nested.llf
    fewer = names["fewer"]
    assert fewer["ground"].drop("train").eq(0).all()
    assert fewer["terminal, free"]["air"] == fewer["terminal, free"]["bus"]
    says(
        "5-estimation",
        f"{fewer['terminal, free']['air']} travellers are less likely to fly",
    )


def test_estimation_free_nest_by_formula():
    """The count of travellers agrees with the formula in reference.py."""
    names, _ = run_notebook("5-estimation")
    p = names["free"].estimates["value"]
    chances = []
    for table in (names["data"], names["dearer"]):
        V = {
            m: p.get(f"a_{m}", 0)
            + p["b_cost"] * table[f"gc_{m}"]
            + p["b_wait"] * table[f"ttme_{m}"]
            for m in MODES
        }
        V["air"] = V["air"] + p["b_income"] * table["hinc"]
        nests = {"terminal": ["air", "train", "bus"]}
        lam = {"terminal": p["terminal"]}
        chances.append(reference_probs(V, nests, lam)["air"])
    fell = (chances[1] - chances[0] < -1e-6).sum()
    assert fell == names["fewer"]["terminal, free"]["air"]


def test_estimation_exercises():
    names, _ = run_notebook("5-estimation")
    data, nests = names["data"], {"ground": ["train", "bus", "car"]}
    income = {
        m: u if m == "air" else u + " + b_income*hinc"
        for m, u in names["utilities"].items()
    }
    with pytest.warns(UserWarning, match="do not determine"):
        result = nl.ChoiceModel(income, "choice", nests).fit(data)
    assert result.undetermined == ["b_income"]
    says("5-estimation", f"falls to −{-result.llf:.2f}")
    for value in (0.3, 0.8):
        held = {"ground": value}
        fit = names["model"].fit(data, lbx=held, ubx=held)
        assert fit.llf < names["nested"].llf - 1


def test_expected_warnings():
    """The cells with problems on purpose really give the warnings."""
    names, _ = run_notebook("5-estimation")
    data = names["data"]
    with pytest.warns(UserWarning, match="did not converge"):
        names["model"].fit(data, ipopt_options={"max_iter": 3})
    with pytest.warns(UserWarning, match="do not determine"):
        nl.ChoiceModel(names["one_more"], choice="choice").fit(data)
    with pytest.warns(UserWarning, match="held at 1"):
        names["odd"].fit(data)
