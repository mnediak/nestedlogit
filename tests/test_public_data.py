"""The models in the notebooks agree with published and independent results.

Published numbers are from the documentation of R packages:
HC: mlogit 2.0-0, vignette e2.nlogit
Yogurt: logitr 1.2.0, vignette basic_usage
Heating: mlogit 2.0-0, vignette e1.mlogit
"""
import numpy as np
import pytest

import nestedlogit as nl

from notebook_runner import run_notebook
from reference import reference_loglike, reference_probs


@pytest.fixture
def hc():
    return run_notebook("heating-cooling")[0]


@pytest.fixture
def yogurt():
    return run_notebook("yogurt")[0]


@pytest.fixture
def heating():
    return run_notebook("heating")[0]


def choices(names, alternatives, column):
    return {a: (names["data"][column] == a).to_numpy() for a in alternatives}


# Heating and cooling: nested logit

HC_PUBLISHED = {
    "b_ich": -0.005549,
    "b_och": -0.008579,
    "b_icca": -0.002251,
    "b_occa": -0.010895,
    "b_inc_room": -0.378971,
    "b_inc_cool": 0.249575,
    "a_cool": -6.000415,
    "lam": 0.585922,
}
HC_PUBLISHED_STD_ERR = {
    "b_ich": 0.001442,
    "b_och": 0.002553,
    "b_icca": 0.001444,
    "b_occa": 0.012198,
    "b_inc_room": 0.099631,
    "b_inc_cool": 0.059213,
    "a_cool": 5.562423,
    "lam": 0.179708,
}


def hc_probs(names, value):
    """The probabilities of the published model, without nestedlogit."""
    df = names["data"]
    cooling = ["gcc", "ecc", "erc", "hpc"]
    V = {}
    for system in cooling + ["gc", "ec", "er"]:
        V[system] = (
            value["b_ich"] * df["ich_" + system]
            + value["b_och"] * df["och_" + system]
        )
        if system in cooling:
            V[system] = (
                V[system]
                + value["a_cool"]
                + value["b_icca"] * df["icca"]
                + value["b_occa"] * df["occa"]
                + value["b_inc_cool"] * df["income"]
            )
        if system in ("erc", "er"):
            V[system] = V[system] + value["b_inc_room"] * df["income"]
    nests = {"cool": cooling, "no_cool": ["gc", "ec", "er"]}
    return reference_probs(V, nests, dict.fromkeys(nests, value["lam"]))


def test_hc_data(hc):
    assert hc["data"].shape == (250, 18)
    assert hc["data"].notna().all().all()


@pytest.mark.parametrize("name", HC_PUBLISHED)
def test_hc_estimates(hc, name):
    value = hc["nested"].estimates.loc[name, "value"]
    assert value == pytest.approx(HC_PUBLISHED[name], rel=2e-4)


def test_hc_loglike(hc):
    result = hc["nested"]
    assert result.converged
    assert result.llf == pytest.approx(-178.1247, abs=1e-4)
    probs = hc_probs(hc, result.estimates["value"])
    independent = reference_loglike(probs, choices(hc, probs, "depvar"))
    assert result.llf == pytest.approx(independent, abs=1e-8)


def test_hc_probabilities(hc):
    probs = hc_probs(hc, hc["nested"].estimates["value"])
    predicted = hc["nested"].predict(hc["data"])
    for system, expected in probs.items():
        np.testing.assert_allclose(predicted[system], expected, atol=1e-10)


def test_hc_nest_test(hc):
    test = hc["nested"].compare(hc["logit"])
    assert test.statistic == pytest.approx(4.323, abs=6e-4)
    assert test.p_value == pytest.approx(0.038, abs=6e-4)
    # BIC prefers logit, as the text says
    assert hc["logit"].bic < hc["nested"].bic


def test_hc_diversion(hc):
    """A small change of the cost, with the independent formula."""
    value = hc["nested"].estimates["value"]
    before = hc_probs(hc, value)
    up = {**hc, "data": hc["data"].copy()}
    up["data"]["ich_gcc"] += 0.001
    gain = {k: (v - before[k]).sum() for k, v in hc_probs(up, value).items()}
    kept = sum(gain[system] for system in ("ecc", "erc", "hpc"))
    kept = -100 * kept / gain["gcc"]
    shown = hc["lost"].loc[["ecc", "erc", "hpc"]].sum()
    assert shown["nested"] == pytest.approx(kept, abs=1e-2)
    assert shown.round().to_dict() == {"logit": 81, "nested": 85}


@pytest.mark.parametrize(
    "tree, llf, lambdas",
    [
        # 0.6299 is the published test statistic against one lambda
        ("two lambdas", -178.1247 + 0.6299 / 2, {}),
        ("room or central", -180.0231, {"lam": 1.362007}),
        ("heat pump apart", -180.2633, {}),
    ],
)
def test_hc_other_trees(hc, tree, llf, lambdas):
    result = hc["others"][tree]
    assert result.converged
    assert result.llf == pytest.approx(llf, abs=2e-4)
    for name, expected in lambdas.items():
        value = result.estimates.loc[name, "value"]
        assert value == pytest.approx(expected, rel=2e-4)


def test_hc_published_std_err_use_the_slopes(hc):
    """The notebook says why the published standard errors are different."""
    estimates = hc["nested"].estimates
    chosen = choices(hc, hc["utilities"], "depvar")

    def loglike_by_house(value):
        probs = hc_probs(hc, value)
        return np.log(sum(probs[a] * chosen[a] for a in probs))

    slopes = []
    for name in HC_PUBLISHED_STD_ERR:
        step = 1e-3 * estimates.loc[name, "std_err"]
        up, down = estimates["value"].copy(), estimates["value"].copy()
        up[name] += step
        down[name] -= step
        change = loglike_by_house(up) - loglike_by_house(down)
        slopes.append(change / (2 * step))
    slopes = np.array(slopes)
    std_err = np.sqrt(np.diag(np.linalg.inv(slopes @ slopes.T)))
    published = list(HC_PUBLISHED_STD_ERR.values())
    np.testing.assert_allclose(std_err, published, rtol=5e-4)


# Yogurt: ordinary logit


def test_yogurt_data(yogurt):
    assert yogurt["long"].shape == (9648, 7)
    assert len(yogurt["data"]) == 2412
    assert yogurt["data"]["id"].nunique() == 100


@pytest.mark.parametrize(
    "name, value, std_err",
    [
        ("b_price", -0.3665845, 0.02436607),
        ("b_feat", 0.4914335, 0.12006301),
        ("a_hiland", -3.7156002, 0.14541901),
        ("a_weight", -0.6411843, 0.05449827),
        ("a_yoplait", 0.7345712, 0.08064420),
    ],
)
def test_yogurt_estimates(yogurt, name, value, std_err):
    ours = yogurt["result"].estimates.loc[name]
    assert ours["value"] == pytest.approx(value, abs=2e-6)
    assert ours["std_err"] == pytest.approx(std_err, rel=1e-4)


def test_yogurt_fit(yogurt):
    result = yogurt["result"]
    assert result.converged
    assert result.llf == pytest.approx(-2656.8878779, abs=1e-6)
    assert result.aic == pytest.approx(5323.7757559, abs=1e-5)
    assert result.bic == pytest.approx(5352.7168000, abs=5e-5)


def test_yogurt_order_does_not_matter(yogurt):
    """Shuffled rows of the long table, and brands in reverse."""
    long = yogurt["long"].drop(columns="alt").sample(frac=1, random_state=1)
    data = nl.long_to_wide(
        long, person="obsID", alternative="brand", chosen="choice"
    )
    utilities = dict(reversed(list(yogurt["utilities"].items())))
    result = nl.ChoiceModel(utilities, choice="choice").fit(data)
    expected = yogurt["result"].estimates["value"]
    ours = result.estimates["value"].loc[expected.index]
    np.testing.assert_allclose(ours, expected, rtol=1e-5)
    assert result.llf == pytest.approx(yogurt["result"].llf, abs=1e-7)


def test_yogurt_base_brand_does_not_matter(yogurt):
    """Compared with Yoplait instead of Dannon."""
    utilities = {
        brand: f"b_price*price_{brand} + b_feat*feat_{brand}"
        + ("" if brand == "yoplait" else f" + a_{brand}")
        for brand in yogurt["brands"]
    }
    result = nl.ChoiceModel(utilities, choice="choice").fit(yogurt["data"])
    old, new = yogurt["result"].estimates["value"], result.estimates["value"]
    assert new["a_dannon"] == pytest.approx(-old["a_yoplait"], abs=1e-5)
    assert new["a_weight"] == pytest.approx(
        old["a_weight"] - old["a_yoplait"], abs=1e-5
    )
    np.testing.assert_allclose(
        result.predict(yogurt["data"])[yogurt["brands"]],
        yogurt["result"].predict(yogurt["data"])[yogurt["brands"]],
        atol=1e-6,
    )


def test_yogurt_units_do_not_matter(yogurt):
    """Prices divided by 100: the coefficient is 100 times as large."""
    prices = ["price_" + brand for brand in yogurt["brands"]]
    data = yogurt["data"].copy()
    data[prices] /= 100
    result = nl.ChoiceModel(yogurt["utilities"], choice="choice").fit(data)
    old = yogurt["result"].estimates.loc["b_price"]
    new = result.estimates.loc["b_price"]
    assert new["value"] == pytest.approx(100 * old["value"], rel=1e-5)
    assert new["std_err"] == pytest.approx(100 * old["std_err"], rel=1e-4)
    assert result.llf == pytest.approx(yogurt["result"].llf, abs=1e-7)


# Heating: ordinary logit


def test_heating_data(heating):
    assert heating["data"].shape == (900, 21)
    assert heating["data"].notna().all().all()


@pytest.mark.parametrize(
    "model, name, value, std_err",
    [
        ("costs_only", "b_ic", -0.0062319, 0.0003528),
        ("costs_only", "b_oc", -0.0045801, 0.0003222),
        ("result", "a_ec", 1.6588459, 0.4484194),
        ("result", "a_er", 1.8534370, 0.3619551),
        ("result", "a_gc", 1.7109793, 0.2267421),
        ("result", "a_gr", 0.3082633, 0.2065922),
        ("result", "b_ic", -0.0015332, 0.0006209),
        ("result", "b_oc", -0.0069964, 0.0015541),
    ],
)
def test_heating_estimates(heating, model, name, value, std_err):
    ours = heating[model].estimates.loc[name]
    assert ours["value"] == pytest.approx(value, rel=1e-5, abs=1e-7)
    assert ours["std_err"] == pytest.approx(std_err, rel=1e-5, abs=1e-7)


def heating_loglike(heating, fitted):
    """The log-likelihood at the estimates, without nestedlogit."""
    df, value = heating["data"], fitted.estimates["value"]
    V = {
        s: value.get("a_" + s, 0.0)
        + value["b_ic"] * df["ic_" + s]
        + value["b_oc"] * df["oc_" + s]
        for s in heating["systems"]
    }
    probs = reference_probs(V, {}, {})
    return reference_loglike(probs, choices(heating, V, "depvar"))


def test_heating_loglike(heating):
    assert heating["costs_only"].llf == pytest.approx(-1095.2, abs=0.05)
    for fitted in (heating["costs_only"], heating["result"]):
        assert fitted.converged
        independent = heating_loglike(heating, fitted)
        assert fitted.llf == pytest.approx(independent, abs=1e-8)


def test_heating_worth_of_savings(heating):
    for model, expected in {"costs_only": 0.7349453, "result": 4.563385}.items():
        value = heating[model].estimates["value"]
        worth = value["b_oc"] / value["b_ic"]
        assert worth == pytest.approx(expected, rel=1e-5)


SYSTEMS = ["hp", "ec", "er", "gc", "gr"]


@pytest.mark.parametrize(
    "column, shares",
    [
        ("today", [0.05555556, 0.07111111, 0.09333333, 0.63666667, 0.14333333]),
        ("rebate", [0.06446230, 0.07045486, 0.09247026, 0.63064443, 0.14196814]),
    ],
)
def test_heating_shares(heating, column, shares):
    ours = heating["shares"].loc[SYSTEMS, column]
    np.testing.assert_allclose(ours, shares, atol=1e-6)


def test_heating_costs_only_shares(heating):
    ours = heating["costs_only"].predict(heating["data"]).mean()[SYSTEMS]
    published = [0.08718915, 0.10413057, 0.05141477, 0.51695653, 0.24030898]
    np.testing.assert_allclose(ours, published, atol=1e-6)


def test_heating_base_system_does_not_matter(heating):
    """Compared with gas in each room; also the answer to exercise 1."""
    utilities = {
        s: utility if s == "gr" else f"a_{s} + {utility}"
        for s, utility in heating["costs"].items()
    }
    result = nl.ChoiceModel(utilities, choice="depvar").fit(heating["data"])
    published = {
        "a_ec": 1.350582664,
        "a_er": 1.545173687,
        "a_gc": 1.402716023,
        "a_hp": -0.308263280,
        "b_ic": -0.001533153,
        "b_oc": -0.006996368,
    }
    for name, value in published.items():
        ours = result.estimates.loc[name, "value"]
        assert ours == pytest.approx(value, rel=1e-5)


def test_heating_income(heating):
    """An effect of income for each system but one: exercise 2."""
    utilities = {
        s: utility if s == "hp" else f"{utility} + b_income_{s}*income"
        for s, utility in heating["with_constants"].items()
    }
    result = nl.ChoiceModel(utilities, choice="depvar").fit(heating["data"])
    gain = 2 * (result.llf - heating["result"].llf)
    assert gain == pytest.approx(4.680, abs=6e-4)


# The functions for decisions agree with calculations by hand


def test_yogurt_functions(yogurt):
    result, data = yogurt["result"], yogurt["data"]
    value = result.estimates["value"]
    shown = result.willingness_to_pay("b_price").loc["b_feat"]
    assert shown["value"] == pytest.approx(-value["b_feat"] / value["b_price"])
    assert shown[["lower", "upper"]].round(2).tolist() == [0.64, 2.04]

    P = result.predict(data)
    lost = (P["yoplait"] * (1 - P["yoplait"])).sum()
    for brand, expected in {"dannon": 60, "weight": 36, "hiland": 5}.items():
        by_hand = 100 * (P["yoplait"] * P[brand]).sum() / lost
        assert round(by_hand) == expected
        by_package = 100 * result.diversion("price_yoplait").loc["yoplait"]
        assert by_package[brand] == pytest.approx(by_hand, abs=1e-3)
    own = value["b_price"] * (
        P["yoplait"] * (1 - P["yoplait"]) * data["price_yoplait"]
    ).sum() / P["yoplait"].sum()
    assert own == pytest.approx(-2.32, abs=5e-3)


def test_heating_functions(heating):
    result = heating["result"]
    value = result.estimates["value"]
    shown = result.willingness_to_pay("b_ic").loc["b_oc"]
    assert shown["value"] == pytest.approx(-value["b_oc"] / value["b_ic"])
    assert shown[["lower", "upper"]].round(2).tolist() == [-8.78, -0.35]
    test = result.compare(heating["costs_only"])
    assert (test.df, round(test.statistic, 1)) == (4, 174.0)
    assert test.p_value < 1e-4
