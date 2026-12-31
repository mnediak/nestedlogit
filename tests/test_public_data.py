"""The models in the notebooks agree with published and independent results.

Published numbers are from the documentation of R packages:
HC: mlogit 2.0-0, vignette e2.nlogit
Yogurt: logitr 1.2.0, vignette basic_usage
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
    assert hc["nested"].nest_llr == pytest.approx(4.323, abs=6e-4)
    assert hc["nested"].nest_llr_pvalue == pytest.approx(0.038, abs=6e-4)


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
