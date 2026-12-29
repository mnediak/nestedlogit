import nestedlogit as nl

from reference import MODES

QUIET = {"print_level": 0, "sb": "yes"}


def make_model(df, nests, coefficients, **kwargs):
    data = nl.data.SimpleModelData(df)
    return nl.NestedLogitModel(
        data, MODES, nests=nests, coefficients=coefficients, **kwargs
    )


def predict(model, df, params):
    """Probabilities with columns passed in the order the model expects."""
    return model.predict(params, df[model.exog_names])
