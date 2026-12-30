"""Models with utilities written as equations."""
from collections import Counter
from collections.abc import Mapping
import warnings

import pandas as pd

from . import formula
from .data import AbstractModelData, column_name, column_names, to_dataframe
from .model import NestedLogitModel
from .nestspec import NestSpec
from .util import name_hint, nearly_same


class WrittenModel(NestedLogitModel):
    """
    The NestedLogitModel that ChoiceModel makes for one table. Attributes can
    be expressions of columns, such as "log(cost)", also in predict.
    """

    # used in the summary
    title = "ChoiceModel"

    def __init__(self, df, expressions, *args, **kwargs):
        """expressions: the attributes that are not columns of df."""
        self.expressions = list(expressions)
        super().__init__(self._with_expressions(df), *args, **kwargs)

    def _with_expressions(self, df):
        new = {text: formula.evaluate(text, df) for text in self.expressions}
        return pd.concat([df, pd.DataFrame(new, index=df.index)], axis=1)

    def _exog_array(self, exog):
        if not isinstance(exog, (pd.DataFrame, Mapping)):
            raise ValueError(
                "Pass a table with the columns that the utilities use, not a "
                f"{type(exog).__name__}"
            )
        df = pd.DataFrame(exog)
        known = column_names(df)
        needed = [n for n in self.exog_names if n not in self.expressions]
        for text in self.expressions:
            needed += formula.names(formula.parse(text))
        needed = list(dict.fromkeys(needed))
        missing = [name_hint(n, known) for n in needed if n not in known]
        if missing:
            raise ValueError(
                f"The table has no column named {', '.join(missing)}. The "
                f"model uses {needed}"
            )
        df = to_dataframe(df.iloc[:, [n in needed for n in known]])
        return super()._exog_array(self._with_expressions(df))


class ChoiceModel:
    """
    Logit or nested logit with utilities written as equations:

        model = ChoiceModel(
            utilities={
                "train": "a_train + b_cost*cost_train",
                "bus": "a_bus + b_cost*cost_bus",
                "car": "b_cost*cost_car",
            },
            nests={"public": ["train", "bus"]},
            choice="mode",
        )
        result = model.fit(data)

    A name that is a column of the data is data. Any other name is a
    coefficient to estimate, and the same name is the same coefficient
    everywhere. Every term needs exactly one coefficient. One that stands
    alone is a constant.
    """

    def __init__(
        self, utilities, choice, nests={}, availability={}, nest_params={}
    ):
        """
        utilities: dict, each entry is (alternative: equation). Equations can
            use + - * / ** and log, exp, sqrt and abs of columns. "0" is a
            utility of zero. A nest can have one too, which is added to the
            utility of each of its members.
        choice: name of the column with the name of the chosen alternative,
            or a dict {alternative: column} for columns with 1 or 0, or the
            number of times each alternative was chosen.
        nests: dict, each entry is (nest: alternatives or nests in it). Its
            parameter, lambda, has the name of the nest.
        availability: dict, each entry is (alternative: column with 1 or 0).
            Alternatives that are left out are always available.
        nest_params: dict {name: nests}, for nests that share one lambda.
        """
        if not isinstance(utilities, Mapping) or not utilities:
            raise ValueError(
                "utilities must be a dict, such as {'bus': 'b_cost*cost_bus'}"
            )
        self.utilities = dict(utilities)
        self.nests = {
            nest: members if isinstance(members, str) else list(members)
            for nest, members in dict(nests).items()
        }
        self.availability = dict(availability)
        self.nest_params = dict(nest_params)
        self.alternatives = [n for n in self.utilities if n not in self.nests]
        self.choice = choice
        if isinstance(choice, Mapping):
            self.choice = dict(choice)
        self._check_names()
        self._trees = self._collect(formula.parse)

    def _check_names(self):
        messages = [
            f"The name of an alternative must be text: '{name}', not {name!r}"
            for name in self.utilities
            if not isinstance(name, str)
        ]
        known = [*self.utilities, *self.nests]
        messages += [
            f"Nest '{nest}' contains {name_hint(name, known)}, which has no "
            'utility. Add one, "0" if it is zero'
            for nest, members in self.nests.items()
            if not isinstance(members, str)
            for name in members
            if name not in known
        ]
        messages += [
            f"availability has {name_hint(name, self.alternatives)}, which "
            "is not an alternative"
            for name in self.availability
            if name not in self.alternatives
        ]
        if self.choice is None:
            messages.append("choice must name the column with the choices")
        if isinstance(self.choice, dict):
            if set(self.choice) != set(self.alternatives):
                messages.append(
                    "choice needs a column for each of the alternatives "
                    f"{self.alternatives}, not {list(self.choice)}"
                )
        if messages:
            raise ValueError("\n".join(messages))
        # reports nests that overlap or form a cycle
        NestSpec(self.nests, self.alternatives)

    def _collect(self, function):
        """
        Calls function(equation) for every utility. Reports all the errors
        together, each with the name of the utility.
        """
        results, messages = {}, []
        for name, equation in self.utilities.items():
            try:
                results[name] = function(equation)
            except ValueError as error:
                messages.append(f"Utility of '{name}': {error}")
        if messages:
            raise ValueError("\n".join(messages))
        return results

    def _table(self, data):
        if isinstance(data, AbstractModelData):
            raise ValueError("Pass the table itself, such as a DataFrame")
        return to_dataframe(data)

    def _choice_columns(self):
        """Dict, each entry is (alternative: column), or one column name."""
        if isinstance(self.choice, dict):
            return {a: column_name(self.choice[a]) for a in self.alternatives}
        return column_name(self.choice)

    def terms(self, data):
        """
        Dict, each entry is (alternative or nest: its terms). A term is
        (coefficient, what it is multiplied by, or None for a constant).
        """
        columns = list(self._table(data).columns)
        choice = self._choice_columns()
        reserved = choice.values() if isinstance(choice, dict) else [choice]

        def split(equation):
            tree = formula.parse(equation)
            for name in formula.names(tree):
                if name in reserved and name in columns:
                    raise ValueError(
                        f"'{name}' has the choices, so it can't be used to "
                        "explain them"
                    )
            return formula.terms(tree, columns)

        return self._collect(split)

    def _members(self, name):
        """The alternatives in a nest, at any depth, or [name]."""
        if name not in self.nests:
            return [name]
        return [a for m in self.nests[name] for a in self._members(m)]

    def _coefficients(self, terms):
        """The coefficients as NestedLogitModel takes them."""
        coefs = {}
        for name, found in terms.items():
            for coef, text in found:
                coefs.setdefault(coef, {}).setdefault(text, []).append(name)
        messages = []
        for coef, spec in coefs.items():
            for text, users in spec.items():
                times = Counter(a for n in users for a in self._members(n))
                twice = [a for a, n in times.items() if n > 1]
                if twice:
                    term = coef if text is None else f"{coef}*({text})"
                    messages.append(
                        f"'{term}' is in the utility of {twice} and of a "
                        "nest around it, so it would count twice. Remove one"
                    )
        if messages:
            raise ValueError("\n".join(messages))
        return coefs

    def build(self, data):
        """The NestedLogitModel for these data, without estimating it."""
        df = self._table(data)
        coefs = self._coefficients(self.terms(df))
        texts = dict.fromkeys(t for spec in coefs.values() for t in spec)
        choice = self._choice_columns()
        separate = isinstance(choice, dict)
        with warnings.catch_warnings():
            # already given when the ChoiceModel was made
            warnings.filterwarnings("ignore", ".*has no siblings")
            return WrittenModel(
                df,
                [t for t in texts if t is not None and t not in df.columns],
                choice if separate else self.alternatives,
                nests=self.nests,
                availability_vars=self.availability,
                coefficients=coefs,
                nest_params=self.nest_params,
                choice=None if separate else choice,
            )

    def _doubts(self, model, df):
        """
        Things that are allowed but are probably mistakes.
        model: from build(df).
        """
        columns = list(df.columns)
        doubts = []
        users = {
            coef: list(dict.fromkeys(sum(spec.values(), [])))
            for coef, spec in model.coefs.items()
        }
        for coef, where in users.items():
            similar = [c for c in columns if nearly_same(coef, c)]
            if similar:
                doubts.append(
                    f"'{coef}' (in {where}) is estimated as a coefficient, "
                    f"but looks like the column '{similar[0]}'. If you meant "
                    "the column, correct the name and give it a coefficient"
                )
            for other, elsewhere in users.items():
                digits = [
                    "".join(c for c in name if not c.isdigit())
                    for name in (coef, other)
                ]
                if (
                    len(where) == 1 < len(elsewhere)
                    and digits[0] != digits[1]
                    and nearly_same(coef, other)
                ):
                    doubts.append(
                        f"'{coef}' (in {where}) and '{other}' (in "
                        f"{elsewhere}) are separate coefficients. If they "
                        "should be the same, correct the name"
                    )
        chosen = model.data.data[model.endog_names].sum()
        doubts += [
            f"Nobody chose {name_hint(name, self.nests)}, so the data say "
            "little or nothing about its utility"
            for name in model.classes
            if chosen[model.classes[name]] == 0
        ]
        doubts += [
            f"'avail_{name}' says that '{name}' was not always available, "
            "but availability does not use it"
            for name in self.alternatives
            if name not in self.availability
            and f"avail_{name}" in columns
            and (df[f"avail_{name}"] == 0).any()
        ]
        return doubts

    def fit(self, data, **options):
        """
        Estimates the model. data: a table with one row for each choice.
        options: start_params, lbx, ubx, ipopt_options, enforce_nest_order
            and verbose, as in NestedLogitModel.fit.

        Returns the results: print them, or use result.estimates and
        result.predict(data).
        """
        df = self._table(data)
        model = self.build(df)
        for doubt in self._doubts(model, df):
            warnings.warn(doubt, stacklevel=2)
        return model.fit(**options)
