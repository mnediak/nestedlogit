"""Models with utilities written as equations."""
from collections import Counter
from collections.abc import Mapping
from copy import copy
import textwrap
import warnings

import numpy as np
import pandas as pd

from . import formula, slips
from .data import (
    AbstractModelData,
    SimpleModelData,
    as_frame,
    column_name,
    column_names,
    label_text,
    to_dataframe,
)
from .model import NestedLogitModel
from .nestspec import NestSpec
from .results import AFTER_FIT, ModelResults
from .util import invert_information, name_hint, nearly_same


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
        used = self._needed_columns()
        self._table = df[used]
        self._table_columns = list(df.columns)
        # not the data themselves, which can be large
        self._unused = slips.fingerprints(
            df, [c for c in df.columns if c not in used]
        )

    def _needed_columns(self):
        behind = [self._columns_behind(name) for name in self.exog_names]
        return list(dict.fromkeys(sum(behind, [])))

    def _columns_behind(self, exog_name):
        if exog_name not in self.expressions:
            return [exog_name]
        return formula.names(formula.parse(exog_name))

    def _fitted_table(self):
        return self._table, super()._fitted_table()[1]

    def _fitted_labels(self):
        return self._table.index

    def _table_slips(self, data):
        used = self._needed_columns()
        return slips.misspelt_columns(
            data, self._table_columns, used
        ) or slips.ignored_changes(data, self._table, self._unused, used)

    def _surplus_slips(self, after, before):
        used = self._needed_columns()
        before = self._table if before is None else before
        found = [
            message
            for table in (after, before)
            for message in slips.misspelt_columns(
                table, self._table_columns, used
            )
        ]
        if not found and slips.same_values(after, before, used):
            found = [
                "The two tables are the same in every column that the model "
                f"uses, so the surplus is 0. It uses {used}"
            ]
        return list(dict.fromkeys(found))

    def _with_expressions(self, df):
        new = {text: formula.evaluate(text, df) for text in self.expressions}
        return pd.concat([df, pd.DataFrame(new, index=df.index)], axis=1)

    def _exog_array(self, exog):
        if not isinstance(exog, (pd.DataFrame, Mapping)):
            raise ValueError(
                "Pass a table with the columns that the utilities use, not a "
                f"{type(exog).__name__}"
            )
        df = as_frame(exog)
        known = column_names(df)
        needed = self._needed_columns()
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
        model.show()  # the model
        model.check(data)  # the data, and how the model uses them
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
        for name, value, example in [
            ("nests", nests, "{'public': ['train', 'bus']}"),
            ("availability", availability, "{'car': 'has_car'}"),
            ("nest_params", nest_params, "{'lam': ['public', 'private']}"),
        ]:
            if not isinstance(value, Mapping):
                raise ValueError(f"{name} must be a dict, such as {example}")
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

    def __getattr__(self, name):
        """Only for names that don't exist: says where results are."""
        if not name.startswith("_"):
            if name in AFTER_FIT or hasattr(ModelResults, name):
                raise AttributeError(
                    f"'{name}' belongs to the results, not to the model. Keep "
                    f"what fit returns: result = model.fit(data), and then "
                    f"use result.{name}"
                )
        raise AttributeError(f"ChoiceModel has no attribute '{name}'")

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
            f"Nest '{nest}' contains '{nest}'. Give the nest a name that is "
            f"not an alternative, such as '{nest}_nest'"
            for nest, members in self.nests.items()
            if nest in members and not isinstance(members, str)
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
        if not separate and choice in df.columns:
            chosen = set(df[choice].dropna().map(label_text))
            nests = [name for name in self.nests if name in chosen]
            if nests:
                raise ValueError(
                    f"{nests} was chosen in the data, but is the name of a "
                    "nest. Give the nest a name that is not an alternative"
                )
        with warnings.catch_warnings():
            # already given when the ChoiceModel was made
            warnings.filterwarnings("ignore", ".*can't determine its lambda")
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

    def _terms_by_alternative(self, model):
        """The coefficients as opposite_signs takes them, no constants."""
        found = {}
        for coef, spec in model.coefs.items():
            for text, names in spec.items():
                if text is None:
                    continue
                sign, columns = 1, [text]
                if text in model.expressions:
                    tree = formula.parse(text)
                    sign, columns = formula.sign(tree), formula.names(tree)
                if not columns:
                    continue
                for name in names:
                    found.setdefault(coef, []).extend(
                        (a, sign, columns) for a in self._members(name)
                    )
        return found

    def _doubts(self, model, df, all_of_them=False):
        """
        Things that are allowed but are probably mistakes.
        model: from build(df).
        all_of_them: also those that are often meant, for check.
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
        found = self._terms_by_alternative(model)
        doubts += slips.opposite_signs(found)
        copied = slips.other_columns(found, self.alternatives, columns)
        doubts += copied.values()
        if all_of_them:
            forgotten = slips.left_out(found, self.alternatives, df)
            doubts += [m for c, m in forgotten.items() if c not in copied]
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

    def __repr__(self):
        return self._description()

    def show(self):
        """Prints the utilities, the nests and the availability."""
        print(self._description())

    def _description(self):
        lines = ["Utilities"]
        width = max(len(name) for name in self.utilities)
        for name, equation in self.utilities.items():
            line = f"  {name:<{width}}  {' '.join(equation.split())}"
            if name in self.nests:
                members = ", ".join(self._members(name))
                line += f"  (added to each of: {members})"
            lines.append(line)

        lines += ["", "Nests"]
        shared = {n: p for p, nests in self.nest_params.items() for n in nests}
        inside = {m for members in self.nests.values() for m in members}

        def tree(name, depth):
            line = "  " * depth + name
            if name in self.nests:
                line += f"  (lambda: {shared.get(name, name)})"
            lines.append(line)
            for member in self.nests.get(name, []):
                tree(member, depth + 1)

        if self.nests:
            for name in dict.fromkeys([*self.nests, *self.alternatives]):
                if name not in inside:
                    tree(name, 1)
        else:
            lines.append("  none")

        lines += ["", "Choice"]
        if isinstance(self.choice, dict):
            lines += [f"  {a}: column '{c}'" for a, c in self.choice.items()]
        else:
            lines.append(f"  the name in column '{self.choice}'")
        lines += ["", "Availability"]
        lines += [
            f"  {a}: where column '{c}' is 1"
            for a, c in self.availability.items()
        ]
        if len(self.availability) < len(self.alternatives):
            others = "the others: " if self.availability else ""
            lines.append(f"  {others}always")
        return "\n".join(lines)

    def check(self, data):
        """
        Prints how the model would use these data, and what to correct before
        estimating. Nothing is estimated. Mistakes are printed, not raised.
        """
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                df = self._table(data)
                model = self.build(df)
        except ValueError as error:
            print("Correct this, then run check again:")
            print(self._bullets(str(error).split("\n")))
            return
        doubts = [str(w.message) for w in caught]
        doubts += self._doubts(model, df, all_of_them=True)
        unknown = self._undetermined(model, df)
        if unknown:
            doubts.append(
                f"No data of this kind can determine {unknown}. Common "
                "causes: a constant for every alternative, a variable that is "
                "the same for all alternatives, a repeated variable, or a "
                "nest with one alternative"
            )
        print(self._data_text(model, df))
        if doubts:
            print("\nLook at these before estimating:")
            print(self._bullets(doubts))
        else:
            print("\nNo problems found.")

    @staticmethod
    def _bullets(messages):
        return "\n".join(
            textwrap.fill(
                message, 78, initial_indent="  - ", subsequent_indent="    "
            )
            for message in messages
        )

    def _data_text(self, model, df):
        counts = model.data.data[model.endog_names]
        total = counts.sum(axis=1)
        rows = []
        for name, column in model.classes.items():
            offered = total
            if name in self.availability:
                there = df[column_name(self.availability[name])]
                offered = total[there.to_numpy(dtype=float) > 0]
            rows.append((counts[column].sum(), offered.sum()))
        table = pd.DataFrame(
            rows, index=list(model.classes), columns=["chosen", "offered"]
        )
        # counts can be fractions, if they are weights
        whole = (table == table.round()).all(axis=None)
        table = table.astype("int64") if whole else table.round(2)
        percent = 100 * table["chosen"] / total.sum()
        table.insert(1, "percent", percent.round(1))
        size = f"{total.sum():.2f}".rstrip("0").rstrip(".")
        lines = [f"{len(df)} rows, {size} choices", "", table.to_string()]

        def item(name, text):
            return textwrap.fill(
                f"  {name:<{width}}  {text}",
                78,
                subsequent_indent=" " * (width + 4),
                break_long_words=False,
            )

        width = max(len(name) for name in model.param_names)
        lines += ["", "Coefficients"]
        for coef, spec in model.coefs.items():
            parts = [
                f"{'constant' if text is None else text} "
                f"({', '.join(names)})"
                for text, names in spec.items()
            ]
            lines.append(item(coef, "; ".join(parts)))
        if self.nests:
            lines += ["", "Nest parameters"]
            for param, nests in model.nest_params.items():
                lines.append(item(param, f"lambda of {', '.join(nests)}"))
        used = model.data.data.columns
        choice = self._choice_columns()
        roles = list(choice.values() if isinstance(choice, dict) else [choice])
        for text in model.expressions:
            roles += formula.names(formula.parse(text))
        unused = [c for c in df.columns if c not in used and c not in roles]
        if unused:
            names = model._columns_text(unused)
            text = f"Columns not used: {names}"
            lines += ["", textwrap.fill(text, 78, subsequent_indent="  ")]
        return "\n".join(lines)

    def _undetermined(self, model, df):
        """
        Coefficients that people's choices could not determine, whatever they
        chose. Found from the information that the choices would give on
        average if some made-up coefficients were true.
        model: from build(df).
        """
        rng = np.random.default_rng(0)
        num_coefs = len(model.coefs)
        num_nests = model.num_params - num_coefs
        free = np.full(model.num_params, True)
        params = np.repeat([0.0, 0.8], [num_coefs, num_nests])
        _, scale, shift = model._centered_information(params, free)
        # so that each term changes the utilities by about 1
        size = np.sqrt(model.num_choices / np.where(scale > 0, scale, np.inf))
        counts = model.data.data[model.endog_names].sum(axis=1).to_numpy()
        q = rng.uniform(0.3, 1, model.num_params) * size
        q *= rng.choice([-1, 1], model.num_params)
        q[num_coefs:] = rng.uniform(0.6, 0.9, num_nests)
        table = model.data.data.astype(float)
        table[model.endog_names] = model.predict(
            shift @ q, df, total_counts=counts
        )[model.endog_names]
        expected = copy(model)
        expected.data = SimpleModelData(table)
        info, scale, shift = expected._centered_information(shift @ q, free)
        known = invert_information(info, scale, shift)[1]
        return [n for n, k in zip(model.param_names, known) if not k]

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
