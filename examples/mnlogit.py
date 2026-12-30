import shutil
import sys

import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
import statsmodels.api as sms

import nestedlogit

ns = 500
nc = 3
nf = 4
X, y = make_classification(
    n_samples=ns,
    n_features=nf,
    n_informative=3,
    n_redundant=0,
    n_classes=nc,
    random_state=2,
)
# No penalty: alpha=0, or C=np.inf in scikit-learn before 1.10
has_alpha = "alpha" in LogisticRegression().get_params()
no_penalty = {"alpha": 0} if has_alpha else {"C": np.inf}
model = LogisticRegression(**no_penalty, fit_intercept=False)
model.fit(X, y)
print("model.coef_:")
print(model.coef_)
print("normalized model.coef_:")
for i in range(1, nc):
    print(model.coef_[i] - model.coef_[0])
model = sms.MNLogit(y, X)
res = model.fit()
print("statsmodels.api.MNLogit:")
print(res.summary())

yy = np.zeros((len(y), nc))
yy[np.arange(len(y)), y] = 1.0
# compiled code is faster, but needs gcc and does not work with it on Windows
casadi_function_opts = {}
if sys.platform != "win32" and shutil.which("gcc"):
    casadi_function_opts = {
        "jit": True,
        "compiler": "shell",
        "jit_options": {"compiler": "gcc", "flags": ["-O3"]},
    }
nmodel = nestedlogit.NestedLogitModel(
    nestedlogit.data.SimpleModelData((yy, X)),
    classes={i: f"y{i}" for i in range(nc)},
    coefficients={
        f"y{i}_x{j}": {f"x{j}": [i]} for i in range(1, nc) for j in range(nf)
    },
    casadi_function_opts=casadi_function_opts,
)
res = nmodel.fit()
res.use_fit_null()

print("nestedlogit.NestedLogitModel:")
print(res.summary())
