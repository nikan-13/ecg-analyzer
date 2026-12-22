"""Run from repository root. No test labels used for model selection."""

import os

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "2"
from time import perf_counter
import json
import sys
import warnings
import joblib
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.base import clone
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, Perceptron
from sklearn.ensemble import (
    RandomForestClassifier,
    BaggingClassifier,
    GradientBoostingClassifier,
    StackingClassifier,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import PredefinedSplit, ParameterSampler
from sklearn.metrics import roc_auc_score
from src.benchmark_data import dataset, DATA, OUT, LABELS

SEED = 42
CACHE = DATA / "benchmark"
CACHE.mkdir(exist_ok=True)
db, fold, y = dataset()
x = pd.read_pickle(DATA / "features.pkl").to_numpy()
tr, va, te = fold <= 8, fold == 9, fold == 10
prep = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
X = prep.fit_transform(x[tr])
V, T = prep.transform(x[va]), prep.transform(x[te])
Y = y[tr]
joblib.dump(prep, CACHE / "prep.pkl")


def models():
    lr = LogisticRegression(max_iter=500)
    tree = DecisionTreeClassifier(random_state=SEED)
    yield "Logistic", lr, [{"C": 0.1}, {"C": 1.0}]
    yield "Bayes", GaussianNB(), [{"var_smoothing": 1e-9}, {"var_smoothing": 0.01}]
    yield (
        "KNN",
        KNeighborsClassifier(n_jobs=2),
        [{"n_neighbors": 5}, {"n_neighbors": 31, "weights": "distance"}],
    )
    yield (
        "Perceptron",
        Perceptron(random_state=SEED),
        [{"alpha": 0.0001}, {"penalty": "l2", "alpha": 0.001}],
    )
    yield (
        "Tree",
        tree,
        [
            {"max_depth": 5, "criterion": "entropy"},
            {"max_depth": 10, "min_samples_leaf": 12},
        ],
    )
    yield (
        "Forest",
        RandomForestClassifier(n_estimators=60, n_jobs=4, random_state=SEED),
        [{"max_depth": 8}, {"min_samples_leaf": 3}],
    )
    yield (
        "Bagging",
        BaggingClassifier(
            estimator=DecisionTreeClassifier(max_features="sqrt"),
            n_estimators=30,
            random_state=SEED,
        ),
        [{"max_samples": 0.6}, {"max_samples": 1.0}],
    )
    # Fold IDs stay aligned with X; the scaler in each OOF estimator is refit on its own split.
    stack = StackingClassifier(
        estimators=[
            ("lr", make_pipeline(clone(prep), lr)),
            ("tree", DecisionTreeClassifier(max_depth=6, random_state=42)),
            ("nb", GaussianNB()),
        ],
        cv=PredefinedSplit((fold[tr] - 1) % 3),
        final_estimator=LogisticRegression(max_iter=500),
    )
    yield "Stacking", stack, [{"final_estimator__C": 0.1}, {"final_estimator__C": 1.0}]
    yield (
        "Gradient",
        GradientBoostingClassifier(
            n_estimators=40, max_features="sqrt", random_state=SEED
        ),
        [{"max_depth": 2}, {"max_depth": 4}],
    )
    from xgboost import XGBClassifier
    from lightgbm import LGBMClassifier
    from catboost import CatBoostClassifier

    yield (
        "XGBoost",
        XGBClassifier(n_estimators=80, n_jobs=4, random_state=SEED),
        [
            {"max_depth": 3, "learning_rate": 0.1},
            {"max_depth": 5, "learning_rate": 0.08},
        ],
    )
    yield (
        "LightGBM",
        LGBMClassifier(n_estimators=80, n_jobs=4, random_state=SEED, verbosity=-1),
        [{"num_leaves": 12}, {"num_leaves": 31}],
    )
    yield (
        "CatBoost",
        CatBoostClassifier(
            iterations=80,
            thread_count=4,
            random_seed=SEED,
            verbose=False,
            allow_writing_files=False,
        ),
        [{"depth": 4}, {"depth": 6}],
    )


def scores(m, a):
    if isinstance(m, Perceptron):
        return expit(m.decision_function(a))
    return m.predict_proba(a)[:, 1]


def run(name, base, options):
    path = CACHE / f"{name}.npz"
    if path.exists() and "--resume" in sys.argv:
        return
    best = -1
    trials = []
    for params in options:
        print(name, params, flush=True)
        start = perf_counter()
        fitted = [clone(base).set_params(**params).fit(X, target) for target in Y.T]
        elapsed = perf_counter() - start
        predict = lambda a: np.column_stack([scores(m, a) for m in fitted])
        v = predict(V)
        auc = roc_auc_score(y[va], v)
        trials.append(dict(params=params, auc=auc))
        if auc > best:
            best = auc
            winner = fitted
            chosen = dict(
                val=v,
                train=roc_auc_score(Y, predict(X)),
                seconds=elapsed,
                params=json.dumps(params),
            )
    start = perf_counter()
    test = np.column_stack([scores(m, T) for m in winner])
    duration = perf_counter() - start
    joblib.dump(winner, CACHE / f"{name}.pkl", compress=1)
    np.savez(path, test=test, infer=duration, trials=json.dumps(trials), **chosen)
    print(name, best, flush=True)


if __name__ == "__main__":
    warnings.filterwarnings("ignore", message="X does not have valid feature names")
    for name, base, options in models():
        if not set(sys.argv[1:]) - {"--resume"} or name in sys.argv[1:]:
            run(name, base, options)
