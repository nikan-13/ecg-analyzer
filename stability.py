"""Secondary stability experiment: MI only, one ECG per training patient."""

from train_comparison import *
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier

warnings.filterwarnings("ignore", message="X does not have valid feature names")
rng = np.random.default_rng(42)
indices = rng.choice(
    np.flatnonzero(~db[tr].patient_id.duplicated().to_numpy()), 4000, replace=False
)
a, b = x[tr][indices], Y[indices, 1]
cv = list(StratifiedKFold(3, shuffle=True, random_state=42).split(a, b))
report = {}
for name, base, options in models():
    params = json.loads(str(np.load(CACHE / f"{name}.npz")["params"]))
    m = clone(base).set_params(**params)
    if name == "Stacking":
        m.set_params(cv=3)
    vals = []
    for train, test in cv:
        scaler = clone(prep)
        fit = m.fit(scaler.fit_transform(a[train]), b[train])
        vals.append(roc_auc_score(b[test], scores(fit, scaler.transform(a[test]))))
    report[name] = vals
    print(name, vals, flush=True)
(OUT / "stability.json").write_text(json.dumps(report))
