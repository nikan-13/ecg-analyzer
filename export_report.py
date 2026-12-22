"""Export only aggregate test metrics; never publish record-level test scores."""

from train_comparison import *
from sklearn.metrics import roc_curve, precision_recall_curve, auc
from sklearn.calibration import calibration_curve


def evaluate(target, score):
    fpr, tpr, _ = roc_curve(target, score)
    precision, recall, _ = precision_recall_curve(target, score)
    obs, avg = calibration_curve(target, score, n_bins=10)

    def sample(a, b):
        ids = np.linspace(0, len(a) - 1, min(len(a), 151)).astype(int)
        return np.column_stack((a[ids], b[ids])).round(5).tolist()

    grid = []
    for threshold in np.arange(1, 100) / 100:
        tn, fp, fn, tp = np.bincount(2 * target + (score >= threshold), minlength=4)
        grid.append([int(v) for v in (tn, fp, fn, tp)])
    return dict(
        roc=sample(fpr, tpr),
        pr=sample(recall, precision),
        cal=sample(avg, obs),
        auc=auc(fpr, tpr),
        pr_auc=auc(recall, precision),
        grid=grid,
    )


def main():
    report = {}
    for name in [
        "Logistic",
        "Bayes",
        "KNN",
        "Perceptron",
        "Tree",
        "Forest",
        "Bagging",
        "Stacking",
        "Gradient",
        "XGBoost",
        "LightGBM",
        "CatBoost",
        "MLP",
        "CNN",
    ]:
        if name == "CNN":
            obj = np.load(DATA / "cnn10.npz")
            test = obj["prob"]
            info = dict(
                train=None,
                seconds=None,
                infer=float(obj["seconds"]),
                params={"architecture": "EcgResNet1D", "weights": 415045},
                trials=[],
                val=roc_auc_score(y[va], np.load(DATA / "cnn9.npz")["prob"]),
            )
        else:
            obj = np.load(CACHE / f"{name}.npz")
            test = obj["test"]
            info = {k: float(obj[k]) for k in ["train", "seconds", "infer"]}
            info.update(
                params=json.loads(str(obj["params"])),
                trials=json.loads(str(obj["trials"])),
                val=roc_auc_score(y[va], obj["val"]),
            )
        assert test.shape == y[te].shape and np.isfinite(test).all()
        info["labels"] = {k: evaluate(t, s) for k, t, s in zip(LABELS, y[te].T, test.T)}
        if name in [
            "Forest",
            "Tree",
            "Gradient",
            "Logistic",
            "LightGBM",
            "XGBoost",
            "CatBoost",
        ]:
            fitted = joblib.load(CACHE / f"{name}.pkl")
            imp = np.array(
                [
                    np.abs(m.coef_).ravel()
                    if name == "Logistic"
                    else m.feature_importances_
                    for m in fitted
                ]
            )
            info["importance"] = (imp / imp.sum(axis=1, keepdims=True)).tolist()
        report[name] = info
        print(name, round(info["val"], 4), round(roc_auc_score(y[te], test), 4))
    (OUT / "models.json").write_text(
        json.dumps(report, allow_nan=False), encoding="utf8"
    )


if __name__ == "__main__":
    main()
