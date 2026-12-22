"""Ancillary experiments: clustering, regression, resampling, co-occurrence."""

from train_comparison import *
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.metrics import (
    silhouette_score,
    pair_confusion_matrix,
    mean_absolute_error,
    root_mean_squared_error,
    r2_score,
    accuracy_score,
)
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedGroupKFold,
    KFold,
    LeaveOneOut,
    cross_val_predict,
    learning_curve,
)
from scipy.stats import f as f_distribution

rng = np.random.default_rng(42)


def save(name, obj):
    (OUT / name).write_text(
        json.dumps(obj, ensure_ascii=False, allow_nan=False), encoding="utf8"
    )


# One recording per person for the illustrative unsupervised analysis.
first = ~db[tr].patient_id.duplicated().to_numpy()
idx = rng.choice(np.flatnonzero(first), 1500, replace=False)
a = X[idx]
pca = PCA().fit(a)
z = pca.transform(a)
cum = np.cumsum(pca.explained_variance_ratio_)
q = np.searchsorted(cum, 0.9) + 1
u = z[:, :q]
elbow = []
fits = {}
for k in range(2, 9):
    m = KMeans(n_clusters=k, n_init=10, random_state=42).fit(u)
    fits[k] = m
    elbow.append([k, m.inertia_, silhouette_score(u, m.labels_)])
k = max(elbow, key=lambda r: r[2])[0]
gm = GaussianMixture(n_components=k, random_state=42, covariance_type="diag").fit(u)
labs = {
    "K-Means": fits[k].labels_,
    "Ward": AgglomerativeClustering(k).fit_predict(u),
    "GMM": gm.predict(u),
}
stats = {}
for name, lab in labs.items():
    tn, fp, fn, tp = pair_confusion_matrix(Y[idx, 0], lab).ravel()
    stats[name] = dict(
        silhouette=silhouette_score(u, lab),
        jaccard=tp / float(tp + fp + fn),
        profiles=[
            dict(n=int((lab == c).sum()), rates=Y[idx][lab == c].mean(0).tolist())
            for c in range(k)
        ],
    )
save(
    "clusters.json",
    dict(
        elbow=elbow,
        k=k,
        components=int(q),
        cum=cum.tolist(),
        stats=stats,
        xy=z[:, :2].round(3).tolist(),
        labels={n: l.tolist() for n, l in labs.items()},
        confidence=gm.predict_proba(u).max(1).round(3).tolist(),
    ),
)

# Predict age from six signal descriptors, without demographic predictors.
cols = [0, 2, 3, 4, 6, 7]
age = db.age.to_numpy()
ok = np.isfinite(age)
a, b = X[ok[tr]][:, cols], T[ok[te]][:, cols]
target = age[tr & ok]
actual = age[te & ok]
sample = rng.choice(len(actual), 400, replace=False)
reg = []
for degree in (1, 2):
    poly = PolynomialFeatures(degree, include_bias=False)
    design = poly.fit_transform(a)
    model = LinearRegression().fit(design, target)
    pred = model.predict(poly.transform(b))
    r = model.score(design, target)
    p = model.rank_
    df = len(target) - p - 1
    F = r * df / ((1 - r) * p)
    reg.append(
        dict(
            degree=degree,
            mae=mean_absolute_error(actual, pred),
            rmse=root_mean_squared_error(actual, pred),
            r2=r2_score(actual, pred),
            F=F,
            p=float(f_distribution.sf(F, p, df)),
            n=len(pred),
            points=np.column_stack([actual[sample], pred[sample]]).round(2).tolist(),
        )
    )
save("regression.json", reg)

# Train-only stratified grouped CV for MI. Refit preprocessing within each fold.
cv = StratifiedGroupKFold(3, shuffle=True, random_state=42)
pipe = make_pipeline(
    SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=500)
)
groups = db.patient_id.to_numpy()[tr]
splits = list(cv.split(x[tr], Y[:, 1], groups))
searches = []
for search in (
    GridSearchCV(
        pipe,
        {"logisticregression__C": [0.01, 0.1, 1, 10]},
        cv=splits,
        scoring="roc_auc",
    ),
    RandomizedSearchCV(
        pipe,
        {"logisticregression__C": np.logspace(-4, 2, 60)},
        n_iter=5,
        cv=splits,
        random_state=42,
        scoring="roc_auc",
    ),
):
    search.fit(x[tr], Y[:, 1])
    i = search.best_index_
    searches.append(
        dict(
            C=search.best_params_["logisticregression__C"],
            auc=search.best_score_,
            folds=[search.cv_results_[f"split{j}_test_score"][i] for j in range(3)],
        )
    )
sizes, training, valid = learning_curve(
    pipe,
    x[tr],
    Y[:, 1],
    train_sizes=[0.1, 0.25, 0.5, 0.75, 1.0],
    cv=splits,
    scoring="roc_auc",
    shuffle=True,
    random_state=42,
)
examples = []
for splitter, n in [
    (KFold(5, shuffle=True, random_state=42), 1500),
    (LeaveOneOut(), 120),
]:
    s = idx[:n]
    pr = cross_val_predict(
        make_pipeline(SimpleImputer(), GaussianNB()), x[tr][s], Y[s, 1], cv=splitter
    )
    examples.append([n, accuracy_score(Y[s, 1], pr)])
save(
    "cv.json",
    dict(
        search=searches,
        sizes=sizes.tolist(),
        train=training.mean(1).tolist(),
        val=valid.mean(1).tolist(),
        examples=examples,
    ),
)
table = pd.read_pickle(DATA / "features.pkl")[tr]
names = table.columns.tolist()
eda = []
for c in table:
    vals = table[c].dropna()
    h, edges = np.histogram(vals, bins=32)
    eda.append(
        dict(
            name=c,
            counts=h.tolist(),
            edges=edges.tolist(),
            missing=int(table[c].isna().sum()),
            quantiles=vals.quantile([0, 0.25, 0.5, 0.75, 1]).tolist(),
        )
    )
joint = Y.T @ Y
save(
    "data.json",
    dict(
        features=eda,
        corr=table.corr().round(3).values.tolist(),
        counts=[y[s].sum(0).tolist() for s in [tr, va, te]],
        joint=joint.tolist(),
        sizes=[int(s.sum()) for s in [tr, va, te]],
        patients=[db.patient_id[s].nunique() for s in [tr, va, te]],
        multi=int((y.sum(1) > 1).sum()),
        none=int((y.sum(1) == 0).sum()),
    ),
)
# Chronological split of first recordings, restricted to the training partition.
from sklearn.model_selection import TimeSeriesSplit
from scipy.cluster.hierarchy import dendrogram, linkage

ids = (
    db[tr].sort_values("recording_date").drop_duplicates("patient_id").index.to_numpy()
)
timeline = []
for left, right in TimeSeriesSplit(n_splits=4).split(ids):
    train_ids, test_ids = ids[left], ids[right]
    m = clone(pipe).fit(x[train_ids], y[train_ids, 1])
    timeline.append(
        [
            len(left),
            len(right),
            roc_auc_score(y[test_ids, 1], m.predict_proba(x[test_ids])[:, 1]),
        ]
    )
tree = dendrogram(linkage(u, method="ward"), truncate_mode="lastp", p=14, no_plot=True)
save(
    "structure.json",
    dict(timeline=timeline, branches=list(zip(tree["icoord"], tree["dcoord"]))),
)
