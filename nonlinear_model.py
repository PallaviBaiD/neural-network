"""Nonlinear deterioration model on the HARD simulated data.

Reuses the simulator in trend_model.py (run with --hard, output silenced) to get
`data`, then adds features and compares a linear baseline with gradient boosting.
All evaluation is grouped by patient.
"""
import sys, io, runpy, contextlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupShuffleSplit, GroupKFold
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.inspection import permutation_importance
from sklearn.calibration import calibration_curve

sys.argv = ["trend_model.py", "--hard"] + (["--interact"] if "--interact" in sys.argv else [])
with contextlib.redirect_stdout(io.StringIO()):
    ns = runpy.run_path("trend_model.py")
data, VITALS, W = ns["data"].copy(), ns["VITALS"], ns["W"]

# ---- Extra features (past data only): rolling std, 3h slope, change vs 12h-ago
g = data.groupby("pid")
for v in VITALS:
    data[f"{v}_std"] = g[v].transform(lambda s: s.rolling(W).std())
    data[f"{v}_d3"] = g[v].transform(lambda s: s - s.shift(3))
data = data.dropna().reset_index(drop=True)

base = VITALS + [f"{v}_slope" for v in VITALS]
rich = base + [f"{v}_{s}" for v in VITALS for s in ("std", "d3", "dev")] 
print(f"{len(data)} rows, {data.pid.nunique()} patients, positive rate {data.y.mean():.1%}\n")

def lr(): return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
def gb(**kw):
    p = dict(max_depth=3, learning_rate=0.05, max_iter=200, min_samples_leaf=100,
             l2_regularization=1.0, random_state=0); p.update(kw)
    return HistGradientBoostingClassifier(**p)

# ---- Small grid for boosting, tuned with patient-grouped CV on a dev set only
devpid = data.pid.unique()
rng = np.random.default_rng(0); rng.shuffle(devpid)
dev_ids, final_ids = devpid[:1000], devpid[1000:]          # 1000 tune / 500 untouched final test
dev, final = data[data.pid.isin(dev_ids)], data[data.pid.isin(final_ids)]
grid = [dict(max_depth=d, learning_rate=lrt, max_iter=n)
        for d in (2, 3, 4) for lrt, n in ((0.05, 150), (0.05, 300), (0.1, 150))]
print("Tuning boosting (5-fold grouped CV on 1000 dev patients, AP)")
best, best_s = None, -1
for kw in grid:
    s = []
    for tr, va in GroupKFold(5).split(dev, groups=dev.pid):
        m = gb(**kw).fit(dev.iloc[tr][rich], dev.y.iloc[tr])
        s.append(average_precision_score(dev.y.iloc[va], m.predict_proba(dev.iloc[va][rich])[:, 1]))
    print(f"   {kw}  AP={np.mean(s):.3f}")
    if np.mean(s) > best_s: best, best_s = kw, np.mean(s)
print("   best:", best, "\n")

# ---- Final comparison on the untouched 500 patients, bootstrapped by patient
models = {
    "LR snapshot+slope": (lr(), base),
    "LR rich features": (lr(), rich),
    "Boosting rich features": (gb(**best), rich),
}
probs = {}
for name, (m, cols) in models.items():
    m.fit(dev[cols], dev.y)
    probs[name] = m.predict_proba(final[cols])[:, 1]

pids = final.pid.values; yv = final.y.values
uniq = np.unique(pids); idx = {p: np.where(pids == p)[0] for p in uniq}
brng = np.random.default_rng(1)
boots = {k: [] for k in probs}
for _ in range(200):
    sel = np.concatenate([idx[p] for p in brng.choice(uniq, len(uniq))])
    if yv[sel].sum() == 0: continue
    for k, p in probs.items():
        boots[k].append((roc_auc_score(yv[sel], p[sel]), average_precision_score(yv[sel], p[sel])))

print("Final test (500 unseen patients), 95% bootstrap CI over patients")
print(f"{'model':24s} {'AUC':>22s} {'PR-AUC':>22s} {'Brier':>7s}")
for k, p in probs.items():
    b = np.array(boots[k])
    auc, ap = roc_auc_score(yv, p), average_precision_score(yv, p)
    print(f"{k:24s} {auc:.3f} [{np.percentile(b[:,0],2.5):.3f},{np.percentile(b[:,0],97.5):.3f}]"
          f" {ap:.3f} [{np.percentile(b[:,1],2.5):.3f},{np.percentile(b[:,1],97.5):.3f}]"
          f" {brier_score_loss(yv, p):.4f}")
print(f"(baseline PR-AUC for a random model = positive rate = {yv.mean():.3f})\n")

# ---- Paired difference: boosting vs LR rich
d = np.array(boots["Boosting rich features"]) - np.array(boots["LR rich features"])
print(f"Boosting - LR(rich): AUC {d[:,0].mean():+.3f} [{np.percentile(d[:,0],2.5):+.3f},"
      f"{np.percentile(d[:,0],97.5):+.3f}]  -> "
      f"{'significant' if np.percentile(d[:,0],2.5) > 0 or np.percentile(d[:,0],97.5) < 0 else 'not significant'}\n")

# ---- Permutation importance (AUC drop) for the boosting model
bm = models["Boosting rich features"][0]
pi = permutation_importance(bm, final[rich], final.y, scoring="roc_auc", n_repeats=5, random_state=0)
imp = pd.Series(pi.importances_mean, index=rich).sort_values(ascending=False)
print("Top permutation importances (AUC drop)\n", imp.head(8).round(4), "\n")

# ---- Plots
fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
from sklearn.metrics import roc_curve, precision_recall_curve
for k, p in probs.items():
    f, t, _ = roc_curve(yv, p); ax[0].plot(f, t, label=k)
    pr, rc, _ = precision_recall_curve(yv, p); ax[1].plot(rc, pr, label=k)
ax[0].plot([0, 1], [0, 1], "k--", alpha=.4); ax[0].set(title="ROC", xlabel="FPR", ylabel="TPR"); ax[0].legend(fontsize=8)
ax[1].axhline(yv.mean(), c="k", ls="--", alpha=.4); ax[1].set(title="Precision-recall", xlabel="recall", ylabel="precision")
for k, p in probs.items():
    fy, fx = calibration_curve(yv, p, n_bins=8, strategy="quantile"); ax[2].plot(fx, fy, "o-", label=k)
ax[2].plot([0, .3], [0, .3], "k--", alpha=.4); ax[2].set(title="Calibration", xlabel="predicted", ylabel="observed")
plt.tight_layout(); plt.savefig("nonlinear_model.png", dpi=120)
print("Saved nonlinear_model.png")
