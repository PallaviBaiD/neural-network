"""Logistic regression vs gradient boosting, then cost-based threshold choice.
Same synthetic data as risk_model.py (true risk is linear in the logit, so
logistic regression has the 'correct' model form - a useful baseline test).
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import roc_auc_score, brier_score_loss

rng = np.random.default_rng(42)
N = 5000
age = rng.normal(60, 15, N).clip(18, 95)
hr = rng.normal(85, 15, N).clip(40, 160)
sbp = rng.normal(120, 18, N).clip(70, 200)
spo2 = rng.normal(96, 2.5, N).clip(70, 100)
temp = rng.normal(37.0, 0.6, N)
rr = rng.normal(16, 3.5, N).clip(6, 40)
logit = (-3.0 + 0.03 * (age - 60) + 0.04 * (hr - 85) - 0.03 * (sbp - 120)
         - 0.25 * (spo2 - 96) + 0.5 * (temp - 37) + 0.10 * (rr - 16))
y = rng.binomial(1, 1 / (1 + np.exp(-logit)))
X = pd.DataFrame(dict(age=age, hr=hr, sbp=sbp, spo2=spo2, temp=temp, rr=rr))

models = {
    "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    "Gradient boosting": HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05,
                                                        max_iter=150, random_state=0),
}

# ---- 1. Compare with 5-fold CV (mean +/- SD tells us if differences exceed noise)
cv = StratifiedKFold(5, shuffle=True, random_state=0)
print("1. 5-fold cross-validated AUC")
for name, m in models.items():
    s = cross_val_score(m, X, y, cv=cv, scoring="roc_auc")
    print(f"   {name:20s} {s.mean():.3f} +/- {s.std():.3f}")
print()

# ---- 2. Hold-out probabilities, Brier score (lower = better calibrated)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=1, stratify=y)
probs = {}
print("2. Hold-out test")
for name, m in models.items():
    m.fit(Xtr, ytr)
    probs[name] = m.predict_proba(Xte)[:, 1]
    print(f"   {name:20s} AUC={roc_auc_score(yte, probs[name]):.3f} "
          f"Brier={brier_score_loss(yte, probs[name]):.4f}")
print()

# ---- 3. Cost-based threshold: a missed event is far worse than a false alarm
COST_FN, COST_FP = 50, 1    # assumed relative costs - a clinical decision, not a statistical one
print(f"3. Optimal threshold (cost FN={COST_FN}, FP={COST_FP}; Bayes-optimal ~ {COST_FP/(COST_FP+COST_FN):.3f})")
ts = np.linspace(0.005, 0.5, 200)
fig, ax = plt.subplots(figsize=(7, 4.5))
for name, p in probs.items():
    cost = [COST_FN * ((p < t) & (yte == 1)).sum() + COST_FP * ((p >= t) & (yte == 0)).sum() for t in ts]
    t_best = ts[int(np.argmin(cost))]
    pred = p >= t_best
    sens = pred[yte == 1].mean(); ppv = yte[pred].mean()
    print(f"   {name:20s} t={t_best:.3f} sensitivity={sens:.2f} PPV={ppv:.2f} total cost={min(cost)}")
    ax.plot(ts, cost, label=name); ax.scatter(t_best, min(cost), zorder=3)
ax.set(title="Total cost vs alert threshold", xlabel="threshold", ylabel="total cost"); ax.legend()
plt.tight_layout(); plt.savefig("threshold_cost.png", dpi=120)
print("\nSaved threshold_cost.png")
