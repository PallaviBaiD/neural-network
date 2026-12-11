"""Patient deterioration early-warning model (synthetic data).

Statistics stages covered, in order:
  1. Describe   - summary stats per outcome group
  2. Infer      - Welch t-tests: do vitals differ between groups?
  3. Model      - logistic regression; coefficients -> odds ratios + 95% CIs
  4. Evaluate   - ROC/AUC, sensitivity/specificity at a threshold, calibration
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.calibration import calibration_curve

rng = np.random.default_rng(42)
N = 5000

# ---- Synthetic data: the TRUE risk is known, so we can check the model recovers it
age = rng.normal(60, 15, N).clip(18, 95)
hr = rng.normal(85, 15, N).clip(40, 160)        # heart rate, bpm
sbp = rng.normal(120, 18, N).clip(70, 200)      # systolic BP, mmHg
spo2 = rng.normal(96, 2.5, N).clip(70, 100)     # oxygen saturation, %
temp = rng.normal(37.0, 0.6, N)                 # deg C
rr = rng.normal(16, 3.5, N).clip(6, 40)         # respiratory rate

logit = (-3.0 + 0.03 * (age - 60) + 0.04 * (hr - 85) - 0.03 * (sbp - 120)
         - 0.25 * (spo2 - 96) + 0.5 * (temp - 37) + 0.10 * (rr - 16))
p_true = 1 / (1 + np.exp(-logit))
y = rng.binomial(1, p_true)

df = pd.DataFrame(dict(age=age, hr=hr, sbp=sbp, spo2=spo2, temp=temp, rr=rr, event=y))
features = ["age", "hr", "sbp", "spo2", "temp", "rr"]
print(f"Event rate: {y.mean():.1%} ({y.sum()} of {N})\n")

# ---- 1. Describe
print("1. Mean (SD) by outcome\n", df.groupby("event")[features].agg(["mean", "std"]).round(2).T, "\n")

# ---- 2. Infer
print("2. Welch t-tests (event vs no event)")
for f in features:
    t, p = stats.ttest_ind(df.loc[df.event == 1, f], df.loc[df.event == 0, f], equal_var=False)
    print(f"   {f:5s} t={t:6.2f}  p={p:.2e}")
print()

# ---- 3. Model (standardize so odds ratios are "per 1 SD" and comparable)
train, test = train_test_split(df, test_size=0.3, random_state=1, stratify=df.event)
mu, sd = train[features].mean(), train[features].std()
Xtr = sm.add_constant((train[features] - mu) / sd)
Xte = sm.add_constant((test[features] - mu) / sd)
fit = sm.Logit(train.event, Xtr).fit(disp=0)

ci = fit.conf_int()
tbl = pd.DataFrame({"odds_ratio": np.exp(fit.params), "ci_low": np.exp(ci[0]),
                    "ci_high": np.exp(ci[1]), "p_value": fit.pvalues}).drop("const")
print("3. Odds ratio per +1 SD of each vital\n", tbl.round(3), "\n")

# ---- 4. Evaluate on held-out data
prob = fit.predict(Xte)
auc = roc_auc_score(test.event, prob)
fpr, tpr, thr = roc_curve(test.event, prob)
# Missing a deteriorating patient is worse than a false alarm -> target 85% sensitivity
i = np.argmax(tpr >= 0.85)
pred = (prob >= thr[i]).astype(int)
tn, fp, fn, tp = confusion_matrix(test.event, pred).ravel()
ppv = tp / (tp + fp)
print(f"4. AUC = {auc:.3f}")
print(f"   Threshold {thr[i]:.3f}: sensitivity={tp/(tp+fn):.2f} specificity={tn/(tn+fp):.2f} "
      f"PPV={ppv:.2f} (only {ppv:.0%} of alerts are real events - alarm fatigue)\n")

# ---- Plots
fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
ax[0].plot(fpr, tpr, label=f"AUC={auc:.3f}"); ax[0].plot([0, 1], [0, 1], "k--", alpha=.4)
ax[0].scatter(fpr[i], tpr[i], c="red", zorder=3, label="chosen threshold")
ax[0].set(title="ROC curve", xlabel="1 - specificity", ylabel="sensitivity"); ax[0].legend()

fy, fx = calibration_curve(test.event, prob, n_bins=8, strategy="quantile")
ax[1].plot(fx, fy, "o-"); ax[1].plot([0, 1], [0, 1], "k--", alpha=.4)
ax[1].set(title="Calibration", xlabel="predicted risk", ylabel="observed rate")

t2 = tbl.sort_values("odds_ratio")
ax[2].errorbar(t2.odds_ratio, range(len(t2)),
               xerr=[t2.odds_ratio - t2.ci_low, t2.ci_high - t2.odds_ratio], fmt="o")
ax[2].axvline(1, c="k", ls="--", alpha=.4); ax[2].set_yticks(range(len(t2)), t2.index)
ax[2].set(title="Odds ratio per +1 SD (95% CI)", xlabel="odds ratio")
plt.tight_layout(); plt.savefig("risk_model.png", dpi=120)
print("Saved risk_model.png")
