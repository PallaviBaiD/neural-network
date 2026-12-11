"""Does a rolling-trend feature help? Hourly synthetic vitals per patient.

Deteriorating patients drift gradually (HR up, SpO2/SBP down, RR up) over the
~10 hours before an event, so a single reading can look near-normal while the
TREND is clearly abnormal. Label at hour t = event occurs within next H hours.
Split is by PATIENT, not by row - rows from one patient are correlated, and a
row-level split would leak and inflate the AUC.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import roc_auc_score

import sys
HARD = "--hard" in sys.argv
INTERACT = "--interact" in sys.argv   # decoys: single-system drift that is NOT deterioration     # python trend_model.py --hard
print("Mode:", "HARD (realistic noise)" if HARD else "EASY (clean signal)")
rng = np.random.default_rng(7)
P, T, H, W = 1500, 48, 6, 6      # patients, hours, prediction horizon, trend window
VITALS = ["hr", "sbp", "spo2", "rr"]
BASE = dict(hr=80, sbp=122, spo2=96.5, rr=15)
SD = dict(hr=7, sbp=9, spo2=1.0, rr=1.8)           # between-patient baseline spread
NOISE = dict(hr=3, sbp=4, spo2=0.6, rr=1.0)        # hourly measurement noise
DRIFT = dict(hr=+1.6, sbp=-2.2, spo2=-0.35, rr=+0.5)  # per hour during deterioration
LEAD = 10                                           # hours of drift before event

rows = []
for pid in range(P):
    base = {v: rng.normal(BASE[v], SD[v]) for v in VITALS}
    event_t = int(rng.integers(14, T)) if rng.random() < 0.25 else None
    d = {}
    lead = int(rng.integers(4, 14)) if HARD else LEAD
    sudden = HARD and rng.random() < 0.2             # event with almost no warning drift
    decoy = None
    if INTERACT and event_t is None and rng.random() < 0.4:
        decoy = (["hr", "rr"], int(rng.integers(8, T - 12))) if rng.random() < 0.5 else (["spo2", "sbp"], int(rng.integers(8, T - 12)))
    bump_t = int(rng.integers(6, T - 6)) if (HARD and rng.random() < 0.3) else None
    for v in VITALS:
        nz = NOISE[v] * (1.5 if HARD else 1.0)
        x = base[v] + np.cumsum(rng.normal(0, NOISE[v] * 0.15, T)) + rng.normal(0, nz, T)
        if event_t is not None:
            ramp = np.clip(np.arange(T) - (event_t - lead), 0, lead)
            scale = rng.lognormal(-0.4, 0.6) if HARD else 1.0   # patient/vital-specific strength
            if sudden:
                scale = 0.1
            x = x + DRIFT[v] * scale * ramp
        if decoy is not None and v in decoy[0]:        # big one-system drift, no joint pattern
            x = x + DRIFT[v] * 2.5 * np.clip(np.arange(T) - decoy[1], 0, lead)
        if bump_t is not None and v in ("hr", "rr"):   # benign transient (e.g. walking, anxiety)
            x[bump_t:bump_t + 5] += DRIFT[v] * 4
        d[v] = x
    df = pd.DataFrame(d); df["pid"] = pid; df["t"] = np.arange(T)
    if HARD:                                           # missing readings, carried forward
        miss = rng.random((T, len(VITALS))) < 0.15
        df[VITALS] = df[VITALS].mask(miss).ffill().bfill()
    df["y"] = 0 if event_t is None else ((df.t >= event_t - H) & (df.t < event_t)).astype(int)
    if event_t is not None:
        df = df[df.t < event_t]                      # no data after the event
    rows.append(df)
data = pd.concat(rows, ignore_index=True)

# ---- Trend features: OLS slope per hour and mean over the last W hours (past data only)
xs = np.arange(W) - (W - 1) / 2
def slope(a): return np.dot(xs, a - a.mean()) / np.dot(xs, xs)
g = data.groupby("pid")
for v in VITALS:
    data[f"{v}_slope"] = g[v].transform(lambda s: s.rolling(W).apply(slope, raw=True))
    data[f"{v}_dev"] = data[v] - g[v].transform(lambda s: s.rolling(W).mean())
data = data.dropna().reset_index(drop=True)
print(f"{len(data)} rows, {data.pid.nunique()} patients, positive rate {data.y.mean():.1%}\n")

snap = VITALS
trend = VITALS + [f"{v}_slope" for v in VITALS]

# ---- Patient-level split, repeated to see the noise in the comparison
aucs = {"snapshot": [], "snapshot + trend": []}
for seed in range(10):
    tr, te = next(GroupShuffleSplit(1, test_size=0.3, random_state=seed).split(data, groups=data.pid))
    for name, cols in [("snapshot", snap), ("snapshot + trend", trend)]:
        m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        m.fit(data.loc[tr, cols], data.y[tr])
        aucs[name].append(roc_auc_score(data.y[te], m.predict_proba(data.loc[te, cols])[:, 1]))
print("AUC over 10 patient-level splits (mean +/- SD)")
for k, v in aucs.items():
    print(f"   {k:18s} {np.mean(v):.3f} +/- {np.std(v):.3f}")
diff = np.array(aucs["snapshot + trend"]) - np.array(aucs["snapshot"])
print(f"   paired gain: {diff.mean():+.3f}, better in {(diff > 0).sum()}/10 splits\n")

# ---- Fit on all data for interpretation
m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(data[trend], data.y)
coef = pd.Series(m[-1].coef_[0], index=trend)
print("Odds ratio per +1 SD:\n", np.exp(coef).round(2).sort_values(ascending=False), "\n")

# ---- Plot: one deteriorating patient, raw HR vs rolling slope vs model risk
pid = data.loc[data.y == 1, "pid"].iloc[0]
p = data[data.pid == pid].copy()
p["risk"] = m.predict_proba(p[trend])[:, 1]
fig, ax = plt.subplots(3, 1, figsize=(8, 7), sharex=True)
ax[0].plot(p.t, p.hr, "o-"); ax[0].set_ylabel("heart rate")
ax[1].plot(p.t, p.hr_slope, "o-", c="C1"); ax[1].axhline(0, c="k", ls="--", alpha=.4); ax[1].set_ylabel("HR slope (bpm/h)")
ax[2].plot(p.t, p.risk, "o-", c="C3"); ax[2].set_ylabel("predicted risk"); ax[2].set_xlabel("hour")
for a in ax:
    a.axvspan(p.t[p.y == 1].min(), p.t.max(), color="red", alpha=.08)
ax[0].set_title(f"Patient {pid}: shaded = 6h before event")
plt.tight_layout(); out = "trend_model_hard.png" if HARD else "trend_model.png"
plt.savefig(out, dpi=120)
print("Saved", out)
