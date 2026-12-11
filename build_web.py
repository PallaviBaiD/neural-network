"""Train the snapshot logistic model (same synthetic data as risk_model.py) and
write patient_risk.html with the coefficients embedded. Run: python build_web.py"""
import json
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_curve, roc_auc_score

rng = np.random.default_rng(42); N = 5000
age = rng.normal(60, 15, N).clip(18, 95); hr = rng.normal(85, 15, N).clip(40, 160)
sbp = rng.normal(120, 18, N).clip(70, 200); spo2 = rng.normal(96, 2.5, N).clip(70, 100)
temp = rng.normal(37.0, 0.6, N); rr = rng.normal(16, 3.5, N).clip(6, 40)
logit = (-3.0 + 0.03*(age-60) + 0.04*(hr-85) - 0.03*(sbp-120) - 0.25*(spo2-96) + 0.5*(temp-37) + 0.10*(rr-16))
y = rng.binomial(1, 1/(1+np.exp(-logit)))
names = ["age", "hr", "sbp", "spo2", "temp", "rr"]
X = np.column_stack([age, hr, sbp, spo2, temp, rr])
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=1, stratify=y)
m = LogisticRegression(C=1e6, max_iter=5000).fit(Xtr, ytr)   # ~unpenalised, raw units
p = m.predict_proba(Xte)[:, 1]; fpr, tpr, thr = roc_curve(yte, p); i = int(np.argmax(tpr >= 0.85))
spec = {
  "features": [
    {"key": "age",  "label": "Age",              "unit": "years", "min": 18,  "max": 95,  "step": 1,   "default": 60},
    {"key": "hr",   "label": "Heart rate",       "unit": "beats/min",   "min": 40,  "max": 160, "step": 1,   "default": 85},
    {"key": "sbp",  "label": "Blood pressure (top number)", "unit": "mmHg",  "min": 70,  "max": 200, "step": 1,   "default": 120},
    {"key": "spo2", "label": "Oxygen in blood","unit": "%",     "min": 70,  "max": 100, "step": 1,   "default": 96},
    {"key": "temp", "label": "Body temperature", "unit": "°C",    "min": 34,  "max": 41,  "step": 0.1, "default": 37.0},
    {"key": "rr",   "label": "Breathing rate", "unit": "breaths/min",  "min": 6,   "max": 40,  "step": 1,   "default": 16},
  ],
  "intercept": float(m.intercept_[0]), "coef": dict(zip(names, map(float, m.coef_[0]))),
  "mean": dict(zip(names, map(float, Xtr.mean(0)))),
  "threshold": float(thr[i]), "sens": float(tpr[i]), "spec": float(1 - fpr[i]),
  "auc": float(roc_auc_score(yte, p)), "base_rate": float(y.mean()),
}
html = open("web_template.html", encoding="utf-8").read().replace("__MODEL__", json.dumps(spec))
open("patient_risk.html", "w", encoding="utf-8").write(html)
print("threshold", round(spec["threshold"], 3), "auc", round(spec["auc"], 3)); print("wrote patient_risk.html")
