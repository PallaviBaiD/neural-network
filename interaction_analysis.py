"""Which feature pairs does the boosting model use jointly? (Friedman H-statistic)

H^2_jk = share of the variance of the joint partial dependence of (j,k) NOT explained
by the two features' separate effects. 0 = purely additive, larger = interaction.
Run on the --interact simulation; logistic regression is included as a control
(it is additive in the logit, so its H should be ~0).
Usage: python interaction_analysis.py
"""
import sys, io, contextlib, itertools
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.argv = ["nonlinear_model.py", "--interact"]
src = open("nonlinear_model.py").read().split("# ---- Small grid")[0]
with contextlib.redirect_stdout(io.StringIO()):
    exec(src)                                   # builds data, base, rich, lr(), gb()

ids = data.pid.unique(); r = np.random.default_rng(0); r.shuffle(ids)   # same split as nonlinear_model.py
dev, final = data[data.pid.isin(ids[:1000])], data[data.pid.isin(ids[1000:])]
models = {"Boosting": gb(max_depth=4, learning_rate=0.05, max_iter=150).fit(dev[rich], dev.y),
          "Logistic": lr().fit(dev[rich], dev.y)}

def logit(m, X):
    p = np.clip(m.predict_proba(X)[:, 1], 1e-6, 1 - 1e-6); return np.log(p / (1 - p))

S = final[rich].sample(250, random_state=0).reset_index(drop=True)
n = len(S)

def pd_vals(m, cols):
    """PD of `cols` evaluated at each sample row's values, averaged over the other features."""
    out = np.empty(n)
    for i in range(n):
        X = S.copy()
        for c in cols: X[c] = S.loc[i, c]
        out[i] = logit(m, X).mean()
    return out - out.mean()

feats = base                                    # 8 main features -> 28 pairs
H = {}
for name, m in models.items():
    single = {f: pd_vals(m, [f]) for f in feats}
    H[name] = {}
    for a, b in itertools.combinations(feats, 2):
        j = pd_vals(m, [a, b])
        H[name][(a, b)] = np.sum((j - single[a] - single[b]) ** 2) / np.sum(j ** 2)

for name in H:
    top = sorted(H[name].items(), key=lambda kv: -kv[1])[:6]
    print(f"{name}: top interaction strengths (H^2)")
    for (a, b), h in top: print(f"   {a:11s} x {b:11s} {h:.3f}")
    print()

fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
top = sorted(H["Boosting"].items(), key=lambda kv: -kv[1])[:8]
lab = [f"{a} x {b}" for (a, b), _ in top]
ax[0].barh(lab[::-1], [h for _, h in top][::-1], label="Boosting")
ax[0].barh(lab[::-1], [H["Logistic"][k] for k, _ in top][::-1], height=.4, label="Logistic (control)")
ax[0].set(title="Interaction strength H$^2$", xlabel="H$^2$"); ax[0].legend()

(a, b), _ = top[0]
ga = np.linspace(*np.percentile(S[a], [5, 95]), 15); gb_ = np.linspace(*np.percentile(S[b], [5, 95]), 15)
Z = np.zeros((15, 15))
for i, va in enumerate(ga):
    for j, vb in enumerate(gb_):
        X = S.copy(); X[a] = va; X[b] = vb
        p = models["Boosting"].predict_proba(X)[:, 1].mean(); Z[j, i] = p
im = ax[1].imshow(Z, origin="lower", aspect="auto", extent=[ga[0], ga[-1], gb_[0], gb_[-1]], cmap="viridis")
ax[1].set(title=f"Boosting: mean predicted risk vs {a} and {b}", xlabel=a, ylabel=b); plt.colorbar(im, ax=ax[1])
plt.tight_layout(); plt.savefig("interactions.png", dpi=120); print("Saved interactions.png")
