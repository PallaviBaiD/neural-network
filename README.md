# CareWatch: patient early warning, learning statistics as the foundation of AI

A learning project that builds a patient-deterioration early-warning model step by step, then puts it on a web page anyone can use.

> **All data is synthetic.** Nothing here has been tested on real patients. It must not be used for any medical decision.

## What it does

Given six everyday measurements (age, heart rate, blood pressure, oxygen in the blood, body temperature, breathing rate), the model estimates the chance a patient gets worse soon. The dashboard shows that as a risk score with a colour (green = low, orange = raised, red = high), explains why, and can read the explanation aloud in English or Kannada.

## Quick start

```
cd c:\Users\HP-Windows\demo
pip install numpy pandas scikit-learn statsmodels scipy matplotlib
```

**See the dashboard:** double-click `patient_risk.html`. It is one self-contained file, with no server and no internet needed.

**Run the analysis (in this order):**

| Command | What it does | Time |
|---|---|---|
| `python risk_model.py` | Statistics tour and logistic regression | seconds |
| `python compare_models.py` | Logistic regression vs gradient boosting; cost-based alert threshold | seconds |
| `python trend_model.py [--hard] [--interact]` | Hourly vitals with trend features | seconds |
| `python nonlinear_model.py [--interact]` | Nonlinear model vs linear, with bootstrap confidence intervals | 1-2 min |
| `python interaction_analysis.py` | Which feature pairs the model uses together | a few min |
| `python build_web.py` | Retrain the web model and regenerate `patient_risk.html` | seconds |

Each analysis script prints results and saves a `.png` chart. Run them from inside the `demo` folder. `nonlinear_model.py` and `interaction_analysis.py` read the other scripts by relative path. The flags `--hard` and `--interact` make the simulation more realistic (see Limitations).

## Statistics topics covered

| Topic | Where |
|---|---|
| Descriptive statistics (mean, SD, grouping by outcome) | `risk_model.py` |
| Probability distributions (normal, clipping to realistic ranges) | all simulators |
| Hypothesis testing (Welch t-test, p-values) | `risk_model.py` |
| Standardization (z-scores) | `risk_model.py` |
| Confidence intervals and the bootstrap (resampled by patient) | `risk_model.py`, `nonlinear_model.py` |
| Odds, log-odds, odds ratios | `risk_model.py`, dashboard "How it works" page |
| Train/test splits and cross-validation (grouped by patient) | every comparison |
| AUC/ROC, precision-recall, sensitivity, specificity, PPV | all models |
| Bayes' theorem and base rates (why most alerts are false alarms) | `risk_model.py` |
| Calibration and the Brier score | `compare_models.py`, `nonlinear_model.py` |
| Decision theory (cost-based alert threshold) | `compare_models.py` |
| Time-series features (rolling slope and standard deviation) | `trend_model.py` |
| Interaction effects (Friedman H-statistic) and permutation importance | `interaction_analysis.py`, `nonlinear_model.py` |

### More topics used, in plain words

| Topic | What it means here | Where |
|---|---|---|
| Binomial / Bernoulli distribution | Whether each patient gets worse is a weighted coin flip, with a higher chance for worse vitals | all simulators (`rng.binomial`) |
| Log-normal distribution | Used for patient-specific drift strength: always positive, with a long tail of strong cases | `trend_model.py --hard` |
| Random walk (cumulative sum of noise) | Makes each patient's baseline wander slowly over time | `trend_model.py` |
| Sampling variability | A result from one split can be luck, so I repeat splits and report the spread (mean ± SD) | `compare_models.py`, `trend_model.py` |
| Class imbalance and stratified splitting | Only 4-8% of patients get worse, so splits keep that ratio the same in train and test | all scripts |
| Maximum likelihood estimation | Logistic regression picks the coefficients that make the observed outcomes most likely | `risk_model.py`, `build_web.py` |
| Regularization | A penalty that stops a model fitting noise; used lightly in boosting, and almost off in the dashboard model so its coefficients stay interpretable | `nonlinear_model.py`, `build_web.py` |
| Overfitting and hyperparameter tuning | Grid search with grouped cross-validation on a dev set, then one final test on untouched patients | `nonlinear_model.py` |
| Data leakage | Splitting by patient and using only past data in rolling features, so the test is honest | `trend_model.py`, `nonlinear_model.py` |
| Missing data | 15% of readings are dropped and carried forward, which flattens trends | `trend_model.py --hard` |
| Paired comparison | Both models are scored on the same resampled patients, so the difference has its own confidence interval | `trend_model.py`, `nonlinear_model.py` |
| Bayes-optimal threshold | If a miss costs 50 times a false alarm, the best cut-off is about 1/51 = 0.020 | `compare_models.py` |
| Effect size vs significance | A tiny p-value doesn't mean a large effect. Odds ratios show how big each effect is | `risk_model.py` |
| Correlated features | Why permutation importance and H^2 describe the model and don't prove a cause | `interaction_analysis.py` |
| Reproducibility | Fixed random seeds, so every run gives the same numbers | all scripts |

### Topics not yet in the project (good next additions)

| Topic | How it would apply here |
|---|---|
| Correlation and the correlation matrix | See which vitals move together (for example heart rate and breathing rate) and why that complicates "which feature matters" |
| Chi-square test and Fisher's exact test | Test whether alert rates differ between groups, such as age bands |
| ANOVA and non-parametric tests (Mann-Whitney, Kruskal-Wallis) | Compare vitals across several patient groups, and handle skewed data where the t-test is a poor fit |
| Multiple-testing correction (Bonferroni, false discovery rate) | The six t-tests in `risk_model.py` are uncorrected; with many more features, some "significant" results would be chance |
| Bayesian inference | Update a patient's risk as each new reading arrives, instead of starting fresh each hour |
| Survival analysis (Kaplan-Meier, Cox model) | Model *time until* deterioration, not just whether it happens, and handle patients discharged before an event |
| Kalman filter or exponential smoothing | Smooth noisy vital-sign streams more carefully than a rolling window |
| Autocorrelation and stationarity | Check how strongly each hour's reading depends on the last, which the random-walk simulation assumes |
| Outlier and anomaly detection (z-score, IQR, isolation forest) | Flag a single impossible reading, such as a loose sensor, before it triggers an alert |
| Multiple imputation | Fill in missing readings with uncertainty, instead of carrying the last value forward |
| Decision-curve analysis | Show whether using the model beats "alert everyone" or "alert no one" at each cost ratio |
| Calibration methods (Platt scaling, isotonic regression) | Fix a boosting model whose "30% risk" does not match what actually happens |
| Fairness checks | Compare sensitivity and false-alarm rates across age groups so the model doesn't work worse for some patients |
| Power and sample size | How many patients are needed before a difference like +0.035 AUC is reliably detected |

## Models

| Model | Role |
|---|---|
| Logistic regression | Main model: interpretable, powers the web dashboard |
| Logistic regression with trend features | Tests whether the direction of change adds information |
| Gradient boosting (HistGradientBoosting) | Nonlinear model, to test whether complexity helps |

## Findings

1. **Logistic regression is hard to beat when the truth is additive.** On snapshot data it won (cross-validated AUC 0.801 vs 0.777 for boosting).
2. **Trend features help.** 6-hour slopes added +0.027 AUC (clean simulation) and +0.035 (hard simulation), better in 10 of 10 patient-level splits.
3. **Nonlinear models only pay off when interactions exist.** On additive data boosting vs logistic was +0.006 AUC (confidence interval spans 0). With joint-pattern events plus single-system decoys (`--interact`) it was **+0.072 AUC (95% CI +0.050 to +0.093)**, and PR-AUC 0.273 vs 0.110.
4. **Interaction analysis.** The boosting model's strongest interactions were within-system pairs (SpO2 x BP, H^2 0.80; heart rate x breathing rate, H^2 0.58), matching how the decoys were built. Logistic regression scored 0.000 on every pair, as a control. The cross-system slope interactions I expected were weak (0.11), because drift also shifts raw levels. H^2 describes the model, not the true mechanism (250-row sample, correlated features).
5. **Alarm fatigue.** At 86% sensitivity and a 7.8% event rate, only about 17% of alerts are real events. The alert threshold is a cost decision (the 50:1 miss-versus-false-alarm ratio in `compare_models.py` is an assumption).

## The web dashboard (`patient_risk.html`)

Built by `build_web.py`, which trains the logistic regression on the same synthetic data as `risk_model.py` and embeds the coefficients in `web_template.html`.

- **Main board:** four example patients with risk gauges, an example heart-monitor line, the body-measurement table, "why is the risk like this" bars, and sliders to try your own numbers. Risk, warnings and suggested next steps update live.
- **All patients** and **How it works** pages. The second explains the model in plain words, with statistics detail folded under "For experts".
- **Voice-over:** "Read aloud" explains the selected patient, and "Guided tour" walks through the page. It uses the browser's built-in speech, so no download or internet is needed, and the same words appear as on-screen captions.
- **Kannada:** the narration, captions and voice controls switch to Kannada. A Kannada voice is needed for speech. Microsoft Edge on Windows 11 usually has one ("Sapna"/"Gagan"), and Chrome often does not. If no voice is found, the page shows the text and a note, and never reads Kannada in an English voice. A native Kannada speaker should review the translation.
- **Dark theme** toggle, remembered between visits.
- **Design:** layout inspired by a healthcare-dashboard concept found on Behance; the name, logo and wording are original.

## Files

| File | Purpose |
|---|---|
| `risk_model.py`, `compare_models.py`, `trend_model.py`, `nonlinear_model.py`, `interaction_analysis.py` | Analysis scripts |
| `build_web.py`, `web_template.html` | Generate the dashboard |
| `patient_risk.html` | The dashboard (generated; edit the template, then run `build_web.py`) |
| `*.png` | Charts written by the scripts |
| `../server.py`, `../kea-assistant.html` | Pre-existing, unrelated to this project (left in the parent folder) |

## Methodology rules

- **Split by patient, not by row.** Hourly rows from one patient are correlated, and a row-level split leaks and inflates AUC.
- **Past data only** in rolling features (no look-ahead).
- **Tune on a dev set and report on untouched patients,** with bootstrap intervals resampled by patient.
- **Report PR-AUC alongside AUC** at low event rates, because precision drives alarm fatigue.

## Limitations

- The simulator, including the decoy design in `--interact`, was written by me, so the nonlinear win shows what is *possible*, not what real data will do.
- The clean simulation's AUC (0.998) is unrealistically high. Use `--hard`.
- The dashboard uses the simple logistic model. The boosting model would need a Python server.
- Trend lines and the ECG on the dashboard are illustrative, not data.
- `nonlinear_model.py` reuses the simulator by running `trend_model.py` through `runpy`. A shared `simulate()` module would be cleaner.
- Next steps: real data (PhysioNet; MIMIC needs credentialed access), missing-value indicators, calibrating the boosting model, decision-curve analysis.
