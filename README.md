# USDA.gov Self-Service & Bot-Traffic Analytics — Team 7

QM 389 · Using AI for Business Analytics · Fall 2026 · Mitch Daniels School of Business, Purdue University
Team 7: Eann Gatuna, Arianna Dilling, Alexis Coberg, Avery Lowry

**Live app:** https://team7-usda-analytics.streamlit.app (no login needed)
**AI assistant:** works without credentials using a rule-based engine; with a Gemini key configured (Streamlit secret `GEMINI_API_KEY`) it answers with Gemini, grounded only on the app's results.

## What the solution does

A two-layer assessment of USDA web usage for USDA executives:

1. **System-wide descriptive analysis** of all participating USDA sites from the GSA Digital Analytics Program (analytics.usa.gov): traffic trend, device, geography, channels, top domains, compared with all federal sites.
2. **Predictive analysis** of the six priority USDA.gov pages (Homepage, Press releases, Radio, Product of USA, Grants & Loans, Veterans) from the USDA GA4 extract (Sep 8 2025 – Sep 7 2026): bot-vs-human separation, a validated model of engaged sessions, eight user profiles with service recommendations, and a page-level friction map.

The app has seven tabs: Overview · Bot vs human · Predictive drivers · Profiles & recommendations · Friction map · Profile simulator · AI strategy assistant.

## Repository layout

```
app.py                       Streamlit app (reads ./data only)
requirements.txt             packages for the app (Streamlit Cloud installs these)
requirements-analysis.txt    extra packages to re-run the analysis
.streamlit/config.toml       Purdue black-and-gold theme
src/
  load.py       parse the wide, device-blocked GA4 workbook into a tidy table
  prep.py       dates (the extract has no year field), rates, features
  screen.py     bot-vs-human screening (four signals + Isolation Forest)
  model.py      grouped binomial logit + gradient boosting, blocked CV, driver importance
  profiles.py   driver-based user profiles P1–P8
  analysis.py   end-to-end pipeline -> data/*.csv, results.json, glm_params.json
data/
  raw/USDA_Dataset_Raw.xlsx          original GA4 workbook (course extract)
  raw/dap_usda.json, dap_federal.json GSA DAP summaries retrieved Dec 1 2026
  segments_screened.csv.gz            final dataset: every segment with signals and flag
  model_data.csv.gz                   final modeling dataset with profile and prediction
  results.json, *.csv                 results the app, deck and booklet use
  recommendations.json                service actions, friction map, AI roadmap (team-authored)
```

## Reproduce

```bash
pip install -r requirements.txt -r requirements-analysis.txt
python src/analysis.py data/raw/USDA_Dataset_Raw.xlsx   # ~1 minute; rewrites data/
streamlit run app.py
```

## How bot traffic was separated from genuine users

Unit: page × day × country × device segment (36,614 segments, 15.2M sessions; the "Totals" block in the workbook is dropped to avoid double counting). The workbook is sampled: counts step in ~13.9 increments.

| Signal | Rule |
|---|---|
| S1 Very short | average session duration < 10 s |
| S2 No history | non-US, desktop, zero returning users |
| S3 Volume spike | sessions > 10× the segment's own median day |
| S4 Anomaly | Isolation Forest outlier (top 5%, 400 trees, seed 42) on log volume, spike ratio, returning share, sessions per user, events per session, US, desktop, share of the page-day |

**Flag (likely automated)** = zero active users OR (≥ 2 signals AND at least one of S1/S2). A spike or anomaly alone never flags (real US news days spike too). **Engagement rate is never used**, so screening cannot create the engagement differences the model later explains.

Result: 40.2% of sessions flagged (strict rule 45.9%, loose 16.3%). Flagged traffic averages 5 s, is 99.7% desktop, 10% US, 0.2% returning. Radio's Jul–Aug 2026 surge is 92% flagged. Grants & Loans (#2) and Radio (#7) keep their engagement rank under every rule; Press releases rises from #6 to #4 once its 18% bot-like traffic is removed.

## How the predictive model was built and validated

* **Outcome:** engaged sessions ÷ sessions (GA4 engaged session = self-service proxy), human-likely traffic, six priority pages (27,070 segments, 9.1M sessions).
* **Predictors** (known at visit time): page, device, region, visitor history (returning share; measured only on segments with ≥ 70 users because the extract is sampled), weekend, season, surge day, page × device.
* **Excluded for leakage:** duration, bounce, views per session, event count (they define engagement).
* **Models:** grouped binomial logit (statsmodels GLM, frequency weights = sessions) and HistGradientBoosting on session-weighted rows; baselines: overall rate, page only.
* **Validation:** 5-fold CV blocked by ISO week (no same-week leakage); temporal holdout (train Sep 2025–May 2026, test Jun–Sep 2026); calibration by decile; robustness without Radio.

| Model (5-fold blocked CV) | AUC | Log loss | Rate error (pts) |
|---|---|---|---|
| Baseline (overall rate) | 0.500 | 0.692 | 23.6 |
| Page only | 0.683 | 0.605 | 14.9 |
| Gradient boosting | 0.746 | 0.606 | 15.9 |
| **Grouped logit (selected)** | **0.740** | **0.576** | **11.5** |

Temporal holdout AUC 0.77 (log loss 0.576 vs 0.686 baseline). Without Radio, AUC 0.61: differences among human-dominated pages are real but smaller. The logit is selected: best log loss and rate error, interpretable odds ratios.

**Ranked drivers** (drop-one increase in CV log loss): geography, content area (page), visitor history, device, surge day, weekend; season adds nothing. Excluding Radio: visitor history, content area, geography, device. Key odds ratios: Grants & Loans ×2.56 vs Homepage; returning-heavy visitors ×1.23 (×1.31 without Radio); mobile ×0.71 vs desktop; Asia ×0.31 vs US.

## Limitations

GA4 engagement is a proxy, not task completion. No verified bot labels exist; screening is probabilistic. Data are aggregated and sampled, so effects describe segments, not people. The workbook has no year field (Sep 8 is assigned to 2025). Veterans traffic starts in June 2026. Associations, not causes.

## Deploy (Streamlit Community Cloud)

New app → repository `egatuna/team7-usda-analytics`, branch `main`, main file `app.py`, URL `team7-usda-analytics`. Optional: Settings → Secrets → `GEMINI_API_KEY = "..."`.
