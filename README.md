# USDA.gov Self-Service & Bot-Traffic Analytics — Team 7

QM 389 · Using AI for Business Analytics · Fall 2026 · Mitch Daniels School of Business, Purdue University
Team 7: Eann Gatuna, Arianna Dilling, Alexis Coberg, Avery Lowry

**Live app:** https://team7-usda-analytics.streamlit.app (no login needed)
**AI assistant:** answers with Google Gemini (Flash models discovered via the REST API; fast Flash-Lite first, then full Flash), grounded only on the app's results; the key is stored in the app's Streamlit secret `GEMINI_API_KEY`. If Gemini is unavailable, a rule-based engine answers from the same data. Users need no credentials.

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
  recommendations.py  service actions, friction map, AI roadmap with figures filled from results
data/
  raw/USDA_Dataset_Raw.xlsx          original GA4 workbook (course extract)
  raw/dap_usda.json, dap_federal.json GSA DAP summaries retrieved Dec 1 2026
  segments_screened.csv.gz            final dataset: every segment with signals and flag
  model_data.csv.gz                   final modeling dataset with profile and prediction
  results.json, *.csv                 results the app, deck and booklet use
  recommendations.json                service actions, friction map, AI roadmap (team-authored text, figures from results)
```

## Reproduce

```bash
pip install -r requirements.txt -r requirements-analysis.txt
python src/analysis.py data/raw/USDA_Dataset_Raw.xlsx   # ~2 minutes; rewrites data/ and recommendations.json
python src/reconcile.py                                     # totals reconciliation + Product of USA spike check
pytest -q tests                                             # app smoke test, simulator guard, headline numbers, reconciliation
streamlit run app.py
```

## How bot traffic was separated from genuine users

Unit: page × day × country × device segment (36,614 segments, 15.2M sessions; the "Totals" block in the workbook is dropped to avoid double counting). **Totals reconciliation** (`src/reconcile.py` → `data/reconciliation.json`): six pages match GA4's header totals within 1.7%, but Radio's rows sum to 8.72M vs a 6.80M header total (+28%, almost all desktop), so the extract is 13.3M sessions by GA4's totals. Flags are per row, so the deduplicated flagged share is bounded between 32% and 40%. Product of USA: 55% of its sessions are a March 2026 spike; excluding it, the verified mobile gap is about −13 points (still the largest program-page gap). The workbook is sampled: counts step in ~13.9 increments.

| Signal | Rule |
|---|---|
| S1 Very short | average session duration < 10 s |
| S2 No history | non-US, desktop, zero returning users |
| S3 Volume spike | sessions > 10× the segment's own median day |
| S4 Anomaly | Isolation Forest outlier (top 5%, 400 trees, seed 42) on log volume, spike ratio, returning share, sessions per user, events per session, US, desktop, share of the page-day |

**Flag (likely automated)** = zero active users OR (≥ 2 signals AND at least one of S1/S2). A spike or anomaly alone never flags (real US news days spike too). **Engagement rate is never used**, so screening cannot create the engagement differences the model later explains.

Result: 40.2% of sessions flagged (strict rule 45.9%, loose 16.3%). Flagged traffic averages 5 s, is 99.7% desktop, 10% US, 0.2% returning. Radio's Jul–Aug 2026 surge is 92% flagged. Grants & Loans (#2) and Radio (#7) keep their engagement rank under every rule; Press releases rises from #6 to #4 of seven pages (#5 to #3 of the six priority pages) once its 18% bot-like traffic is removed.

**Caveats tested.** (1) S1 overlaps GA4's 10-second engagement rule; without S1 the screen still flags 22% and the top/bottom engagement ranks hold. (2) A further 16% of sessions passed screening but are Asia-routed (88% on Radio, 14% engaged, 7% returning). They are reported as **unverified (profile P8)** and set aside from the driver model, because leaving them in makes geography an artefact driver.

## How the predictive model was built and validated

* **Sample:** verified human traffic: screened segments on the six priority pages, excluding unverified Asia-routed segments (20,758 segments, 6.7M sessions).
* **Outcome:** engaged sessions ÷ sessions (GA4 engaged session = self-service proxy).
* **Predictors** (known at visit time): page, device, region, visitor history (returning share; measured only on segments with ≥ 70 users because the extract is sampled), weekend, season, surge day, page × device.
* **Excluded for leakage:** duration, bounce, views per session, event count (they define engagement).
* **Models:** grouped binomial logit (statsmodels GLM, frequency weights = sessions) and HistGradientBoosting on session-weighted rows; baselines: overall rate, page only.
* **Validation:** 5-fold CV blocked by ISO week; later-period holdout (train Sep 2025–May 2026, test Jun–Sep 2026); calibration by decile; robustness excluding Radio and including unverified traffic.

| Model (5-fold blocked CV, verified traffic) | AUC | Log loss | Rate error (pts) |
|---|---|---|---|
| Baseline (overall rate) | 0.500 | 0.682 | 15.0 |
| Page only | 0.555 | 0.672 | 13.9 |
| Gradient boosting | 0.628 | 0.655 | 11.1 |
| **Grouped logit (selected)** | **0.608** | **0.662** | **12.2** |

The logit is selected for interpretable odds ratios; gradient boosting is only marginally better (0.628 AUC). Later period, five pages excluding Radio: AUC 0.545 (weak out-of-time ranking), log loss 0.654 vs 0.662 baseline, rate error 11.2 vs 12.2 points. With Radio, the later-period fit is worse than baseline because Radio's verified engagement shifted from 30% to 45% in summer 2026: retrain quarterly. Including unverified traffic raises CV AUC to 0.74, but that lift comes from the Asia-routed segments, so it is not used.

**Ranked drivers** (share of the drop-one increase in CV log loss): Content area (page) 69%, Geography (region) 14%, Device 10%, Weekend 4%, Visitor history (returning share) 3%. Excluding Radio: Content area (page) 42%, Visitor history (returning share) 30%, Device 12%, Geography (region) 11%, Weekend 4%. Stable in every specification: Grants & Loans ×2.62 vs Homepage (desktop contrast), mobile ×0.70 vs desktop (Homepage contrast), returning-heavy visitors ×1.22. The model includes page × device interactions, so mobile odds differ by page: ×0.59 Grants & Loans, ×0.53 Product of USA, ×0.42 Radio, ×0.79 Veterans, ×1.92 Press releases.

## Limitations

GA4 engagement is a proxy, not task completion. No verified bot labels exist; screening is probabilistic, and the model's discrimination on verified traffic is modest (AUC 0.61), so recommendations rest on stable effect sizes rather than individual predictions. Data are aggregated and sampled, so effects describe segments, not people. The workbook has no year field (Sep 8 is assigned to 2025). Veterans traffic starts in June 2026. Associations, not causes.

## Deploy (Streamlit Community Cloud)

New app → repository `egatuna/team7-usda-analytics`, branch `main`, main file `app.py`, URL `team7-usda-analytics`. Optional: Settings → Secrets → `GEMINI_API_KEY = "..."`.
