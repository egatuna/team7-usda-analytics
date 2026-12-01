"""Predictive model of engaged sessions on retained (human-likely) traffic, six priority pages.
Outcome: engaged sessions out of sessions (GA4 engaged session = self-service success proxy).
Predictors (all known before/at the visit, none define engagement): page, device, region,
returning-visitor share, weekend, season, surge day.  Excluded for leakage: duration, bounce,
views per session, event count.
Models: grouped binomial logit (statsmodels GLM, frequency weights = sessions) and a
gradient-boosted tree (HistGradientBoosting) on session-weighted expanded rows.
Validation: 5-fold blocked CV grouped by ISO week + temporal holdout (train Sep 2025-May 2026, test Jun-Sep 2026)."""
import numpy as np, pandas as pd, statsmodels.api as sm, statsmodels.formula.api as smf
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, log_loss, brier_score_loss
from sklearn.ensemble import HistGradientBoostingClassifier

PAGES = ["Homepage", "Radio", "Press releases", "Product of USA", "Grants & Loans", "Veterans"]
REGION = {"United States": "US"}
ASIA = {"Singapore","China","Vietnam","Hong Kong","India","Bangladesh","Pakistan","Japan","South Korea","Philippines","Indonesia","Taiwan","Thailand","Malaysia"}
LATAM = {"Brazil","Mexico","Argentina","Colombia","Peru","Chile","Ecuador","Venezuela"}
EUROPE = {"Germany","United Kingdom","France","Netherlands","Ireland","Spain","Italy","Poland","Sweden","Belgium"}
NA = {"Canada"}

def region(c):
    if c == "United States": return "US"
    if c in ASIA: return "Asia"
    if c in LATAM: return "Latin America"
    if c in EUROPE: return "Europe"
    if c in NA: return "Canada"
    return "Other intl"

def features(df, include_unverified=False):
    """Human-likely segments on the six pages. By default the retained Asia-routed segments are set aside as
    'unverified' (profile P8): they passed screening but behave like residual automation (14% engaged, 7% returning,
    88% on Radio), and leaving them in makes geography an artefact driver. include_unverified=True keeps them (sensitivity)."""
    d = df[df.page.isin(PAGES) & df.retained].copy()
    d["region"] = d.country.map(region)
    if not include_unverified:
        d = d[d.region != "Asia"].copy()
    # Sampled extract: counts step in ~13.9 increments, so returning share is only measured on segments with >= 70 users
    big = d["Total users"] >= 70
    d["visitor"] = np.where(~big, "Small segment", np.where(d.ret_share < 0.10, "New-heavy (<10%)",
                   np.where(d.ret_share < 0.30, "Some returning (10-30%)", "Returning-heavy (30%+)")))
    d["weekend"] = (d.weekday >= 5).astype(int)
    d["season"] = d.date.dt.month.map(lambda m: "Fall" if m in (9,10,11) else "Winter" if m in (12,1,2) else "Spring" if m in (3,4,5) else "Summer")
    pday = d.groupby(["page", "date"]).Sessions.transform("sum")
    pmed = d.groupby(["page", "date"]).Sessions.sum().groupby(level=0).median()
    d["surge"] = (pday > 3 * d.page.map(pmed)).astype(int)
    d["engaged"] = d["Engaged sessions"].clip(upper=d.Sessions).round()
    d["sess"] = d.Sessions.round()
    d["not_eng"] = d.sess - d.engaged
    d["week"] = d.date.dt.isocalendar().week.astype(int) + 100 * d.date.dt.isocalendar().year.astype(int)
    for c, ref in [("page", "Homepage"), ("device", "desktop"), ("region", "US"), ("visitor", "Some returning (10-30%)"), ("season", "Fall")]:
        d[c] = pd.Categorical(d[c], categories=[ref] + sorted(set(d[c].astype(str)) - {ref}))
    return d

FORMULA = "C(page) + C(device) + C(region) + C(visitor) + weekend + C(season) + surge + C(page):C(device)"
DRIVERS = {"Content area (page)": ["page"], "Device": ["device"], "Visitor history (returning share)": ["visitor"],
           "Geography (region)": ["region"], "Surge day": ["surge"], "Season": ["season"], "Weekend": ["weekend"]}

def glm(tr, formula=FORMULA):
    tr = tr.copy(); tr["p"] = tr.engaged / tr.sess
    return smf.glm("p ~ " + formula, data=tr, family=sm.families.Binomial(), freq_weights=tr.sess).fit()

def expand(d):
    pos = d.assign(y=1, w=d.engaged); neg = d.assign(y=0, w=d.not_eng)
    e = pd.concat([pos, neg]); return e[e.w > 0]

def metrics(d, p):
    e = expand(d.assign(pred=p)); y, w, q = e.y.values, e.w.values, np.clip(e.pred.values, 1e-6, 1 - 1e-6)
    return {"auc": roc_auc_score(y, q, sample_weight=w), "logloss": log_loss(y, q, sample_weight=w),
            "brier": brier_score_loss(y, q, sample_weight=w),
            "rate_mae_pts": 100 * np.average(np.abs(d.engaged / d.sess - p), weights=d.sess)}

CAT = ["page", "device", "region", "visitor", "season"]; NUM = ["weekend", "surge"]
def gbm_xy(d):
    X = pd.concat([d[CAT].apply(lambda s: s.cat.codes), d[NUM]], axis=1); return X
def gbm_fit(tr):
    e = expand(tr); m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_depth=4,
            categorical_features=list(range(len(CAT))), random_state=42)
    m.fit(gbm_xy(e), e.y, sample_weight=e.w); return m

def cv_eval(d, k=5, formula=FORMULA):
    gkf = GroupKFold(n_splits=k); rows = []; oof = np.zeros(len(d)); oofg = np.zeros(len(d))
    for i, (a, b) in enumerate(gkf.split(d, groups=d.week)):
        tr, te = d.iloc[a], d.iloc[b]
        g = glm(tr, formula); p = g.predict(te).values; oof[b] = p
        base = np.full(len(te), tr.engaged.sum() / tr.sess.sum())
        pg = tr.groupby("page", observed=True).apply(lambda x: x.engaged.sum() / x.sess.sum()); pp = te.page.map(pg).astype(float).values
        hb = gbm_fit(tr).predict_proba(gbm_xy(te))[:, 1]; oofg[b] = hb
        for name, pr in [("Baseline (overall rate)", base), ("Page only", pp), ("Grouped logit", p), ("Gradient boosting", hb)]:
            rows.append({"fold": i, "model": name, **metrics(te, pr)})
    r = pd.DataFrame(rows); return r, oof, oofg

def importance(d, k=5):
    """Drop-one-driver increase in CV log loss (grouped logit), session-weighted."""
    full = cv_eval_glm_only(d, FORMULA, k)
    out = {}
    for name, cols in DRIVERS.items():
        terms = [t.strip() for t in FORMULA.split("+")]
        keep = [t for t in terms if not any(c in t for c in cols)]
        out[name] = cv_eval_glm_only(d, " + ".join(keep), k) - full
    return pd.Series(out).sort_values(ascending=False), full

def cv_eval_glm_only(d, formula, k=5):
    gkf = GroupKFold(n_splits=k); ll = []; w = []
    for a, b in gkf.split(d, groups=d.week):
        tr, te = d.iloc[a], d.iloc[b]; p = glm(tr, formula).predict(te).values
        ll.append(metrics(te, p)["logloss"] * te.sess.sum()); w.append(te.sess.sum())
    return sum(ll) / sum(w)
