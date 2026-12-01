"""Bot-vs-human screening (final). Unit = page x day x country x device segment.
Four behaviour signals, none of which is the engagement outcome:
  S1 short   : average session duration < 10 s
  S2 noreturn: non-US, desktop, zero returning users
  S3 spike   : sessions > 10x the segment's own page-country-device median day
  S4 anomaly : Isolation Forest outlier (top 5%) on volume/repeat/event-mix features
Flag (likely automated) = zero active users OR (>= 2 of 4 signals AND at least one quality signal S1/S2).
A volume spike or statistical anomaly alone is never enough (real US news days spike too).
Strict = zero OR any quality signal (S1 or S2).  Loose = zero OR (S1 and S2 and a volume signal S3/S4).
Layered multi-signal design follows bot-management practice (Cloudflare) and behaviour-based
detection research (Doran & Gokhale 2011; Liu et al. 2008)."""
import numpy as np, pandas as pd
from sklearn.ensemble import IsolationForest

IF_FEATS = ["log_sess", "spike_ratio", "ret_share", "sess_per_user", "log_events_ps", "us", "desktop", "conc"]

def add_screen(df, contamination=0.05, seed=42):
    df = df.copy()
    df["desktop"] = (df.device == "desktop").astype(int)
    df["log_sess"] = np.log1p(df.Sessions)
    med = df.groupby(["page", "country", "device"]).Sessions.transform("median").clip(lower=1)
    df["spike_ratio"] = np.log1p(df.Sessions / med)
    df["log_events_ps"] = np.log1p(df.events_ps)
    df["conc"] = df.Sessions / df.groupby(["page", "date"]).Sessions.transform("sum")
    iso = IsolationForest(n_estimators=400, contamination=contamination, random_state=seed)
    X = df[IF_FEATS].fillna(0).values
    iso.fit(X)
    df["if_score"] = -iso.score_samples(X)
    df["S1_short"] = df["Average session duration"] < 10
    df["S2_noreturn"] = (df.us == 0) & (df.device == "desktop") & (df["Returning users"] == 0)
    df["S3_spike"] = (df.Sessions / med) > 10
    df["S4_anomaly"] = iso.predict(X) == -1
    sig = df[["S1_short", "S2_noreturn", "S3_spike", "S4_anomaly"]].sum(axis=1)
    zero = df["Active users"] == 0
    df["n_signals"] = sig
    q = df.S1_short | df.S2_noreturn
    df["flag"] = zero | ((sig >= 2) & q)
    df["flag_strict"] = zero | q
    df["flag_loose"] = zero | (df.S1_short & df.S2_noreturn & (df.S3_spike | df.S4_anomaly))
    df["retained"] = ~df.flag
    return df

def wshare(df, col, by="page"):
    return (df[col] * df.Sessions).groupby(df[by]).sum() / df.groupby(by).Sessions.sum()
