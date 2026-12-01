import pandas as pd, numpy as np
def prep(path="data/raw/long.csv"):
    df = pd.read_csv(path)
    df = df[df.device.isin(["desktop","mobile","tablet"])].copy()
    df["month"] = df.month.astype(int); df["day"] = df.day.astype(int)
    # Extract covers 2025-09-08..2026-09-08; no year field. Sep 1-7 -> 2026, Sep 9-30 -> 2025.
    # Sep 8 appears at both ends of the window; assigned to 2025 (start), documented as a limitation.
    yr = np.where((df.month > 9) | ((df.month == 9) & (df.day >= 8)), 2025, 2026)
    df["date"] = pd.to_datetime(dict(year=yr, month=df.month, day=df.day), errors="coerce")
    df = df.dropna(subset=["date"])
    s = df["Sessions"]
    df["eng_rate"] = df["Engaged sessions"] / s
    df["exits_ps"] = df["Exits"] / s
    df["ret_share"] = (df["Returning users"] / df["Total users"].replace(0, np.nan)).fillna(0).clip(0, 1)
    df["sess_per_user"] = s / df["Active users"].replace(0, np.nan)
    df["events_ps"] = df["Event count"] / s
    df["us"] = (df.country == "United States").astype(int)
    df["weekday"] = df.date.dt.dayofweek
    return df
