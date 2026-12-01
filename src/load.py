"""Parse the USDA GA4 raw workbook (wide, device-blocked) into a tidy long table."""
import openpyxl, pandas as pd, sys

PAGE_MAP = {"Homepage": "Homepage", "Radio Page": "Radio", "Press Release Page": "Press releases",
            "Product of USA Page": "Product of USA", "Grants and Loans Page": "Grants & Loans",
            "Veterans": "Veterans", "Disaster Resources Page": "Disaster Resources"}
METRICS = ["Active users", "Total users", "Returning users", "Sessions", "Engaged sessions",
           "Views per session", "Average session duration", "Bounce rate", "Event count", "Exits"]

def load(path):
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    rows, totals = [], []
    for ws in wb.worksheets:
        page = PAGE_MAP.get(ws.title.strip(), ws.title.strip())
        it = ws.iter_rows(values_only=True)
        dev = hdr = None
        for r in it:
            if r and len(r) > 4 and r[4] == "Device category":
                dev = list(r); hdr = list(next(it)); break
        tot = next(it)
        blocks = {}
        for j in range(5, len(hdr)):
            if dev[j] is None or hdr[j] is None: continue
            blocks.setdefault(dev[j], {})[hdr[j]] = j
        for d, cols in blocks.items():
            totals.append({"page": page, "device": d, **{m: tot[cols[m]] for m in cols}})
        for r in it:
            if r is None or r[0] is None: continue
            for d, cols in blocks.items():
                rec = {"page": page, "title": r[0], "month": r[1], "day": r[2], "country": r[3],
                       "path": r[4], "device": d}
                for m, j in cols.items():
                    rec[m] = r[j] if j < len(r) else None
                rows.append(rec)
    df = pd.DataFrame(rows); tdf = pd.DataFrame(totals)
    for m in METRICS:
        if m in df: df[m] = pd.to_numeric(df[m], errors="coerce").fillna(0)
    df = df[df["Sessions"] > 0].copy()
    return df, tdf

if __name__ == "__main__":
    df, tdf = load(sys.argv[1])
    df.to_csv("data/long.csv", index=False); tdf.to_csv("data/header_totals.csv", index=False)
    print(df.shape); print(df.head())
    print(df.groupby("page")[["Sessions","Engaged sessions","Exits"]].sum().sort_values("Sessions", ascending=False))
    print(tdf.groupby("page")[["Sessions"]].sum())
    print("cols per device:", tdf.columns.tolist())
    print(df.groupby(["page","device"])["Sessions"].sum().unstack())
    print("months", sorted(df.month.dropna().unique()), "countries", df.country.nunique())
