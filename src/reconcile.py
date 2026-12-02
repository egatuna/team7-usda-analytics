"""Reconcile detail-row sessions with the workbook's own GA4 header totals, and test the
Product of USA mobile gap without the March 2026 spike. Writes data/reconciliation.json.

Run after analysis.py:  python src/reconcile.py
"""
import json
import pandas as pd
from load import load

RAW = "data/raw/USDA_Dataset_Raw.xlsx"


def main():
    df, tdf = load(RAW)
    tdf["Sessions"] = pd.to_numeric(tdf["Sessions"], errors="coerce")
    hdr = tdf[tdf.device == "Totals"].set_index("page").Sessions
    det = df[df.device != "Totals"].groupby("page").Sessions.sum()
    pages = {p: {"header_total": int(hdr[p]), "detail_sum": int(det[p]), "gap_pct": round(100 * (det[p] / hdr[p] - 1), 1)} for p in hdr.index}

    seg = pd.read_csv("data/segments_screened.csv.gz")
    detail_total, flagged = seg.Sessions.sum(), seg.loc[seg.flag == 1, "Sessions"].sum()
    header_total = float(hdr.sum())
    radio_excess = float(det["Radio"] - hdr["Radio"])
    # Flags are set per row, so the deduplicated flagged share can only be bounded:
    # upper = all detail rows count; lower = the whole Radio excess was duplicated flagged traffic.
    flag_upper = flagged / detail_total
    flag_lower = (flagged - radio_excess) / header_total

    m = pd.read_csv("data/model_data.csv.gz", parse_dates=["date"])
    pou = m[(m.page == "Product of USA") & m.device.isin(["desktop", "mobile"])]
    march = (pou.date.dt.year == 2026) & (pou.date.dt.month == 3)

    def gap(d):
        g = d.groupby("device")[["sess", "engaged"]].sum()
        er = g.engaged / g.sess
        return {"desktop": round(er["desktop"], 3), "mobile": round(er["mobile"], 3), "gap_pts": round(100 * (er["mobile"] - er["desktop"]), 1)}

    out = {
        "pages": pages,
        "detail_total": int(detail_total), "header_total": int(header_total),
        "radio_excess": int(radio_excess),
        "flag_share_upper": round(flag_upper, 3), "flag_share_lower": round(flag_lower, 3),
        "product_of_usa": {"all_months": gap(pou), "excluding_march_2026": gap(pou[~march]),
                           "march_2026_only": gap(pou[march]), "march_share_of_sessions": round(pou[march].sess.sum() / pou.sess.sum(), 3)},
    }
    json.dump(out, open("data/reconciliation.json", "w"), indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
