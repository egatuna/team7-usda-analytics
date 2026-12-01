"""End-to-end pipeline: raw GA4 workbook + DAP summaries -> screened data, model, profiles, results.json.
Run from the repo root:  python src/analysis.py data/raw/USDA_Dataset_Raw.xlsx  (also regenerates data/recommendations.json)"""
import sys, json, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
sys.path.insert(0, "src")
from load import load
from prep import prep
from screen import add_screen, wshare
import model as M
from profiles import PROFILES, assign

OUT = "data"
def r(x, n=3): return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), n)

def main(raw):
    import os; os.makedirs(OUT, exist_ok=True)
    long, _ = load(raw); long.to_csv("data/raw/long.csv", index=False)
    df = add_screen(prep("data/raw/long.csv"))
    R = {}
    # ---------- system-wide (DAP) ----------
    dap = json.load(open("data/raw/dap_usda.json")); fed = json.load(open("data/raw/dap_federal.json"))
    dev = dap["dev90"]["by_device"]; dt = sum(dev.values()); fdev = fed["dev90"]["by_device"]; fdt = sum(fdev.values())
    us_share = dict(dap["c90"]["top"])["United States"] / dap["c90"]["tot"]
    fus = dict(fed["c90"]["top"])["United States"] / fed["c90"]["tot"]
    daily = pd.DataFrame(dap["daily"], columns=["date", "visits"])
    R["system"] = {
        "visits30": dap["total30"]["visits"], "er30": r(dap["er30"]), "fed_er30": r(fed["er30"]),
        "eng_sec_per_visit": r(dap["dur30"]["userEngagementDuration"] / dap["dur30"]["visits"], 1),
        "fed_eng_sec_per_visit": r(fed["dur30"]["userEngagementDuration"] / fed["dur30"]["visits"], 1),
        "desktop_share": r(dev["desktop"] / dt), "mobile_share": r(dev["mobile"] / dt),
        "fed_desktop_share": r(fdev["desktop"] / fdt), "fed_mobile_share": r(fdev["mobile"] / fdt),
        "us_share90": r(us_share), "fed_us_share90": r(fus),
        "asia4_share90": r(sum(v for c, v in dap["c90"]["top"] if c in ("Singapore", "China", "Vietnam", "Hong Kong")) / dap["c90"]["tot"]),
        "top_countries90": [[c, r(v / dap["c90"]["tot"])] for c, v in dap["c90"]["top"][:8]],
        "top_domains90": dap["dom90"][:12],
        "direct_share30": r(dap["source_medium30"]["direct"] / dap["source_medium30"]["visits"]),
        "organic_share30": r((dap["source_medium30"]["google_organic"] + dap["source_medium30"]["bing_organic"]) / dap["source_medium30"]["visits"]),
        "ai_assistant_share7": r(dap["channel7"]["AI Assistant"] / dap["channel7"]["visits"], 4),
        "fed_ai_assistant_share7": r(fed["channel7"]["AI Assistant"] / fed["channel7"]["visits"], 4),
        "daily30_mean": int(daily.visits.mean()), "daily30_peak": dap["daily"][int(daily.visits.idxmax())],
        "daily30_first_half": int(daily.visits[:15].mean()), "daily30_second_half": int(daily.visits[15:].mean()),
        "source": dap["source"], "retrieved": dap["retrieved"]}
    daily.to_csv(f"{OUT}/dap_daily30.csv", index=False)
    pd.DataFrame(dap["dom90"], columns=["domain", "visits90"]).to_csv(f"{OUT}/dap_domains90.csv", index=False)
    pd.DataFrame(dap["c90"]["top"], columns=["country", "active_users90"]).to_csv(f"{OUT}/dap_countries90.csv", index=False)
    # ---------- GA4 workbook descriptive ----------
    df["ym"] = df.date.dt.to_period("M").astype(str)
    m = df.groupby(["ym", "page"]).agg(sessions=("Sessions", "sum"), engaged=("Engaged sessions", "sum")).reset_index()
    mr = df[df.retained].groupby(["ym", "page"]).agg(ret_sessions=("Sessions", "sum"), ret_engaged=("Engaged sessions", "sum")).reset_index()
    m = m.merge(mr, how="left").fillna(0); m.to_csv(f"{OUT}/monthly_page.csv", index=False)
    tot = df.Sessions.sum()
    R["workbook"] = {"period": "2025-09-08 to 2026-09-07", "segments": int(len(df)), "sessions": int(tot),
        "countries": int(df.country.nunique()),
        "us_share": r((df.us * df.Sessions).sum() / tot), "desktop_share": r((df.desktop * df.Sessions).sum() / tot)}
    # ---------- screening ----------
    sc = pd.DataFrame({c: wshare(df, c) for c in ["S1_short", "S2_noreturn", "S3_spike", "S4_anomaly", "flag_strict", "flag", "flag_loose"]})
    sc["sessions"] = df.groupby("page").Sessions.sum()
    def er(d): g = d.groupby("page")[["Engaged sessions", "Sessions"]].sum(); return g["Engaged sessions"] / g.Sessions
    sc["er_raw"] = er(df); sc["er_retained"] = er(df[df.retained])
    sc["er_strict"] = er(df[~df.flag_strict]); sc["er_loose"] = er(df[~df.flag_loose])
    sc["ret_sessions"] = df[df.retained].groupby("page").Sessions.sum()
    sc["vol_rank_raw"] = sc.sessions.rank(ascending=False); sc["vol_rank_ret"] = sc.ret_sessions.rank(ascending=False)
    for c in ["er_raw", "er_retained", "er_strict", "er_loose"]: sc["rank_" + c] = sc[c].rank(ascending=False)
    sc.reset_index().to_csv(f"{OUT}/screening_by_page.csv", index=False)
    fl = df[df.flag]; rt = df[df.retained]
    prof = lambda d: {"sessions": int(d.Sessions.sum()), "share": r(d.Sessions.sum() / tot),
        "engaged": r(d["Engaged sessions"].sum() / d.Sessions.sum()),
        "avg_dur_s": r((d["Average session duration"] * d.Sessions).sum() / d.Sessions.sum(), 1),
        "us": r((d.us * d.Sessions).sum() / d.Sessions.sum()), "desktop": r((d.desktop * d.Sessions).sum() / d.Sessions.sum()),
        "returning": r(d["Returning users"].sum() / d["Total users"].sum())}
    radio = df[df.page == "Radio"]
    rm = radio.groupby("ym").apply(lambda d: pd.Series({"sessions": d.Sessions.sum(), "flagged": (d.flag * d.Sessions).sum()})).reset_index()
    rm.to_csv(f"{OUT}/radio_monthly.csv", index=False)
    R["screening"] = {"overall": {k: r((df[k] * df.Sessions).sum() / tot) for k in ["flag_strict", "flag", "flag_loose"]},
        "flagged": prof(fl), "retained": prof(rt),
        "flagged_top_countries": [[c, r(v)] for c, v in (fl.groupby("country").Sessions.sum() / fl.Sessions.sum()).sort_values(ascending=False).head(5).items()],
        "radio_flag_share": r(sc.loc["Radio", "flag"]), "radio_jul_aug_flag": r(rm[rm.ym.isin(["2026-07", "2026-08"])].flagged.sum() / rm[rm.ym.isin(["2026-07", "2026-08"])].sessions.sum()),
        "radio_peak_month": rm.loc[rm.sessions.idxmax(), "ym"], "radio_mar_sessions": int(rm.set_index("ym").loc["2026-03", "sessions"]),
        "radio_jul_sessions": int(rm.set_index("ym").loc["2026-07", "sessions"]),
        "flag_without_S1": r(((df["Active users"] == 0) | ((df[["S2_noreturn", "S3_spike", "S4_anomaly"]].sum(axis=1) >= 2) & df.S2_noreturn)).mul(df.Sessions).sum() / tot),
        "ranks_stable": bool((sc[["rank_er_raw", "rank_er_retained", "rank_er_strict", "rank_er_loose"]].nunique(axis=1) == 1).all())}
    # ---------- model ----------
    d = M.features(df)
    cv, oof, oofg = M.cv_eval(d)
    cvs = cv.groupby("model")[["auc", "logloss", "brier", "rate_mae_pts"]].agg(["mean", "std"])
    cvs.columns = ["_".join(c) for c in cvs.columns]; cvs = cvs.reset_index(); cvs.to_csv(f"{OUT}/model_cv.csv", index=False)
    imp, full = M.importance(d)
    impd = (imp / imp.clip(lower=0).sum()).clip(lower=0)
    g = M.glm(d)
    ors = pd.DataFrame({"term": g.params.index, "odds_ratio": np.exp(g.params.values),
                        "lo": np.exp(g.conf_int()[0].values), "hi": np.exp(g.conf_int()[1].values), "p": g.pvalues.values})
    ors.to_csv(f"{OUT}/odds_ratios.csv", index=False)
    json.dump({"params": {k: float(v) for k, v in g.params.items()}, "formula": M.FORMULA}, open(f"{OUT}/glm_params.json", "w"), indent=1)
    tr = d[d.date < "2026-06-01"]; te = d[(d.date >= "2026-06-01") & (d.page != "Veterans")]
    f2 = M.FORMULA.replace(" + C(page):C(device)", "")
    gt = M.glm(tr[tr.page != "Veterans"], f2)
    temporal = M.metrics(te, gt.predict(te).values)
    tbase = M.metrics(te, np.full(len(te), tr.engaged.sum() / tr.sess.sum()))
    ten = te[te.page != "Radio"]
    temporal_nr = M.metrics(ten, gt.predict(ten).values); tbase_nr = M.metrics(ten, np.full(len(ten), tr.engaged.sum() / tr.sess.sum()))
    radio_shift = [r(tr[tr.page == "Radio"].engaged.sum() / tr[tr.page == "Radio"].sess.sum()), r(te[te.page == "Radio"].engaged.sum() / te[te.page == "Radio"].sess.sum())]
    dn = d[d.page != "Radio"].copy(); dn["page"] = dn.page.cat.remove_unused_categories()
    cvn, _, _ = M.cv_eval(dn); impn, _ = M.importance(dn)
    gn = M.glm(dn)
    def ov(t, gg): return r(np.exp(gg.params[t]), 2) if t in gg.params else None
    da = M.features(df, include_unverified=True)
    cva, _, _ = M.cv_eval(da); impa, _ = M.importance(da); ga = M.glm(da)
    UNV = {"n_sessions": int(da.sess.sum()), "unverified_sessions": int(da[da.region == "Asia"].sess.sum()),
           "cv": {mname: {k: r(v, 3) for k, v in row.items()} for mname, row in cva.groupby("model")[["auc", "logloss", "rate_mae_pts"]].mean().iterrows()},
           "importance": [[k, r(v, 3)] for k, v in (impa / impa.clip(lower=0).sum()).clip(lower=0).items()],
           "or": {"Grants & Loans": ov("C(page)[T.Grants & Loans]", ga), "mobile": ov("C(device)[T.mobile]", ga), "returning_heavy": ov("C(visitor)[T.Returning-heavy (30%+)]", ga),
                  "new_heavy": ov("C(visitor)[T.New-heavy (<10%)]", ga), "asia": ov("C(region)[T.Asia]", ga)}}
    d["oof"] = oof; d["dec"] = pd.qcut(d.oof.rank(method="first"), 10, labels=False)
    cal = d.groupby("dec").apply(lambda x: pd.Series({"pred": np.average(x.oof, weights=x.sess), "obs": x.engaged.sum() / x.sess.sum(), "sessions": x.sess.sum()})).reset_index()
    cal.to_csv(f"{OUT}/calibration.csv", index=False)
    def orv(t, gg=g): return r(np.exp(gg.params[t]), 2) if t in gg.params else None
    R["model"] = {"n_segments": int(len(d)), "n_sessions": int(d.sess.sum()), "formula": M.FORMULA,
        "cv": {mname: {k: r(cvs.set_index("model").loc[mname, k + "_mean"], 3) for k in ["auc", "logloss", "brier", "rate_mae_pts"]} | {"auc_sd": r(cvs.set_index("model").loc[mname, "auc_std"], 3)} for mname in cvs.model},
        "temporal": {k: r(v, 3) for k, v in temporal.items()}, "temporal_base": {k: r(v, 3) for k, v in tbase.items()},
        "temporal_no_radio": {k: r(v, 3) for k, v in temporal_nr.items()}, "temporal_no_radio_base": {k: r(v, 3) for k, v in tbase_nr.items()}, "radio_human_er_train_test": radio_shift,
        "no_radio_cv": {mname: {k: r(v, 3) for k, v in row.items()} for mname, row in cvn.groupby("model")[["auc", "logloss", "rate_mae_pts"]].mean().iterrows()},
        "importance": [[k, r(v, 3), r(imp[k] * 1000, 2)] for k, v in impd.items()],
        "importance_no_radio": [[k, r(v * 1000, 2)] for k, v in impn.items()],
        "importance_no_radio_share": [[k, r(v, 3)] for k, v in (impn / impn.clip(lower=0).sum()).clip(lower=0).items()],
        "or": {"Grants & Loans": orv("C(page)[T.Grants & Loans]"), "Veterans": orv("C(page)[T.Veterans]"),
               "Press releases": orv("C(page)[T.Press releases]"), "Product of USA": orv("C(page)[T.Product of USA]"),
               "Radio": orv("C(page)[T.Radio]"), "mobile": orv("C(device)[T.mobile]"), "tablet": orv("C(device)[T.tablet]"),
               "returning_heavy": orv("C(visitor)[T.Returning-heavy (30%+)]"), "new_heavy": orv("C(visitor)[T.New-heavy (<10%)]"),
               "other_intl": orv("C(region)[T.Other intl]"), "small_segment": orv("C(visitor)[T.Small segment]"), "europe": orv("C(region)[T.Europe]"), "canada": orv("C(region)[T.Canada]"),
               "latam": orv("C(region)[T.Latin America]"), "weekend": orv("weekend"), "surge": orv("surge"),
               "gl_mobile_interaction": orv("C(page)[T.Grants & Loans]:C(device)[T.mobile]"),
               "press_mobile_interaction": orv("C(page)[T.Press releases]:C(device)[T.mobile]"),
               "usa_mobile_interaction": orv("C(page)[T.Product of USA]:C(device)[T.mobile]")},
        "or_no_radio": {"returning_heavy": orv("C(visitor)[T.Returning-heavy (30%+)]", gn), "new_heavy": orv("C(visitor)[T.New-heavy (<10%)]", gn),
                        "mobile": orv("C(device)[T.mobile]", gn), "europe": orv("C(region)[T.Europe]", gn)},
        "with_unverified": UNV,
        "calibration_top_decile": [r(cal.pred.iloc[-1]), r(cal.obs.iloc[-1])], "calibration_bottom_decile": [r(cal.pred.iloc[0]), r(cal.obs.iloc[0])]}
    # ---------- profiles ----------
    d["profile"] = assign(d); d["pred"] = g.predict(d).values
    u = da[da.region == "Asia"].copy(); u["profile"] = "P8"; u["pred"] = u.engaged / u.sess   # unverified: not modelled, observed rate
    d = pd.concat([d, u[d.columns.intersection(u.columns)]], ignore_index=True)
    R_unv_share = u.sess.sum() / tot
    names = {p: (n, desc) for p, n, desc in PROFILES}
    ps = d.groupby("profile").apply(lambda x: pd.Series({"sessions": x.sess.sum(), "share": x.sess.sum() / d.sess.sum(),
        "engaged_obs": x.engaged.sum() / x.sess.sum(), "engaged_pred": np.average(x.pred, weights=x.sess),
        "exits_ps": x.Exits.sum() / x.sess.sum(), "returning": x["Returning users"].sum() / x["Total users"].sum(),
        "mobile": (x.device.astype(str).isin(["mobile", "tablet"]) * x.sess).sum() / x.sess.sum()})).reset_index()
    ps["name"] = ps.profile.map(lambda p: names[p][0]); ps["description"] = ps.profile.map(lambda p: names[p][1])
    ps.to_csv(f"{OUT}/profiles.csv", index=False)
    pp = d.groupby(["profile", "page"], observed=True).apply(lambda x: pd.Series({"sessions": x.sess.sum(), "engaged": x.engaged.sum() / x.sess.sum(), "exits_ps": x.Exits.sum() / x.sess.sum()})).reset_index()
    pp.to_csv(f"{OUT}/profile_page.csv", index=False)
    # ---------- friction (retained, page x device) ----------
    fr = df[df.retained & df.page.isin(M.PAGES) & (df.country.map(M.region) != "Asia")].groupby(["page", "device"]).agg(sessions=("Sessions", "sum"), engaged=("Engaged sessions", "sum"), exits=("Exits", "sum"),
            dur=("Average session duration", lambda s: np.average(s, weights=df.loc[s.index, "Sessions"]))).reset_index()
    fr["er"] = fr.engaged / fr.sessions; fr["exits_ps"] = fr.exits / fr.sessions; fr.to_csv(f"{OUT}/friction_page_device.csv", index=False)
    R["profiles"] = ps.round(4).to_dict(orient="records")
    R["screening"]["unverified_share"] = r(R_unv_share)
    R["screening"]["radio_share_of_unverified"] = r(u[u.page.astype(str) == "Radio"].sess.sum() / u.sess.sum())
    # ---------- datasets for repo ----------
    keep = ["page", "date", "country", "device", "Active users", "Total users", "Returning users", "Sessions", "Engaged sessions",
            "Average session duration", "Exits", "Event count", "S1_short", "S2_noreturn", "S3_spike", "S4_anomaly", "n_signals", "flag", "retained"]
    df[keep].to_csv(f"{OUT}/segments_screened.csv.gz", index=False, compression="gzip")
    d[["page", "date", "country", "region", "device", "visitor", "weekend", "season", "surge", "sess", "engaged", "profile", "pred"]].to_csv(f"{OUT}/model_data.csv.gz", index=False, compression="gzip")
    json.dump(R, open(f"{OUT}/results.json", "w"), indent=1, default=str)
    print(json.dumps(R, indent=1, default=str)[:9000])

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/raw/USDA_Dataset_Raw.xlsx")
    import runpy; runpy.run_path("src/recommendations.py")
