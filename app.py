"""
USDA.gov Self-Service & Bot-Traffic Analytics — Team 7, QM 389 (Fall 2026)

Streamlit app for USDA executives. Seven views:
  1. Overview (all USDA sites, GSA DAP)       5. Content friction map
  2. Bot-vs-human screening                    6. Profile simulator
  3. Predictive drivers                        7. AI strategy assistant (Gemini, grounded; rule-based fallback)
  4. User profiles & service recommendations

All numbers are read from ./data, produced by src/analysis.py from the USDA GA4 extract
(Sep 8 2025 - Sep 7 2026) and GSA Digital Analytics Program summaries (retrieved Dec 1 2026).
"""
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

DATA = Path(__file__).parent / "data"

# ---------------------------------------------------------------- brand (Purdue black & gold, no blue)
BLACK, GOLD, AGED, BROWN, CRIMSON, GREY, CREAM, STEEL = "#000000", "#CFB991", "#DAAA00", "#8E6F3E", "#B1182E", "#555960", "#F4F2EE", "#9D9795"
SEQ = [CRIMSON, AGED, BROWN, GREY, GOLD, "#C4BFB6", "#6F6A64", "#EBD99F"]
st.set_page_config(page_title="USDA Self-Service Analytics · Team 7", page_icon="🌾", layout="wide")
st.markdown(f"""
<style>
  .block-container {{padding-top: 1.4rem;}}
  h1, h2, h3 {{font-family: Inter, 'Helvetica Neue', Arial, sans-serif;}}
  .hdr {{background:{BLACK}; color:white; padding:18px 24px; border-bottom:5px solid {GOLD}; border-radius:6px; margin-bottom:10px}}
  .hdr h1 {{color:white; font-style:italic; font-weight:300; margin:0; font-size:1.9rem}}
  .hdr p {{color:{GOLD}; margin:4px 0 0 0; letter-spacing:.08em; font-size:.8rem; text-transform:uppercase}}
  .card {{background:white; border:1px solid #E2DDD3; border-top:4px solid {GOLD}; border-radius:4px; padding:12px 14px; min-height:112px}}
  .card .big {{font-size:2rem; font-weight:700; color:{BLACK}; line-height:1.1}}
  .card .lbl {{color:{GREY}; font-size:.85rem}}
  .note {{background:{CREAM}; border-left:4px solid {BROWN}; padding:8px 12px; font-size:.85rem; color:#333; border-radius:2px}}
  .stTabs [aria-selected="true"] {{color:{BLACK} !important; border-bottom-color:{AGED} !important}}
</style>""", unsafe_allow_html=True)


def data_stamp():
    """Hash of the data files, so cached data refreshes whenever the analysis is re-run and redeployed."""
    import hashlib
    h = hashlib.md5()
    for f in sorted(DATA.glob("*.json")) + sorted(DATA.glob("*.csv")):
        h.update(f.read_bytes())
    return h.hexdigest()


@st.cache_data
def load(stamp):
    R = json.load(open(DATA / "results.json"))
    REC = json.load(open(DATA / "recommendations.json"))
    P = json.load(open(DATA / "glm_params.json"))["params"]
    t = {n: pd.read_csv(DATA / f"{n}.csv") for n in ["monthly_page", "screening_by_page", "radio_monthly", "model_cv", "odds_ratios",
                                                      "calibration", "profiles", "profile_page", "friction_page_device",
                                                      "dap_daily30", "dap_domains90", "dap_countries90"]}
    return R, REC, P, t


R, REC, PARAMS, T = load(data_stamp())
S, SCR, MOD = R["system"], R["screening"], R["model"]
PROF = T["profiles"].set_index("profile")
PAGES = ["Homepage", "Radio", "Press releases", "Product of USA", "Grants & Loans", "Veterans"]


def pct(x, d=0):
    return f"{100 * x:.{d}f}%"


def card(col, big, lbl):
    col.markdown(f'<div class="card"><div class="big">{big}</div><div class="lbl">{lbl}</div></div>', unsafe_allow_html=True)


def style(fig, h=340):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=40, b=10), paper_bgcolor="white", plot_bgcolor="white",
                      font=dict(family="Inter, Arial", color="#1F1F1F"), legend=dict(orientation="h", y=-0.2),
                      colorway=SEQ)
    fig.update_xaxes(showgrid=False); fig.update_yaxes(gridcolor="#EEE")
    return fig


# ---------------------------------------------------------------- model scoring (grouped logit coefficients)
def predict(page, device, region, visitor, weekend=0, surge=0, season="Fall"):
    z = PARAMS["Intercept"]
    def add(term):
        return PARAMS.get(term, 0.0)
    if page != "Homepage": z += add(f"C(page)[T.{page}]")
    if device != "desktop": z += add(f"C(device)[T.{device}]")
    if region != "US": z += add(f"C(region)[T.{region}]")
    if visitor != "Some returning (10-30%)": z += add(f"C(visitor)[T.{visitor}]")
    if season != "Fall": z += add(f"C(season)[T.{season}]")
    if page != "Homepage" and device != "desktop": z += add(f"C(page)[T.{page}]:C(device)[T.{device}]")
    z += weekend * add("weekend") + surge * add("surge")
    return 1 / (1 + math.exp(-z))


def profile_of(page, device, region, visitor):
    program = page in ("Grants & Loans", "Veterans", "Product of USA")
    ret = visitor == "Returning-heavy (30%+)"
    mob = device in ("mobile", "tablet")
    if region == "Asia": return "P8"
    if region != "US": return "P7"
    if program and ret: return "P1"
    if program and mob: return "P2"
    if program: return "P3"
    if ret: return "P4"
    if mob: return "P5"
    return "P6"


# ---------------------------------------------------------------- header + KPIs
st.markdown('<div class="hdr"><p>QM 389 · Team 7 · USDA executive analytics</p>'
            '<h1>Who USDA.gov serves well, who it misses, and what is not human</h1></div>', unsafe_allow_html=True)
st.markdown('<div class="note"><b>Responsible use:</b> results describe aggregated traffic segments (page × day × country × device), '
            'not individuals. GA4 engaged session is a proxy for self-service success, not proof a task was completed. '
            'Bot screening is probabilistic; no verified bot labels exist.</div>', unsafe_allow_html=True)
k = st.columns(5)
card(k[0], f"{S['visits30'] / 1e6:.1f}M", "USDA visits, last 30 days (DAP)")
card(k[1], pct(SCR["overall"]["flag"]), "of sessions in the page extract flagged as likely automated")
card(k[2], f"×{MOD['or']['mobile']:.2f}", "odds of an engaged session on mobile vs desktop, Homepage (verified traffic)")
card(k[3], f"×{MOD['or']['Grants & Loans']:.2f}", "odds of engaging on Grants & Loans vs Homepage (desktop)")
card(k[4], f"−{abs(REC['friction']['Product of USA']['gap_pts']):.1f} pts", "mobile gap on Product of USA (largest program-page gap)")
st.write("")

tabs = st.tabs(["① Overview: all USDA sites", "② Bot vs human", "③ Predictive drivers", "④ Profiles & recommendations",
                "⑤ Friction map", "⑥ Profile simulator", "⑦ AI strategy assistant"])

# ================================================================= 1 OVERVIEW
with tabs[0]:
    st.subheader("System-wide: USDA's web ecosystem in the last 30–90 days")
    c = st.columns(4)
    card(c[0], pct(S["er30"]), f"USDA engagement rate vs {pct(S['fed_er30'])} across all federal sites")
    card(c[1], pct(S["desktop_share"]), f"desktop share of active users vs {pct(S['fed_desktop_share'])} federal")
    card(c[2], pct(S["us_share90"]), f"of USDA users are in the US; Singapore, China, Vietnam, Hong Kong = {pct(S['asia4_share90'])}")
    card(c[3], pct(S["direct_share30"]), f"of sessions arrive 'Direct'; AI assistants {pct(S['ai_assistant_share7'], 1)} (federal {pct(S['fed_ai_assistant_share7'], 1)})")
    a, b = st.columns([3, 2])
    dd = T["dap_daily30"].copy(); dd["date"] = pd.to_datetime(dd.date)
    fig = px.line(dd, x="date", y="visits", title="Daily visits to participating USDA sites (DAP, last 30 days)")
    fig.update_traces(line_color=BROWN, line_width=3)
    a.plotly_chart(style(fig), width="stretch")
    dm = T["dap_domains90"].head(10).iloc[::-1]
    fig = px.bar(dm, x="visits90", y="domain", orientation="h", title="Top USDA domains, visits (90 days)")
    fig.update_traces(marker_color=GOLD)
    b.plotly_chart(style(fig), width="stretch")
    a, b = st.columns(2)
    cc = T["dap_countries90"].copy()
    cc["share"] = cc.active_users90 / (cc.active_users90.iloc[0] / S["us_share90"])  # DAP total = US users / US share
    fig = px.bar(cc.head(8), x="country", y="share", title="Share of USDA active users by country (90 days)", text=cc.head(8).share.map(lambda v: pct(v)))
    fig.update_traces(marker_color=[BLACK] + [CRIMSON if c in ("Singapore", "China", "Vietnam", "Hong Kong") else GREY for c in cc.head(8).country[1:]])
    fig.update_yaxes(tickformat=".0%")
    a.plotly_chart(style(fig), width="stretch")
    m = T["monthly_page"]
    view = b.radio("Priority-page traffic (GA4 workbook)", ["All sessions", "Human-likely sessions"], horizontal=True)
    ycol = "sessions" if view == "All sessions" else "ret_sessions"
    fig = px.line(m[m.page.isin(PAGES)], x="ym", y=ycol, color="page", title="Monthly sessions, six priority pages", color_discrete_sequence=SEQ)
    b.plotly_chart(style(fig), width="stretch")
    st.markdown(f'<div class="note">USDA engages visitors at roughly half the federal rate and skews desktop and foreign, '
                f'the same signature as the flagged traffic in tab ②. Daily visits rose from '
                f'{S["daily30_first_half"] / 1e3:.0f}K to {S["daily30_second_half"] / 1e3:.0f}K between the two halves of the last 30 days, but DAP cannot separate people from automation, so treat this as traffic, not demand. '
                f'Source: {S["source"]}.</div>', unsafe_allow_html=True)

# ================================================================= 2 BOT VS HUMAN
with tabs[1]:
    st.subheader("Separating human-likely traffic from automation")
    st.markdown("Each page × day × country × device segment is checked against **four behaviour signals**. "
                "Engagement is never used to flag, so screening cannot manufacture the result it is later used to explain.")
    c = st.columns(4)
    for col, (t, d) in zip(c, [("S1 · Very short", "average session under 10 seconds"),
                                ("S2 · No history", "non-US desktop with zero returning users"),
                                ("S3 · Volume spike", "over 10× the segment's own median day"),
                                ("S4 · Anomaly", "Isolation Forest outlier on volume, repeat and event mix")]):
        card(col, t, d)
    st.write("")
    rule = st.radio("Screening rule (sensitivity)", ["Strict: any quality signal", "Final: ≥2 signals incl. a quality signal", "Loose: all of S1, S2 + a volume signal"], index=1, horizontal=True)
    col = {"Strict": "flag_strict", "Final": "flag", "Loose": "flag_loose"}[rule.split(":")[0]]
    erc = {"flag_strict": "er_strict", "flag": "er_retained", "flag_loose": "er_loose"}[col]
    sc = T["screening_by_page"]; sc = sc[sc.page.isin(PAGES)]
    a, b = st.columns(2)
    fig = px.bar(sc.sort_values(col), x=col, y="page", orientation="h", title="Share of sessions flagged as likely automated",
                 text=sc.sort_values(col)[col].map(lambda v: pct(v)))
    fig.update_traces(marker_color=CRIMSON); fig.update_xaxes(tickformat=".0%")
    a.plotly_chart(style(fig), width="stretch")
    long = sc.melt(id_vars="page", value_vars=["er_raw", erc], var_name="v", value_name="rate")
    long["v"] = long.v.map({"er_raw": "All traffic", erc: "Human-likely"})
    fig = px.bar(long, x="page", y="rate", color="v", barmode="group", title="Engaged-session rate before and after screening",
                 color_discrete_map={"All traffic": "#C4BFB6", "Human-likely": BROWN})
    fig.update_yaxes(tickformat=".0%")
    b.plotly_chart(style(fig), width="stretch")
    a, b = st.columns([3, 2])
    rm = T["radio_monthly"]; rm["human"] = rm.sessions - rm.flagged
    fig = go.Figure([go.Bar(x=rm.ym, y=rm.human, name="Human-likely", marker_color=GOLD),
                     go.Bar(x=rm.ym, y=rm.flagged, name="Flagged", marker_color=CRIMSON)])
    fig.update_layout(barmode="stack", title="Radio page: the summer 2026 surge is almost entirely flagged")
    a.plotly_chart(style(fig), width="stretch")
    f, h = SCR["flagged"], SCR["retained"]
    b.markdown("**Flagged vs retained traffic**")
    b.dataframe(pd.DataFrame({"Flagged": [pct(f["share"]), f"{f['avg_dur_s']:.0f} s", pct(f["desktop"], 1), pct(f["us"]), pct(f["returning"], 1), pct(f["engaged"])],
                              "Human-likely": [pct(h["share"]), f"{h['avg_dur_s']:.0f} s", pct(h["desktop"]), pct(h["us"]), pct(h["returning"], 1), pct(h["engaged"])]},
                             index=["Share of sessions", "Avg session", "Desktop", "From US", "Returning users", "Engaged"]), width="stretch")
    try:
        RC = json.load(open(DATA / "reconciliation.json"))
        b.caption(f"Totals check: Radio's detail rows sum to {RC['pages']['Radio']['detail_sum']/1e6:.2f}M sessions vs GA4's header total of "
                  f"{RC['pages']['Radio']['header_total']/1e6:.2f}M (other pages match within 1.7%), so the deduplicated flagged share is between "
                  f"{RC['flag_share_lower']:.0%} and {RC['flag_share_upper']:.0%}.")
    except Exception:
        pass
    b.caption("Sensitivity: Grants & Loans stays #2 and Radio #7 on engagement under every rule; Press releases rises from #6 to #4 of seven pages (#5 to #3 of the six priority pages) once its 18% bot-like traffic is removed.")
    st.markdown(f'<div class="note"><b>Two caveats we test.</b> (1) S1 overlaps GA4\'s 10-second engagement rule; dropping S1 still flags {pct(SCR["flag_without_S1"])} of sessions and Grants &amp; Loans (#2) and Radio (#7) keep their ranks. '
                f'(2) A further {pct(SCR["unverified_share"])} of sessions passed screening but are Asia-routed, {pct(SCR["radio_share_of_unverified"])} on Radio, 14% engaged and 7% returning. We treat them as <b>unverified</b> (profile P8): reported, but set aside from the driver model.</div>', unsafe_allow_html=True)

# ================================================================= 3 DRIVERS
with tabs[2]:
    st.subheader("What predicts an engaged (self-service) session")
    st.markdown("**Model:** grouped binomial logit on engaged ÷ sessions for **verified human traffic** on the six priority pages "
                f"(screened, excluding unverified Asia-routed segments: {MOD['n_segments']:,} segments, {MOD['n_sessions'] / 1e6:.1f}M sessions). "
                "Predictors are known at visit time; duration, bounce, views and events are excluded because they define engagement (leakage).")
    scope = st.radio("Scope", ["Verified human traffic (primary)", "Excluding Radio", "Including unverified traffic (sensitivity)"], horizontal=True)
    a, b = st.columns(2)
    src_imp = {"Verified human traffic (primary)": [[d_, s_] for d_, s_, _ in MOD["importance"]], "Excluding Radio": MOD["importance_no_radio_share"],
               "Including unverified traffic (sensitivity)": MOD["with_unverified"]["importance"]}[scope]
    imp = pd.DataFrame(src_imp, columns=["driver", "share"]).sort_values("share")
    fig = px.bar(imp, x="share", y="driver", orientation="h", title="Share of predictive power (drop-one increase in CV log loss)", text=imp.share.map(lambda v: pct(v)))
    fig.update_xaxes(tickformat=".0%")
    fig.update_traces(marker_color=[GOLD if v > 0.05 else "#C4BFB6" for v in imp.share])
    a.plotly_chart(style(fig), width="stretch")
    o = MOD["or"]
    orr = pd.DataFrame([("Grants & Loans (vs Homepage)", o["Grants & Loans"]), ("Veterans", o["Veterans"]), ("Product of USA", o["Product of USA"]),
                        ("Press releases", o["Press releases"]), ("Radio", o["Radio"]), ("Returning-heavy visitors", o["returning_heavy"]),
                        ("Mobile (vs desktop, Homepage)", o["mobile"]), ("Weekend", o["weekend"]),
                        ("Surge day", o["surge"]), ("Europe (vs US)", o["europe"]), ("Canada (vs US)", o["canada"])], columns=["factor", "OR"]).sort_values("OR")
    fig = px.bar(orr, x="OR", y="factor", orientation="h", log_x=True, title="Odds ratios (1 = no effect; right = more engaged)")
    fig.update_traces(marker_color=[BROWN if v >= 1 else CRIMSON for v in orr.OR]); fig.add_vline(x=1, line_color=BLACK)
    b.plotly_chart(style(fig, 380), width="stretch")
    a, b = st.columns(2)
    cv = T["model_cv"].rename(columns={"model": "Model"})
    show = cv[["Model", "auc_mean", "auc_std", "logloss_mean", "rate_mae_pts_mean"]].copy()
    show.columns = ["Model", "AUC", "AUC sd", "Log loss", "Rate error (pts)"]
    a.markdown("**Validation:** 5-fold CV blocked by week, session-weighted")
    a.dataframe(show.round(3), hide_index=True, width="stretch")
    a.caption(f"Later period (train Sep 2025–May 2026, test Jun–Sep 2026), five pages excl. Radio: AUC {MOD['temporal_no_radio']['auc']:.3f}, log loss {MOD['temporal_no_radio']['logloss']:.3f} vs {MOD['temporal_no_radio_base']['logloss']:.3f} baseline, "
              f"rate error {MOD['temporal_no_radio']['rate_mae_pts']:.1f} vs {MOD['temporal_no_radio_base']['rate_mae_pts']:.1f} pts. Radio's verified engagement shifted from {pct(MOD['radio_human_er_train_test'][0])} to {pct(MOD['radio_human_er_train_test'][1])} in summer 2026, "
              f"so with Radio the later-period fit is worse than baseline: retrain quarterly. Including unverified traffic raises AUC to {MOD['with_unverified']['cv']['Grouped logit']['auc']:.2f}, but that lift comes from the Asia-routed segments, so we do not use it.")
    cal = T["calibration"]
    fig = go.Figure([go.Scatter(x=cal.pred, y=cal.obs, mode="markers+lines", marker=dict(color=BROWN, size=9), name="Deciles"),
                     go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color="#BBB", dash="dash"), name="Perfect")])
    fig.update_layout(title="Calibration: predicted vs observed engaged rate (out-of-fold)", xaxis_title="Predicted", yaxis_title="Observed")
    b.plotly_chart(style(fig), width="stretch")
    st.markdown(f'<div class="note"><b>Well-served vs underserved:</b> content is the dominant driver. Visitors on program pages, on desktop and with a returning history engage most; '
                f'mobile visitors on information pages engage least. Stable in every specification: Grants &amp; Loans ×{o["Grants & Loans"]:.2f} (desktop), mobile ×{o["mobile"]:.2f} (Homepage), returning-heavy ×{o["returning_heavy"]:.2f}. Associations, not causes.</div>', unsafe_allow_html=True)

# ================================================================= 4 PROFILES
with tabs[3]:
    st.subheader("Eight profiles built from the drivers, each with a service action")
    st.caption("P1–P7: predicted engaged rate from the model on verified human traffic. P8: unverified Asia-routed traffic, observed rate (not modelled).")
    pr = T["profiles"].copy()
    pr["priority"] = pr.profile.map(lambda p: REC["profiles"][p]["priority"])
    pr = pr.sort_values("priority")
    pr["label"] = pr.profile
    fig = px.scatter(pr, x="share", y="engaged_pred", size="sessions", text="label", color="name", hover_name="name",
                     color_discrete_sequence=SEQ, size_max=60,
                     title="Profile size vs predicted likelihood of an engaged session")
    fig.update_traces(textposition="middle right", marker=dict(sizemin=10, line=dict(width=1, color="white")))
    fig.update_xaxes(tickformat=".0%", title="Share of human-likely sessions (incl. unverified P8)")
    fig.update_yaxes(tickformat=".0%", title="Predicted engaged rate", range=[0, 1])
    fig = style(fig, 420); fig.update_layout(showlegend=False)
    st.plotly_chart(fig, width="stretch")
    st.caption(" · ".join(f"{p} {PROF.loc[p, 'name']}" for p in sorted(PROF.index)))
    pick = st.selectbox("Profile", pr.profile, format_func=lambda p: f"{p} · {PROF.loc[p, 'name']}")
    rec, row = REC["profiles"][pick], PROF.loc[pick]
    c = st.columns(4)
    card(c[0], pct(row.engaged_pred), "predicted engaged rate")
    card(c[1], pct(row.share), "of human-likely sessions")
    card(c[2], f"{row.exits_ps:.2f}", "exits per session")
    card(c[3], f"#{rec['priority']}", "action priority")
    st.markdown(f"**Who:** {row.description}  \n**Action:** {rec['action']} — {rec['detail']}  \n"
                f"**AI-enabled tool:** {rec['ai_tool']}  \n**Target KPI:** {rec['kpi']}  \n**Driver evidence:** {'; '.join(rec['drivers'])}")
    tbl = pr[["priority", "profile", "name", "share", "engaged_pred", "exits_ps"]].copy()
    tbl["action"] = tbl.profile.map(lambda p: REC["profiles"][p]["action"])
    tbl["share"] = tbl.share.map(pct); tbl["engaged_pred"] = tbl.engaged_pred.map(pct); tbl["exits_ps"] = tbl.exits_ps.round(2)
    st.dataframe(tbl.rename(columns={"engaged_pred": "pred. engaged", "exits_ps": "exits/session"}), hide_index=True, width="stretch")
    st.caption("Priority = strength of the driver behind the gap × size of the audience × mission relevance (program access first).")

# ================================================================= 5 FRICTION
with tabs[4]:
    st.subheader("Where underserved profiles struggle, page by page")
    fr = T["friction_page_device"]; fr = fr[fr.device.isin(["desktop", "mobile"])]
    a, b = st.columns(2)
    hm = fr.pivot(index="page", columns="device", values="er").reindex(PAGES)
    fig = px.imshow(hm, text_auto=".0%", color_continuous_scale=[[0, CRIMSON], [0.5, "#F1E6C8"], [1, BROWN]], aspect="auto",
                    title="Engaged rate, verified human traffic")
    a.plotly_chart(style(fig), width="stretch")
    hx = fr.pivot(index="page", columns="device", values="exits_ps").reindex(PAGES)
    fig = px.imshow(hx, text_auto=".2f", color_continuous_scale=[[0, BROWN], [0.5, "#F1E6C8"], [1, CRIMSON]], aspect="auto",
                    title="Exits per session (higher = more drop-off)")
    b.plotly_chart(style(fig), width="stretch")
    gaps = pd.DataFrame([(p, v["gap_pts"], v["issue"], v["content_gap"], ", ".join(v["profiles"])) for p, v in REC["friction"].items()],
                        columns=["Page", "Mobile − desktop (pts)", "Friction point", "Content gap", "Profiles affected"])
    st.dataframe(gaps, hide_index=True, width="stretch")
    pp = T["profile_page"]
    pv = pp.pivot(index="profile", columns="page", values="engaged").reindex(columns=PAGES)
    pv.index = [f"{p} {PROF.loc[p, 'name']}" for p in pv.index]
    fig = px.imshow(pv, text_auto=".0%", color_continuous_scale=[[0, CRIMSON], [0.5, "#F1E6C8"], [1, BROWN]], aspect="auto",
                    title="Profile × page engaged rate (blank = profile not defined on that page)")
    st.plotly_chart(style(fig, 420), width="stretch")

TABLET_N = {"Homepage": 39323, "Grants & Loans": 5352, "Press releases": 1442, "Product of USA": 210, "Veterans": 195, "Radio": 28}   # verified tablet sessions per page (data/model_data.csv.gz)

# ================================================================= 6 SIMULATOR
with tabs[5]:
    st.subheader("Simulate a visitor segment")
    c = st.columns(4)
    page = c[0].selectbox("Page", PAGES, index=4)
    device = c[1].selectbox("Device", ["mobile", "desktop", "tablet"])
    region = c[2].selectbox("Region", ["US", "Canada", "Europe", "Latin America", "Other intl", "Asia (unverified)"])
    visitor = c[3].selectbox("Visitor history", ["Some returning (10-30%)", "New-heavy (<10%)", "Returning-heavy (30%+)"])
    c = st.columns(3)
    weekend = int(c[0].toggle("Weekend")); surge = int(c[1].toggle("Surge day (3× normal traffic)"))
    season = c[2].selectbox("Season", ["Fall", "Winter", "Spring", "Summer"])
    tab_n = TABLET_N.get(page, 0)
    if device == "tablet" and tab_n < 1000:
        st.info(f"Tablets are 0.5% of verified sessions and only {tab_n:,} tablet sessions reach {page}, too few for a reliable estimate. "
                "Showing the mobile prediction instead; tablet behaves closer to desktop on the Homepage (odds ×1.28).")
        device = "mobile"
    if region.startswith("Asia"):
        st.warning(f"Asia-routed traffic is unverified (profile P8: {pct(PROF.loc['P8', 'engaged_obs'])} engaged, {PROF.loc['P8', 'exits_ps']:.2f} exits per session, mostly Radio). "
                   "It is set aside from the model, so no prediction is shown. Recommended action: " + REC["profiles"]["P8"]["action"] + ".")
        st.session_state["sim"] = dict(page=page, device=device, region=region, visitor=visitor, weekend=weekend, surge=surge, season=season, p=PROF.loc["P8", "engaged_obs"], profile="P8")
    else:
        p = predict(page, device, region, visitor, weekend, surge, season)
        base = predict("Homepage", "desktop", "US", "Some returning (10-30%)")
        prof = profile_of(page, device, region, visitor)
        st.session_state["sim"] = dict(page=page, device=device, region=region, visitor=visitor, weekend=weekend, surge=surge, season=season, p=p, profile=prof)
        a, b = st.columns([2, 3])
        fig = go.Figure(go.Indicator(mode="gauge+number+delta", value=100 * p, number={"suffix": "%"},
                                     delta={"reference": 100 * base, "suffix": " pts vs US desktop Homepage", "valueformat": ".1f",
                                            "increasing": {"color": BROWN}, "decreasing": {"color": CRIMSON}},
                                     gauge={"axis": {"range": [0, 100]}, "bar": {"color": BROWN},
                                            "steps": [{"range": [0, 40], "color": "#F3D6DA"}, {"range": [40, 65], "color": "#F1E6C8"}, {"range": [65, 100], "color": "#E2DDD3"}]},
                                     title={"text": "Predicted engaged-session rate"}))
        a.plotly_chart(style(fig, 300), width="stretch")
        rec = REC["profiles"][prof]
        b.markdown(f"#### {prof} · {PROF.loc[prof, 'name']}")
        b.markdown(f"**Recommended action (priority #{rec['priority']}):** {rec['action']}  \n{rec['detail']}  \n\n**AI tool:** {rec['ai_tool']}  \n**KPI:** {rec['kpi']}")
        b.caption("Prediction uses the fitted grouped-logit coefficients. It describes a segment average, not an individual.")

# ================================================================= 7 AI ASSISTANT
def context_text():
    prof_lines = "\n".join(f"{p} {r['name']}: {r['description']}; share {pct(r['share'])} of human-likely sessions; "
                           f"{'OBSERVED engaged (unverified traffic, not modelled, no prediction)' if p == 'P8' else 'predicted engaged'} {pct(r['engaged_pred'])}; exits/session {r['exits_ps']:.2f}; action #{REC['profiles'][p]['priority']}: "
                           f"{REC['profiles'][p]['action']} - {REC['profiles'][p]['detail']} AI tool: {REC['profiles'][p]['ai_tool']}. KPI: {REC['profiles'][p]['kpi']}"
                           for p, r in PROF.iterrows())
    fr = "\n".join(f"{p}: {v['issue']}. Content gap: {v['content_gap']}. Profiles: {', '.join(v['profiles'])}" for p, v in REC["friction"].items())
    rm = "\n".join(f"{x['phase']}: {'; '.join(x['items'])}" for x in REC["roadmap"])
    sc = T["screening_by_page"]
    scr = "\n".join(f"{r.page}: {pct(r.flag)} flagged; engaged {pct(r.er_raw)} all traffic -> {pct(r.er_retained)} human-likely" for r in sc.itertuples())
    sim = st.session_state.get("sim")
    simt = (f"Current simulation: {sim['page']}, {sim['device']}, {sim['region']}, {sim['visitor']}, weekend={sim['weekend']}, surge={sim['surge']}, "
            f"season={sim['season']} -> predicted engaged {pct(sim['p'], 1)}, profile {sim['profile']}.") if sim else "No simulation yet."
    o = MOD["or"]
    return f"""SYSTEM-WIDE (GSA DAP, retrieved {S['retrieved']}): {S['visits30']:,} USDA visits in 30 days; engagement rate {pct(S['er30'])} vs {pct(S['fed_er30'])} federal;
desktop {pct(S['desktop_share'])} vs {pct(S['fed_desktop_share'])} federal; US users {pct(S['us_share90'])}; Singapore+China+Vietnam+Hong Kong {pct(S['asia4_share90'])};
direct {pct(S['direct_share30'])}; AI assistant referrals {pct(S['ai_assistant_share7'], 2)} (federal {pct(S['fed_ai_assistant_share7'], 2)}). Top domains: {', '.join(d for d, _ in S['top_domains90'][:6])}.
WORKBOOK: USDA GA4 extract {R['workbook']['period']}, {R['workbook']['sessions']:,} sessions on 7 pages, aggregated page x day x country x device.
BOT SCREENING: four signals (S1 avg session <10 s; S2 non-US desktop with zero returning users; S3 >10x the segment's median day; S4 Isolation Forest anomaly).
Flag = zero active users OR >=2 signals including S1 or S2. Engagement never used to flag. Overall flagged {pct(SCR['overall']['flag'])} (strict {pct(SCR['overall']['flag_strict'])}, loose {pct(SCR['overall']['flag_loose'])}).
Flagged traffic: avg {SCR['flagged']['avg_dur_s']} s, {pct(SCR['flagged']['desktop'])} desktop, {pct(SCR['flagged']['us'])} US, {pct(SCR['flagged']['returning'], 1)} returning. Radio Jul-Aug 2026 {pct(SCR['radio_jul_aug_flag'])} flagged.
{scr}
TOTALS CHECK: Radio detail rows sum to 8.72M sessions but GA4's own header total is 6.80M (+28%, almost all desktop; other pages match within 1.7%). Each Radio day x country x device appears once, so the likely cause is GA4 counting the same automated session once in every country row it touches (proxy rotation); the extract is 15.2M sessions by rows, 13.3M by GA4 totals; deduplicated flagged share is between 32% and 40%. Product of USA: 55% of sessions came in a March 2026 spike; excluding it the mobile gap is about -13 pts, still the largest program-page gap.
MODEL: grouped binomial logit, engaged/sessions, human-likely traffic, six pages, {MOD['n_segments']:,} segments. 5-fold week-blocked CV AUC {MOD['cv']['Grouped logit']['auc']:.2f}
(page-only {MOD['cv']['Page only']['auc']:.2f}, baseline 0.50); later period excl. Radio: AUC {MOD['temporal_no_radio']['auc']} (weak ranking out of time), beats baseline on log loss ( {MOD['temporal_no_radio']['logloss']}, baseline {MOD['temporal_no_radio_base']['logloss']}); Radio engagement shifted in summer so retrain quarterly.
Driver ranking, verified human traffic: {', '.join(f"{d} {pct(v)}" for d, v, _ in MOD['importance'])}. Excluding Radio: {', '.join(f"{d} {pct(v)}" for d, v in MOD['importance_no_radio_share'])}.
Unverified Asia-routed traffic (P8, {pct(SCR['unverified_share'])} of sessions) is reported but set aside; S1 overlaps GA4's 10-s rule, and without S1 the screen still flags {pct(SCR['flag_without_S1'])}.
Odds ratios: Grants & Loans {o['Grants & Loans']}, Veterans {o['Veterans']}, Product of USA {o['Product of USA']}, Press releases {o['Press releases']}, Radio {o['Radio']} (vs Homepage);
mobile {o['mobile']} (vs desktop, Homepage contrast; the model has page x device interactions, so page-specific mobile odds are: mobile x0.59 on Grants & Loans, x0.53 on Product of USA, x0.42 on Radio, x0.79 on Veterans and x1.92 on Press releases); returning-heavy {o['returning_heavy']}, new-heavy {o['new_heavy']} (vs some returning); Europe {o['europe']}, Canada {o['canada']} (vs US); Asia-routed traffic is unverified and not modelled; weekend {o['weekend']}; surge {o['surge']}.
PROFILES:\n{prof_lines}\nFRICTION:\n{fr}\nROADMAP:\n{rm}\n{simt}"""


SYSTEM = ("You are the Team 7 USDA strategy assistant for USDA executives. Answer ONLY from the CONTEXT. Be concise (under 170 words), "
          "use numbers from the context, name the profile (P1-P8) and the recommended service action when relevant, and say when the data "
          "cannot answer. Remind users that engagement is a proxy and results describe aggregated segments, not individuals. Never invent figures. KPI values are pilot targets (current rate -> target), not baselines. P8 rates are observed, never predictions.")


def rule_answer(q):
    ql = q.lower()
    sim = st.session_state.get("sim")
    for p, r in PROF.iterrows():
        if p.lower() in ql or r["name"].lower() in ql:
            rec = REC["profiles"][p]
            return (f"**{p} {r['name']}** ({r['description']}): {pct(r['share'])} of human-likely sessions, {'observed' if p == 'P8' else 'predicted'} engaged {pct(r['engaged_pred'])}. "
                    f"Priority #{rec['priority']}: **{rec['action']}**. {rec['detail']} AI tool: {rec['ai_tool']}. KPI: {rec['kpi']}.")
    for pg, v in REC["friction"].items():
        if pg.lower() in ql or (pg == "Grants & Loans" and ("grant" in ql or "loan" in ql)) or (pg == "Press releases" and "press" in ql):
            return f"**{pg}:** {v['issue']}. Content gap: {v['content_gap']}. Profiles most affected: {', '.join(v['profiles'])}."
    if "simulat" in ql and sim:
        rec = REC["profiles"][sim["profile"]]
        verb = "is unverified traffic with an observed" if sim["profile"] == "P8" else "predicts a"
        return (f"Your simulation ({sim['page']}, {sim['device']}, {sim['region']}, {sim['visitor']}) {verb} {pct(sim['p'], 1)} engaged rate and maps to "
                f"**{sim['profile']} {PROF.loc[sim['profile'], 'name']}**. Recommended: {rec['action']}.")
    if "mobile" in ql or "underserved" in ql or "struggl" in ql or "gap" in ql:
        fr = sorted(REC["friction"].items(), key=lambda kv: kv[1]["gap_pts"])
        return ("Mobile is the clearest human gap (mobile odds ×%.2f vs desktop on the Homepage; ×0.59 on Grants & Loans, ×0.53 on Product of USA). Largest mobile − desktop gaps: " % MOD["or"]["mobile"] +
                "; ".join(f"{p} {v['gap_pts']:+.1f} pts" for p, v in fr[:4]) +
                f". Most underserved profile by size: **P5 Casual mobile browsers** ({pct(PROF.loc['P5', 'share'])} of human sessions, {pct(PROF.loc['P5', 'engaged_pred'])} engaged, "
                f"{PROF.loc['P5', 'exits_ps']:.2f} exits/session) → {REC['profiles']['P5']['action']}. Most mission-critical: **P2 Mobile program seekers** → {REC['profiles']['P2']['action']}.")
    if "well" in ql and "serv" in ql:
        return (f"Best served: **P1 Returning program seekers** ({pct(PROF.loc['P1', 'engaged_pred'])} engaged) and **P3 Desktop program seekers** "
                f"({pct(PROF.loc['P3', 'engaged_pred'])}). Program content (Grants & Loans ×{MOD['or']['Grants & Loans']:.2f}) and a returning history (×{MOD['or']['returning_heavy']:.2f}) drive success.")
    if "bot" in ql or "screen" in ql or "human" in ql or "automat" in ql:
        return (f"{pct(SCR['overall']['flag'])} of sessions were flagged (strict {pct(SCR['overall']['flag_strict'])}, loose {pct(SCR['overall']['flag_loose'])}). "
                f"Flagged traffic averages {SCR['flagged']['avg_dur_s']:.0f} s, is {pct(SCR['flagged']['desktop'], 1)} desktop and {pct(SCR['flagged']['us'])} US. "
                "A segment is flagged with zero active users or at least two of four behaviour signals including very short sessions or foreign desktop with no returning users. "
                f"The engagement rate is never used; S1 overlaps GA4's 10-s rule, and without it the screen still flags {pct(SCR['flag_without_S1'])}. "
                f"Another {pct(SCR['unverified_share'])} (Asia-routed, mostly Radio) is unverified and set aside from the driver model.")
    if "driver" in ql or "factor" in ql or "predict" in ql or "model" in ql:
        return (f"Grouped logit on verified human traffic (CV AUC {MOD['cv']['Grouped logit']['auc']:.2f} vs {MOD['cv']['Page only']['auc']:.2f} page-only). "
                f"Ranked drivers: " + ", ".join(f"{d} {pct(v)}" for d, v, _ in MOD['importance'][:4]) + ". "
                f"Stable in every specification: Grants & Loans ×{MOD['or']['Grants & Loans']:.2f} vs Homepage (desktop), mobile ×{MOD['or']['mobile']:.2f} vs desktop on the Homepage (lower on Grants & Loans, Product of USA and Radio), returning-heavy visitors ×{MOD['or']['returning_heavy']:.2f}.")
    if "priorit" in ql or "first" in ql or "roadmap" in ql or "recommend" in ql or "ai" in ql:
        top = sorted(REC["profiles"].items(), key=lambda kv: kv[1]["priority"])[:4]
        return "**Priorities (driver strength × audience × mission):**\n\n" + "\n".join(
            f"{v['priority']}. **{v['action']}** for {k} {PROF.loc[k, 'name']} ({pct(PROF.loc[k, 'share'])} of human-likely sessions). Evidence: {'; '.join(v['drivers'])}. Target: {v['kpi']}."
            for k, v in top) + "\n\n**Roadmap:** " + " | ".join(f"{x['phase']}: {'; '.join(x['items'])}" for x in REC["roadmap"])
    if "system" in ql or "overall" in ql or "all usda" in ql or "trend" in ql:
        return (f"Across USDA sites (DAP): {S['visits30'] / 1e6:.1f}M visits in 30 days, engagement {pct(S['er30'])} vs {pct(S['fed_er30'])} federal, "
                f"{pct(S['desktop_share'])} desktop, {pct(S['us_share90'])} US users.")
    return "I can answer about bot screening, predictive drivers, profiles P1–P8, any priority page, your simulation, or the AI roadmap. Try: 'What should USDA do first?'"


_GEMINI_MODELS = []


def gemini_key():
    try:
        return (st.secrets.get("GEMINI_API_KEY", "") or "").strip()
    except Exception:  # no secrets.toml (local run) -> rule engine
        return ""


def gemini_models(key):
    """Ask Google which models this key can use (names change over time); fast flash models first, newest first."""
    import re
    import requests
    if _GEMINI_MODELS:
        return _GEMINI_MODELS
    names = []
    try:
        r = requests.get("https://generativelanguage.googleapis.com/v1beta/models?pageSize=200", headers={"x-goog-api-key": key}, timeout=6)
        if r.status_code == 200:
            for m in r.json().get("models", []):
                n = m.get("name", "").replace("models/", "")
                if "generateContent" in m.get("supportedGenerationMethods", []) and "flash" in n and not re.search(r"image|tts|audio|live|embed|thinking|exp", n):
                    names.append(n)
    except Exception:
        pass

    def version(n):
        v = re.search(r"gemini-(\d+(?:\.\d+)?)", n)
        return float(v.group(1)) if v else 0.0

    names.sort(key=lambda n: ("lite" not in n, "preview" in n, -version(n), n))   # fast flash-lite first (live demo), newest first
    _GEMINI_MODELS[:] = list(dict.fromkeys(names + ["gemini-flash-lite-latest", "gemini-flash-latest"]))
    return _GEMINI_MODELS


def gemini_answer(q, history):
    """Gemini via REST, grounded on the app's results. Tries available flash models in turn (404/429/5xx -> next);
    a key error stops at once. Returns (answer, source) or (None, reason) so the rule engine can answer instead."""
    import time
    import requests
    key = gemini_key()
    if not key:
        return None, "rule engine (no API key configured)"
    convo = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in history[-6:])
    body = {"systemInstruction": {"parts": [{"text": SYSTEM + "\n\nCONTEXT:\n" + context_text()}]},
            "contents": [{"role": "user", "parts": [{"text": f"CONVERSATION SO FAR:\n{convo}\n\nQUESTION: {q}"}]}],
            "generationConfig": {"temperature": 0.2, "maxOutputTokens": 4096}}
    deadline, errors = time.time() + 45, []
    for m in gemini_models(key):
        left = deadline - time.time()
        if left < 4:
            break
        try:
            r = requests.post(f"https://generativelanguage.googleapis.com/v1beta/models/{m}:generateContent",
                              headers={"x-goog-api-key": key, "Content-Type": "application/json"}, json=body, timeout=min(30, left))
        except requests.RequestException as e:
            errors.append(f"{m}: {type(e).__name__}")
            continue
        if r.status_code in (404, 429, 500, 503):
            errors.append(f"{m}: HTTP {r.status_code}")
            if r.status_code == 404 and m in _GEMINI_MODELS:
                _GEMINI_MODELS.remove(m)
            continue
        if r.status_code != 200:
            return None, f"rule engine (Gemini key error HTTP {r.status_code})"
        cand = r.json().get("candidates") or []
        text = "".join(p.get("text", "") for p in (cand[0].get("content", {}).get("parts", []) if cand else []))
        if text.strip():
            return text.strip(), f"Gemini ({m}), grounded on app results"
        errors.append(f"{m}: empty answer")
    return None, "rule engine (Gemini unavailable: " + ("; ".join(errors[:3]) or "no model") + ")"


with tabs[6]:
    st.subheader("Ask the strategy assistant")
    st.caption("Grounded: the assistant sees only this app's results, profiles, friction map, roadmap and your current simulation. "
               "If Gemini is unavailable, a rule engine answers from the same data.")
    if "chat" not in st.session_state:
        st.session_state.chat = []
    ex = st.columns(4)
    starters = ["What should USDA do first?", "How did you separate bots from humans?", "Which profile is most underserved on mobile?", "Explain my simulation"]
    clicked = None
    for c_, s_ in zip(ex, starters):
        if c_.button(s_, width="stretch"):
            clicked = s_
    box = st.container()
    q = st.chat_input("Ask about drivers, profiles, a page, or the AI roadmap") or clicked
    if q:
        st.session_state.chat.append({"role": "user", "content": q})
        ans, src = gemini_answer(q, st.session_state.chat)
        if not ans:
            ans = rule_answer(q)
        st.session_state.chat.append({"role": "assistant", "content": ans, "src": src})
    with box:
        for m in st.session_state.chat:
            with st.chat_message(m["role"], avatar="🧑‍💼" if m["role"] == "user" else "🌾"):
                st.markdown(m["content"])
                if m.get("src"):
                    st.caption(f"Answered by: {m['src']}")

st.markdown("---")
st.caption("Team 7 · Eann Gatuna, Arianna Dilling, Alexis Coberg, Avery Lowry · QM 389, Mitch Daniels School of Business, Purdue University · "
           "Data: USDA GA4 extract (Sep 2025–Sep 2026); GSA Digital Analytics Program (analytics.usa.gov), retrieved Dec 1, 2026.")
