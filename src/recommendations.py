"""Team-authored service recommendations, friction map and AI roadmap, with every figure filled in from
data/results.json and data/friction_page_device.csv so the text can never drift from the analysis.
Run after analysis.py:  python src/recommendations.py"""
import json
import pandas as pd

R = json.load(open("data/results.json"))
FR = pd.read_csv("data/friction_page_device.csv")
PR = pd.read_csv("data/profiles.csv").set_index("profile")
o = R["model"]["or"]
SC = R["screening"]
SCP = pd.read_csv("data/screening_by_page.csv").set_index("page")


def er(p, d, k="er"):
    return float(FR[(FR.page == p) & (FR.device == d)][k].iloc[0])


def pc(x):
    return f"{100 * x:.0f}%"


def gap(p):
    return round(100 * (er(p, "mobile") - er(p, "desktop")), 1)


fr_pages = ["Homepage", "Press releases", "Radio", "Product of USA", "Grants & Loans", "Veterans"]
G = {p: gap(p) for p in fr_pages}
P5 = PR.loc["P5"]

rec = {
    "profiles": {
        "P5": {"priority": 1, "action": "Mobile task-first Homepage",
               "detail": "Replace the mobile Homepage hero with the top 5 tasks (find assistance, disaster help, food safety, loans and grants, contact a local office) and an AI answer box that routes plain-language questions to the right program page.",
               "ai_tool": "AI search answer box (retrieval over usda.gov content)",
               "kpi": f"Mobile Homepage engaged rate {pc(er('Homepage', 'mobile'))} -> 60%; exits per session {er('Homepage', 'mobile', 'exits_ps'):.2f} -> 0.70",
               "drivers": [f"Device: mobile odds x{o['mobile']:.2f}", f"Largest human group: {pc(P5.share)} of human-likely sessions"]},
        "P2": {"priority": 2, "action": "Mobile program finder and label explainer",
               "detail": "A 4-question eligibility finder on Grants & Loans and Veterans (who you are, what you need, where you farm, timeline) that returns 2-3 matching programs, the documents to bring and a click-to-call for the local Service Center; plus a one-screen mobile explainer and FAQ for the Product of USA labeling rule.",
               "ai_tool": "Guided program-finder chatbot with handoff to a person",
               "kpi": f"Grants & Loans mobile engaged {pc(er('Grants & Loans', 'mobile'))} -> 78%; Product of USA mobile {pc(er('Product of USA', 'mobile'))} -> 55%",
               "drivers": [f"Content: Grants & Loans odds x{o['Grants & Loans']:.2f}", f"Device: mobile x{o['mobile']:.2f}; Product of USA x mobile x{o['usa_mobile_interaction']:.2f}"]},
        "P8": {"priority": 3, "action": "Bot management and clean KPIs",
               "detail": "Apply rate limiting or a managed challenge on the Radio page to desktop sessions under 10 s with no returning users, report human-only KPIs to leadership, and audit the unverified Asia-routed traffic monthly.",
               "ai_tool": "Behaviour-based bot detection (anomaly scoring) feeding the analytics pipeline",
               "kpi": "Monthly flagged and unverified shares reported; executive KPIs use verified traffic only",
               "drivers": [f"Screening: {pc(SC['overall']['flag'])} flagged + {pc(SC['unverified_share'])} unverified",
                           f"Radio: {pc(SC['radio_flag_share'])} of its sessions flagged"]},
        "P6": {"priority": 4, "action": "Press releases that point to action",
               "detail": "Add a 3-line plain-language summary and a 'What this means for you' box linking to the related program page on each release; surface the same summary in the listing page.",
               "ai_tool": "AI-drafted release summaries, reviewed by Office of Communications",
               "kpi": f"Press release desktop engaged {pc(er('Press releases', 'desktop'))} -> 62%",
               "drivers": [f"Content: Press releases odds x{o['Press releases']:.2f}", f"Mobile readers already engage more (x{o['press_mobile_interaction']:.2f} interaction)"]},
        "P3": {"priority": 5, "action": "Program comparison and checklist",
               "detail": "A side-by-side comparison of loan and grant programs with a downloadable eligibility checklist for desktop planners.",
               "ai_tool": "Chatbot answers 'which program fits me' with the comparison table as its source",
               "kpi": f"Desktop program-seeker engaged rate held at {pc(PR.loc['P3'].engaged_pred)}+; checklist downloads tracked from launch (new event, no baseline yet)",
               "drivers": [f"Content: Grants & Loans odds x{o['Grants & Loans']:.2f}"]},
        "P7": {"priority": 6, "action": "International routing",
               "detail": "Detect non-US visitors and offer routes to Foreign Agricultural Service trade and export content (fas.usda.gov) plus translated summaries for top pages.",
               "ai_tool": "Multilingual assistant for trade and export questions",
               "kpi": f"International visitor engaged rate {pc(PR.loc['P7'].engaged_pred)} -> 60%; share reaching FAS content tracked from launch (new event, no baseline yet)",
               "drivers": [f"Geography: Europe x{o['europe']:.2f}, Canada x{o['canada']:.2f} vs US"]},
        "P4": {"priority": 7, "action": "Personal quick links and alerts",
               "detail": "Let returning desktop users pin favourite sections and subscribe to topic alerts via GovDelivery.",
               "ai_tool": "Personalised recommendations based on recent topics",
               "kpi": f"Returning-user engaged rate held at {pc(PR.loc['P4'].engaged_pred)}+",
               "drivers": [f"Visitor history: returning-heavy odds x{o['returning_heavy']:.2f}"]},
        "P1": {"priority": 8, "action": "Keep the experience; add status alerts",
               "detail": "Well served today. Add deadline and application-status reminders so returning program seekers come back at the right moment.",
               "ai_tool": "Proactive reminders (email/SMS) triggered by program deadlines",
               "kpi": "Maintain 80%+ engaged rate",
               "drivers": [f"Visitor history: returning-heavy x{o['returning_heavy']:.2f}", f"Content: Grants & Loans x{o['Grants & Loans']:.2f}"]},
    },
    "friction": {
        "Homepage": {"gap_pts": G["Homepage"], "issue": f"Mobile engaged {pc(er('Homepage', 'mobile'))} vs {pc(er('Homepage', 'desktop'))} desktop; {er('Homepage', 'mobile', 'exits_ps'):.2f} exits per mobile session",
                     "content_gap": "No task-based entry point on mobile; visitors leave without choosing a path", "profiles": ["P5", "P6", "P4"]},
        "Press releases": {"gap_pts": G["Press releases"], "issue": f"{pc(SCP.loc['Press releases', 'flag'])} of sessions bot-like; desktop drop-in readers engage least ({pc(er('Press releases', 'desktop'))})",
                           "content_gap": "Releases rarely link to the program or action they announce", "profiles": ["P6", "P4"]},
        "Radio": {"gap_pts": G["Radio"], "issue": f"{pc(SC['radio_flag_share'])} of sessions flagged and most of the rest unverified; verified listeners engage {pc(er('Radio', 'desktop'))} on desktop vs {pc(er('Radio', 'mobile'))} on mobile",
                  "content_gap": "Audio lacks transcripts and topic tags, so real listeners cannot scan it", "profiles": ["P8", "P5", "P6"]},
        "Product of USA": {"gap_pts": G["Product of USA"], "issue": f"Mobile {pc(er('Product of USA', 'mobile'))} vs {pc(er('Product of USA', 'desktop'))} desktop; {er('Product of USA', 'mobile', 'exits_ps'):.2f} exits per mobile session; {er('Product of USA', 'mobile', 'dur'):.0f} s vs {er('Product of USA', 'desktop', 'dur'):.0f} s",
                           "content_gap": "Labeling rule is long-form text; no short mobile explainer or FAQ", "profiles": ["P2", "P3"]},
        "Grants & Loans": {"gap_pts": G["Grants & Loans"], "issue": f"Best page but mobile {pc(er('Grants & Loans', 'mobile'))} vs {pc(er('Grants & Loans', 'desktop'))} desktop; mobile exits {er('Grants & Loans', 'mobile', 'exits_ps'):.2f} vs {er('Grants & Loans', 'desktop', 'exits_ps'):.2f}",
                           "content_gap": "No eligibility finder; mobile users must read long program lists", "profiles": ["P2", "P1", "P3"]},
        "Veterans": {"gap_pts": G["Veterans"], "issue": f"Mobile {pc(er('Veterans', 'mobile'))} vs desktop {pc(er('Veterans', 'desktop'))}; small, new audience since June 2026",
                     "content_gap": "Program directory not organized by veteran need (loans, training, land)", "profiles": ["P2", "P1"]},
    },
    "roadmap": [
        {"phase": "Now (0-3 months)", "items": ["Bot management on Radio; verified-traffic KPIs", "Mobile task-first Homepage prototype and A/B test"]},
        {"phase": "Next (3-6 months)", "items": ["Program finder on Grants & Loans and Veterans; Product of USA mobile explainer", "Plain-language summaries on press releases"]},
        {"phase": "Later (6-12 months)", "items": ["AI answer box across usda.gov with human handoff", "Task-completion survey (OMB M-23-22) to replace the engagement proxy"]},
    ],
}
json.dump(rec, open("data/recommendations.json", "w"), indent=1)
print({p: v["gap_pts"] for p, v in rec["friction"].items()})
