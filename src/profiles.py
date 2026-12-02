"""User profiles built from the ranked predictive drivers (content area, visitor history, geography, device)."""
import pandas as pd, numpy as np
PROGRAM = {"Grants & Loans", "Veterans", "Product of USA"}
INFO = {"Homepage", "Press releases", "Radio"}
PROFILES = [
 ("P1", "Returning program seekers", "US visitors with a returning-heavy history on program pages (Grants & Loans, Veterans, Product of USA)"),
 ("P2", "Mobile program seekers", "US mobile/tablet visitors without a returning-heavy history on program pages"),
 ("P3", "Desktop program seekers", "US desktop visitors without a returning-heavy history on program pages"),
 ("P4", "Loyal navigators", "US returning-heavy visitors on the Homepage, Press releases or Radio (mostly desktop; about 10% mobile)"),
 ("P5", "Casual mobile browsers", "US mobile/tablet visitors without a returning-heavy history on the Homepage, Press releases or Radio"),
 ("P6", "Drop-in news readers", "US desktop visitors without a returning-heavy history on the Homepage, Press releases or Radio"),
 ("P7", "International visitors", "Retained non-US traffic outside Asia (Canada, Europe, Latin America, other)"),
 ("P8", "Unverified Asia-routed traffic", "Retained Asia traffic, 88% on Radio; behaves like residual automation, so it is set aside from the driver model"),
]
def assign(d):
    prog = d.page.astype(str).isin(PROGRAM)
    ret = (d["Total users"] >= 70) & (d.ret_share >= 0.30)
    mob = d.device.astype(str).isin(["mobile", "tablet"])
    us = d.us == 1
    asia = d.region.astype(str) == "Asia"
    p = np.select([~us & asia, ~us, prog & ret, prog & mob, prog, ret, mob],
                  ["P8", "P7", "P1", "P2", "P3", "P4", "P5"], default="P6")
    return pd.Series(p, index=d.index)
