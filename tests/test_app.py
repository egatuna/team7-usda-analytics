"""Smoke and consistency tests. Run from the repo root:  pytest -q tests"""
import json
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def run_app():
    return AppTest.from_file(str(ROOT / "app.py"), default_timeout=180).run()


def test_app_loads_all_tabs_without_errors():
    at = run_app()
    assert not at.exception
    assert len(at.tabs) == 7


def test_simulator_tablet_guard_on_thin_pages():
    at = run_app()
    [s for s in at.selectbox if s.label == "Device"][0].select("tablet").run()
    [s for s in at.selectbox if s.label == "Page"][0].select("Radio").run()
    assert not at.exception
    assert any("too few for a reliable estimate" in i.value for i in at.info)


def test_headline_numbers_match_results():
    R = json.load(open(DATA / "results.json"))
    assert abs(R["screening"]["overall"]["flag"] - 0.402) < 0.001
    o = R["model"]["or"]
    assert round(o["Grants & Loans"], 2) == 2.62 and round(o["mobile"], 2) == 0.70


def test_reconciliation_bounds():
    rc = json.load(open(DATA / "reconciliation.json"))
    assert rc["pages"]["Radio"]["gap_pct"] > 25                     # Radio rows over-count GA4's header total
    assert all(abs(v["gap_pct"]) < 2 for p, v in rc["pages"].items() if p != "Radio")
    assert 0.30 < rc["flag_share_lower"] < rc["flag_share_upper"] < 0.41


def test_profiles_cover_all_sessions():
    pr = pd.read_csv(DATA / "profiles.csv")
    assert set(pr.profile) == {f"P{i}" for i in range(1, 9)}
    assert abs(pr.share.sum() - 1) < 0.01
