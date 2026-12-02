"""The committed dashboard exists, its embedded JSON parses, and the builder embeds data correctly."""
import json
import re

import pytest

from src.build_dashboard import PLACEHOLDER, TEMPLATE, embed
from tests.conftest import ROOT

DASH = ROOT / "dashboard" / "index.html"
BLOCK = re.compile(r'<script id="dashboard-data" type="application/json">(.*?)</script>', re.S)


def _payload(html: str) -> dict:
    m = BLOCK.search(html)
    assert m, "embedded data block not found"
    return json.loads(m.group(1), parse_constant=lambda c: pytest.fail(f"non-standard JSON constant {c}"))


def test_dashboard_file_exists_and_json_parses():
    assert DASH.exists(), "run `make dashboard`"
    html = DASH.read_text()
    assert PLACEHOLDER not in html
    assert DASH.stat().st_size < 5e6
    d = _payload(html)
    names = [f"{p['module']} {p['presentation']}" for p in d["presentations"]]
    assert d["default"] in names
    for p in d["presentations"]:
        assert len(p["students"]) == p["n_students"] > 0
        risks = [s["r"] for s in p["students"]]
        assert risks == sorted(risks, reverse=True)          # stored in call-list order
        assert all(len(s["w"]) == len(p["weeks"]) == len(p["cohort_mean"]) for s in p["students"])
        assert "id_student" not in p["students"][0]          # anonymised
    assert d["clusters"] and d["model_summary"]
    # self-contained: no external scripts, stylesheets or fonts
    assert not re.search(r'<(script|link)[^>]+(src|href)=["\']https?:', html)


def test_embed_roundtrip(tmp_path):
    data = {"decision": {"C": 1.0, "V": 10.0, "e": 0.3, "eu_threshold": 0.3333},
            "model_summary": [{"model": "xgb", "fit_seconds_mean": float("nan")}],
            "clusters": [{"name": "steady", "n": 3}], "meta": {"curve_bins": "12 bins"}}
    calls = {"model": "xgb", "cutoff": "midterm", "presentations": [
        {"module": "AAA", "presentation": "2014J", "n_students": 1, "weeks": [-2], "cohort_mean": [1.0],
         "students": [{"s": 1, "r": 0.5, "a": "steady", "why": ["a </script> b"], "o": "Pass", "y": 0, "w": [1]}]}]}
    out = embed(data, calls, ["AAA", "2014J"], tmp_path / "index.html", TEMPLATE)
    d = _payload(out.read_text())
    assert d["model_summary"][0]["fit_seconds_mean"] is None      # NaN cleaned to null
    assert d["presentations"][0]["students"][0]["why"] == ["a </script> b"]
