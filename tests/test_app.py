"""取得部分を保存済みHTMLに差し替えて、画面とAPIを通しで動かす。"""
from datetime import datetime

import pytest
from fastapi.testclient import TestClient

from boatpred import fetch, service, store
from tests.test_parse import html


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    monkeypatch.setattr(store, "DB_PATH", str(tmp_path / "picks.db"))
    monkeypatch.setattr(fetch, "index", lambda hd: html("index"))
    monkeypatch.setattr(fetch, "racelist", lambda j, r, hd: html("racelist"))
    monkeypatch.setattr(fetch, "beforeinfo", lambda j, r, hd: html("beforeinfo"))
    monkeypatch.setattr(fetch, "odds2", lambda j, r, hd: html("odds2tf"))
    monkeypatch.setattr(fetch, "odds3f", lambda j, r, hd: html("odds3f"))
    monkeypatch.setattr(fetch, "raceresult", lambda j, r, hd: html("raceresult"))
    # 2026-12-14 19:50 JST(若松11Rの締切8分前)に固定
    monkeypatch.setattr(service, "now_jst", lambda: datetime(2026, 12, 14, 19, 50, tzinfo=service.JST))
    monkeypatch.setattr(service, "today_hd", lambda: "20261214")


def test_api_today_and_page():
    from boatpred.main import app
    c = TestClient(app)
    data = c.get("/api/today").json()
    assert data["daily_budget"] == 1000
    assert [(r["venue"], r["rno"]) for r in data["races"]][0] == ("若松", 11)
    assert all(r["decision"] for r in data["races"])
    assert "控除" in data["disclaimer"]
    page = c.get("/")
    assert page.status_code == 200 and "若松 11R" in page.text


def test_settle_records_payout(monkeypatch):
    store.save_picks("20261214", "02", 12, "15:55",
                     [{"kind": "exacta", "combo": "4-5", "stake": 100, "odds": 30.0, "prob": 0.05, "ev": 1.5},
                      {"kind": "quinella", "combo": "1=2", "stake": 100, "odds": 3.0, "prob": 0.4, "ev": 1.2}],
                     "now")
    assert service.settle_pending() == 1
    s = store.stats()
    assert (s["total_stake"], s["total_payout"], s["hits"]) == (200, 3850, 1)


def test_access_key(monkeypatch):
    from boatpred import main
    monkeypatch.setattr(main, "ACCESS_KEY", "secret")
    c = TestClient(main.app)
    assert c.get("/api/stats").status_code == 401
    assert c.get("/api/stats?key=secret").status_code == 200
    monkeypatch.setattr(main, "ACCESS_KEY", "a+b/c=")
    assert c.get("/api/stats?key=a+b/c=").status_code == 200  # + が空白になっても通る
