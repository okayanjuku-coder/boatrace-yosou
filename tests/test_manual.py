from datetime import datetime

import pytest
from fastapi.testclient import TestClient

from boatpred import service, store
from boatpred.main import app

Q = ("/api/m?jcd=24&rno=12&dl=20:40&grade=A1,A2,B1,A1,B1,A2&win=7.1,5.8,4.9,6.5,4.2,5.5"
     "&local=6.8,5.2,0,6.1,4.0,5.0&motor=38.5,30.2,28.1,45.0,33.3,29.9&st=0.15,0.17,0.16,0.14,0.18,0.16"
     "&f=0,0,0,0,1,0&ex=6.75,6.80,6.82,6.74,6.85,6.79&course=1,2,3,4,5,6&tan=1.8,6.5,12.0,5.2,25.0,15.0")


@pytest.fixture(autouse=True)
def tmpdb(monkeypatch, tmp_path):
    monkeypatch.setattr(store, "DB_PATH", str(tmp_path / "p.db"))
    monkeypatch.setattr(service, "today_hd", lambda: "20261215")
    monkeypatch.setattr(service, "now_jst", lambda: datetime(2026, 12, 15, 20, 20, tzinfo=service.JST))


def test_two_steps_and_settle():
    c = TestClient(app)
    r1 = c.get(Q).json()
    assert r1["decision"] == "オッズ待ち" and r1["candidates"]
    assert abs(sum(r1["win_prob"].values()) - 1) < 0.01
    # 候補すべてに高いオッズを付ければ買いになる(最大3点)
    odds = ",".join(f"{x['code']}:{x['combo']}:{x['need_odds'] + 5}" for x in r1["candidates"])
    r2 = c.get(Q + "&odds=" + odds).json()
    assert r2["decision"] == "買う" and 1 <= len(r2["picks"]) <= 3
    assert all(p["ev"] >= 1.15 for p in r2["picks"])
    # 低いオッズなら見送り
    low = ",".join(f"{x['code']}:{x['combo']}:1.1" for x in r1["candidates"])
    r_low = c.get(Q + "&odds=" + low).json()
    assert all(p["kind"] == "win" for p in r_low["picks"])  # 組み合わせは安ければ買わない
    # 結果を記録
    c.get(Q + "&odds=" + odds)
    p = r2["picks"][0]
    code = {"win": "t1", "exacta": "t2", "quinella": "f2", "trio": "f3"}[p["kind"]]
    s = c.get(f"/api/m/result?hd=20261215&jcd=24&rno=12&{code}={p['combo']}:500").json()
    assert s["hits"] == 1 and s["total_payout"] == 500


def test_input_errors_and_pages():
    c = TestClient(app)
    assert "6艇分" in c.get("/api/m?jcd=24&rno=12&win=1,2,3").json()["error"]
    assert "1〜6を1回ずつ" in c.get(Q.replace("course=1,2,3,4,5,6", "course=1,1,3,4,5,6")).json()["error"]
    assert "必要オッズ" in c.get(Q.replace("/api/m", "/m")).text
    assert "エージェント向け" in c.get("/muse").text
    no_ex = c.get(Q.replace("&ex=6.75,6.80,6.82,6.74,6.85,6.79", "")).json()
    assert "展示" in no_ex["next"]


def test_warnings_logging_and_report(monkeypatch):
    c = TestClient(app)
    bad = c.get(Q.replace("tan=1.8,6.5,12.0,5.2,25.0,15.0", "tan=1.0,0.0,12.0,5.2,25.0,15.0")
                .replace("motor=38.5,30.2,28.1,45.0,33.3,29.9", "motor=0,0,0,0,0,0")).json()
    assert not bad["market_used"]
    assert any("0.0" in w for w in bad["warnings"]) and any("モーター" in w for w in bad["warnings"])
    assert bad["inputs"]["tan"].startswith("1.0")
    ok = c.get(Q.replace("tan=1.8,6.5,12.0,5.2,25.0,15.0", "tan=1.6,5.0,9.0,4.5,20.0,12.0") + "&final=1").json()
    assert ok["market_used"] and len(ok["win_eval"]) == 6
    # 本命でもオッズが安すぎれば単勝は買わない
    assert all(not (p["kind"] == "win" and p["ev"] < 1.10) for p in ok["picks"])
    assert len(store.latest_predictions()) == 1
    # 結果を入れると答え合わせに出る
    c.get("/api/m/result?hd=20261215&jcd=24&rno=12&order=1-2-3-4-5-6&t1=1:160")
    rep = c.get("/api/report").json()
    assert rep["races_with_result"] == 1 and sum(b["n"] for b in rep["calibration"]) == 6
    assert "答え合わせ" in c.get("/stats").text
    assert "{{" not in c.get("/muse").text

