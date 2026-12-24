from datetime import datetime

import pytest
from fastapi.testclient import TestClient

from boatpred import service, store
from boatpred.main import app

Q = ("/api/m?jcd=24&rno=12&dl=20:40&grade=A1,A2,B1,A1,B1,A2&win=7.1,5.8,4.9,6.5,4.2,5.5"
     "&local=6.8,5.2,0,6.1,4.0,5.0&motor=38.5,30.2,28.1,45.0,33.3,29.9&st=0.15,0.17,0.16,0.14,0.18,0.16"
     "&f=0,0,0,0,1,0&ex=6.75,6.80,6.82,6.74,6.85,6.79&course=1,2,3,4,5,6&tan=1.5,6.5,9.0,5.2,25.0,15.0")


@pytest.fixture(autouse=True)
def tmpdb(monkeypatch, tmp_path):
    monkeypatch.setattr(store, "DB_PATH", str(tmp_path / "p.db"))
    # 買い目の流れを確かめるテストでは、食い違いによる重みの引き下げを止めておく(専用のテストで確かめる)
    from boatpred import manual
    monkeypatch.setattr(manual, "GAP_FULL", 1.0)
    monkeypatch.setattr(manual, "GAP_ZERO", 1.1)
    monkeypatch.setattr(service, "today_hd", lambda: "20261215")
    monkeypatch.setattr(service, "now_jst", lambda: datetime(2026, 12, 15, 20, 20, tzinfo=service.JST))


# 1号艇が弱いレース(荒れ狙いの対象)
WEAK = (Q.replace("grade=A1,A2,B1,A1,B1,A2", "grade=B2,A1,A1,A2,B1,A2")
         .replace("win=7.1,5.8,4.9,6.5,4.2,5.5", "win=3.1,7.5,7.0,6.5,4.2,5.5")
         .replace("ex=6.75,6.80,6.82,6.74,6.85,6.79", "ex=6.95,6.70,6.72,6.74,6.85,6.79")
         .replace("tan=1.5,6.5,9.0,5.2,25.0,15.0", "tan=3.5,4.3,3.2,4.5,24.0,11.0"))


WEAK_BUY = WEAK + "&odds=2t:2-3:20.0,2t:3-2:20.0"


def test_strong_boat1_is_skipped_and_weak_is_bought():
    c = TestClient(app)
    strong = c.get(Q).json()
    assert not strong["upset_target"] and not any(p.get("rule") for p in strong["picks"])
    early = c.get(Q.replace("&ex=6.75,6.80,6.82,6.74,6.85,6.79", "")).json()
    assert "対象外" in early["decision"]
    w = c.get(WEAK).json()
    assert w["decision_code"] == "need_exacta_odds" and not w["picks"] and len(w["pending_picks"]) == 3
    assert "2t:2-3" in w["next"]
    r = c.get(WEAK_BUY).json()
    assert r["upset_target"] and r["decision"] == "買う" and r["decision_code"] == "buy", r
    kinds = [p["kind"] for p in r["picks"]]
    assert kinds.count("win") == 1 and kinds.count("exacta") == 2
    assert all("1" not in p["combo"].split("-") for p in r["picks"] if p["kind"] == "exacta")
    assert r["spent_today"] == 300
    # 結果を記録
    p = r["picks"][0]
    s = c.get(f"/api/m/result?hd=20261215&jcd=24&rno=12&order={p['combo']}-1-2&t1={p['combo']}:500").json()
    assert s["hits"] == 1 and s["total_payout"] == 500 and not s["already_settled"]
    s2 = c.get(f"/api/m/result?hd=20261215&jcd=24&rno=12&order={p['combo']}-1-2").json()
    assert s2["already_settled"] and s2["total_payout"] == 500 and s2["protocol_version"]
    assert "荒れ狙い" in c.get(WEAK_BUY.replace("/api/m", "/m")).text


def test_input_errors_and_pages():
    c = TestClient(app)
    assert "6艇分" in c.get("/api/m?jcd=24&rno=12&win=1,2,3").json()["error"]
    assert "1〜6を1回ずつ" in c.get(Q.replace("course=1,2,3,4,5,6", "course=1,1,3,4,5,6")).json()["error"]
    assert "必要オッズ" in c.get(Q.replace("/api/m", "/m")).text
    assert "エージェント向け" in c.get("/muse").text
    no_ex = c.get(WEAK.replace("&ex=6.95,6.70,6.72,6.74,6.85,6.79", "")).json()
    assert "展示" in no_ex["next"]


def test_warnings_logging_and_report(monkeypatch):
    c = TestClient(app)
    bad = c.get(Q.replace("tan=1.5,6.5,9.0,5.2,25.0,15.0", "tan=0.5,0.0,12.0,5.2,25.0,15.0")
                .replace("motor=38.5,30.2,28.1,45.0,33.3,29.9", "motor=0,0,0,0,0,0")).json()
    assert not bad["market_used"]
    assert any("1.0未満" in w for w in bad["warnings"]) and any("モーター" in w for w in bad["warnings"])
    assert bad["inputs"]["tan"].startswith("0.5")
    ok = c.get(Q.replace("tan=1.5,6.5,9.0,5.2,25.0,15.0", "tan=1.6,5.0,9.0,4.5,20.0,12.0")).json()
    assert ok["market_used"] and len(ok["win_eval"]) == 6
    # 本命でもオッズが安すぎれば単勝は買わない
    assert all(not (p["kind"] == "win" and p["ev"] < 1.10) for p in ok["picks"])
    assert len(store.latest_predictions()) == 1
    # 結果を入れると答え合わせに出る
    c.get("/api/m/result?hd=20261215&jcd=24&rno=12&order=1-2-3-4-5-6&t1=1:160")
    rep = c.get("/api/report").json()
    assert rep["accuracy"]["races"] == 1 and rep["accuracy"]["model"]["log_loss"] > 0
    assert sum(g["races"] for g in rep["by_gap"]) == 1
    assert rep["races_with_result"] == 1 and sum(b["n"] for b in rep["calibration"]) == 6
    assert "答え合わせ" in c.get("/stats").text
    assert "{{" not in c.get("/muse").text



def test_upset_guards():
    c = TestClient(app)
    # 2連単のオッズが安ければ外す
    r = c.get(WEAK + "&odds=2t:2-3:2.0,2t:3-2:50.0").json()
    assert r["decision_code"] == "buy"
    combos = [p["combo"] for p in r["picks"] if p["kind"] == "exacta"]
    assert "2-3" not in combos and "3-2" in combos and any("2-3" in n for n in r["notes"])
    assert [p["kind"] for p in r["picks"]][0] == "win"
    # 市場が1号艇を強く見ていれば、警告して単勝だけ
    g = c.get(WEAK.replace("tan=3.5,4.3,3.2,4.5,24.0,11.0", "tan=1.6,4.0,6.0,8.0,40.0,25.0")).json()
    assert any("食い違" in w for w in g["warnings"])
    assert not g["picks"] and (not g.get("paper_picks") or g["decision"].startswith("記録のみ"))
    # 気象の鮮度とオッズの時刻
    r = c.get(WEAK + "&wx_r=9&odds_at=20:20").json()
    assert any("9R時点" in x for x in r["warnings"])
    assert r["decision"].startswith("判定停止") and "20分前" in r["next"] and not r["picks"]
    assert any("9分前" in x for x in c.get(WEAK + "&odds_at=20:31").json()["warnings"])
    # オッズの異常は判定停止
    for bad in ("1.0,4.3,3.2,4.5,24.0,11.0", "3.5,15.0,15.0,15.0,24.0,11.0", "3.5,4.3,3.2,0.5,24.0,11.0",
                "9.0,9.5,8.0,9.9,24.0,11.0", "0.0,0.0,0.0,4.5,24.0,11.0"):
        rb = c.get(WEAK.replace("tan=3.5,4.3,3.2,4.5,24.0,11.0", "tan=" + bad)).json()
        assert rb["decision"].startswith("判定停止") and not rb["picks"], (bad, rb["decision"])
        assert rb["stop_code"] and rb["recover"], rb
    # 0.0 が2艇までは欠測として判定を続ける(その艇の単勝は買わない)
    zm = c.get(WEAK_BUY.replace("tan=3.5,4.3,3.2,4.5,24.0,11.0", "tan=3.5,4.3,3.2,4.5,0.0,0.0")).json()
    assert zm["decision_code"] != "stopped" and zm["market_used"], zm["decision"]
    assert any("欠測" in w for w in zm["warnings"]) and not any(p["kind"] == "win" and p["combo"] in "56" for p in zm["picks"])
    # 1.0 は正常値
    one = c.get(Q.replace("tan=1.5,6.5,9.0,5.2,25.0,15.0", "tan=1.0,9.0,12.0,9.5,40.0,30.0")).json()
    assert one["decision_code"] != "stopped", one.get("next")
    # tan_ok=1 は同じ値が何組あっても効く
    two = WEAK_BUY.replace("tan=3.5,4.3,3.2,4.5,24.0,11.0", "tan=3.5,4.3,3.5,4.3,24.0,11.0")
    assert c.get(two).json()["stop_code"] == "odds_duplicate"
    assert c.get(two + "&tan_ok=1").json()["decision_code"] != "stopped"
    ab = c.get(WEAK.replace("tan=3.5,4.3,3.2,4.5,24.0,11.0", "tan=3.5,4.3,3.2,欠,24.0,11.0")).json()
    assert ab["decision_code"] == "withdrawn" and "4号艇" in ab["decision"]
    assert c.get(WEAK + "&absent=5").json()["decision_code"] == "withdrawn"
    nt = c.get(WEAK.replace("&tan=3.5,4.3,3.2,4.5,24.0,11.0", "")).json()
    assert nt["decision"].startswith("判定停止")
    # 展示前は tan がなくても警告にしない
    early = c.get(WEAK.replace("&ex=6.95,6.70,6.72,6.74,6.85,6.79", "").replace("&tan=3.5,4.3,3.2,4.5,24.0,11.0", "")).json()
    assert not any("tan" in x for x in early["warnings"])
    assert c.get("/api/log").json()["predictions"]


def test_over_budget_is_recorded_for_verification(monkeypatch):
    c = TestClient(app)
    monkeypatch.setattr(store, "spent_on", lambda hd, exclude=(): 900)
    r = c.get(WEAK_BUY).json()
    assert r["decision"].startswith("記録のみ") and not r["picks"] and r["paper_picks"]
    pk = r["paper_picks"][0]
    c.get(f"/api/m/result?hd=20261215&jcd=24&rno=12&order={pk['combo']}-1-3&t1={pk['combo']}:300")
    rep = c.get("/api/report").json()["rule_result"]
    assert rep["record_only"]["races"] == 1 and rep["record_only"]["payout"] == 300
    assert rep["bought"]["races"] == 0
    assert "記録のみ" in c.get("/stats").text


def test_status():
    c = TestClient(app)
    s0 = c.get("/api/m/status?hd=20261215&jcd=24&rno=12").json()
    assert not s0["judged"] and s0["calls"] == 0
    assert c.get(WEAK).json()["call_no"] == 1
    assert c.get(WEAK).json()["call_no"] == 2
    s1 = c.get("/api/m/status?hd=20261215&jcd=24&rno=12").json()
    assert s1["judged"] and s1["calls"] == 2 and s1["latest"]["decision"] and not s1["result_recorded"]


def test_cancel_removes_budget_and_picks():
    c = TestClient(app)
    r = c.get(WEAK_BUY).json()
    assert r["decision"] == "買う" and store.spent_on("20261215") > 0
    x = c.get("/api/m/cancel?hd=20261215&jcd=24&rno=12&reason=締切に間に合わず").json()
    assert x["decision_code"] == "cancelled" and x["spent_today"] == 0
    st = c.get("/api/m/status?hd=20261215&jcd=24&rno=12").json()
    assert st["latest"]["decision"].startswith("取り消し")
    c.get("/api/m/result?hd=20261215&jcd=24&rno=12&order=2-1-3-4-5-6&t1=2:400")
    rep = c.get("/api/report").json()
    assert rep["rule_result"]["all"]["races"] == 0 and rep["picks"]["bets"] == 0
    assert rep["races_with_result"] == 1


def test_final_odds_and_breakdowns():
    c = TestClient(app)
    c.get(WEAK.replace("&ex=6.95,6.70,6.72,6.74,6.85,6.79", "").replace("&tan=3.5,4.3,3.2,4.5,24.0,11.0", ""))
    r = c.get("/api/m/result?hd=20261215&jcd=24&rno=12&order=2-1-3&t1=2:390&tan=3.6,3.9,3.1,4.6,25.0,12.0").json()
    assert r["final_tan_recorded"] and any("3着まで" in w for w in r["warnings"])
    c.get("/api/m/result?hd=20261215&jcd=24&rno=12&order=2-1-3-4-5-6")
    rep = c.get("/api/report").json()
    assert rep["final_odds_recorded"] == 1 and rep["accuracy"]["races"] == 1
    assert rep["calibration_by_stage"]["early"] and not rep["calibration_by_stage"]["final"]
    st = c.get("/api/m/status?hd=20261215&jcd=24&rno=12").json()
    assert st["finish"] == [2, 1, 3, 4, 5, 6] and st["payouts"]["_tan"][0] == 3.6
    assert "場別" in c.get("/stats").text


def test_continuous_weight_dup_odds_and_skip_exacta(monkeypatch):
    from boatpred import manual
    c = TestClient(app)
    # 同じ値2艇は確認を求め、tan_ok=1 で通る
    dup = WEAK_BUY.replace("tan=3.5,4.3,3.2,4.5,24.0,11.0", "tan=3.5,4.3,3.2,4.5,11.0,11.0")
    d = c.get(dup).json()
    assert d["decision_code"] == "stopped" and "tan_ok=1" in d["next"]
    assert c.get(dup + "&tan_ok=1").json()["decision_code"] != "stopped"
    # 2連単のオッズが読めないときは exacta=skip で単勝だけ
    sk = c.get(WEAK + "&exacta=skip").json()
    assert sk["decision_code"] == "buy" and all(p["kind"] == "win" for p in sk["picks"])
    assert any("オッズが読めなかった" in n for n in sk["notes"])
    # 食い違いが大きいと重みが下がる
    monkeypatch.setattr(manual, "GAP_FULL", 0.10)
    monkeypatch.setattr(manual, "GAP_ZERO", 0.30)
    g = c.get(WEAK_BUY.replace("tan=3.5,4.3,3.2,4.5,24.0,11.0", "tan=1.6,4.0,6.0,8.0,40.0,25.0")).json()
    assert g["model_weight"] < 0.5 and g["decision_code"] in ("record_gap", "skip", "buy")
    assert manual.model_weight(0.05) == 0.5 and manual.model_weight(0.5) == manual.MIN_MODEL_WEIGHT
    assert manual.MIN_MODEL_WEIGHT < manual.model_weight(0.2) < 0.5


def test_overwrite_reasons_paper_ev_and_early_weather(monkeypatch):
    c = TestClient(app)
    # 「買う」のあと最終判定が停止になれば、買い目と予算は上書きで消える
    assert c.get(WEAK_BUY).json()["decision_code"] == "buy" and store.spent_on("20261215") == 300
    st = c.get(WEAK_BUY.replace("tan=3.5,4.3,3.2,4.5,24.0,11.0", "tan=3.5,4.3,3.2,4.5,24.0,0.5")).json()
    assert st["decision_code"] == "stopped" and "6号艇=0.5" in st["next"]
    assert store.spent_on("20261215") == 0 and c.get("/api/report").json()["picks"]["bets"] == 0
    # 一次判定でも気象を使う
    early = WEAK.replace("&ex=6.95,6.70,6.72,6.74,6.85,6.79", "").replace("&tan=3.5,4.3,3.2,4.5,24.0,11.0", "")
    a = c.get(early).json()["model_win_prob"]
    b = c.get(early.replace("&wind=3&wave=2", "") + "&wind=9&wave=10").json()["model_win_prob"]
    assert a != b
    # 記録のみ(食い違い)は、標準の重みと下げた重みの両方の期待値を返す
    from boatpred import manual
    monkeypatch.setattr(manual, "GAP_FULL", 0.0)
    monkeypatch.setattr(manual, "GAP_ZERO", 0.01)
    r = c.get(WEAK + "&odds=2t:2-3:8.5,2t:3-2:8.5").json()
    assert r["decision_code"] == "record_gap", (r["decision"], r["model_weight"], r.get("notes"))
    assert all("ev_at_weight" in p and p["weight_used_for_ev"] == 0.5 for p in r["paper_picks"])
    rep = c.get("/api/report").json()
    assert "results_missing" in rep and all("buy" in g and "paper" in g for g in rep["by_gap"])


def test_result_tan_dnf_noex_drift_and_since():
    c = TestClient(app)
    r = c.get(WEAK_BUY).json()
    assert r["decided_by"]["ev_field"] == "ev_at_weight" and all("ev_at_weight" in p for p in r["picks"])
    # 確定オッズの1.0は受け付け、1.0未満は艇ごとの理由つきで拒否
    ok = c.get("/api/m/result?hd=20261215&jcd=24&rno=12&order=1-3-2&dnf=4,5,6&t1=1:100"
               "&tan=1.0,4.4,3.0,4.6,25.0,12.0").json()
    assert ok["recorded"] and ok["final_tan_recorded"] and ok["complete"] and not ok["warnings"]
    ng = c.get("/api/m/result?hd=20261215&jcd=24&rno=11&order=1-2-3-4-5-6&tan=0.5,4.4,3.0,4.6,25.0,12.0").json()
    assert not ng["final_tan_recorded"] and any("1号艇=0.5" in w for w in ng["warnings"])
    rep = c.get("/api/report").json()
    assert rep["results_partial"] == 0 and rep["odds_drift"]["win_picks"]["n"] == 1
    assert rep["odds_drift"]["by_band"][1]["n"] >= 1
    assert c.get("/api/report?since=20261216").json()["races_logged"] == 0
    # 展示が未発表なら noex=1 で最終判定(買い目は記録のみ)
    ne = c.get(WEAK_BUY.replace("&ex=6.95,6.70,6.72,6.74,6.85,6.79", "").replace("rno=12", "rno=10") + "&noex=1").json()
    assert ne["decision_code"] == "record_noex" and not ne["picks"] and ne["paper_picks"], ne["decision"]
