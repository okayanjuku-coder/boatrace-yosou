"""記録した予想と実際の結果の答え合わせ(確率の当たり具合と回収率)。"""
from __future__ import annotations

import math

from . import store

GAP_BANDS = [(0, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 1.01)]


def _market(tan):
    if not tan or any(not t or t <= 1.0 for t in tan):
        return None
    inv = [1 / t for t in tan]
    tot = sum(inv)
    return {str(i + 1): v / tot for i, v in enumerate(inv)}


def accuracy(done: list[dict]) -> dict:
    """1着の予想の正確さ。モデル単独・市場(単勝オッズ)・混合を同じレースで比べる(小さいほど正確)。"""
    acc = {k: [0.0, 0.0] for k in ("model", "market", "blend")}  # 対数損失, ブライアスコア
    n = 0
    for p in done:
        mk = _market((p.get("odds") or {}).get("tan"))
        if not mk:
            continue
        w = str(p["finish"][0])
        n += 1
        for k, probs in (("model", p["model_win_prob"]), ("market", mk), ("blend", p["win_prob"])):
            pw = max(float(probs.get(w, 0)), 1e-4)
            acc[k][0] += -math.log(pw)
            acc[k][1] += sum((float(probs.get(str(b), 0)) - (str(b) == w)) ** 2 for b in range(1, 7))
    return {"races": n, **{k: {"log_loss": round(v[0] / n, 4), "brier": round(v[1] / n, 4)} if n else None
                           for k, v in acc.items()}}


def by_gap(done: list[dict]) -> list[dict]:
    """モデルと市場の食い違い(どこかの艇の1着確率の差の最大)の大きさ別に、判定どおりの成績と1着の当たり方。"""
    kind_ja = {"win": "単勝", "exacta": "2連単", "quinella": "2連複", "trio": "3連複"}
    out = []
    for lo, hi in GAP_BANDS:
        races = stake = pay = hit = 0
        n = model_hit = market_hit = 0
        for p in done:
            mk = _market((p.get("odds") or {}).get("tan"))
            if not mk:
                continue
            gap = max(abs(float(p["model_win_prob"].get(b, 0)) - mk[b]) for b in mk)
            if not (lo <= gap < hi):
                continue
            w = str(p["finish"][0])
            n += 1
            model_hit += max(p["model_win_prob"], key=lambda b: p["model_win_prob"][b]) == w
            market_hit += max(mk, key=mk.get) == w
            if p["picks"] and p["payouts"]:
                races += 1
                h = 0
                for pk in p["picks"]:
                    stake += pk.get("stake", 100)
                    y = int((p["payouts"].get(kind_ja.get(pk["kind"], ""), {}) or {}).get(pk["combo"].replace("=", "-"), 0))
                    pay += y * pk.get("stake", 100) // 100
                    h |= y > 0
                hit += h
        out.append({"band": f"{int(lo*100)}〜{min(int(hi*100), 100)}pt", "races": n,
                    "model_top_hit": round(model_hit / n, 3) if n else None,
                    "market_top_hit": round(market_hit / n, 3) if n else None,
                    "pick_races": races, "pick_hit_races": hit, "stake": stake, "payout": pay,
                    "roi": round(pay / stake, 3) if stake else None})
    return out

BANDS = [(0.0, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.4), (0.4, 0.5), (0.5, 0.6), (0.6, 0.7),
         (0.7, 0.8), (0.8, 0.9), (0.9, 1.01)]


def report() -> dict:
    preds = store.latest_predictions()
    done = [p for p in preds if p["finish"]]
    calib = []
    for lo, hi in BANDS:
        n = hit = 0
        psum = 0.0
        tan_bet = tan_ret = 0
        for p in done:
            winner = p["finish"][0]
            tan = ((p.get("odds") or {}).get("tan")) or None
            pay = ((p.get("payouts") or {}).get("単勝") or {})
            for b, pr in p["win_prob"].items():
                if lo <= pr < hi:
                    n += 1
                    psum += pr
                    won = int(b) == winner
                    hit += won
                    # この帯の艇を毎回100円単勝で買っていたら(実際の払戻で計算)
                    if not pay:
                        continue  # 単勝の払戻を記録していないレースは回収率に数えない
                    tan_bet += 100
                    if won:
                        tan_ret += int(pay.get(str(winner), 0))
        if n:
            calib.append({"band": f"{int(lo*100)}〜{min(int(hi*100), 100)}%", "n": n,
                          "predicted": round(psum / n, 3), "actual": round(hit / n, 3),
                          "tan_roi": round(tan_ret / tan_bet, 3) if tan_bet else None})
    # 判定どおりに買っていたら(予算オーバーで記録のみのものも含む)。各レースの最後の判定を使う
    rule = {"bought": [0, 0, 0, 0], "record_only": [0, 0, 0, 0]}  # レース数, 投資, 払戻, 的中レース
    kind_ja = {"win": "単勝", "exacta": "2連単", "quinella": "2連複", "trio": "3連複"}
    for p in done:
        if not p["picks"] or not p["payouts"]:
            continue
        key = "record_only" if p["decision"].startswith("記録のみ") else "bought"
        r = rule[key]
        r[0] += 1
        hit = 0
        for pk in p["picks"]:
            r[1] += pk.get("stake", 100)
            y = int((p["payouts"].get(kind_ja.get(pk["kind"], ""), {}) or {}).get(pk["combo"].replace("=", "-"), 0))
            r[2] += y * pk.get("stake", 100) // 100
            hit |= y > 0
        r[3] += hit
    tot = [a + b for a, b in zip(rule["bought"], rule["record_only"])]

    def fmt(r):
        return {"races": r[0], "stake": r[1], "payout": r[2], "hit_races": r[3],
                "roi": round(r[2] / r[1], 3) if r[1] else None}
    picks = store.stats()
    return {
        "storage": store.backend(),
        "races_logged": len(preds), "races_with_result": len(done),
        "calibration": calib,
        "picks": picks,
        "accuracy": accuracy(done),
        "by_gap": by_gap(done),
        "rule_result": {"all": fmt(tot), "bought": fmt(rule["bought"]), "record_only": fmt(rule["record_only"])},
        "note": "calibration は各レースの最後の予想で、予想した1着確率の帯ごとに実際に1着になった割合を比べたもの。"
                "tan_roi はその帯の艇を毎回単勝100円買っていた場合の回収率。件数が少ないうちは当てにならない。",
    }
