"""記録した予想と実際の結果の答え合わせ(確率の当たり具合と回収率)。"""
from __future__ import annotations

from . import store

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
                    tan_bet += 100
                    if won:
                        tan_ret += int(pay.get(str(winner), 0))
        if n:
            calib.append({"band": f"{int(lo*100)}〜{min(int(hi*100), 100)}%", "n": n,
                          "predicted": round(psum / n, 3), "actual": round(hit / n, 3),
                          "tan_roi": round(tan_ret / tan_bet, 3) if tan_bet else None})
    picks = store.stats()
    return {
        "storage": store.backend(),
        "races_logged": len(preds), "races_with_result": len(done),
        "calibration": calib,
        "picks": picks,
        "note": "calibration は各レースの最後の予想で、予想した1着確率の帯ごとに実際に1着になった割合を比べたもの。"
                "tan_roi はその帯の艇を毎回単勝100円買っていた場合の回収率。件数が少ないうちは当てにならない。",
    }
