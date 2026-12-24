"""記録した予想と実際の結果の答え合わせ(確率の当たり具合・正確さの比較・回収率の内訳)。"""
from __future__ import annotations

import math
from collections import defaultdict

from . import store
from .parse import VENUES


def store_today() -> str:
    from .service import today_hd
    return today_hd()

BANDS = [(0.0, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.4), (0.4, 0.5), (0.5, 0.6), (0.6, 0.7),
         (0.7, 0.8), (0.8, 0.9), (0.9, 1.01)]
GAP_BANDS = [(0, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 1.01)]
KIND_JA = {"win": "単勝", "exacta": "2連単", "quinella": "2連複", "trio": "3連複"}


def _market(tan):
    if not tan or len(tan) != 6 or any(not t or t <= 1.0 for t in tan):
        return None
    inv = [1 / t for t in tan]
    tot = sum(inv)
    return {str(i + 1): v / tot for i, v in enumerate(inv)}


def market_of(p: dict) -> dict | None:
    """比べる市場の確率。締切後の確定オッズ(結果と一緒に記録)があればそれ、なければ判定時のオッズ。"""
    return _market((p.get("payouts") or {}).get("_tan")) or _market((p.get("odds") or {}).get("tan"))


def stage_of(p: dict) -> str:
    return "final" if (p.get("inputs") or {}).get("ex") else "early"


def category_of(p: dict) -> str:
    d = p.get("decision") or ""
    for key, label in (("買う", "buy"), ("記録のみ(予算", "record_budget"), ("記録のみ(展示", "record_noex"), ("記録のみ", "record_gap"),
                       ("取り消し", "cancelled"), ("見送り(欠場", "withdrawn"), ("判定停止", "stopped"), ("見送り(1号艇", "out_of_scope"),
                       ("展示待ち", "waiting"), ("オッズ待ち", "waiting_odds"), ("見送り", "skip")):
        if d.startswith(key):
            return label
    return "other"


CATEGORY_JA = {"buy": "買う", "record_budget": "記録のみ(予算オーバー)", "record_gap": "記録のみ(食い違いで重みを下げた/旧版の食い違い)", "record_noex": "記録のみ(展示未発表)",
               "cancelled": "取り消し", "withdrawn": "欠場で見送り", "stopped": "判定停止", "out_of_scope": "対象外の見込み",
               "waiting": "展示待ちのまま", "waiting_odds": "2連単オッズ待ちのまま", "skip": "見送り", "other": "その他"}


def _pick_result(p: dict) -> tuple[int, int, int] | None:
    """(投資, 払戻, 的中したか)。買い目がない・払戻がないなら None。"""
    if not p["picks"] or not p["payouts"]:
        return None
    stake = pay = hit = 0
    for pk in p["picks"]:
        st = pk.get("stake", 100)
        stake += st
        y = int((p["payouts"].get(KIND_JA.get(pk["kind"], ""), {}) or {}).get(pk["combo"].replace("=", "-"), 0))
        pay += y * st // 100
        hit |= y > 0
    return stake, pay, hit


def _agg(rows: list[dict], keyf) -> list[dict]:
    g = defaultdict(lambda: [0, 0, 0, 0])
    for p in rows:
        r = _pick_result(p)
        if not r:
            continue
        x = g[keyf(p)]
        x[0] += 1; x[1] += r[0]; x[2] += r[1]; x[3] += r[2]
    return [{"key": k, "races": v[0], "hit_races": v[3], "stake": v[1], "payout": v[2],
             "roi": round(v[2] / v[1], 3) if v[1] else None} for k, v in sorted(g.items())]


def calibration(done: list[dict]) -> list[dict]:
    out = []
    for lo, hi in BANDS:
        n = hit = 0
        psum = 0.0
        tan_bet = tan_ret = 0
        for p in done:
            winner = p["finish"][0]
            pay = ((p.get("payouts") or {}).get("単勝") or {})
            for b, pr in (p["win_prob"] or {}).items():
                if lo <= pr < hi:
                    n += 1
                    psum += pr
                    won = int(b) == winner
                    hit += won
                    if not pay:
                        continue  # 単勝の払戻を記録していないレースは回収率に数えない
                    tan_bet += 100
                    if won:
                        tan_ret += int(pay.get(str(winner), 0))
        if n:
            out.append({"band": f"{int(lo*100)}〜{min(int(hi*100), 100)}%", "n": n,
                        "predicted": round(psum / n, 3), "actual": round(hit / n, 3),
                        "tan_roi": round(tan_ret / tan_bet, 3) if tan_bet else None})
    return out


def accuracy(done: list[dict]) -> dict:
    """1着の予想の正確さ。モデル単独・市場・混合を同じレースで比べる(小さいほど正確)。"""
    acc = {k: [0.0, 0.0] for k in ("model", "market", "blend")}
    n = 0
    for p in done:
        mk = market_of(p)
        if not mk or not p["model_win_prob"]:
            continue
        w = str(p["finish"][0])
        n += 1
        blend = p["win_prob"] if p["win_prob"] != p["model_win_prob"] else \
            {b: 0.5 * float(p["model_win_prob"].get(b, 0)) + 0.5 * mk[b] for b in mk}
        for k, probs in (("model", p["model_win_prob"]), ("market", mk), ("blend", blend)):
            pw = max(float(probs.get(w, 0)), 1e-4)
            acc[k][0] += -math.log(pw)
            acc[k][1] += sum((float(probs.get(str(b), 0)) - (str(b) == w)) ** 2 for b in range(1, 7))
    return {"races": n, **{k: {"log_loss": round(v[0] / n, 4), "brier": round(v[1] / n, 4)} if n else None
                           for k, v in acc.items()}}


def gap_of(p: dict) -> float | None:
    mk = market_of(p)
    if not mk or not p["model_win_prob"]:
        return None
    return max(abs(float(p["model_win_prob"].get(b, 0)) - mk[b]) for b in mk)


def by_gap(done: list[dict]) -> list[dict]:
    out = []
    for lo, hi in GAP_BANDS:
        rows = [p for p in done if (g := gap_of(p)) is not None and lo <= g < hi]
        n = len(rows)
        mh = sum(max(p["model_win_prob"], key=lambda b: p["model_win_prob"][b]) == str(p["finish"][0]) for p in rows)
        kh = sum((lambda mk: max(mk, key=mk.get))(market_of(p)) == str(p["finish"][0]) for p in rows)
        agg = {r["key"]: r for r in _agg(rows, lambda p: "paper" if (p["decision"] or "").startswith("記録のみ") else "buy")}
        empty = {"races": 0, "hit_races": 0, "stake": 0, "payout": 0, "roi": None}
        a = _agg(rows, lambda p: "all")
        a = a[0] if a else empty
        out.append({"band": f"{int(lo*100)}〜{min(int(hi*100), 100)}pt", "races": n,
                    "model_top_hit": round(mh / n, 3) if n else None,
                    "market_top_hit": round(kh / n, 3) if n else None,
                    "pick_races": a["races"], "pick_hit_races": a["hit_races"], "stake": a["stake"],
                    "payout": a["payout"], "roi": a["roi"],
                    "buy": agg.get("buy", empty), "paper": agg.get("paper", empty)})
    return out


DRIFT_BANDS = [(1.0, 3.0), (3.0, 10.0), (10.0, 30.0), (30.0, 10000.0)]


def odds_drift(done: list[dict]) -> dict:
    """判定時の単勝オッズと確定単勝オッズのずれ(確定 ÷ 判定時)。買い目にした単勝と、全艇の帯別。"""
    def summary(rs):
        if not rs:
            return {"n": 0}
        rs = sorted(rs)
        return {"n": len(rs), "mean": round(sum(rs) / len(rs), 3), "median": round(rs[len(rs) // 2], 3),
                "p10": round(rs[len(rs) // 10], 3), "p90": round(rs[min(len(rs) - 1, len(rs) * 9 // 10)], 3),
                "dropped_30pct": round(sum(r < 0.7 for r in rs) / len(rs), 3)}
    bands = {b: [] for b in DRIFT_BANDS}
    picks = []
    for p in done:
        jt = (p.get("odds") or {}).get("tan")
        ft = (p.get("payouts") or {}).get("_tan")
        if not jt or not ft:
            continue
        for i in range(6):
            if not jt[i] or not ft[i]:
                continue
            r = ft[i] / jt[i]
            for lo, hi in DRIFT_BANDS:
                if lo <= jt[i] < hi:
                    bands[(lo, hi)].append(r)
        for pk in p["picks"] or []:
            if pk["kind"] == "win" and jt[int(pk["combo"]) - 1] and ft[int(pk["combo"]) - 1]:
                picks.append(ft[int(pk["combo"]) - 1] / jt[int(pk["combo"]) - 1])
    return {"win_picks": summary(picks),
            "by_band": [{"band": f"{lo:g}〜{hi:g}倍" if hi < 1000 else f"{lo:g}倍以上", **summary(v)}
                        for (lo, hi), v in bands.items()],
            "note": "比 = 確定オッズ ÷ 判定時オッズ。1より小さいほど締切までに下がった(人気が集まった)。"
                    "2連単は確定オッズが分からないため、単勝だけで見ている"}


def report(since: str = "") -> dict:
    preds = store.latest_predictions()
    if since:
        preds = [p for p in preds if p["hd"] >= since]
    done = [p for p in preds if p["finish"]]
    rule = {"bought": [0, 0, 0, 0], "record_only": [0, 0, 0, 0]}
    for p in done:
        r = _pick_result(p)
        if not r:
            continue
        x = rule["record_only" if (p["decision"] or "").startswith("記録のみ") else "bought"]
        x[0] += 1; x[1] += r[0]; x[2] += r[1]; x[3] += r[2]
    tot = [a + b for a, b in zip(rule["bought"], rule["record_only"])]

    def fmt(r):
        return {"races": r[0], "stake": r[1], "payout": r[2], "hit_races": r[3],
                "roi": round(r[2] / r[1], 3) if r[1] else None}
    def ref(p):
        return {"hd": p["hd"], "jcd": p["jcd"], "rno": p["rno"], "race": f"{p['hd']} {VENUES.get(p['jcd'], p['jcd'])}{p['rno']}R"}
    unrecorded = [ref(p) for p in preds if not p["finish"] and p["hd"] < store_today()]
    partial = [ref(p) for p in done
               if len(p["finish"]) + len((p.get("payouts") or {}).get("_dnf", [])) < 6]
    counts = defaultdict(int)
    for p in preds:
        counts[category_of(p)] += 1
    return {
        "storage": store.backend(),
        "races_logged": len(preds), "races_with_result": len(done),
        "since": since or None,
        "results_missing": len(unrecorded), "results_missing_races": unrecorded,
        "results_partial": len(partial), "results_partial_races": partial,
        "odds_drift": odds_drift(done),
        "races_with_market": sum(1 for p in done if market_of(p)),
        "races_with_judgment_odds": sum(1 for p in done if _market((p.get("odds") or {}).get("tan"))),
        "final_odds_recorded": sum(1 for p in done if _market((p.get("payouts") or {}).get("_tan"))),
        "decision_counts": {CATEGORY_JA[k]: v for k, v in sorted(counts.items())},
        "calibration": calibration(done),
        "calibration_by_stage": {"early": calibration([p for p in done if stage_of(p) == "early"]),
                                 "final": calibration([p for p in done if stage_of(p) == "final"])},
        "picks": store.stats(),
        "accuracy": accuracy(done),
        "by_gap": by_gap(done),
        "by_decision": [{**r, "key": CATEGORY_JA[r["key"]]} for r in _agg(done, category_of)],
        "by_venue": [{**r, "key": VENUES.get(r["key"], r["key"])} for r in _agg(done, lambda p: p["jcd"])],
        "rule_result": {"all": fmt(tot), "bought": fmt(rule["bought"]), "record_only": fmt(rule["record_only"])},
        "note": "各レースの最後の判定で集計。市場の確率は、結果と一緒に記録した確定単勝オッズがあればそれ、"
                "なければ判定時のオッズから計算。件数が少ないうちは当てにならない。",
    }
