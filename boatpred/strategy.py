"""期待値で買い目を選び、1日の予算に収める。"""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass

from .model import Probabilities, blend, market_probs

DAILY_BUDGET = int(os.environ.get("BOATPRED_DAILY_BUDGET", "1000"))
UNIT = 100

# 買う条件(控えめな初期値)
MIN_EV = float(os.environ.get("BOATPRED_MIN_EV", "1.15"))  # 期待値(払戻/賭け金)の下限
MIN_PROB = 0.05          # 当たる確率の下限(5%未満の大穴は買わない)
MAX_ODDS = 60.0          # モデルの誤差が大きい高配当は追わない
MAX_BETS_PER_RACE = 3
MODEL_WEIGHT = float(os.environ.get("BOATPRED_MODEL_WEIGHT", "0.5"))

KIND_LABEL = {"win": "単勝", "exacta": "2連単", "quinella": "2連複", "trio": "3連複"}


@dataclass
class Bet:
    kind: str        # exacta / quinella / trio
    label: str       # 2連単 など
    combo: str       # "1-2" / "1=2" / "1=2=3"
    prob: float      # 当たる確率(モデルと市場を混ぜた値)
    model_prob: float
    odds: float
    ev: float        # 期待値 = prob * odds (1.0 で収支トントン)
    stake: int = UNIT

    def to_dict(self):
        d = asdict(self)
        d["prob"] = round(self.prob, 4)
        d["model_prob"] = round(self.model_prob, 4)
        d["ev"] = round(self.ev, 3)
        return d


def _combo_str(kind: str, k: tuple) -> str:
    return "-".join(map(str, k)) if kind == "exacta" else "=".join(map(str, k))


def evaluate(probs: Probabilities, odds: dict[str, dict]) -> list[Bet]:
    """全ての買い目の期待値を計算する(期待値の高い順)。"""
    model_by_kind = {"exacta": probs.exacta(), "quinella": probs.quinella(), "trio": probs.trio()}
    bets = []
    for kind, model in model_by_kind.items():
        o = odds.get(kind) or {}
        if not o:
            continue
        p = blend(model, market_probs(o), MODEL_WEIGHT)
        for k, v in o.items():
            if not v:
                continue
            bets.append(Bet(kind, KIND_LABEL[kind], _combo_str(kind, k),
                            p.get(k, 0.0), model.get(k, 0.0), v, p.get(k, 0.0) * v))
    bets.sort(key=lambda b: b.ev, reverse=True)
    return bets


def pick(bets: list[Bet]) -> list[Bet]:
    """条件を満たす買い目を最大 MAX_BETS_PER_RACE 点選ぶ。"""
    ok = [b for b in bets if b.ev >= MIN_EV and b.prob >= MIN_PROB and b.odds <= MAX_ODDS]
    return ok[:MAX_BETS_PER_RACE]


def race_rating(picks: list[Bet]) -> float:
    """レースの推奨度。期待値の超過分 × 当たりやすさ。"""
    return sum((b.ev - 1.0) * b.prob for b in picks)


def plan_day(races: list[dict], spent_today: int = 0) -> list[dict]:
    """推奨度の高い順に、残り予算に収まるレースだけ「買う」にする。"""
    remaining = max(0, DAILY_BUDGET - spent_today)
    ranked = sorted((r for r in races if r.get("picks")), key=lambda r: r["rating"], reverse=True)
    for r in ranked:
        cost = sum(b["stake"] for b in r["picks"])
        if cost <= remaining:
            r["decision"] = "買う"
            remaining -= cost
        else:
            r["decision"] = "予算オーバーで見送り"
    for r in races:
        r.setdefault("decision", "見送り" if not r.get("picks") else r.get("decision"))
    return races
