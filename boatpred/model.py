"""各艇の着順確率を出すモデル。

weights.json(tools/train.py で過去データから学習した係数)があればそれを使う(v2)。
無ければ下の経験則による v1 を使う。

--- v1 の説明 ---

各艇に「強さ」s_i = exp(score_i) を与え、Plackett-Luce モデルで
1着 = s_i / Σs、2着 = s_j / (Σs - s_i)、... と順に確率を出す。

score_i はコース別の基本1着率(対数)に、選手・モーター・展示の補正を足したもの。
係数 WEIGHTS は経験則による仮の値。過去データで学習・検証して置き換える前提
(README の「今後の改善」参照)。数字を過信しないこと。
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import permutations

from .parse import BeforeInfo, Entry

# 全国平均のコース別1着率(おおよそ。場ごとの差は今後の改善点)
COURSE_WIN_PRIOR = {1: 0.55, 2: 0.14, 3: 0.12, 4: 0.11, 5: 0.06, 6: 0.02}

WEIGHTS = {
    "nat_win": 0.35,       # 全国勝率 1.0 ごと(レース内平均との差)
    "loc_win": 0.08,       # 当地勝率 1.0 ごと
    "motor_2": 0.01,       # モーター2連率 1% ごと(期の初めは数字がぶれやすい)
    "exhibition": -3.0,    # 展示タイム 1秒ごと(速いほどプラス)
    "avg_st": -4.0,        # 平均ST 1秒ごと(早いほどプラス)
    "f_penalty": -0.15,    # フライング持ち(F1以上)
}
MAX_PART = 0.6  # 1つの要素で強さが極端に動かないように上限をつける


@dataclass
class BoatScore:
    boat: int
    course: int
    score: float
    parts: dict[str, float]


def _centered(values: dict[int, float | None]) -> dict[int, float]:
    known = [v for v in values.values() if v is not None and v > 0]
    if not known:
        return {k: 0.0 for k in values}
    mean = sum(known) / len(known)
    return {k: (v - mean) if (v is not None and v > 0) else 0.0 for k, v in values.items()}


def score_boats(entries: list[Entry], before: BeforeInfo | None = None) -> list[BoatScore]:
    by_boat = {e.boat: e for e in entries}
    course = (before.start_course if before and before.start_course else
              {b: b for b in by_boat})
    nat = _centered({b: e.nat_win for b, e in by_boat.items()})
    loc = _centered({b: e.loc_win for b, e in by_boat.items()})
    mot = _centered({b: e.motor_2 for b, e in by_boat.items()})
    st = _centered({b: e.avg_st for b, e in by_boat.items()})
    ex = _centered({b: (before.exhibition_time.get(b) if before else None) for b in by_boat})

    out = []
    for b, e in sorted(by_boat.items()):
        c = course.get(b, b)
        parts = {
            "course": math.log(COURSE_WIN_PRIOR.get(c, 0.02)),
            "nat_win": WEIGHTS["nat_win"] * nat[b],
            "loc_win": WEIGHTS["loc_win"] * loc[b],
            "motor_2": WEIGHTS["motor_2"] * mot[b],
            "avg_st": WEIGHTS["avg_st"] * st[b],
            "exhibition": WEIGHTS["exhibition"] * ex[b],
            "f_penalty": WEIGHTS["f_penalty"] if e.f_count > 0 else 0.0,
        }
        for k in parts:
            if k != "course":
                parts[k] = max(-MAX_PART, min(MAX_PART, parts[k]))
        out.append(BoatScore(b, c, sum(parts.values()), parts))
    return out


@dataclass
class Probabilities:
    win: dict[int, float]
    trifecta: dict[tuple[int, int, int], float]  # 3連単

    def exacta(self) -> dict[tuple[int, int], float]:
        out: dict[tuple[int, int], float] = {}
        for (a, b, _), p in self.trifecta.items():
            out[(a, b)] = out.get((a, b), 0.0) + p
        return out

    def quinella(self) -> dict[tuple[int, int], float]:
        out: dict[tuple[int, int], float] = {}
        for (a, b), p in self.exacta().items():
            k = tuple(sorted((a, b)))
            out[k] = out.get(k, 0.0) + p
        return out

    def trio(self) -> dict[tuple[int, int, int], float]:
        out: dict[tuple[int, int, int], float] = {}
        for k, p in self.trifecta.items():
            kk = tuple(sorted(k))
            out[kk] = out.get(kk, 0.0) + p
        return out


def plackett_luce(scores: list[BoatScore]) -> Probabilities:
    s = {x.boat: math.exp(x.score) for x in scores}
    total = sum(s.values())
    win = {b: v / total for b, v in s.items()}
    tri = {}
    for a, b, c in permutations(s, 3):
        r1 = total - s[a]
        r2 = r1 - s[b]
        tri[(a, b, c)] = (s[a] / total) * (s[b] / r1) * (s[c] / r2)
    return Probabilities(win, tri)


def market_probs(odds: dict[tuple, float]) -> dict[tuple, float]:
    """オッズから市場の見立て(控除分を除いた確率)を出す。"""
    inv = {k: 1.0 / v for k, v in odds.items() if v and v > 0}
    total = sum(inv.values())
    return {k: v / total for k, v in inv.items()} if total else {}


def blend(model: dict[tuple, float], market: dict[tuple, float], w: float) -> dict[tuple, float]:
    """モデルと市場の確率を混ぜる。モデルの思い込みを和らげるため。"""
    if not market:
        return dict(model)
    return {k: w * model.get(k, 0.0) + (1 - w) * market.get(k, 0.0)
            for k in set(model) | set(market)}


# ---------------------------------------------------------------- v2: 学習済みモデル
import json  # noqa: E402
from pathlib import Path  # noqa: E402

from .features import FEATURES, race_matrix  # noqa: E402

WEIGHTS_PATH = Path(__file__).resolve().parent / "weights.json"
_trained = None


def trained() -> dict | None:
    global _trained
    if _trained is None and WEIGHTS_PATH.exists():
        w = json.loads(WEIGHTS_PATH.read_text())
        if w.get("features") == FEATURES:
            _trained = w
    return _trained


def staged_probs(strength: dict[int, float], lam2: float, lam3: float) -> Probabilities:
    """1着は強さそのもの、2着・3着は強さを lam 倍した確率で順に決まるとして全着順の確率を出す。"""
    boats = sorted(strength)
    def softmax(keys, lam):
        m = max(strength[k] for k in keys)
        e = {k: math.exp(lam * (strength[k] - m)) for k in keys}
        t = sum(e.values())
        return {k: v / t for k, v in e.items()}
    p1 = softmax(boats, 1.0)
    tri = {}
    for a in boats:
        r2 = [b for b in boats if b != a]
        p2 = softmax(r2, lam2)
        for b in r2:
            r3 = [c for c in r2 if c != b]
            p3 = softmax(r3, lam3)
            for c in r3:
                tri[(a, b, c)] = p1[a] * p2[b] * p3[c]
    return Probabilities(p1, tri)


# 高確率帯の再較正。2025年の公式データで、1着確率が CALIB_KNEE を超える分を k 倍に縮める k を学習した
# (展示前 k=0.72、展示後 k=0.877)。2026年の検証データでも対数損失がわずかに改善した。tools/calib2.py を参照
CALIB_KNEE = 0.7
CALIB_K = {"early": 0.72, "full": 0.877}


def calibrate(p1: dict[int, float], k: float) -> dict[int, float]:
    """KNEE を超える艇の確率を縮め、減らした分を残りの艇に元の比で配る。"""
    top = {b: CALIB_KNEE + (p - CALIB_KNEE) * k for b, p in p1.items() if p > CALIB_KNEE}
    if not top:
        return p1
    rest = {b: p for b, p in p1.items() if b not in top}
    scale = (1 - sum(top.values())) / sum(rest.values()) if rest else 1.0
    return {**top, **{b: p * scale for b, p in rest.items()}}


def predict_trained(jcd: str, entries: list[Entry], before: BeforeInfo | None,
                    wind: float = 0, wave: float = 0) -> tuple[Probabilities, dict[int, int]]:
    w = trained()
    course = before.start_course if before and before.start_course else {e.boat: e.boat for e in entries}
    rows = race_matrix(jcd, [{
        "course": course.get(e.boat, e.boat), "grade": e.grade, "nat_win": e.nat_win, "nat_2": e.nat_2,
        "loc_win": e.loc_win, "motor_2": e.motor_2, "boat_2": e.boat_2,
        "exhibition": before.exhibition_time.get(e.boat) if before else None,
        "age": e.age, "weight": e.weight,
    } for e in sorted(entries, key=lambda x: x.boat)], wind=wind, wave=wave)
    strength = {e.boat: sum(b * x for b, x in zip(w["beta"], row))
                for e, row in zip(sorted(entries, key=lambda x: x.boat), rows)}
    m = max(strength.values())
    ex = {b: math.exp(v - m) for b, v in strength.items()}
    tot = sum(ex.values())
    stage = "full" if before and before.exhibition_time else "early"
    p1 = calibrate({b: v / tot for b, v in ex.items()}, CALIB_K[stage])
    strength = {b: math.log(max(p, 1e-9)) for b, p in p1.items()}
    return staged_probs(strength, w["lam2"], w["lam3"]), course


def predict(jcd: str, entries: list[Entry], before: BeforeInfo | None) -> tuple[Probabilities, dict[int, int], str]:
    """(着順確率, 艇番→コース, モデル名)"""
    wind = wave = 0.0
    if before and before.weather:
        import re
        m = re.search(r"\d+", before.weather.get("風速", "") or "")
        wind = float(m.group()) if m else 0.0
        m = re.search(r"\d+", before.weather.get("波高", "") or "")
        wave = float(m.group()) if m else 0.0
    if trained():
        p, course = predict_trained(jcd, entries, before, wind, wave)
        return p, course, "v2(過去データで学習)"
    scores = score_boats(entries, before)
    return plackett_luce(scores), {s.boat: s.course for s in scores}, "v1(経験則)"
