"""予想モデルの特徴量。学習(tools/train.py)とアプリ本番で同じものを使う。"""
from __future__ import annotations

VENUE_CODES = [f"{i:02d}" for i in range(1, 25)]
FEATURES = (
    [f"course_{c}" for c in range(2, 7)]
    + [f"in_{j}" for j in VENUE_CODES]           # 場ごとの1コースの強さ
    + ["grade_A1", "grade_A2", "grade_B1",
       "nat_win", "nat_2", "loc_win", "motor_2", "boat_2", "exhibition", "age", "weight",
       "in_wind", "in_wave", "out_wind"]
)


def _center(vals):
    known = [v for v in vals if v is not None]
    m = sum(known) / len(known) if known else 0.0
    return [(v - m) if v is not None else 0.0 for v in vals]


def race_matrix(jcd: str, boats: list[dict], wind: float = 0, wave: float = 0) -> list[list[float]]:
    """6艇分の特徴量(各艇の行)。数値はレース内の平均との差にする。

    boats の各要素: course, grade, nat_win, nat_2, loc_win, motor_2, boat_2, exhibition, age, weight
    (無い値は None で可)
    """
    def col(k, scale=1.0, zero_none=False):
        vals = []
        for b in boats:
            v = b.get(k)
            if v is None or (zero_none and v == 0):
                vals.append(None)
            else:
                vals.append(float(v) / scale)
        return _center(vals)

    loc = [b.get("loc_win") if b.get("loc_win") else b.get("nat_win") for b in boats]
    cols = {
        "nat_win": col("nat_win"), "nat_2": col("nat_2", 10), "loc_win": _center(loc),
        "motor_2": col("motor_2", 10, zero_none=True), "boat_2": col("boat_2", 10, zero_none=True),
        "exhibition": col("exhibition", 0.1), "age": col("age", 10), "weight": col("weight", 5),
    }
    rows = []
    for i, b in enumerate(boats):
        c = b.get("course") or (i + 1)
        f = {name: 0.0 for name in FEATURES}
        if c >= 2:
            f[f"course_{c}"] = 1.0
        if c == 1 and f"in_{jcd}" in f:
            f[f"in_{jcd}"] = 1.0
            f["in_wind"] = wind / 5
            f["in_wave"] = wave / 5
        if c >= 4:
            f["out_wind"] = wind / 5
        g = b.get("grade") or ""
        if f"grade_{g}" in f:
            f[f"grade_{g}"] = 1.0
        for k, v in cols.items():
            f[k] = v[i]
        rows.append([f[n] for n in FEATURES])
    return rows
