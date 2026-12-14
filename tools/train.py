"""公式の過去データで予想モデルの係数を学習し、別の期間で検証する。

使い方:
    python tools/train.py --data /path/to/mbrace --train-until 2025-12-31 --out boatpred/weights.json --report docs/backtest.md

data フォルダには K/kYYMMDD.lzh(競走成績)と B/bYYMMDD.lzh(番組表)を置く。
2025年までで学習し、2026年で検証する(検証期間のデータは学習に使わない)。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import defaultdict
from datetime import date
from itertools import permutations
from pathlib import Path

import numpy as np
from scipy.optimize import minimize, minimize_scalar

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from boatpred.features import FEATURES, race_matrix  # noqa: E402
from boatpred.history import parse_b, parse_k, read_lzh  # noqa: E402


def load(data: Path):
    rows = []
    for kf in sorted((data / "K").glob("k*.lzh")):
        ymd = kf.stem[1:]
        bf = data / "B" / f"b{ymd}.lzh"
        if not bf.exists():
            continue
        d = date(2000 + int(ymd[:2]), int(ymd[2:4]), int(ymd[4:6]))
        prog = {(r.jcd, r.rno): r for r in parse_b(read_lzh(str(bf)))}
        for res in parse_k(read_lzh(str(kf))):
            p = prog.get((res.jcd, res.rno))
            if not p or any(b.place is None for b in res.boats):
                continue  # 欠場・失格などがあるレースは除く
            if any(b.course is None for b in res.boats):
                continue
            rows.append((d, p, res))
    return rows


def build(rows):
    X, order, meta = [], [], []
    for d, p, res in rows:
        by = {b.boat: b for b in res.boats}
        X.append(race_matrix(
            jcd=p.jcd,
            boats=[{
                "course": by[b.boat].course, "grade": b.grade, "nat_win": b.nat_win, "nat_2": b.nat_2,
                "loc_win": b.loc_win, "motor_2": b.motor_2, "boat_2": b.boat_2,
                "exhibition": by[b.boat].exhibition, "age": b.age, "weight": b.weight,
            } for b in sorted(p.boats, key=lambda x: x.boat)],
            wind=res.wind or 0, wave=res.wave or 0))
        order.append([b.boat for b in sorted(res.boats, key=lambda x: x.place)][:3])
        meta.append((d, p.jcd, p.rno, res.payouts))
    return np.array(X), np.array(order), meta


def nll_winner(beta, X, win_idx, l2):
    s = X @ beta  # (races, 6)
    s = s - s.max(axis=1, keepdims=True)
    logp = s - np.log(np.exp(s).sum(axis=1, keepdims=True))
    ll = logp[np.arange(len(X)), win_idx].sum()
    p = np.exp(logp)
    # 勾配: Σ (x_win - Σ p x)
    grad = (X[np.arange(len(X)), win_idx] - (p[:, :, None] * X).sum(axis=1)).sum(axis=0)
    n = len(X)
    return -ll / n + l2 * beta @ beta, -grad / n + 2 * l2 * beta


def stage_nll(lam, s, order, stage):
    """2着(stage=1)・3着(stage=2)を、強さ s を lam 倍した確率で説明できるか。"""
    tot = 0.0
    for i in range(len(s)):
        rem = [b for b in range(6) if b not in order[i, :stage] - 1]
        v = lam * s[i, rem]
        v = v - v.max()
        tgt = rem.index(order[i, stage] - 1)
        tot += v[tgt] - math.log(np.exp(v).sum())
    return -tot / len(s)


def probs_from(s, lam2, lam3):
    e1 = np.exp(s - s.max())
    out = {}
    for a, b, c in permutations(range(6), 3):
        p1 = e1[a] / e1.sum()
        r2 = [k for k in range(6) if k != a]
        e2 = np.exp(lam2 * (s[r2] - s[r2].max()))
        p2 = e2[r2.index(b)] / e2.sum()
        r3 = [k for k in r2 if k != b]
        e3 = np.exp(lam3 * (s[r3] - s[r3].max()))
        p3 = e3[r3.index(c)] / e3.sum()
        out[(a + 1, b + 1, c + 1)] = p1 * p2 * p3
    return out


def combos(tri):
    ex, qu, tf, wn = defaultdict(float), defaultdict(float), defaultdict(float), defaultdict(float)
    for (a, b, c), p in tri.items():
        wn[(a,)] += p
        ex[(a, b)] += p
        qu[tuple(sorted((a, b)))] += p
        tf[tuple(sorted((a, b, c)))] += p
    return {"3連単": dict(tri), "2連単": dict(ex), "2連複": dict(qu), "3連複": dict(tf), "単勝": dict(wn)}


def strategy_table(S, meta, lam2, lam3, kinds=("単勝", "2連単", "2連複", "3連複", "3連単"), topk=(1, 2), ths=None):
    """「モデルの上位 k 点を、1番目の確率が θ 以上のレースだけ買う」の成績表。"""
    ths = ths or [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    stats = defaultdict(lambda: [0, 0, 0, 0])  # races, stake, payout, hits
    for s, (_, _, _, pay) in zip(S, meta):
        c = combos(probs_from(s, lam2, lam3))
        for kind in kinds:
            ranked = sorted(c[kind].items(), key=lambda kv: -kv[1])
            for k in topk:
                for th in ths:
                    if ranked[0][1] < th:
                        continue
                    st = stats[(kind, k, th)]
                    st[0] += 1
                    for combo, _ in ranked[:k]:
                        st[1] += 100
                        y = pay.get(kind, {}).get(combo, 0)
                        st[2] += y
                        st[3] += y > 0
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--train-until", default="2025-12-31")
    ap.add_argument("--out", default="boatpred/weights.json")
    ap.add_argument("--report", default="docs/backtest.md")
    ap.add_argument("--l2", type=float, default=1e-4)
    a = ap.parse_args()

    rows = load(Path(a.data))
    cut = date.fromisoformat(a.train_until)
    tr = [r for r in rows if r[0] <= cut]
    te = [r for r in rows if r[0] > cut]
    Xtr, Otr, Mtr = build(tr)
    Xte, Ote, Mte = build(te)
    print(f"学習 {len(Xtr)} レース / 検証 {len(Xte)} レース", flush=True)

    beta0 = np.zeros(Xtr.shape[2])
    r = minimize(nll_winner, beta0, args=(Xtr, Otr[:, 0] - 1, a.l2), jac=True, method="L-BFGS-B")
    beta = r.x
    Str, Ste = Xtr @ beta, Xte @ beta
    sub = slice(0, min(len(Str), 20000))
    lam2 = minimize_scalar(lambda l: stage_nll(l, Str[sub], Otr[sub], 1), bounds=(0.1, 1.5), method="bounded").x
    lam3 = minimize_scalar(lambda l: stage_nll(l, Str[sub], Otr[sub], 2), bounds=(0.1, 1.5), method="bounded").x
    print("lam2", lam2, "lam3", lam3, flush=True)

    # コースだけのモデル(比較用)
    course_cols = [i for i, f in enumerate(FEATURES) if f.startswith("course_")]
    Xc = Xtr[:, :, course_cols]
    rc = minimize(nll_winner, np.zeros(len(course_cols)), args=(Xc, Otr[:, 0] - 1, a.l2), jac=True, method="L-BFGS-B")

    def winner_eval(S, O):
        p = np.exp(S - S.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
        ll = -np.log(p[np.arange(len(S)), O[:, 0] - 1]).mean()
        acc = (p.argmax(1) == O[:, 0] - 1).mean()
        return ll, acc, p

    ll, acc, P = winner_eval(Ste, Ote)
    llc, accc, _ = winner_eval(Xte[:, :, course_cols] @ rc.x, Ote)
    # 確率の当たり具合(予測1着確率の帯ごとの実際の1着率)
    bins = [0, .1, .2, .3, .4, .5, .6, .7, .8, 1.01]
    calib = []
    flatp = P.ravel(); won = np.zeros_like(P); won[np.arange(len(P)), Ote[:, 0] - 1] = 1; flatw = won.ravel()
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (flatp >= lo) & (flatp < hi)
        if m.sum():
            calib.append((lo, hi, int(m.sum()), float(flatp[m].mean()), float(flatw[m].mean())))

    # 買い方の基準は学習期間で決め、検証期間で成績を見る
    st_tr = strategy_table(Str[:15000], Mtr[:15000], lam2, lam3)
    st_te = strategy_table(Ste, Mte, lam2, lam3)

    weights = {"features": FEATURES, "beta": [float(x) for x in beta], "lam2": float(lam2), "lam3": float(lam3),
               "trained_until": a.train_until, "n_train": len(Xtr)}
    Path(a.out).write_text(json.dumps(weights, ensure_ascii=False, indent=1))

    days_te = len({m[0] for m in Mte})
    lines = ["# 過去データでの検証結果", "",
             f"- 学習: {tr[0][0]}〜{a.train_until}(3日おき) {len(Xtr):,}レース",
             f"- 検証: {te[0][0] if te else '-'}〜{te[-1][0] if te else '-'}(3日おき) {len(Xte):,}レース・{days_te}日分(学習には使っていない期間)",
             "- 欠場・失格・フライングなどがあったレースは除外", "",
             "## 1着の当たり方", "",
             "| モデル | 1着的中率(1番手が1着) | 対数損失(小さいほど良い) |", "| --- | --- | --- |",
             f"| コースだけ | {accc:.1%} | {llc:.4f} |",
             f"| 学習したモデル | {acc:.1%} | {ll:.4f} |", "",
             "## 確率の正確さ(予測した1着確率と実際の1着率)", "",
             "| 予測の帯 | 艇数 | 予測の平均 | 実際の1着率 |", "| --- | --- | --- | --- |"]
    lines += [f"| {lo:.0%}〜{min(hi,1):.0%} | {n:,} | {pm:.1%} | {wm:.1%} |" for lo, hi, n, pm, wm in calib]
    lines += ["", "## 買い方ごとの回収率(100円ずつ)", "",
              "「モデルの上位k点を、1番手の確率がθ以上のレースだけ買う」場合。回収率100%で収支トントン、平均は約75%。", "",
              "| 券種 | 点数 | θ | 学習期間の回収率 | 検証期間の回収率 | 検証の的中率 | 検証で買ったレース数(1日あたり) |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
    for key in sorted(st_te, key=lambda k: (k[0], k[1], k[2])):
        rt, rs = st_tr.get(key), st_te[key]
        if rs[0] < 30:
            continue
        roi_tr = f"{rt[2]/rt[1]:.1%}" if rt and rt[1] else "-"
        lines.append(f"| {key[0]} | {key[1]} | {key[2]:.1f} | {roi_tr} | {rs[2]/rs[1]:.1%} | {rs[3]/rs[0]:.1%} | {rs[0]:,} ({rs[0]/days_te:.1f}) |")
    lines += ["", "## 係数", "", "| 特徴 | 係数 |", "| --- | --- |"]
    lines += [f"| {f} | {b:+.3f} |" for f, b in zip(FEATURES, beta)]
    lines += ["", f"2着の強さの倍率 λ2={lam2:.3f}、3着 λ3={lam3:.3f}"]
    os.makedirs(os.path.dirname(a.report), exist_ok=True)
    Path(a.report).write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:40]))


if __name__ == "__main__":
    main()
