"""Muse などのエージェントが、公式ページで読んだ数字をURLに入れて使うための計算。

公式サイトはサーバーからの取得を断るため、エージェントがブラウザで公式ページを読み、
必要な数字だけを URL のパラメータで渡す。2段階で使う。

1. 出走表・直前情報・単勝オッズの数字を渡す → 各艇の1着確率と、買い目の候補ごとに
   「このオッズ以上なら買い」という必要オッズを返す
2. 候補の実際のオッズ(odds=...)も渡す → 期待値を計算し、1日の予算内で買い目を確定して記録する
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass

from . import store
from .model import Probabilities, plackett_luce, predict, staged_probs, trained
from .parse import VENUES, BeforeInfo, Entry
from .strategy import (DAILY_BUDGET, KIND_LABEL, MAX_BETS_PER_RACE, MAX_ODDS, MIN_EV, MIN_PROB,
                       MODEL_WEIGHT, UNIT)

# 候補として出す数(種類ごと)
N_CANDIDATES = {"win": 1, "exacta": 4, "quinella": 3, "trio": 4}
KIND_CODE = {"1t": "win", "2t": "exacta", "2f": "quinella", "3f": "trio"}
CODE_OF = {v: k for k, v in KIND_CODE.items()}


class InputError(ValueError):
    pass


def _list(raw: str | None, name: str, cast=float, required=False) -> list | None:
    if raw is None or raw.strip() == "":
        if required:
            raise InputError(f"{name} が必要です(6艇分をカンマ区切り)")
        return None
    vals = [v.strip() for v in re.split(r"[,、\s]+", raw.strip()) if v.strip()]
    if len(vals) != 6:
        raise InputError(f"{name} は6艇分をカンマ区切りで入れてください(今は{len(vals)}個)")
    out = []
    for v in vals:
        if v in ("-", "欠", "欠場"):
            out.append(None)
            continue
        try:
            out.append(cast(v.replace("F", "-").lstrip("+")) if cast is not str else v)
        except ValueError:
            raise InputError(f"{name} の値 {v} を数字として読めません")
    return out


@dataclass
class ManualRace:
    jcd: str
    rno: int
    deadline: str
    entries: list[Entry]
    before: BeforeInfo | None
    tan: list[float | None] | None


def parse_params(q: dict) -> ManualRace:
    jcd = (q.get("jcd") or "").zfill(2)
    if jcd not in VENUES:
        raise InputError("jcd(場コード 01〜24)が必要です")
    try:
        rno = int(q.get("rno", ""))
    except ValueError:
        raise InputError("rno(レース番号)が必要です")
    win = _list(q.get("win"), "win(全国勝率)", required=True)
    win2 = _list(q.get("win2"), "win2(全国2連率)") or [None] * 6
    boat2 = _list(q.get("boat"), "boat(ボート2連率)") or [None] * 6
    grade = _list(q.get("grade"), "grade(級別)", cast=str) or [""] * 6
    local = _list(q.get("local"), "local(当地勝率)") or [None] * 6
    motor = _list(q.get("motor"), "motor(モーター2連率)") or [None] * 6
    st = _list(q.get("st"), "st(平均ST)") or [None] * 6
    fcount = _list(q.get("f"), "f(F数)") or [0] * 6
    entries = [Entry(boat=i + 1, toban="", name="", grade=grade[i], age=None, weight=None,
                     f_count=int(fcount[i] or 0), l_count=0, avg_st=st[i],
                     nat_win=win[i], nat_2=win2[i], nat_3=None, loc_win=local[i], loc_2=None, loc_3=None,
                     motor_no="", motor_2=motor[i], motor_3=None, boat_no="", boat_2=boat2[i], boat_3=None)
               for i in range(6)]
    ex = _list(q.get("ex"), "ex(展示タイム)")
    course = _list(q.get("course"), "course(進入コース)", cast=int)
    before = None
    if ex:
        if course and sorted(c for c in course if c) != list(range(1, 7)):
            raise InputError("course は1〜6を1回ずつ入れてください(例: 1,2,3,4,5,6)")
        before = BeforeInfo(
            exhibition_time={i + 1: v for i, v in enumerate(ex) if v},
            tilt={}, start_course={i + 1: c for i, c in enumerate(course)} if course else {},
            start_st={}, weather={"風速": q.get("wind", ""), "波高": q.get("wave", "")})
    tan = _list(q.get("tan"), "tan(単勝オッズ)")
    return ManualRace(jcd, rno, (q.get("dl") or "").strip(), entries, before, tan)


def blended_probs(race: ManualRace) -> tuple[Probabilities, dict[int, float]]:
    """モデルの1着確率と単勝オッズから読む市場の1着確率を混ぜ、それを強さにして着順確率を出す。"""
    model, _, _ = predict(race.jcd, race.entries, race.before)
    model_win = dict(model.win)
    if race.tan and all(t and t > 0 for t in race.tan):
        inv = [1 / t for t in race.tan]
        tot = sum(inv)
        market = {i + 1: v / tot for i, v in enumerate(inv)}
        win = {b: MODEL_WEIGHT * model_win[b] + (1 - MODEL_WEIGHT) * market[b] for b in model_win}
    else:
        return model, model_win
    strength = {b: math.log(max(p, 1e-6)) for b, p in win.items()}
    w = trained()
    if w:
        return staged_probs(strength, w["lam2"], w["lam3"]), model_win
    from .model import BoatScore
    return plackett_luce([BoatScore(b, b, s, {}) for b, s in strength.items()]), model_win


def candidates(probs: Probabilities) -> list[dict]:
    out = []
    win = {(b,): p for b, p in probs.win.items()}
    for kind, table in (("win", win), ("exacta", probs.exacta()), ("quinella", probs.quinella()), ("trio", probs.trio())):
        ranked = sorted(((k, p) for k, p in table.items() if p >= MIN_PROB), key=lambda kv: -kv[1])
        for k, p in ranked[:N_CANDIDATES[kind]]:
            need = MIN_EV / p
            if need > MAX_ODDS:
                continue
            sep = "-" if kind == "exacta" else "="
            out.append({"kind": kind, "code": CODE_OF[kind], "label": KIND_LABEL[kind],
                        "combo": sep.join(map(str, k)), "prob": round(p, 4),
                        "need_odds": round(need, 1)})
    return out


def parse_odds(raw: str | None) -> dict[tuple[str, str], float]:
    """odds=2t:1-2:5.4,2f:1=2:3.1,3f:1=2=4:12.0"""
    out = {}
    if not raw:
        return out
    for part in re.split(r"[,、\s]+", raw.strip()):
        if not part:
            continue
        m = re.fullmatch(r"(1t|2t|2f|3f):([1-6](?:[-=][1-6]){0,2}):([\d.]+)", part)
        if not m:
            raise InputError(f"odds の {part} を読めません(例: 2t:1-2:5.4)")
        kind = KIND_CODE[m.group(1)]
        nums = [int(x) for x in re.split(r"[-=]", m.group(2))]
        if kind != "exacta":
            nums.sort()
        sep = "-" if kind == "exacta" else "="
        out[(kind, sep.join(map(str, nums)))] = float(m.group(3))
    return out


def run(q: dict, hd: str, now_iso: str) -> dict:
    race = parse_params(q)
    probs, model_win = blended_probs(race)
    cands = candidates(probs)
    odds = parse_odds(q.get("odds"))
    if odds and race.tan:  # 単勝は最初に読んだ単勝オッズを使う
        for b, t in enumerate(race.tan, start=1):
            if t:
                odds.setdefault(("win", str(b)), t)
    res = {
        "hd": hd, "jcd": race.jcd, "venue": VENUES[race.jcd], "rno": race.rno, "deadline": race.deadline,
        "exhibition_ready": race.before is not None,
        "market_used": bool(race.tan),
        "win_prob": {b: round(p, 3) for b, p in probs.win.items()},
        "model_win_prob": {b: round(p, 3) for b, p in model_win.items()},
        "candidates": cands,
    }
    if not odds:
        res["decision"] = "オッズ待ち"
        res["next"] = ("candidates の買い目について、公式サイトのオッズページで実際のオッズを読み、"
                       "同じURLに odds=2t:1-2:5.4,2f:1=2:3.1,3f:1=2=4:12.0 の形で付けて開き直してください。")
        if not race.before:
            res["next"] = "展示航走の後に、展示タイム(ex)と進入コース(course)を入れて開き直してください。" + res["next"]
        return res

    picks = []
    for c in cands:
        o = odds.get((c["kind"], c["combo"]))
        if o is None:
            continue
        ev = c["prob"] * o
        c.update(odds=o, ev=round(ev, 3))
        if ev >= MIN_EV and o <= MAX_ODDS:
            picks.append({**c, "stake": UNIT})
    picks.sort(key=lambda p: -p["ev"])
    picks = picks[:MAX_BETS_PER_RACE]
    spent = store.spent_on(hd, exclude=[(race.jcd, race.rno)])
    cost = UNIT * len(picks)
    if not race.before:
        decision, picks = "見送り(展示航走の前)", []
    elif not picks:
        decision = "見送り"
    elif spent + cost > DAILY_BUDGET:
        decision, picks = f"予算オーバーで見送り(今日はすでに{spent}円)", []
    else:
        decision = "買う"
    if race.deadline:
        store.save_picks(hd, race.jcd, race.rno, race.deadline,
                         [{"kind": p["kind"], "combo": p["combo"], "stake": p["stake"], "odds": p["odds"],
                           "prob": p["prob"], "ev": p["ev"]} for p in picks], now_iso)
    res.update(decision=decision, picks=picks, spent_today=spent + (cost if decision == "買う" else 0),
               daily_budget=DAILY_BUDGET)
    res["summary"] = (f"{res['venue']}{race.rno}R: " + ("、".join(
        f"{p['label']} {p['combo']} {p['stake']}円(オッズ{p['odds']}, 期待値{p['ev']:.2f})" for p in picks)
        if decision == "買う" else decision))
    return res


def settle(q: dict) -> dict:
    """結果の払戻金を記録する。t2=4-5:3850&f2=4=5:1730&f3=3=4=5:2640(100円あたり)"""
    hd = q.get("hd", "")
    jcd = (q.get("jcd") or "").zfill(2)
    rno = int(q.get("rno", "0") or 0)
    payouts: dict[str, dict] = {}
    for code, kind in (("t1", "単勝"), ("t2", "2連単"), ("f2", "2連複"), ("f3", "3連複")):
        raw = q.get(code)
        if not raw:
            continue
        m = re.fullmatch(r"([1-6](?:[-=][1-6]){0,2}):(\d+)", raw.strip().replace(",", ""))
        if not m:
            raise InputError(f"{code} は 4-5:3850 の形で入れてください")
        nums = [int(x) for x in re.split(r"[-=]", m.group(1))]
        key = tuple(nums) if kind in ("2連単", "単勝") else tuple(sorted(nums))
        payouts[kind] = {key: int(m.group(2))}
    if not (re.fullmatch(r"\d{8}", hd) and jcd in VENUES and rno and payouts):
        raise InputError("hd(日付8桁)・jcd・rno と、t2/f2/f3 のどれかが必要です")
    store.settle(hd, jcd, rno, payouts)
    return {"settled": f"{hd} {VENUES[jcd]}{rno}R", **store.stats()}
