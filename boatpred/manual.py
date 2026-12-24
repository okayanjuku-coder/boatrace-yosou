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
from dataclasses import dataclass, field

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
    absent: list[int] = field(default_factory=list)
    pred_before: BeforeInfo | None = None
    missing: list[int] = field(default_factory=list)
    stop_code: str = ""
    recover: str = ""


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
    absent = sorted({int(x) for x in re.findall(r"[1-6]", q.get("absent") or "")})
    for name in ("win", "tan", "ex"):
        for i, v in enumerate(re.split(r"[,、\s]+", (q.get(name) or "").strip())):
            if v.strip() in ("欠", "欠場") and i < 6:
                absent = sorted(set(absent) | {i + 1})
    if before is None and q.get("noex") == "1":
        # 展示が未発表のまま締切が近い: 展示タイムなしで最終判定する(買わずに記録のみ)
        if course and sorted(c for c in course if c) != list(range(1, 7)):
            raise InputError("course は1〜6を1回ずつ入れてください(例: 1,2,3,4,5,6)")
        before = BeforeInfo(exhibition_time={}, tilt={},
                            start_course={i + 1: c for i, c in enumerate(course)} if course else {},
                            start_st={}, weather={"風速": q.get("wind", ""), "波高": q.get("wave", "")})
    pred_before = before
    if before is None and (q.get("wind") or q.get("wave")):
        # 展示前でも気象が分かれば予想に使う(展示タイムとコースは空のまま)
        pred_before = BeforeInfo(exhibition_time={}, tilt={}, start_course={}, start_st={},
                                 weather={"風速": q.get("wind", ""), "波高": q.get("wave", "")})
    return ManualRace(jcd, rno, (q.get("dl") or "").strip(), entries, before, tan, absent, pred_before)


def model_weight(gap: float) -> float:
    """モデルと市場の食い違いが大きいほど、モデルの重みを連続的に下げる。"""
    if gap <= GAP_FULL:
        return MODEL_WEIGHT
    if gap >= GAP_ZERO:
        return MIN_MODEL_WEIGHT
    return MODEL_WEIGHT - (MODEL_WEIGHT - MIN_MODEL_WEIGHT) * (gap - GAP_FULL) / (GAP_ZERO - GAP_FULL)


def market_probs_of(tan: list, model_win: dict[int, float]) -> dict[int, float]:
    """単勝オッズから市場の1着確率。0.0/空欄(まだ票がない)の艇はモデルの確率を置き、残りの艇を残りの分で割り振る。"""
    valid = {i + 1: 1 / t for i, t in enumerate(tan) if t}
    missing = [b for b in range(1, 7) if b not in valid]
    rest = 1 - sum(model_win[b] for b in missing)
    tot = sum(valid.values())
    return {**{b: v / tot * rest for b, v in valid.items()}, **{b: model_win[b] for b in missing}}


def blended_probs(race: ManualRace, weight: float = MODEL_WEIGHT, model=None,
                  market: dict | None = None) -> tuple[Probabilities, dict[int, float]]:
    """モデルの1着確率と単勝オッズから読む市場の1着確率を混ぜ、それを強さにして着順確率を出す。"""
    if model is None:
        model, _, _ = predict(race.jcd, race.entries, race.pred_before)
    model_win = dict(model.win)
    if market is None and race.tan and any(race.tan):
        market = market_probs_of(race.tan, model_win)
    if market:
        win = {b: weight * model_win[b] + (1 - weight) * market[b] for b in model_win}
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


PROTOCOL_VERSION = "2026-12-25.1"

# 判定の基準(期待値ベース)
EV_MIN = 1.15          # 混合確率 × オッズ の下限
MODEL_EV_MIN = 1.25    # モデル単独の確率 × オッズ の下限(市場より明らかに高く見ているときだけ)
WIN_EDGE_MIN = 0.05    # 単勝: モデルの1着確率 − 市場の1着確率 の下限
TAN_TOTAL_RANGE = (1.15, 1.40)
TAN_TOTAL_RANGE_MISSING = (0.90, 1.40)  # 0.0(欠測)の艇があるときは、残りの艇だけの逆数の合計で見る
MAX_MISSING_ODDS = 2   # 0.0(まだ票がない)を欠測として扱える艇数  # 単勝の払戻率80%なら逆数の合計は約1.25〜1.3

# 荒れ狙い: モデルが1号艇の1着を低く見るレースだけ、配当の高い買い目を買う。
# 過去データ(2025年で決め、2026年で検証)で回収率が100%を超えた買い方(docs/upset.md)。
UPSET_TH = 0.25        # モデルの1号艇の1着確率がこれ未満のレースが対象
UPSET_SKIP_EARLY = 0.40  # 展示前の時点でこれ以上なら、対象外の見込みなので読み進めなくてよい
UPSET_EXACTA = 2       # 1号艇を含まない2連単を上位から何点
UPSET_MIN_EV = 1.10    # 荒れ狙いの2連単: 混合確率×オッズがこれ未満の点は外す
UPSET_WIN_MIN_EV = 1.15  # 荒れ狙いの単勝: 混合確率×オッズがこれ未満なら外す
GAP_WARN = 0.20        # モデルと市場の1着確率がこれ以上食い違う艇があれば警告する
GAP_FULL = 0.10        # 食い違いがこれ以下ならモデルの重みはそのまま(MODEL_WEIGHT)
GAP_ZERO = 0.30        # 食い違いがこれ以上ならモデルの重みは最小(MIN_MODEL_WEIGHT)。間は連続的に下げる
MIN_MODEL_WEIGHT = 0.1
ODDS_EARLY_MIN = 7     # 単勝オッズを締切の何分より前に読んだら警告するか
ODDS_STALE_MIN = 10    # これより前に読んだオッズでは判定しない


def validate(race: ManualRace, q: dict) -> tuple[list[str], bool, str]:
    """入力の警告と、単勝オッズ(市場)を使ってよいか、判定を止める理由(空なら止めない)。"""
    warn: list[str] = []
    stop = ""
    e = race.entries
    for b in e:
        if b.nat_win is not None and not (0 <= b.nat_win <= 10):
            warn.append(f"{b.boat}号艇の全国勝率 {b.nat_win} が範囲外(0〜10)です")
        if b.grade and b.grade not in ("A1", "A2", "B1", "B2"):
            warn.append(f"{b.boat}号艇の級別 {b.grade} が A1/A2/B1/B2 ではありません")
        if b.avg_st is not None and not (0 <= b.avg_st <= 0.4):
            warn.append(f"{b.boat}号艇の平均ST {b.avg_st} が範囲外(0〜0.40)です")
    if all(not b.motor_2 for b in e):
        warn.append("モーター2連率が全艇0か空欄です(モーター入れ替え直後など)。モーターは使わずに予想しています")
    if all(not b.boat_2 for b in e) and q.get("boat"):
        warn.append("ボート2連率が全艇0です。ボートは使わずに予想しています")
    if race.before:
        for b, t in race.before.exhibition_time.items():
            if not (6.0 <= t <= 7.6):
                warn.append(f"{b}号艇の展示タイム {t} が範囲外(6.00〜7.60)です")
    if q.get("local"):
        for b in e:
            if b.loc_win == 0:
                warn.append(f"{b.boat}号艇は当地の実績がありません(当地勝率0.00)。全国勝率で代わりに計算しています")
    wx_r = q.get("wx_r")
    if race.before and wx_r:
        if not str(wx_r).isdigit():
            warn.append(f"wx_r(気象が何R時点か)は数字で入れてください: {wx_r}")
        elif race.rno - int(wx_r) >= 2:
            warn.append(f"風・波は{wx_r}R時点の値です({race.rno}Rより{race.rno - int(wx_r)}レース前)。"
                        "直前情報を開き直して新しい値があれば入れ直してください")
    oa = q.get("odds_at")
    if race.before and race.tan and oa:
        m1, m2 = re.fullmatch(r"(\d{1,2}):(\d{2})", oa), re.fullmatch(r"(\d{1,2}):(\d{2})", race.deadline or "")
        if not m1:
            warn.append(f"odds_at(オッズを読んだ時刻)は 20:35 の形で入れてください: {oa}")
        elif m2:
            before = (int(m2[1]) * 60 + int(m2[2])) - (int(m1[1]) * 60 + int(m1[2]))
            if before > ODDS_STALE_MIN:
                stop = (f"単勝オッズが締切の{before}分前の値です。締切5分前ごろにオッズのページを読み込み直して"
                        "(古い表示が返るときはURLの最後に &t=現在時刻 を付ける)、新しい値で開き直してください")
            elif before > ODDS_EARLY_MIN:
                warn.append(f"単勝オッズは締切の{before}分前の値です。締切が近づくと大きく動くことがあるので、"
                            "締切5分前ごろに読み直してください")
    market_ok = False
    race.stop_code, race.recover, race.missing = "", "", []
    if stop:
        race.stop_code, race.recover = "odds_stale", "reread"
    if race.before and not race.tan:
        if not stop:
            stop = "単勝オッズ(tan)がないため判定できません。締切5分前ごろの単勝オッズを入れて開き直してください"
            race.stop_code, race.recover = "odds_missing", "reread"
    elif race.tan:
        tan = race.tan
        reason, code, rec = "", "", "reread"
        missing = [i + 1 for i, t in enumerate(tan) if t is None or t == 0]
        valid = {i + 1: t for i, t in enumerate(tan) if t}
        if len(missing) >= MAX_MISSING_ODDS + 1:
            reason, code = (f"単勝オッズが0.0か空欄の艇が{len(missing)}艇あります({','.join(map(str, missing))}号艇)。"
                            f"欠測として扱えるのは{MAX_MISSING_ODDS}艇までです"), "odds_too_many_missing"
        elif any(t < 1.0 for t in valid.values()):
            bad = [f"{b}号艇={t}" for b, t in valid.items() if t < 1.0]
            reason, code = f"単勝オッズに1.0未満の値があります({', '.join(bad)}。読み取りの誤りの可能性が高い)", "odds_below_one"
        else:
            vals = {b: round(t, 1) for b, t in valid.items()}
            same: dict[float, list[int]] = {}
            for b, v in vals.items():
                same.setdefault(v, []).append(b)
            same = {v: bs for v, bs in same.items() if len(bs) >= 2}
            desc = "、".join(f"{v}が{'・'.join(map(str, bs))}号艇" for v, bs in same.items())
            total = sum(1 / t for t in valid.values())
            lo, hi = TAN_TOTAL_RANGE if not missing else TAN_TOTAL_RANGE_MISSING
            if not (lo <= total <= hi):
                implied = ", ".join(f"{b}号艇={t}({1 / t:.0%})" for b, t in valid.items())
                reason, code = (f"単勝オッズ全体の釣り合いが不自然です(逆数の合計 {total:.2f}、ふつうは{lo}〜{hi}。"
                                f"{'大きすぎる: どこかの値が小さすぎる' if total > hi else '小さすぎる: どこかの値が大きすぎる'}。"
                                f"読んだ値: {implied})。艇番との対応や読み取り位置を確認してください"), "odds_sum_out_of_range"
            elif same and q.get("tan_ok") != "1":
                reason, code, rec = (f"単勝オッズに同じ値の艇があります({desc})。読み直して本当に同じ値なら、"
                                     "tan_ok=1 を付けて開き直してください(tan_ok=1 は同じ値の艇が何組・何艇あっても効きます)"), \
                    "odds_duplicate", "reread_then_tan_ok"
            else:
                market_ok = True
                race.missing = missing
                if missing:
                    warn.append(f"単勝オッズが0.0の艇({','.join(map(str, missing))}号艇)は、まだ票が入っていない欠測として扱い、"
                                "残りの艇で判定します(欠測の艇の単勝は買いません)")
        if reason:
            warn.append(reason)
            if race.before and not stop:
                stop = reason + "。オッズのページを読み込み直して(古い表示が返るときはURLの最後に &t=現在時刻 を付ける)、正しい値で開き直してください"
                race.stop_code, race.recover = code, rec
    return warn, market_ok, stop


ORDER_K = {"win": 0, "exacta": 1, "quinella": 2, "trio": 3}


def select(race: ManualRace, probs: Probabilities, model_win: dict, model_tables: dict, market_win: dict,
           odds: dict, upset: bool) -> tuple[list[dict], list[dict], list[str]]:
    """確率(混合)とオッズから買い目を選ぶ。(買い目, オッズ待ちの2連単, 外した理由)"""
    picks, pending, notes = [], [], []
    market_ok = bool(market_win)
    if not race.before or not market_ok:
        return picks, pending, notes
    # ふつうの期待値の買い目(単勝)
    for b in sorted(probs.win):
        t = race.tan[b - 1]
        if not t:
            continue  # 欠測(0.0)の艇の単勝は買わない
        ev, mev = probs.win[b] * t, model_win[b] * t
        if ev >= EV_MIN and mev >= MODEL_EV_MIN and model_win[b] - market_win[b] >= WIN_EDGE_MIN and t <= MAX_ODDS:
            picks.append({"kind": "win", "code": "1t", "label": "単勝", "combo": str(b), "prob": round(probs.win[b], 4),
                          "model_prob": round(model_win[b], 4), "odds": t, "ev": round(ev, 3), "stake": UNIT,
                          "rule": "期待値"})
    # ふつうの期待値の買い目(組み合わせ。オッズを入れたものだけ)
    tables = {"exacta": probs.exacta(), "quinella": probs.quinella(), "trio": probs.trio()}
    for (kind, combo), o in odds.items():
        if kind == "win":
            continue
        nums = tuple(int(x) for x in re.split(r"[-=]", combo))
        key = nums if kind == "exacta" else tuple(sorted(nums))
        bp, mp = tables[kind].get(key, 0.0), model_tables[kind].get(key, 0.0)
        if bp * o >= EV_MIN and mp * o >= MODEL_EV_MIN and o <= MAX_ODDS:
            picks.append({"kind": kind, "code": CODE_OF[kind], "label": KIND_LABEL[kind], "combo": combo,
                          "prob": round(bp, 4), "model_prob": round(mp, 4), "odds": o, "ev": round(bp * o, 3),
                          "stake": UNIT, "rule": "期待値"})
    if upset:
        have = {(p["kind"], p["combo"]) for p in picks}
        top = max(model_win, key=model_win.get)
        t = race.tan[top - 1]
        ev = probs.win[top] * t if t else 0.0
        if not t:
            notes.append(f"単勝{top}は単勝オッズが0.0(欠測)なので買いません")
        elif ev >= UPSET_WIN_MIN_EV:
            if ("win", str(top)) not in have:
                picks.append({"kind": "win", "code": "1t", "label": "単勝", "combo": str(top),
                              "prob": round(probs.win[top], 4), "model_prob": round(model_win[top], 4), "odds": t,
                              "ev": round(ev, 3), "stake": UNIT, "rule": "荒れ狙い"})
        else:
            notes.append(f"単勝{top}はオッズ{t}で期待値{ev:.2f}({UPSET_WIN_MIN_EV}未満)なので外しました")
        ex = sorted(((k, v) for k, v in model_tables["exacta"].items() if 1 not in k), key=lambda kv: -kv[1])
        for (a_, b_), mp in ex[:UPSET_EXACTA]:
            combo = f"{a_}-{b_}"
            if ("exacta", combo) in have:
                continue
            bp = tables["exacta"].get((a_, b_), mp)
            need = round(UPSET_MIN_EV / bp, 1) if bp else None
            o = odds.get(("exacta", combo))
            row = {"kind": "exacta", "code": "2t", "label": "2連単", "combo": combo, "prob": round(bp, 4),
                   "model_prob": round(mp, 4), "need_odds": need, "stake": UNIT, "rule": "荒れ狙い"}
            if o is None:
                pending.append({**row, "odds": None, "ev": None})
            elif bp * o < UPSET_MIN_EV:
                notes.append(f"2連単{combo}はオッズ{o}で期待値{bp * o:.2f}({UPSET_MIN_EV}未満)なので外しました")
            else:
                picks.append({**row, "odds": o, "ev": round(bp * o, 3)})
    picks.sort(key=lambda p: (ORDER_K[p["kind"]], -p["ev"]))
    return picks[:MAX_BETS_PER_RACE], pending, notes


def run(q: dict, hd: str, now_iso: str) -> dict:
    race = parse_params(q)
    if race.absent:
        # 欠場があるレースは判定に使わない(確率もオッズも6艇そろわないため)
        decision = f"見送り(欠場あり: {','.join(map(str, race.absent))}号艇)"
        res = {"protocol_version": PROTOCOL_VERSION, "hd": hd, "jcd": race.jcd, "venue": VENUES[race.jcd],
               "rno": race.rno, "deadline": race.deadline, "decision_code": "withdrawn", "decision": decision,
               "picks": [], "warnings": [], "notes": [],
               "next": "欠場のあるレースは判定しません。結果の記録だけしてください。",
               "inputs": {k: v for k, v in q.items() if k != "key"}}
        if race.deadline:
            store.save_picks(hd, race.jcd, race.rno, race.deadline, [], now_iso)
        res["call_no"] = store.race_status(hd, race.jcd, race.rno)["calls"] + 1
        store.log_prediction({"created_at": now_iso, "hd": hd, "jcd": race.jcd, "rno": race.rno,
                              "deadline": race.deadline, "source": "muse", "model": "", "inputs": res["inputs"],
                              "win_prob": {}, "model_win_prob": {}, "odds": {"tan": None, "tan_raw": q.get("tan")},
                              "decision": decision, "picks": [], "warnings": []})
        return res
    warnings, market_ok, stop = validate(race, q)
    if not market_ok:
        race.tan = None  # 怪しいオッズは確率のブレンドにも使わない
    model_probs, _, model_name = predict(race.jcd, race.entries, race.pred_before)
    model_win = dict(model_probs.win)
    odds = {}
    for k, v in parse_odds(q.get("odds")).items():
        if v < 1.0:
            warnings.append(f"{KIND_LABEL[k[0]]} {k[1]} のオッズ {v} は1.0未満なので使いません")
        else:
            odds[k] = v
    market_win = market_probs_of(race.tan, model_win) if market_ok else {}
    gap = max((abs(model_win[b] - market_win[b]) for b in market_win), default=0.0)
    weight = model_weight(gap) if market_ok else MODEL_WEIGHT
    probs, _ = blended_probs(race, weight, model_probs, market_win or None)
    model_tables = {"exacta": model_probs.exacta(), "quinella": model_probs.quinella(), "trio": model_probs.trio()}
    upset = model_win[1] < UPSET_TH
    if market_ok and gap >= GAP_WARN:
        far = max(market_win, key=lambda b: abs(model_win[b] - market_win[b]))
        warnings.append(f"モデルと市場の見方が大きく食い違っています({far}号艇: モデル{model_win[far]:.0%}・"
                        f"市場{market_win[far]:.0%})。モデルが見落としている事情があるかもしれないので、"
                        f"モデルの重みを{weight:.2f}に下げて判定します")
    notes = []
    if race.before and upset and not market_ok:
        notes.append("荒れ狙いの対象ですが、単勝オッズ(tan)が使えないため買い目を決められません")
    picks, pending, n2 = select(race, probs, model_win, model_tables, market_win, odds, upset)
    notes += n2
    std_picks: list[dict] = []
    if weight < MODEL_WEIGHT:
        std_probs, _ = blended_probs(race, MODEL_WEIGHT, model_probs, market_win or None)
        std_picks, _, _ = select(race, std_probs, model_win, model_tables, market_win, odds, upset)

    win_eval = []
    for b in sorted(probs.win):
        row = {"boat": b, "prob": round(probs.win[b], 4), "model_prob": round(model_win[b], 4)}
        if market_ok:
            t = race.tan[b - 1]
            row.update(odds=t or None, market_prob=round(market_win[b], 4), missing=not t,
                       ev=round(probs.win[b] * t, 3) if t else None, model_ev=round(model_win[b] * t, 3) if t else None)
        win_eval.append(row)

    res = {
        "protocol_version": PROTOCOL_VERSION, "model": model_name,
        "hd": hd, "jcd": race.jcd, "venue": VENUES[race.jcd], "rno": race.rno, "deadline": race.deadline,
        "inputs": {k: q.get(k) for k in ("grade", "win", "win2", "local", "motor", "boat", "st", "f",
                                         "ex", "course", "wind", "wave", "wx_r", "tan", "odds_at", "odds",
                                         "tan_ok", "exacta") if q.get(k)},
        "warnings": warnings,
        "exhibition_ready": race.before is not None, "market_used": market_ok,
        "model_weight": round(weight, 3),
        "win_prob": {b: round(p, 3) for b, p in probs.win.items()},
        "model_win_prob": {b: round(p, 3) for b, p in model_win.items()},
        "market_win_prob": {b: round(p, 3) for b, p in market_win.items()},
        "win_eval": win_eval,
        "upset_target": upset, "boat1_model_prob": round(model_win[1], 3), "notes": notes,
        "model_market_gap": round(gap, 3),
        "rule": f"荒れ狙い: モデルの1号艇の1着確率が{int(UPSET_TH * 100)}%未満のレースで、モデル1番手の単勝と"
                f"1号艇抜きの2連単上位{UPSET_EXACTA}点(混合確率×オッズが単勝は{UPSET_WIN_MIN_EV}、2連単は{UPSET_MIN_EV}以上のもの)。"
                f"ほかに、混合確率×オッズ≥{EV_MIN}かつモデル単独≥{MODEL_EV_MIN}の買い目。"
                f"混合のモデルの重みは{MODEL_WEIGHT}で、食い違いが{int(GAP_FULL * 100)}〜{int(GAP_ZERO * 100)}ポイントの間で"
                f"{MIN_MODEL_WEIGHT}まで連続的に下げる。判定は decision_code で見ること",
    }
    spent = store.spent_on(hd, exclude=[(race.jcd, race.rno)])
    cost = UNIT * len(picks)
    if not race.before:
        picks = []
        if model_win[1] >= UPSET_SKIP_EARLY:
            code, decision = "out_of_scope", "見送り(1号艇が強く、荒れ狙いの対象外の見込み)"
            res["next"] = "このレースは展示を待たずに飛ばしてかまいません。次のレースへ。"
        else:
            code, decision = "waiting_exhibition", "展示待ち(荒れ狙いの対象になるかもしれない)"
            res["next"] = ("締切5分前ごろに、展示タイム(ex)・進入コース(course)・風・波・wx_r・単勝オッズ(tan)・"
                           "odds_at を入れて開き直してください。")
    elif stop:
        code, decision, picks = "stopped", "判定停止(入力の確認が必要)", []
        res["next"] = stop
        res["stop_code"], res["recover"] = race.stop_code or "input", race.recover or "reread"
    elif pending and q.get("exacta") != "skip":
        code, decision = "need_exacta_odds", "オッズ待ち(2連単のオッズを入れて開き直す)"
        res["pending_picks"] = picks + pending
        res["next"] = ("pending_picks の2連単のオッズを読み、同じURLに odds=" +
                       ",".join(f"2t:{p['combo']}:12.0" for p in pending) +
                       " の形で付けて開き直してください(need_odds がその点を買ってよい最低のオッズ)。"
                       "2連単のオッズが読めないときは exacta=skip を付けて開き直すと、2連単なしで判定します。")
        picks = []
    elif picks and q.get("noex") == "1" and not q.get("ex"):
        code, decision = "record_noex", "記録のみ(展示が未発表のため購入しない)"
        res["paper_picks"] = picks
        picks = []
    elif not picks and std_picks:
        code, decision = "record_gap", "記録のみ(モデルと市場の食い違いで重みを下げたため購入しない)"
        adj_ex = probs.exacta()
        for p in std_picks:  # 標準の重み(0.5)での期待値 ev と、下げた重みでの期待値 ev_at_weight の両方を返す
            ap = probs.win[int(p["combo"])] if p["kind"] == "win" else \
                adj_ex.get(tuple(int(x) for x in p["combo"].split("-")), 0.0)
            p["prob_at_weight"] = round(ap, 4)
            p["ev_at_weight"] = round(ap * p["odds"], 3) if p.get("odds") else None
            p["ev_standard"] = p["ev"]
            p["weight_used_for_ev"] = MODEL_WEIGHT
        res["paper_picks"] = std_picks
        res["next"] = (f"記録のみです。paper_picks の ev は標準の重み{MODEL_WEIGHT}での期待値、ev_at_weight は"
                       f"このレースの重み{weight:.2f}での期待値です(後者が基準に届かないので購入しない)。結果は記録してください。")
    elif not picks:
        code, decision = "skip", "見送り"
    elif spent + cost > DAILY_BUDGET:
        code, decision = "record_budget", f"記録のみ(予算オーバーのため購入しない。今日はすでに{spent}円)"
        res["paper_picks"] = picks
        picks = []
    else:
        code, decision = "buy", "買う"
    if pending and q.get("exacta") == "skip":
        notes.append("2連単はオッズが読めなかったので買いません(" + "、".join(p["combo"] for p in pending) + ")")
    if race.before and race.deadline and code != "need_exacta_odds":
        store.save_picks(hd, race.jcd, race.rno, race.deadline,
                         [{"kind": p["kind"], "combo": p["combo"], "stake": p["stake"], "odds": p["odds"],
                           "prob": p["prob"], "ev": p["ev"]} for p in picks], now_iso)
    for p in picks + res.get("paper_picks", []) + res.get("pending_picks", []):
        p.setdefault("ev_at_weight", p.get("ev"))
    res["decided_by"] = {
        "ev_field": "ev_at_weight", "model_weight": round(weight, 3),
        "thresholds": {"upset_win": UPSET_WIN_MIN_EV, "upset_exacta": UPSET_MIN_EV, "ev_rule": EV_MIN,
                       "ev_rule_model_only": MODEL_EV_MIN},
        "explain": ("買う・見送りは、各買い目の ev_at_weight(このレースのモデルの重みで混ぜた確率×オッズ)が"
                    "しきい値以上かで決める。record_gap の paper_picks の ev_standard は標準の重み0.5での参考値で、判定には使わない"),
    }
    res.update(decision_code=code, decision=decision, picks=picks,
               spent_today=spent + (cost if code == "buy" else 0), daily_budget=DAILY_BUDGET)
    res["summary"] = (f"{res['venue']}{race.rno}R: " + ("、".join(
        f"{p['label']} {p['combo']} {p['stake']}円" + (f"(オッズ{p['odds']})" if p.get("odds") else "")
        for p in picks) if code == "buy" else decision) + (f"(警告{len(warnings)}件)" if warnings else ""))
    res["call_no"] = store.race_status(hd, race.jcd, race.rno)["calls"] + 1
    store.log_prediction({
        "created_at": now_iso, "hd": hd, "jcd": race.jcd, "rno": race.rno, "deadline": race.deadline,
        "source": "muse", "model": model_name, "inputs": res["inputs"], "win_prob": res["win_prob"],
        "model_win_prob": res["model_win_prob"],
        "odds": {"tan": race.tan, "tan_raw": q.get("tan"), "odds_at": q.get("odds_at"),
                 "combos": {f"{k[0]}:{k[1]}": v for k, v in odds.items()}},
        "decision": decision, "picks": picks or res.get("paper_picks", []), "warnings": warnings})
    return res


def status(q: dict) -> dict:
    """判定・結果の記録があるかを返す(タイムアウトのあとに確かめる用)。"""
    hd = q.get("hd", "")
    jcd = (q.get("jcd") or "").zfill(2)
    rno = int(q.get("rno", "0") or 0)
    if not (re.fullmatch(r"\d{8}", hd) and jcd in VENUES and 1 <= rno <= 12):
        raise InputError("hd(日付8桁)・jcd・rno が必要です")
    return {"protocol_version": PROTOCOL_VERSION, "version_check": "not_required", "race": f"{hd} {VENUES[jcd]}{rno}R",
            **store.race_status(hd, jcd, rno)}


def cancel(q: dict, now_iso: str) -> dict:
    """「買う」と判定したあと取りこぼした(買わなかった)レースの買い目と予算を取り消す。"""
    hd = q.get("hd", "")
    jcd = (q.get("jcd") or "").zfill(2)
    rno = int(q.get("rno", "0") or 0)
    if not (re.fullmatch(r"\d{8}", hd) and jcd in VENUES and 1 <= rno <= 12):
        raise InputError("hd(日付8桁)・jcd・rno が必要です")
    reason = (q.get("reason") or "取りこぼし")[:100]
    st = store.race_status(hd, jcd, rno)
    if not st["judged"]:
        raise InputError("このレースの判定の記録がありません")
    settled = bool(store.query("SELECT 1 FROM picks WHERE hd=? AND jcd=? AND rno=? AND settled=1", (hd, jcd, rno)))
    if settled and q.get("force") != "1":
        raise InputError("このレースは結果を記録済みです。実際には買っていなかったなら force=1 を付けて取り消してください")
    last = store.recent_race_prediction(hd, jcd, rno)
    store.delete_picks(hd, jcd, rno, include_settled=settled)
    store.log_prediction({
        "created_at": now_iso, "hd": hd, "jcd": jcd, "rno": rno, "deadline": last.get("deadline", ""),
        "source": "muse", "model": last.get("model", ""), "inputs": last.get("inputs"),
        "win_prob": last.get("win_prob"), "model_win_prob": last.get("model_win_prob"), "odds": last.get("odds"),
        "decision": f"取り消し({reason})", "picks": [], "warnings": []})
    return {"protocol_version": PROTOCOL_VERSION, "version_check": "not_required", "decision_code": "cancelled",
            "cancelled": f"{hd} {VENUES[jcd]}{rno}R", "spent_today": store.spent_on(hd)}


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
    order = [int(x) for x in re.findall(r"[1-6]", q.get("order") or "")]
    if not order:
        first = next(iter(payouts.get("単勝") or payouts.get("2連単") or {}), None)
        order = [first[0]] if first else []
    if not (re.fullmatch(r"\d{8}", hd) and jcd in VENUES and rno and (payouts or order)):
        raise InputError("hd(日付8桁)・jcd・rno と、order(着順)か t1/t2/f2/f3 のどれかが必要です")
    old = store.query("SELECT payouts FROM results WHERE hd=? AND jcd=? AND rno=?", (hd, jcd, rno))
    already = bool(old)
    merged: dict[str, dict] = {}
    if old and old[0][0]:  # 送り直しで一部だけ入れても、前に入れた払戻は残す
        import json
        for kind, tbl in json.loads(old[0][0]).items():
            if kind.startswith("_"):
                continue
            merged[kind] = {tuple(int(x) for x in k.split("-")): y for k, y in tbl.items()}
    for kind, tbl in payouts.items():
        merged[kind] = tbl
    store.settle(hd, jcd, rno, merged)
    extra_warn = []
    final_tan = None
    if q.get("tan"):
        try:
            final_tan = _list(q.get("tan"), "tan")
        except InputError as e:
            extra_warn.append(f"確定オッズ(tan)を記録できませんでした: {e}")
        if final_tan:
            bad = [f"{i + 1}号艇={'空欄' if t is None else t}" for i, t in enumerate(final_tan) if t is None or t < 1.0]
            if bad:
                extra_warn.append(f"確定オッズ(tan)を記録しませんでした。確定オッズは1.0以上のはずですが、"
                                  f"{', '.join(bad)} でした(欠場の艇は「欠」ではなく、その艇を含めずに記録できないため、"
                                  "欠場のあるレースは tan を省いてください)")
                final_tan = None
    dnf = sorted({int(x) for x in re.findall(r"[1-6]", q.get("dnf") or "")} - set(order))
    if len(order) + len(dnf) < 6:
        extra_warn.append(f"着順が{len(order)}着までしかありません。分かったら6着まで入れて送り直してください"
                          "(転覆・失格・欠場で着順がつかない艇は dnf=艇番 で入れると、そろったものとして扱います)")
    store.save_result(hd, jcd, rno, order, payouts, final_tan=final_tan, dnf=dnf)
    saved = store.race_status(hd, jcd, rno)
    return {"protocol_version": PROTOCOL_VERSION, "settled": f"{hd} {VENUES[jcd]}{rno}R",
            "recorded": saved["result_recorded"], "finish": saved["finish"],
            "complete": len(saved["finish"] or []) + len((saved["payouts"] or {}).get("_dnf", [])) >= 6,
            "final_tan_recorded": bool((saved["payouts"] or {}).get("_tan")), "warnings": extra_warn,
            "already_settled": already, "version_check": "not_required",
            "note": "同じレースを送り直しても二重には記録されません(上書き)" , **store.stats()}
