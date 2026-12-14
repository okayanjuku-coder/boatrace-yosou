"""取得・予想・買い目選びをまとめる。"""
from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone

from . import fetch, store
from .model import plackett_luce, score_boats
from .parse import (VENUES, parse_beforeinfo, parse_index, parse_odds2, parse_odds3f,
                    parse_racelist, parse_result)
from .strategy import DAILY_BUDGET, evaluate, pick, plan_day, race_rating

JST = timezone(timedelta(hours=9))
log = logging.getLogger(__name__)

DISCLAIMER = ("舟券は売上の約25%が控除され、平均の払戻率は約75%です。"
              "この予想は損を減らすための目安で、儲けを保証するものではありません。"
              "期待値はモデルによる推定で、誤差があります。")


def now_jst() -> datetime:
    return datetime.now(JST)


def today_hd() -> str:
    return now_jst().strftime("%Y%m%d")


def _deadline_dt(hd: str, hhmm: str) -> datetime:
    h, m = map(int, hhmm.split(":"))
    d = datetime.strptime(hd, "%Y%m%d").replace(tzinfo=JST)
    return d + timedelta(hours=h, minutes=m)


def analyze_race(hd: str, jcd: str, rno: int) -> dict:
    """公式サイトから取得して1レースを予想する(取得できる環境用)。"""
    return analyze_html(hd, jcd, rno, fetch.racelist(jcd, rno, hd), fetch.beforeinfo(jcd, rno, hd),
                        fetch.odds2(jcd, rno, hd), fetch.odds3f(jcd, rno, hd))


def analyze_html(hd: str, jcd: str, rno: int, racelist_html: str, beforeinfo_html: str,
                 odds2_html: str, odds3f_html: str) -> dict:
    """ページのHTMLを受け取って1レースを予想する(ブラウザから渡される場合もこちら)。"""
    card = parse_racelist(racelist_html)
    if len(card.entries) != 6:
        return {"jcd": jcd, "venue": VENUES.get(jcd, jcd), "rno": rno,
                "error": "出走表を読み取れませんでした(欠場などで6艇そろっていない可能性)"}
    before = parse_beforeinfo(beforeinfo_html)
    exacta, quinella = parse_odds2(odds2_html)
    trio = parse_odds3f(odds3f_html)

    scores = score_boats(card.entries, before if before.available else None)
    probs = plackett_luce(scores)
    bets = evaluate(probs, {"exacta": exacta, "quinella": quinella, "trio": trio})
    picks = pick(bets) if before.available else []
    deadline = card.deadlines.get(rno, "")

    names = {e.boat: e for e in card.entries}
    result = {
        "hd": hd, "jcd": jcd, "venue": VENUES.get(jcd, jcd), "rno": rno,
        "title": card.title, "deadline": deadline,
        "exhibition_ready": before.available,
        "weather": before.weather,
        "boats": [{
            "boat": s.boat, "course": s.course, "name": names[s.boat].name,
            "grade": names[s.boat].grade, "nat_win": names[s.boat].nat_win,
            "motor_2": names[s.boat].motor_2,
            "exhibition_time": before.exhibition_time.get(s.boat),
            "win_prob": round(probs.win[s.boat], 3),
        } for s in scores],
        "picks": [b.to_dict() for b in picks],
        "rating": round(race_rating(picks), 4),
        "top_bets": [b.to_dict() for b in bets[:8]],
        "note": None if before.available else "展示航走の前なので買い目はまだ出しません(締切の約15分前に出ます)。",
    }
    return result


def upcoming(window_min: int = 45, max_races: int = 6, index_html: str | None = None) -> list[dict]:
    hd = today_hd()
    now = now_jst()
    out = []
    for v in parse_index(index_html if index_html is not None else fetch.index(hd)):
        if not (v.next_rno and v.next_deadline):
            continue
        dl = _deadline_dt(hd, v.next_deadline)
        mins = (dl - now).total_seconds() / 60
        if 1 <= mins <= window_min:
            out.append({"jcd": v.jcd, "venue": v.name, "rno": v.next_rno,
                        "deadline": v.next_deadline, "minutes_left": round(mins)})
    out.sort(key=lambda r: r["minutes_left"])
    return out[:max_races]


def today(window_min: int = 45, max_races: int = 6) -> dict:
    hd = today_hd()
    races = []
    for r in upcoming(window_min, max_races):
        try:
            a = analyze_race(hd, r["jcd"], r["rno"])
        except Exception as e:  # 1レースの失敗で全体を止めない
            log.exception("analyze failed")
            a = {"jcd": r["jcd"], "venue": r["venue"], "rno": r["rno"], "error": str(e)}
        a["minutes_left"] = r["minutes_left"]
        races.append(a)
    return finish_day(hd, races)


def today_from_html(hd: str, pages: list[dict]) -> dict:
    """ブラウザで取得したページ一式から、today() と同じ形の結果を作る。"""
    now = now_jst()
    races = []
    for p in pages:
        try:
            a = analyze_html(hd, p["jcd"], int(p["rno"]), p["racelist"], p["beforeinfo"],
                             p["odds2tf"], p["odds3f"])
        except Exception as e:
            log.exception("analyze failed")
            a = {"jcd": p["jcd"], "venue": VENUES.get(p["jcd"], p["jcd"]), "rno": p["rno"], "error": str(e)}
        if a.get("deadline"):
            a["minutes_left"] = round((_deadline_dt(hd, a["deadline"]) - now).total_seconds() / 60)
        races.append(a)
    return finish_day(hd, races)


def finish_day(hd: str, races: list[dict]) -> dict:
    # 今回の候補レースは記録を上書きするので、それ以外のレースで使った額を数える
    spent = store.spent_on(hd, exclude=[(a["jcd"], a["rno"]) for a in races])
    plan_day(races, spent)
    buys = [a for a in races if a.get("decision") == "買う"]
    stamp = now_jst().isoformat()
    for a in races:
        if a.get("deadline"):
            store.save_picks(hd, a["jcd"], a["rno"], a["deadline"],
                             a["picks"] if a.get("decision") == "買う" else [], stamp)
    return {
        "generated_at": now_jst().isoformat(timespec="seconds"),
        "date": hd, "daily_budget": DAILY_BUDGET,
        "disclaimer": DISCLAIMER,
        "summary": summary_text(buys, races),
        "races": races,
    }


def summary_text(buys: list[dict], races: list[dict]) -> str:
    if not races:
        return "今から45分以内に締切のレースはありません。"
    if not buys:
        return "今は条件を満たすレースがないので見送りです。"
    parts = []
    for a in buys:
        bets = "、".join(f"{p['label']} {p['combo']}({p['stake']}円, 期待値{p['ev']:.2f})" for p in a["picks"])
        parts.append(f"{a['venue']}{a['rno']}R(締切{a['deadline']}): {bets}")
    return "おすすめ: " + " / ".join(parts)


def pending_results(limit: int = 5) -> list[dict]:
    """結果を取りに行くべきレース(締切から20分以上たった未確定のもの)。"""
    now = now_jst()
    return [{"hd": hd, "jcd": jcd, "rno": rno} for hd, jcd, rno, dl in store.unsettled_races(limit)
            if dl and now >= _deadline_dt(hd, dl) + timedelta(minutes=20)]


def settle_from_html(results: list[dict]) -> int:
    n = 0
    for r in results:
        res = parse_result(r["raceresult"])
        if res.finished:
            store.settle(r["hd"], r["jcd"], int(r["rno"]), res.payouts)
            n += 1
    return n


def settle_pending(limit: int = 5) -> int:
    """締切から20分以上たったレースの結果を取りに行き、記録を確定する。"""
    now = now_jst()
    n = 0
    for hd, jcd, rno, deadline in store.unsettled_races(limit):
        if not deadline or now < _deadline_dt(hd, deadline) + timedelta(minutes=20):
            continue
        res = parse_result(fetch.raceresult(jcd, rno, hd))
        if res.finished:
            store.settle(hd, jcd, rno, res.payouts)
            n += 1
        elif now > _deadline_dt(hd, deadline) + timedelta(hours=3):
            store.settle(hd, jcd, rno, {}, refund=True)  # 中止など: 返還扱い
            n += 1
    return n
