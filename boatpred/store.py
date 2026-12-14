"""おすすめした買い目と結果を記録して、実際の回収率を出す。

「おすすめを全部100円ずつ買っていたら」という仮の成績(紙上の成績)。
"""
from __future__ import annotations

import os
import sqlite3
import threading

DB_PATH = os.environ.get("BOATPRED_DB", os.path.join(os.path.dirname(__file__), "..", "data", "picks.db"))
_lock = threading.Lock()

SCHEMA = """
CREATE TABLE IF NOT EXISTS picks (
  hd TEXT, jcd TEXT, rno INTEGER, kind TEXT, combo TEXT,
  stake INTEGER, odds REAL, prob REAL, ev REAL, deadline TEXT,
  payout INTEGER, settled INTEGER DEFAULT 0, updated_at TEXT,
  PRIMARY KEY (hd, jcd, rno, kind, combo)
);
"""


def _conn():
    os.makedirs(os.path.dirname(os.path.abspath(DB_PATH)), exist_ok=True)
    c = sqlite3.connect(DB_PATH)
    c.execute(SCHEMA)
    return c


def save_picks(hd: str, jcd: str, rno: int, deadline: str, picks: list[dict], now: str) -> None:
    """締切前の最新の買い目で上書きする(確定済みのレースは触らない)。"""
    with _lock, _conn() as c:
        settled = c.execute("SELECT 1 FROM picks WHERE hd=? AND jcd=? AND rno=? AND settled=1",
                            (hd, jcd, rno)).fetchone()
        if settled:
            return
        c.execute("DELETE FROM picks WHERE hd=? AND jcd=? AND rno=?", (hd, jcd, rno))  # 見送りに変わったら消える
        for p in picks:
            c.execute("INSERT INTO picks VALUES (?,?,?,?,?,?,?,?,?,?,NULL,0,?)",
                      (hd, jcd, rno, p["kind"], p["combo"], p["stake"], p["odds"],
                       p["prob"], p["ev"], deadline, now))


def spent_on(hd: str, exclude: list[tuple[str, int]] = ()) -> int:
    with _lock, _conn() as c:
        rows = c.execute("SELECT jcd, rno, stake FROM picks WHERE hd=?", (hd,)).fetchall()
    skip = {(j, int(r)) for j, r in exclude}
    return sum(st for j, r, st in rows if (j, r) not in skip)


def unsettled_races(limit: int = 5) -> list[tuple[str, str, int, str]]:
    with _lock, _conn() as c:
        return c.execute("SELECT DISTINCT hd, jcd, rno, deadline FROM picks WHERE settled=0 "
                         "ORDER BY hd, deadline LIMIT ?", (limit,)).fetchall()


def settle(hd: str, jcd: str, rno: int, payouts: dict[str, dict], refund: bool = False) -> None:
    kind_map = {"win": "単勝", "exacta": "2連単", "quinella": "2連複", "trio": "3連複"}
    with _lock, _conn() as c:
        rows = c.execute("SELECT kind, combo, stake FROM picks WHERE hd=? AND jcd=? AND rno=?",
                         (hd, jcd, rno)).fetchall()
        for kind, combo, stake in rows:
            nums = tuple(int(x) for x in combo.replace("=", "-").split("-"))
            table = payouts.get(kind_map[kind], {})
            key = nums if kind in ("exacta", "win") else tuple(sorted(nums))
            pay = stake if refund else table.get(key, 0) * stake // 100
            c.execute("UPDATE picks SET payout=?, settled=1 WHERE hd=? AND jcd=? AND rno=? "
                      "AND kind=? AND combo=?", (pay, hd, jcd, rno, kind, combo))


def stats() -> dict:
    with _lock, _conn() as c:
        rows = c.execute("SELECT hd, COUNT(*), SUM(stake), SUM(payout), SUM(payout>0) "
                         "FROM picks WHERE settled=1 GROUP BY hd ORDER BY hd").fetchall()
    days = [{"date": hd, "bets": n, "stake": s, "payout": p, "hits": h,
             "roi": round(p / s, 3) if s else None} for hd, n, s, p, h in rows]
    ts = sum(d["stake"] for d in days); tp = sum(d["payout"] for d in days)
    return {"days": days, "total_stake": ts, "total_payout": tp,
            "roi": round(tp / ts, 3) if ts else None,
            "bets": sum(d["bets"] for d in days), "hits": sum(d["hits"] for d in days)}
