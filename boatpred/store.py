"""予想・買い目・結果の記録。

DATABASE_URL(PostgreSQL、例: Neon の無料DB)があればそこに、無ければ SQLite ファイルに保存する。
Render の無料プランは再起動でファイルが消えるので、記録を残すには DATABASE_URL を設定する。
"""
from __future__ import annotations

import json
import os
import sqlite3
import threading
from contextlib import contextmanager

DB_PATH = os.environ.get("BOATPRED_DB", os.path.join(os.path.dirname(__file__), "..", "data", "picks.db"))
DATABASE_URL = os.environ.get("DATABASE_URL", "")
_lock = threading.Lock()
_ready: set[str] = set()


def _schema(pg: bool) -> list[str]:
    serial = "SERIAL PRIMARY KEY" if pg else "INTEGER PRIMARY KEY AUTOINCREMENT"
    return [
        """CREATE TABLE IF NOT EXISTS picks (
          hd TEXT, jcd TEXT, rno INTEGER, kind TEXT, combo TEXT,
          stake INTEGER, odds REAL, prob REAL, ev REAL, deadline TEXT,
          payout INTEGER, settled INTEGER DEFAULT 0, updated_at TEXT,
          PRIMARY KEY (hd, jcd, rno, kind, combo))""",
        f"""CREATE TABLE IF NOT EXISTS predictions (
          id {serial}, created_at TEXT, hd TEXT, jcd TEXT, rno INTEGER, deadline TEXT,
          source TEXT, model TEXT, inputs TEXT, win_prob TEXT, model_win_prob TEXT,
          odds TEXT, decision TEXT, picks TEXT, warnings TEXT)""",
        """CREATE TABLE IF NOT EXISTS results (
          hd TEXT, jcd TEXT, rno INTEGER, finish TEXT, payouts TEXT,
          PRIMARY KEY (hd, jcd, rno))""",
    ]


@contextmanager
def _db():
    """(接続, プレースホルダ) を返す。SQL は ? で書き、PostgreSQL では %s に置き換える。"""
    if DATABASE_URL:
        import psycopg
        conn = psycopg.connect(DATABASE_URL, autocommit=False)
        key, pg = DATABASE_URL, True
    else:
        os.makedirs(os.path.dirname(os.path.abspath(DB_PATH)), exist_ok=True)
        conn = sqlite3.connect(DB_PATH)
        key, pg = DB_PATH, False
    try:
        if key not in _ready:
            for s in _schema(pg):
                conn.execute(s)
            _ready.add(key)
        yield conn, pg
        conn.commit()
    finally:
        conn.close()


def _q(sql: str, pg: bool) -> str:
    return sql.replace("?", "%s") if pg else sql


def execute(sql: str, params=()) -> None:
    with _lock, _db() as (c, pg):
        c.execute(_q(sql, pg), params)


def query(sql: str, params=()) -> list[tuple]:
    with _lock, _db() as (c, pg):
        return list(c.execute(_q(sql, pg), params).fetchall())


def backend() -> str:
    return "PostgreSQL" if DATABASE_URL else "SQLite(再起動で消える)"


# ---------------------------------------------------------------- 買い目(紙上の成績)
def save_picks(hd: str, jcd: str, rno: int, deadline: str, picks: list[dict], now: str) -> None:
    """締切前の最新の買い目で上書きする(確定済みのレースは触らない)。"""
    with _lock, _db() as (c, pg):
        if c.execute(_q("SELECT 1 FROM picks WHERE hd=? AND jcd=? AND rno=? AND settled=1", pg),
                     (hd, jcd, rno)).fetchone():
            return
        c.execute(_q("DELETE FROM picks WHERE hd=? AND jcd=? AND rno=?", pg), (hd, jcd, rno))
        for p in picks:
            c.execute(_q("INSERT INTO picks VALUES (?,?,?,?,?,?,?,?,?,?,NULL,0,?)", pg),
                      (hd, jcd, rno, p["kind"], p["combo"], p["stake"], p["odds"],
                       p["prob"], p["ev"], deadline, now))


def spent_on(hd: str, exclude: list[tuple[str, int]] = ()) -> int:
    rows = query("SELECT jcd, rno, stake FROM picks WHERE hd=?", (hd,))
    skip = {(j, int(r)) for j, r in exclude}
    return sum(st for j, r, st in rows if (j, r) not in skip)


def unsettled_races(limit: int = 5) -> list[tuple[str, str, int, str]]:
    return query("SELECT DISTINCT hd, jcd, rno, deadline FROM picks WHERE settled=0 "
                 "ORDER BY hd, deadline LIMIT ?", (limit,))


KIND_JA = {"win": "単勝", "exacta": "2連単", "quinella": "2連複", "trio": "3連複"}


def settle(hd: str, jcd: str, rno: int, payouts: dict[str, dict], refund: bool = False) -> None:
    with _lock, _db() as (c, pg):
        rows = c.execute(_q("SELECT kind, combo, stake FROM picks WHERE hd=? AND jcd=? AND rno=?", pg),
                         (hd, jcd, rno)).fetchall()
        for kind, combo, stake in rows:
            nums = tuple(int(x) for x in combo.replace("=", "-").split("-"))
            table = payouts.get(KIND_JA[kind], {})
            key = nums if kind in ("exacta", "win") else tuple(sorted(nums))
            pay = stake if refund else table.get(key, 0) * stake // 100
            c.execute(_q("UPDATE picks SET payout=?, settled=1 WHERE hd=? AND jcd=? AND rno=? "
                         "AND kind=? AND combo=?", pg), (pay, hd, jcd, rno, kind, combo))


def stats() -> dict:
    rows = query("SELECT hd, COUNT(*), SUM(stake), SUM(payout), SUM(CASE WHEN payout>0 THEN 1 ELSE 0 END) "
                 "FROM picks WHERE settled=1 GROUP BY hd ORDER BY hd")
    days = [{"date": hd, "bets": n, "stake": s, "payout": p, "hits": h,
             "roi": round(p / s, 3) if s else None} for hd, n, s, p, h in rows]
    ts = sum(d["stake"] for d in days); tp = sum(d["payout"] for d in days)
    return {"days": days, "total_stake": ts, "total_payout": tp,
            "roi": round(tp / ts, 3) if ts else None,
            "bets": sum(d["bets"] for d in days), "hits": sum(d["hits"] for d in days)}


# ---------------------------------------------------------------- 全予想の記録と結果
def log_prediction(row: dict) -> None:
    j = lambda v: json.dumps(v, ensure_ascii=False)  # noqa: E731
    execute("INSERT INTO predictions (created_at, hd, jcd, rno, deadline, source, model, inputs, win_prob, "
            "model_win_prob, odds, decision, picks, warnings) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (row["created_at"], row["hd"], row["jcd"], row["rno"], row.get("deadline", ""), row.get("source", ""),
             row.get("model", ""), j(row.get("inputs")), j(row.get("win_prob")), j(row.get("model_win_prob")),
             j(row.get("odds")), row.get("decision", ""), j(row.get("picks")), j(row.get("warnings"))))


def save_result(hd: str, jcd: str, rno: int, finish: list[int], payouts: dict, final_tan: list | None = None,
                dnf: list[int] | None = None) -> None:
    """結果を保存する。final_tan(締切後の確定単勝オッズ、1〜6号艇)は payouts の "_tan" に入れる。"""
    pay = {k: {"-".join(map(str, c)): y for c, y in v.items()} for k, v in payouts.items()}
    if final_tan:
        pay["_tan"] = final_tan
    if dnf:
        pay["_dnf"] = dnf
    with _lock, _db() as (c, pg):
        old = c.execute(_q("SELECT payouts FROM results WHERE hd=? AND jcd=? AND rno=?", pg), (hd, jcd, rno)).fetchone()
        if old and old[0]:
            pay = {**json.loads(old[0]), **pay}  # 着順だけを送り直しても、前に入れた払戻は消さない
        if not finish and old:
            prev = c.execute(_q("SELECT finish FROM results WHERE hd=? AND jcd=? AND rno=?", pg), (hd, jcd, rno)).fetchone()
            finish = json.loads(prev[0]) if prev and prev[0] else finish
        c.execute(_q("DELETE FROM results WHERE hd=? AND jcd=? AND rno=?", pg), (hd, jcd, rno))
        c.execute(_q("INSERT INTO results VALUES (?,?,?,?,?)", pg),
                  (hd, jcd, rno, json.dumps(finish), json.dumps(pay, ensure_ascii=False)))


def dates_needing_results() -> list[str]:
    """記録はあるが結果がまだのレースがある日付。"""
    rows = query("SELECT DISTINCT p.hd FROM predictions p LEFT JOIN results r "
                 "ON p.hd=r.hd AND p.jcd=r.jcd AND p.rno=r.rno WHERE r.hd IS NULL "
                 "UNION SELECT DISTINCT hd FROM picks WHERE settled=0")
    return sorted({r[0] for r in rows})


def latest_predictions() -> list[dict]:
    """レースごとの最後の予想と、その結果。"""
    rows = query(
        "SELECT p.hd, p.jcd, p.rno, p.win_prob, p.model_win_prob, p.odds, p.decision, p.picks, p.created_at, "
        "p.inputs, r.finish, r.payouts FROM predictions p JOIN "
        "(SELECT hd, jcd, rno, MAX(id) AS mid FROM predictions GROUP BY hd, jcd, rno) last ON p.id=last.mid "
        "LEFT JOIN results r ON p.hd=r.hd AND p.jcd=r.jcd AND p.rno=r.rno ORDER BY p.hd, p.created_at")
    out = []
    for hd, jcd, rno, wp, mwp, odds, dec, picks, at, inp, fin, pay in rows:
        out.append({"hd": hd, "jcd": jcd, "rno": rno, "win_prob": json.loads(wp or "{}"),
                    "model_win_prob": json.loads(mwp or "{}"), "odds": json.loads(odds or "null"),
                    "decision": dec, "picks": json.loads(picks or "[]"), "created_at": at,
                    "inputs": json.loads(inp or "{}"),
                    "finish": json.loads(fin) if fin else None, "payouts": json.loads(pay) if pay else None})
    return out


def recent_predictions(limit: int = 50) -> list[dict]:
    cols = ["id", "created_at", "hd", "jcd", "rno", "deadline", "model", "inputs", "win_prob", "model_win_prob",
            "odds", "decision", "picks", "warnings"]
    rows = query(f"SELECT {', '.join(cols)} FROM predictions ORDER BY id DESC LIMIT ?", (limit,))
    out = []
    for r in rows:
        d = dict(zip(cols, r))
        for k in ("inputs", "win_prob", "model_win_prob", "odds", "picks", "warnings"):
            d[k] = json.loads(d[k] or "null")
        out.append(d)
    return out


def race_status(hd: str, jcd: str, rno: int) -> dict:
    """このレースの判定の記録と、結果の記録があるか。"""
    rows = query("SELECT created_at, decision, picks, warnings FROM predictions WHERE hd=? AND jcd=? AND rno=? "
                 "ORDER BY id", (hd, jcd, rno))
    res = query("SELECT finish, payouts FROM results WHERE hd=? AND jcd=? AND rno=?", (hd, jcd, rno))
    latest = None
    if rows:
        at, dec, picks, warns = rows[-1]
        latest = {"created_at": at, "decision": dec, "picks": json.loads(picks or "[]"),
                  "warnings": json.loads(warns or "[]")}
    return {"judged": bool(rows), "calls": len(rows), "latest": latest,
            "history": [{"created_at": r[0], "decision": r[1]} for r in rows],
            "result_recorded": bool(res), "finish": json.loads(res[0][0]) if res else None,
            "payouts": json.loads(res[0][1]) if res and res[0][1] else None}


def delete_picks(hd: str, jcd: str, rno: int, include_settled: bool = False) -> None:
    execute("DELETE FROM picks WHERE hd=? AND jcd=? AND rno=?" + ("" if include_settled else " AND settled=0"),
            (hd, jcd, rno))


def recent_race_prediction(hd: str, jcd: str, rno: int) -> dict:
    cols = ["deadline", "model", "inputs", "win_prob", "model_win_prob", "odds"]
    rows = query(f"SELECT {', '.join(cols)} FROM predictions WHERE hd=? AND jcd=? AND rno=? ORDER BY id DESC LIMIT 1",
                 (hd, jcd, rno))
    if not rows:
        return {}
    d = dict(zip(cols, rows[0]))
    for k in ("inputs", "win_prob", "model_win_prob", "odds"):
        d[k] = json.loads(d[k] or "null")
    return d
