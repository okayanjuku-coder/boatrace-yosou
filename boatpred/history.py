"""公式の過去データ(番組表 B ファイル・競走成績 K ファイル)の読み取り。

配布元: https://www1.mbrace.or.jp/od2/B/ と /od2/K/ (LZH 圧縮の固定長テキスト、Shift_JIS)
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field


def _norm(line: str) -> str:
    return unicodedata.normalize("NFKC", line).rstrip()


def read_lzh(path: str) -> str:
    import lhafile
    f = lhafile.Lhafile(path)
    return "".join(f.read(n).decode("cp932", errors="replace") for n in f.namelist())


@dataclass
class ProgramBoat:
    boat: int
    toban: str
    age: int
    weight: int
    grade: str
    nat_win: float
    nat_2: float
    loc_win: float
    loc_2: float
    motor_no: int
    motor_2: float
    boat_no: int
    boat_2: float


@dataclass
class ProgramRace:
    jcd: str
    rno: int
    deadline: str
    boats: list[ProgramBoat] = field(default_factory=list)


R = r"(\d{1,3}\.\d{2})"
B_ROW = re.compile(
    r"^([1-6]) (\d{4})(.+?)(\d{2})(\S{2})(\d{2})([AB][12]) *" + R + " *" + R + " *" + R + " *" + R
    + r" *(\d{1,2}) *" + R + r" *(\d{1,3}) *" + R)


def parse_b(text: str) -> list[ProgramRace]:
    races: list[ProgramRace] = []
    jcd = None
    cur = None
    for raw in text.splitlines():
        line = _norm(raw)
        m = re.match(r"^(\d{2})BBGN", line)
        if m:
            jcd = m.group(1)
            continue
        m = re.match(r"^\s*(\d{1,2})R .*?締切予定(\d{1,2}:\d{2})", line)
        if m and jcd:
            cur = ProgramRace(jcd, int(m.group(1)), m.group(2))
            races.append(cur)
            continue
        m = B_ROW.match(line)
        if m and cur is not None:
            g = m.groups()
            cur.boats.append(ProgramBoat(
                boat=int(g[0]), toban=g[1], age=int(g[3]), weight=int(g[5]), grade=g[6],
                nat_win=float(g[7]), nat_2=float(g[8]), loc_win=float(g[9]), loc_2=float(g[10]),
                motor_no=int(g[11]), motor_2=float(g[12]), boat_no=int(g[13]), boat_2=float(g[14])))
    return [r for r in races if len(r.boats) == 6]


@dataclass
class ResultBoat:
    boat: int
    place: int | None  # 1〜6。失格・欠場などは None
    exhibition: float | None
    course: int | None


@dataclass
class ResultRace:
    jcd: str
    rno: int
    wind: int | None
    wave: int | None
    boats: list[ResultBoat] = field(default_factory=list)
    payouts: dict[str, dict[tuple[int, ...], int]] = field(default_factory=dict)


K_ROW = re.compile(r"^\s+(\S{1,2})\s+([1-6])\s+(\d{4})\s+(.+?)\s+(\d+)\s+(\d+)\s+([\d.]+|\s)\s+([1-6])?\s")
PAY = re.compile(r"^\s+(単勝|2連単|2連複|3連単|3連複)\s+([\d-]+)\s+(\d+)")


def parse_k(text: str) -> list[ResultRace]:
    races: list[ResultRace] = []
    jcd = None
    cur = None
    in_detail = False
    for raw in text.splitlines():
        line = _norm(raw)
        m = re.match(r"^(\d{2})KBGN", line)
        if m:
            jcd, cur, in_detail = m.group(1), None, False
            continue
        m = re.match(r"^\s+(\d{1,2})R\s+.*?H\d+m", line)
        if m and jcd:
            wind = re.search(r"風\s+\S+\s+(\d+)m", line)
            wave = re.search(r"波\s+(\d+)cm", line)
            cur = ResultRace(jcd, int(m.group(1)), int(wind.group(1)) if wind else None,
                             int(wave.group(1)) if wave else None)
            races.append(cur)
            in_detail = True
            continue
        if cur is None or not in_detail:
            continue
        m = re.match(r"^\s+(\S{2})\s+([1-6])\s+(\d{4})\s", line)
        if m:
            parts = line.split()
            place = int(parts[0]) if parts[0].isdigit() else None
            # 選手名の後ろ: モーター ボート 展示 進入 ST タイム
            tail = re.search(r"\s(\d+)\s+(\d+)\s+(\d\.\d\d)\s+([1-6])\s", line + " ")
            ex = float(tail.group(3)) if tail else None
            course = int(tail.group(4)) if tail else None
            cur.boats.append(ResultBoat(int(m.group(2)), place, ex, course))
            continue
        m = PAY.match(line)
        if m:
            kind, combo, yen = m.groups()
            nums = tuple(int(x) for x in combo.split("-"))
            if kind in ("2連複", "3連複"):
                nums = tuple(sorted(nums))
            cur.payouts.setdefault(kind, {})[nums] = int(yen)
    return [r for r in races if len(r.boats) == 6]
