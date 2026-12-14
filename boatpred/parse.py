"""公式サイトのHTMLを読み取る。ページの作りが変わったらここを直す。"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

from bs4 import BeautifulSoup, Tag

VENUES = {
    "01": "桐生", "02": "戸田", "03": "江戸川", "04": "平和島", "05": "多摩川",
    "06": "浜名湖", "07": "蒲郡", "08": "常滑", "09": "津", "10": "三国",
    "11": "びわこ", "12": "住之江", "13": "尼崎", "14": "鳴門", "15": "丸亀",
    "16": "児島", "17": "宮島", "18": "徳山", "19": "下関", "20": "若松",
    "21": "芦屋", "22": "福岡", "23": "唐津", "24": "大村",
}


def norm(s: str | None) -> str:
    return unicodedata.normalize("NFKC", s or "").replace("\xa0", " ").strip()


def to_float(s: str | None) -> float | None:
    m = re.search(r"-?(?:\d+\.?\d*|\.\d+)", norm(s))
    return float(m.group()) if m else None


def lines(cell: Tag) -> list[str]:
    return [t for t in (norm(x) for x in cell.get_text("\n").split("\n")) if t]


def soup(html: str) -> BeautifulSoup:
    return BeautifulSoup(html, "lxml")


def table_grid(table: Tag) -> list[list[Tag]]:
    """rowspan/colspan を展開して、行ごとのセル配列にする(tbody のみ)。"""
    grid: list[list[Tag]] = []
    carry: dict[int, tuple[Tag, int]] = {}  # 列 -> (セル, 残り行数)
    for tr in table.select("tbody > tr"):
        row: list[Tag] = []
        cells = tr.find_all(["td", "th"], recursive=False)
        col = 0
        it = iter(cells)
        pending = next(it, None)
        while pending is not None or any(c >= col for c in carry):
            if col in carry:
                cell, left = carry[col]
                row.append(cell)
                if left - 1 > 0:
                    carry[col] = (cell, left - 1)
                else:
                    del carry[col]
                col += 1
                continue
            if pending is None:
                col += 1
                if col > 64:
                    break
                continue
            rs = int(pending.get("rowspan", 1) or 1)
            cs = int(pending.get("colspan", 1) or 1)
            for _ in range(cs):
                row.append(pending)
                if rs > 1:
                    carry[col] = (pending, rs - 1)
                col += 1
            pending = next(it, None)
        grid.append(row)
    return grid


# ---------------------------------------------------------------- 本日の開催
@dataclass
class VenueStatus:
    jcd: str
    name: str
    title: str
    next_rno: int | None
    next_deadline: str | None  # "HH:MM"
    status: str


def parse_index(html: str) -> list[VenueStatus]:
    out: list[VenueStatus] = []
    for tbody in soup(html).select("div.table1 tbody"):
        link = tbody.select_one('a[href*="raceindex?jcd="]')
        if not link:
            continue
        jcd = re.search(r"jcd=(\d\d)", link["href"]).group(1)
        trs = tbody.find_all("tr", recursive=False)
        tds = trs[0].find_all("td", recursive=False)
        status = norm(tds[1].get_text(" ")) if len(tds) > 1 else ""
        next_rno = None
        deadline = None
        m = re.fullmatch(r"(\d+)R", norm(tds[2].get_text()) if len(tds) > 2 else "")
        if m:
            next_rno = int(m.group(1))
        if len(trs) > 1:
            t = norm(trs[1].get_text())
            if re.fullmatch(r"\d{1,2}:\d\d", t):
                deadline = t
        out.append(VenueStatus(jcd, VENUES.get(jcd, jcd), norm(link.get_text()),
                               next_rno, deadline, status))
    return out


# ---------------------------------------------------------------- 出走表
@dataclass
class Entry:
    boat: int
    toban: str
    name: str
    grade: str
    age: int | None
    weight: float | None
    f_count: int
    l_count: int
    avg_st: float | None
    nat_win: float | None
    nat_2: float | None
    nat_3: float | None
    loc_win: float | None
    loc_2: float | None
    loc_3: float | None
    motor_no: str
    motor_2: float | None
    motor_3: float | None
    boat_no: str
    boat_2: float | None
    boat_3: float | None


@dataclass
class RaceCard:
    deadlines: dict[int, str]
    title: str
    entries: list[Entry] = field(default_factory=list)


def _deadlines(s: BeautifulSoup) -> dict[int, str]:
    for tr in s.select("div.table1 tbody tr"):
        tds = tr.find_all("td", recursive=False)
        if tds and "締切予定時刻" in tds[0].get_text():
            return {i + 1: norm(td.get_text()) for i, td in enumerate(tds[1:])
                    if re.fullmatch(r"\d{1,2}:\d\d", norm(td.get_text()))}
    return {}


def parse_racelist(html: str) -> RaceCard:
    s = soup(html)
    title_el = s.select_one(".heading2_titleName")
    card = RaceCard(_deadlines(s), norm(title_el.get_text()) if title_el else "")
    for tbody in s.select("div.table1 tbody.is-fs12"):
        tds = tbody.find("tr").find_all("td", recursive=False)
        if len(tds) < 8:
            continue
        divs = tds[2].find_all("div", recursive=False)
        head = norm(divs[0].get_text(" ")) if divs else ""
        m = re.match(r"(\d{4})\s*/\s*(\S+)", head)
        toban, grade = (m.group(1), m.group(2)) if m else ("", "")
        name = re.sub(r"\s+", " ", norm(divs[1].get_text())) if len(divs) > 1 else ""
        age = weight = None
        for t in lines(tds[2]):
            am = re.search(r"(\d+)歳/([\d.]+)kg", t.replace(" ", ""))
            if am:
                age, weight = int(am.group(1)), float(am.group(2))
        fl = lines(tds[3])
        f_count = int(to_float(fl[0]) or 0) if fl else 0
        l_count = int(to_float(fl[1]) or 0) if len(fl) > 1 else 0
        avg_st = to_float(fl[2]) if len(fl) > 2 else None

        def three(cell):
            v = [to_float(x) for x in lines(cell)] + [None] * 3
            return v[0], v[1], v[2]

        nat = three(tds[4]); loc = three(tds[5])
        mo = lines(tds[6]) + [""] * 3; bo = lines(tds[7]) + [""] * 3
        card.entries.append(Entry(
            boat=int(to_float(tds[0].get_text())), toban=toban, name=name,
            grade=grade, age=age, weight=weight, f_count=f_count, l_count=l_count,
            avg_st=avg_st, nat_win=nat[0], nat_2=nat[1], nat_3=nat[2],
            loc_win=loc[0], loc_2=loc[1], loc_3=loc[2],
            motor_no=mo[0], motor_2=to_float(mo[1]), motor_3=to_float(mo[2]),
            boat_no=bo[0], boat_2=to_float(bo[1]), boat_3=to_float(bo[2]),
        ))
    return card


# ---------------------------------------------------------------- 直前情報
@dataclass
class BeforeInfo:
    exhibition_time: dict[int, float]  # 艇番 -> 展示タイム
    tilt: dict[int, float]
    start_course: dict[int, int]  # 艇番 -> スタート展示の進入コース
    start_st: dict[int, float]  # 艇番 -> スタート展示ST(フライングは負)
    weather: dict[str, str]

    @property
    def available(self) -> bool:
        return len(self.exhibition_time) == 6


def parse_beforeinfo(html: str) -> BeforeInfo:
    s = soup(html)
    ex, tilt = {}, {}
    for tbody in s.select("div.table1 tbody.is-fs12"):
        tds = tbody.find("tr").find_all("td", recursive=False)
        if len(tds) < 6:
            continue
        boat = int(to_float(tds[0].get_text()))
        t = to_float(tds[4].get_text())
        if t:
            ex[boat] = t
        tl = to_float(tds[5].get_text())
        if tl is not None:
            tilt[boat] = tl
    course, st = {}, {}
    for i, div in enumerate(s.select("div.table1_boatImage1")):
        num = div.select_one(".table1_boatImage1Number")
        tm = div.select_one(".table1_boatImage1Time")
        if not num:
            continue
        boat = int(to_float(num.get_text()))
        course[boat] = i + 1
        txt = norm(tm.get_text()) if tm else ""
        v = to_float(txt.replace("F", "").replace("L", ""))
        if v is not None:
            st[boat] = -v if txt.startswith("F") else v
    weather = {}
    for unit in s.select(".weather1_bodyUnitLabel"):
        k = unit.select_one(".weather1_bodyUnitLabelTitle")
        v = unit.select_one(".weather1_bodyUnitLabelData")
        if k:
            weather[norm(k.get_text())] = norm(v.get_text()) if v else ""
    if len(course) != 6:
        course, st = {}, {}
    return BeforeInfo(ex, tilt, course, st, weather)


# ---------------------------------------------------------------- オッズ
def _odds_tables(html: str) -> list[Tag]:
    return [t for t in soup(html).select("div.table1 table") if t.select_one(".oddsPoint")]


def _parse_odds_grid(table: Tag, group: int) -> dict[tuple[int, ...], float]:
    """列を group 個ずつに区切り、各グループ = 1着(または軸)艇。

    group=2: [相手, オッズ]、group=3: [2番目, 3番目, オッズ]
    """
    out: dict[tuple[int, ...], float] = {}
    for row in table_grid(table):
        for g in range(len(row) // group):
            cells = row[g * group:(g + 1) * group]
            odds_cell = cells[-1]
            if "oddsPoint" not in (odds_cell.get("class") or []):
                continue
            val = to_float(odds_cell.get_text())
            others = [to_float(c.get_text()) for c in cells[:-1]]
            if val is None or any(o is None for o in others):
                continue
            out[(g + 1, *[int(o) for o in others])] = val
    return out


def parse_odds2(html: str) -> tuple[dict, dict]:
    """(2連単 {(1着,2着): オッズ}, 2連複 {(小,大): オッズ})"""
    tables = _odds_tables(html)
    exacta = _parse_odds_grid(tables[0], 2) if tables else {}
    quin_raw = _parse_odds_grid(tables[1], 2) if len(tables) > 1 else {}
    quinella = {tuple(sorted(k)): v for k, v in quin_raw.items()}
    return exacta, quinella


def parse_odds3f(html: str) -> dict:
    """3連複 {(a,b,c) 昇順: オッズ}"""
    tables = _odds_tables(html)
    raw = _parse_odds_grid(tables[0], 3) if tables else {}
    return {tuple(sorted(k)): v for k, v in raw.items()}


# ---------------------------------------------------------------- 結果
@dataclass
class RaceResult:
    order: list[int]  # 着順どおりの艇番(完走艇のみ)
    payouts: dict[str, dict[tuple[int, ...], int]]  # 勝式 -> {組番: 払戻(100円あたり)}

    @property
    def finished(self) -> bool:
        return bool(self.payouts)


def parse_result(html: str) -> RaceResult:
    s = soup(html)
    order: list[int] = []
    payouts: dict[str, dict] = {}
    for table in s.select("div.table1 table"):
        th = table.select_one("thead")
        head = re.sub(r"\s+", " ", norm(th.get_text(" "))) if th else ""
        if head.startswith("着 枠"):
            for tr in table.select("tbody tr"):
                tds = tr.find_all("td", recursive=False)
                if len(tds) >= 2 and re.fullmatch(r"\d", norm(tds[0].get_text())):
                    order.append(int(to_float(tds[1].get_text())))
        elif head.startswith("勝式"):
            for row in table_grid(table):
                if len(row) < 3:
                    continue
                kind = norm(row[0].get_text())
                nums = [int(to_float(x.get_text())) for x in row[1].select(".numberSet1_number")]
                yen = norm(row[2].get_text()).replace("¥", "").replace(",", "")
                if nums and yen.isdigit():
                    key = tuple(nums) if kind in ("3連単", "2連単", "単勝") else tuple(sorted(nums))
                    payouts.setdefault(kind, {})[key] = int(yen)
    return RaceResult(order, payouts)
