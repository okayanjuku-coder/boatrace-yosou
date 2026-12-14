"""実際の公式ページ(2026-12-14 若松11R / 戸田12R)を縮めた HTML で読み取りを確認する。"""
from pathlib import Path

import pytest

from boatpred.parse import (parse_beforeinfo, parse_index, parse_odds2, parse_odds3f,
                            parse_racelist, parse_result, to_float)

FIX = Path(__file__).parent / "fixtures"


def html(name):
    return (FIX / f"{name}.html").read_text()


def test_index_next_races():
    venues = {v.jcd: v for v in parse_index(html("index"))}
    assert venues["20"].name == "若松"
    assert venues["20"].next_rno == 11 and venues["20"].next_deadline == "19:58"
    assert venues["02"].next_rno is None  # 最終R発売終了


def test_racelist():
    card = parse_racelist(html("racelist"))
    assert card.deadlines[11] == "19:58" and len(card.deadlines) == 12
    assert [e.boat for e in card.entries] == [1, 2, 3, 4, 5, 6]
    e1 = card.entries[0]
    assert (e1.toban, e1.grade, e1.name) == ("3554", "A1", "仲口 博崇")
    assert (e1.nat_win, e1.loc_win, e1.motor_2, e1.avg_st) == (6.25, 5.61, 12.5, 0.18)
    assert card.entries[4].f_count == 1


def test_beforeinfo():
    b = parse_beforeinfo(html("beforeinfo"))
    assert b.available
    assert b.exhibition_time[2] == 6.97
    assert b.start_course == {i: i for i in range(1, 7)}
    assert b.start_st[1] == pytest.approx(0.09)
    assert b.weather["風速"] == "7m"


def test_odds():
    exacta, quinella = parse_odds2(html("odds2tf"))
    assert len(exacta) == 30 and len(quinella) == 15
    assert exacta[(1, 2)] == 2.8 and exacta[(2, 1)] == 4.0
    assert quinella[(1, 3)] == 2.1
    trio = parse_odds3f(html("odds3f"))
    assert len(trio) == 20 and trio[(1, 2, 4)] == 2.6


def test_result():
    r = parse_result(html("raceresult"))
    assert r.order == [4, 5, 3, 6, 2, 1]
    assert r.payouts["2連単"][(4, 5)] == 3850
    assert r.payouts["3連複"][(3, 4, 5)] == 2640


def test_to_float():
    assert to_float(".09") == 0.09 and to_float("F.05") == 0.05 and to_float("-") is None
