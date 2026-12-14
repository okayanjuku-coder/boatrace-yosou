import pytest

from boatpred.model import blend, market_probs, plackett_luce, score_boats
from boatpred.parse import parse_beforeinfo, parse_odds2, parse_odds3f, parse_racelist
from boatpred.strategy import MIN_EV, evaluate, pick, plan_day
from tests.test_parse import html


def probs():
    card = parse_racelist(html("racelist"))
    return plackett_luce(score_boats(card.entries, parse_beforeinfo(html("beforeinfo"))))


def test_probabilities_sum_to_one():
    p = probs()
    assert sum(p.win.values()) == pytest.approx(1)
    assert sum(p.trifecta.values()) == pytest.approx(1)
    assert sum(p.exacta().values()) == pytest.approx(1)
    assert sum(p.quinella().values()) == pytest.approx(1)
    assert sum(p.trio().values()) == pytest.approx(1)
    assert max(p.win, key=p.win.get) == 1  # 1コースが最有力


def test_market_and_blend():
    m = market_probs({(1, 2): 2.0, (2, 1): 2.0})
    assert m == {(1, 2): 0.5, (2, 1): 0.5}
    assert blend({(1, 2): 1.0}, m, 0.5)[(1, 2)] == 0.75


def test_picks_meet_rules():
    ex, q = parse_odds2(html("odds2tf"))
    bets = evaluate(probs(), {"exacta": ex, "quinella": q, "trio": parse_odds3f(html("odds3f"))})
    assert len(bets) == 65
    for b in pick(bets):
        assert b.ev >= MIN_EV and b.prob >= 0.05


def test_plan_day_respects_budget():
    pk = [{"stake": 100}] * 3
    races = [{"picks": pk, "rating": r} for r in (0.3, 0.2, 0.1, 0.05)]
    plan_day(races, spent_today=500)
    assert [r["decision"] for r in races] == ["買う", "予算オーバーで見送り", "予算オーバーで見送り", "予算オーバーで見送り"]
    races = [{"picks": [], "rating": 0}]
    assert plan_day(races)[0]["decision"] == "見送り"
