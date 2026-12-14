"""ボートレース公式サイトからの取得。

サイトポリシーで「大量のアクセス」が禁止されているため、
- リクエストの間隔を最低 MIN_INTERVAL 秒あける
- 同じURLは TTL の間キャッシュして再取得しない
- 取得するのは必要なページだけ
という作りにしている。個人利用の範囲で使うこと。
"""
from __future__ import annotations

import os
import threading
import time

import httpx

BASE = "https://www.boatrace.jp/owpc/pc/race"
MIN_INTERVAL = float(os.environ.get("BOATPRED_MIN_INTERVAL", "1.0"))
USER_AGENT = os.environ.get(
    "BOATPRED_USER_AGENT", "Mozilla/5.0 (personal use; boatrace-yosou)"
)

_lock = threading.Lock()
_last_request = 0.0
_cache: dict[str, tuple[float, str]] = {}


def _throttle() -> None:
    global _last_request
    wait = _last_request + MIN_INTERVAL - time.monotonic()
    if wait > 0:
        time.sleep(wait)
    _last_request = time.monotonic()


def get(page: str, ttl: float, **params) -> str:
    """BASE/page を取得する。ttl 秒以内に取得済みならキャッシュを返す。"""
    query = "&".join(f"{k}={v}" for k, v in sorted(params.items()))
    url = f"{BASE}/{page}?{query}"
    now = time.monotonic()
    hit = _cache.get(url)
    if hit and now - hit[0] < ttl:
        return hit[1]
    with _lock:
        hit = _cache.get(url)
        if hit and time.monotonic() - hit[0] < ttl:
            return hit[1]
        _throttle()
        resp = httpx.get(url, headers={"User-Agent": USER_AGENT}, timeout=20)
        resp.raise_for_status()
        text = resp.text
        _cache[url] = (time.monotonic(), text)
        if len(_cache) > 500:
            oldest = sorted(_cache.items(), key=lambda kv: kv[1][0])[:100]
            for k, _ in oldest:
                _cache.pop(k, None)
        return text


# ページごとのキャッシュ時間(秒)
TTL_INDEX = 120
TTL_RACELIST = 1800
TTL_BEFOREINFO = 120
TTL_ODDS = 60
TTL_RESULT = 3600


def index(hd: str) -> str:
    return get("index", TTL_INDEX, hd=hd)


def racelist(jcd: str, rno: int, hd: str) -> str:
    return get("racelist", TTL_RACELIST, rno=rno, jcd=jcd, hd=hd)


def beforeinfo(jcd: str, rno: int, hd: str) -> str:
    return get("beforeinfo", TTL_BEFOREINFO, rno=rno, jcd=jcd, hd=hd)


def odds2(jcd: str, rno: int, hd: str) -> str:
    return get("odds2tf", TTL_ODDS, rno=rno, jcd=jcd, hd=hd)


def odds3f(jcd: str, rno: int, hd: str) -> str:
    return get("odds3f", TTL_ODDS, rno=rno, jcd=jcd, hd=hd)


def raceresult(jcd: str, rno: int, hd: str) -> str:
    return get("raceresult", TTL_RESULT, rno=rno, jcd=jcd, hd=hd)
