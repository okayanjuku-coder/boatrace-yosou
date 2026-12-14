"""Webアプリ本体。画面(/)と、Museなどのエージェント向けJSON(/api/...)。"""
from __future__ import annotations

import os
import secrets
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse
import httpx
from fastapi.templating import Jinja2Templates

from . import service, store

ACCESS_KEY = os.environ.get("BOATPRED_ACCESS_KEY", "")

app = FastAPI(title="競艇予想(個人用)", docs_url="/docs")
templates = Jinja2Templates(directory=str(Path(__file__).resolve().parent.parent / "templates"))


def check_key(request: Request) -> None:
    """BOATPRED_ACCESS_KEY を設定した場合、?key= か X-Access-Key が必要。"""
    if not ACCESS_KEY:
        return
    given = request.query_params.get("key") or request.headers.get("x-access-key") or ""
    # Render が自動で作るキーには + / = が入ることがあり、URLに貼ると + が空白になるため戻す
    given = given.strip().replace(" ", "+")
    if not secrets.compare_digest(given.encode(), ACCESS_KEY.strip().encode()):
        raise HTTPException(status_code=401, detail="key が違います")


@app.exception_handler(httpx.HTTPError)
async def upstream_error(request: Request, exc: httpx.HTTPError):
    """公式サイトから取得できなかったときに、原因が分かる形で返す。"""
    status = getattr(getattr(exc, "response", None), "status_code", None)
    return JSONResponse(status_code=502, content={
        "error": "公式サイトからデータを取得できませんでした",
        "upstream_status": status, "detail": f"{type(exc).__name__}: {exc}"[:300]})


@app.exception_handler(Exception)
async def any_error(request: Request, exc: Exception):
    return JSONResponse(status_code=500, content={
        "error": "アプリ内でエラーが起きました", "detail": f"{type(exc).__name__}: {exc}"[:300]})


@app.get("/healthz")
def healthz():
    return {"ok": True}


@app.get("/api/today", dependencies=[Depends(check_key)])
def api_today(window: int = Query(45, ge=5, le=120), max_races: int = Query(6, ge=1, le=10)):
    """これから締切のレースの予想と、今日の予算内のおすすめ買い目。"""
    return service.today(window, max_races)


@app.get("/api/race", dependencies=[Depends(check_key)])
def api_race(jcd: str = Query(..., pattern=r"^\d\d$"), rno: int = Query(..., ge=1, le=12),
             hd: str | None = Query(None, pattern=r"^\d{8}$")):
    """1レースの詳しい予想。jcd=場コード(01〜24), rno=レース番号。"""
    return service.analyze_race(hd or service.today_hd(), jcd, rno)


@app.get("/api/stats", dependencies=[Depends(check_key)])
def api_stats():
    """おすすめを全部買っていた場合の成績(紙上の回収率)。"""
    settled = service.settle_pending()
    return {"newly_settled": settled, **store.stats()}


@app.get("/", response_class=HTMLResponse, dependencies=[Depends(check_key)])
def index(request: Request, window: int = Query(45, ge=5, le=120)):
    data = service.today(window)
    settled = service.settle_pending(limit=3)
    return templates.TemplateResponse(request, "index.html", {
        "data": data, "stats": store.stats(), "key": request.query_params.get("key", ""),
        "window": window, "settled": settled,
    })
