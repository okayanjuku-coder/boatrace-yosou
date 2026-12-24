"""Webアプリ本体。画面(/)と、Museなどのエージェント向けJSON(/api/...)。"""
from __future__ import annotations

import os
import secrets
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, Response
from pydantic import BaseModel
import httpx
from fastapi.templating import Jinja2Templates

from . import service, store

ACCESS_KEY = os.environ.get("BOATPRED_ACCESS_KEY", "")

app = FastAPI(title="競艇予想(個人用)", docs_url="/docs")
# 公式サイトのページ上で動くブックマークレットから呼べるようにする
app.add_middleware(CORSMiddleware, allow_origins=["https://www.boatrace.jp", "https://boatrace.jp"],
                   allow_methods=["GET", "POST"], allow_headers=["content-type", "x-access-key"])
STATIC = Path(__file__).resolve().parent.parent / "static"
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


# ---------------------------------------------------------------- ブラウザ経由
# 公式サイトはサーバーからの直接取得を拒否するため、利用者のブラウザ(Museのブラウザなど)で
# 公式ページを開き、そのページの内容をここに送って計算する。

class PlanIn(BaseModel):
    index_html: str
    window: int = 45
    max_races: int = 6


class RacePages(BaseModel):
    jcd: str
    rno: int
    racelist: str
    beforeinfo: str
    odds2tf: str
    odds3f: str


class AnalyzeIn(BaseModel):
    hd: str
    races: list[RacePages]


class ResultPage(BaseModel):
    hd: str
    jcd: str
    rno: int
    raceresult: str


class SettleIn(BaseModel):
    results: list[ResultPage]


@app.post("/api/plan", dependencies=[Depends(check_key)])
def api_plan(body: PlanIn):
    """本日のレース一覧のHTMLから、予想するレースと、結果を確認するレースを返す。"""
    return {"hd": service.today_hd(),
            "races": service.upcoming(min(max(body.window, 5), 120), min(max(body.max_races, 1), 10),
                                      index_html=body.index_html),
            "pending_results": service.pending_results()}


@app.post("/api/analyze", dependencies=[Depends(check_key)])
def api_analyze(body: AnalyzeIn):
    """レースごとのページ(出走表・直前情報・オッズ)のHTMLから予想する。"""
    return service.today_from_html(body.hd, [r.model_dump() for r in body.races])


@app.post("/api/settle", dependencies=[Depends(check_key)])
def api_settle(body: SettleIn):
    """結果ページのHTMLで記録を確定し、成績を返す。"""
    n = service.settle_from_html([r.model_dump() for r in body.results])
    return {"newly_settled": n, **store.stats()}


@app.get("/bm.js")
def bookmarklet_js():
    return Response((STATIC / "bm.js").read_text(encoding="utf-8"),
                    media_type="application/javascript; charset=utf-8",
                    headers={"Cache-Control": "no-cache"})


@app.get("/setup", response_class=HTMLResponse)
def setup(request: Request):
    """ブックマークレットの登録ページ。"""
    base = str(request.base_url).rstrip("/").replace("http://", "https://")
    return templates.TemplateResponse(request, "setup.html", {"base": base})


# ---------------------------------------------------------------- 数字をURLで渡す(Muse向け)
from . import manual  # noqa: E402


def _manual(request: Request, fn):
    q = dict(request.query_params)
    try:
        if fn == "run":
            return manual.run(q, service.today_hd(), service.now_jst().isoformat())
        if fn == "status":
            return manual.status(q)
        if fn == "cancel":
            return manual.cancel(q, service.now_jst().isoformat())
        return manual.settle(q)
    except manual.InputError as e:
        return {"error": str(e), "help": "/muse に使い方があります"}


@app.get("/api/m", dependencies=[Depends(check_key)])
def api_manual(request: Request):
    """公式ページで読んだ数字から予想する(JSON)。使い方は /muse。"""
    return _manual(request, "run")


@app.get("/m", response_class=HTMLResponse, dependencies=[Depends(check_key)])
def page_manual(request: Request):
    """/api/m と同じ内容を、読みやすい画面で返す。"""
    return templates.TemplateResponse(request, "manual.html", {"r": _manual(request, "run")})


@app.get("/api/m/status", dependencies=[Depends(check_key)])
def api_manual_status(request: Request):
    """そのレースを判定済みか・結果を記録済みか。例: ?hd=20261216&jcd=14&rno=4"""
    return _manual(request, "status")


@app.get("/api/m/cancel", dependencies=[Depends(check_key)])
def api_manual_cancel(request: Request):
    """「買う」判定のあと取りこぼしたレースの買い目と予算を取り消す。例: ?hd=20261218&jcd=13&rno=2&reason=取りこぼし"""
    return _manual(request, "cancel")


@app.get("/api/m/result", dependencies=[Depends(check_key)])
def api_manual_result(request: Request):
    """結果の払戻金を記録する。例: ?hd=20261215&jcd=24&rno=12&t2=1-2:450&f2=1=2:300&f3=1=2=3:800"""
    return _manual(request, "settle")


@app.get("/muse", response_class=HTMLResponse)
def muse_help(request: Request):
    """Muse などのエージェントに渡す手順。"""
    base = str(request.base_url).rstrip("/").replace("http://", "https://")
    return templates.TemplateResponse(request, "muse.html", {
        "base": base, "version": manual.PROTOCOL_VERSION, "ev_min": manual.EV_MIN,
        "model_ev_min": manual.MODEL_EV_MIN,
        "upset_th": f"{int(manual.UPSET_TH * 100)}%", "edge": f"{int(manual.WIN_EDGE_MIN * 100)}ポイント"})


# ---------------------------------------------------------------- 答え合わせ
from . import stats  # noqa: E402


@app.get("/api/report", dependencies=[Depends(check_key)])
def api_report(since: str = Query("", pattern=r"^(\d{8})?$")):
    """記録した予想と結果の答え合わせ。since=YYYYMMDD でその日以降だけ。"""
    return stats.report(since)


@app.get("/stats", response_class=HTMLResponse, dependencies=[Depends(check_key)])
def page_report(request: Request, since: str = Query("", pattern=r"^(\d{8})?$")):
    return templates.TemplateResponse(request, "stats.html", {"s": stats.report(since)})


@app.get("/api/log", dependencies=[Depends(check_key)])
def api_log(limit: int = Query(50, ge=1, le=500)):
    """記録した予想(新しい順)。入力値・確率・判定・警告を見直すため。"""
    return {"predictions": store.recent_predictions(limit)}
