@echo off
chcp 65001 >nul
cd /d %~dp0
where py >nul 2>nul
if errorlevel 1 (
  echo Python が見つかりません。https://www.python.org/downloads/ からインストールしてから、もう一度ダブルクリックしてください。
  pause
  exit /b 1
)
if not exist .venv (
  echo 初回の準備をしています(1〜2分)...
  py -3 -m venv .venv
)
.venv\Scripts\python -m pip install -q --disable-pip-version-check -r requirements.txt
if not exist key.txt (
  .venv\Scripts\python -c "import secrets;print(secrets.token_urlsafe(12))" > key.txt
)
set /p BOATPRED_ACCESS_KEY=<key.txt
echo.
echo ===============================================
echo  このPCで開く:  http://localhost:8000/?key=%BOATPRED_ACCESS_KEY%
echo  止めるときは この画面を閉じてください
echo ===============================================
echo.
start "" "http://localhost:8000/?key=%BOATPRED_ACCESS_KEY%"
.venv\Scripts\python -m uvicorn boatpred.main:app --host 127.0.0.1 --port 8000
pause
