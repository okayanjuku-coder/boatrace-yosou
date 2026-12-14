@echo off
chcp 65001 >nul
cd /d %~dp0
where cloudflared >nul 2>nul
if errorlevel 1 (
  echo cloudflared をインストールします...
  winget install --id Cloudflare.cloudflared -e --accept-source-agreements
  echo インストールが終わったら、この画面を閉じて tunnel.bat をもう一度ダブルクリックしてください。
  pause
  exit /b 0
)
set /p KEY=<key.txt
echo.
echo ===============================================
echo  下に出る https://〜.trycloudflare.com のURLの後ろに
echo    /api/today?key=%KEY%
echo  を付けたものを Muse やスマホで開いてください。
echo  URLは起動するたびに変わります。止めるときはこの画面を閉じます。
echo ===============================================
echo.
cloudflared tunnel --url http://127.0.0.1:8000
pause
