@echo off
chcp 65001 >nul
cd /d %~dp0
where ngrok >nul 2>nul
if errorlevel 1 (
  echo ngrok をインストールします...
  winget install --id ngrok.ngrok -e --accept-source-agreements
  echo インストールが終わったら、この画面を閉じて ngrok.bat をもう一度ダブルクリックしてください。
  pause
  exit /b 0
)
ngrok config check >nul 2>nul
if errorlevel 1 (
  echo https://dashboard.ngrok.com/get-started/your-authtoken に表示される Authtoken を貼り付けて Enter を押してください。
  set /p TOKEN=Authtoken: 
  call ngrok config add-authtoken %%TOKEN%%
)
set /p KEY=<key.txt
echo.
echo ===============================================
echo  下に出る Forwarding の https://〜.ngrok-free.app が外から入れるURLです(毎回同じ)。
echo  Muse には次のURLを開くよう頼んでください:
echo    https://(そのURL)/api/today?key=%KEY%
echo  止めるときはこの画面を閉じます。
echo ===============================================
echo.
ngrok http 8000
pause
