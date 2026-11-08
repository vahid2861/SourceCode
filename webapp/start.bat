@echo off
chcp 65001 >nul
title Ganjineh launcher
cd /d "%~dp0"

set PY=python

echo.
echo  ===== راه‌اندازی «گنجینه» =====
echo  بک‌اند:  http://127.0.0.1:8000
echo  فرانت:   http://localhost:3000
echo.

REM بک‌اند
start "Ganjineh Backend" cmd /k "cd /d %~dp0backend && "%PY%" manage.py runserver 127.0.0.1:8000 --noreload"

REM فرانت
start "Ganjineh Frontend" cmd /k "cd /d %~dp0frontend-glass && "%PY%" -m http.server 3000"

REM باز کردن مرورگر
timeout /t 4 >nul
start "" http://localhost:3000

echo  مرورگر باز شد. برای خاموش‌کردن، دو پنجره‌ی Backend و Frontend را ببند.
echo.
