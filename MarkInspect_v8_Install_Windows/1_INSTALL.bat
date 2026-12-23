@echo off
chcp 65001 >nul
setlocal EnableDelayedExpansion
title ติดตั้งครั้งแรก - ระบบตรวจมาร์คกระจก AATH v8
cd /d "%~dp0"
set "DEST=C:\MarkInspect"
echo ==============================================================
echo   ติดตั้งครั้งแรก  ระบบตรวจมาร์คกระจก AATH  v8  (15/12/2026)
echo   ตำแหน่งติดตั้ง: %DEST%
echo ==============================================================
if not exist "app\mark_ui_sharp.py" (
  echo [X] ไม่พบโฟลเดอร์ app - ต้องแตกไฟล์ zip ก่อน ห้ามรันจากในไฟล์ zip
  pause & exit /b 1
)

rem ---------- 1) Python
set "PY="
py -3 --version >nul 2>nul && set "PY=py -3"
if not defined PY ( python --version >nul 2>nul && set "PY=python" )
if not defined PY (
  echo [1/6] ไม่พบ Python - กำลังติดตั้ง Python 3.12 ด้วย winget ...
  winget install -e --id Python.Python.3.12 --scope user --accept-package-agreements --accept-source-agreements
  if errorlevel 1 (
    echo.
    echo [X] ติดตั้งอัตโนมัติไม่ได้ - ดาวน์โหลดเองที่ https://www.python.org/downloads/windows/
    echo     ตอนติดตั้ง ติ๊ก "Add python.exe to PATH"  แล้วรันไฟล์นี้ใหม่
    start https://www.python.org/downloads/windows/
    pause & exit /b 1
  )
  set "PY=%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
  if not exist "!PY!" set "PY=py -3"
)
for /f "delims=" %%v in ('!PY! --version 2^>^&1') do echo [1/6] พบ %%v

rem ---------- 2) คัดลอกโปรแกรม (สำรองไฟล์เดิมถ้ามี)
if exist "%DEST%\mark_ui.py" (
  for /f %%i in ('powershell -NoProfile -Command "Get-Date -Format yyyyMMdd_HHmmss"') do set TS=%%i
  mkdir "%DEST%\backup_!TS!" 2>nul
  copy /y "%DEST%\*.py" "%DEST%\backup_!TS!\" >nul
  echo [2/6] พบโปรแกรมเดิม - สำรองไว้ที่ %DEST%\backup_!TS!  ^(settings/config/results ไม่ถูกแตะ^)
) else (
  echo [2/6] สร้างโฟลเดอร์ %DEST%
)
mkdir "%DEST%" 2>nul
copy /y app\*.py "%DEST%\" >nul
rem config: คัดลอกเฉพาะเครื่องใหม่ (ค่าที่ปรับไว้หน้างานไม่ถูกทับ)
if not exist "%DEST%\sharp_config.json" copy /y app\sharp_config.json "%DEST%\" >nul
rem unit test ไม่ใช่ส่วนของโปรแกรมแล้ว (อยู่ใน app\tests ของชุดติดตั้ง) -> ลบ test_*.py เก่าที่เคยคัดลอกมา
rem รวม test_polarity.py ที่เปลี่ยนชื่อเป็น polarity.py แล้ว (ไฟล์เดิมทั้งหมดถูกสำรองไว้ใน backup_ ด้านบน)
if exist "%DEST%\polarity.py" del /q "%DEST%\test_*.py" 2>nul
copy /y requirements.txt "%DEST%\" >nul
copy /y 2_RUN.bat "%DEST%\" >nul
copy /y README_INSTALL.txt "%DEST%\" >nul

rem ---------- 3) venv
echo [3/6] สร้าง Python environment (.venv) ...
if not exist "%DEST%\.venv\Scripts\python.exe" (
  !PY! -m venv "%DEST%\.venv"
  if errorlevel 1 ( echo [X] สร้าง venv ไม่ได้ & pause & exit /b 1 )
)
set "VPY=%DEST%\.venv\Scripts\python.exe"

rem ---------- 4) ไลบรารี
echo [4/6] ติดตั้งไลบรารี (ต้องต่ออินเทอร์เน็ต ใช้เวลา 1-3 นาที) ...
"%VPY%" -m pip install --upgrade pip >nul
"%VPY%" -m pip install -r "%DEST%\requirements.txt"
if errorlevel 1 (
  echo [!] ติดตั้งไลบรารีไม่สำเร็จ - ถ้าใช้ Proxy บริษัท ลอง:
  echo     "%VPY%" -m pip install --proxy http://proxy:port -r "%DEST%\requirements.txt"
  pause & exit /b 1
)

rem ---------- 5) ตรวจระบบ
echo [5/6] ตรวจระบบ ...
pushd "%DEST%"
"%VPY%" selftest_update.py
set ST=!errorlevel!
popd

rem ---------- 6) Shortcut บน Desktop
echo [6/6] สร้าง Shortcut บน Desktop ...
powershell -NoProfile -Command ^
 "$d=[Environment]::GetFolderPath('Desktop'); $w=New-Object -ComObject WScript.Shell;" ^
 "$s=$w.CreateShortcut(\"$d\ตรวจมาร์คกระจก.lnk\"); $s.TargetPath='%DEST%\2_RUN.bat'; $s.WorkingDirectory='%DEST%'; $s.IconLocation='%SystemRoot%\System32\imageres.dll,109'; $s.Save();" ^
 "$s=$w.CreateShortcut(\"$d\ตรวจมาร์คกระจก (เต็มจอ).lnk\"); $s.TargetPath='%DEST%\2_RUN.bat'; $s.Arguments='full'; $s.WorkingDirectory='%DEST%'; $s.IconLocation='%SystemRoot%\System32\imageres.dll,109'; $s.Save()"

echo.
if "!ST!"=="0" (
  echo ==============================================================
  echo   [OK] ติดตั้งเสร็จ - ดับเบิลคลิก "ตรวจมาร์คกระจก" บน Desktop
  echo ==============================================================
) else (
  echo [!] ติดตั้งแล้วแต่ selftest มีรายการไม่ผ่าน - ดูบรรทัด [ไม่ผ่าน] ด้านบน
)
pause
