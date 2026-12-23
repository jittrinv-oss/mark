@echo off
chcp 65001 >nul
cd /d "%~dp0"
rem ใช้:  2_RUN.bat          = หน้าจอปกติ (mark_ui_sharp - ครบทุกส่วน)
rem       2_RUN.bat full     = เต็มจอ
rem       2_RUN.bat plus     = หน้าจอแบบเดิม (mark_ui_plus)
rem       2_RUN.bat kiosk    = kiosk + จัดภาพก่อนตรวจ
rem       2_RUN.bat web      = ใช้ผ่านเว็บ http://<IP เครื่องนี้>:8080
set "VPY=%~dp0.venv\Scripts\python.exe"
if not exist "%VPY%" set "VPY=python"
set "APP=mark_ui_sharp.py" & set "ARG="
if /i "%~1"=="full"  set "ARG=--fullscreen"
if /i "%~1"=="plus"  set "APP=mark_ui_plus.py"
if /i "%~1"=="kiosk" ( set "APP=mark_ui_kiosk.py" & set "ARG=--fullscreen" )
if /i "%~1"=="web"   ( set "APP=web_sharp.py" & set "ARG=8080" )
"%VPY%" %APP% %ARG%
if errorlevel 1 ( echo. & echo [!] โปรแกรมปิดพร้อม error - ส่งภาพหน้าจอนี้ให้ผู้ดูแล & pause )
