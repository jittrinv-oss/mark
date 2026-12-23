@echo off
chcp 65001 >nul
setlocal
rem ทดสอบระบบทั้งชุด (สำหรับผู้ดูแล — รันในโฟลเดอร์ชุดติดตั้ง ไม่ได้คัดลอกไป C:\MarkInspect)
rem   run_tests.bat          = selftest + unit test ทั้งหมด (ไม่พบภาพตัวอย่างใน samples\fixtures = ล้ม ไม่ใช่ข้ามเงียบ ๆ)
rem   run_tests.bat quick    = test ที่ไม่ต้องใช้ภาพตัวอย่าง (test ที่ใช้ภาพจริงจะถูกข้าม)
cd /d "%~dp0"
if not exist "app\tests\__init__.py" (
  echo [X] ไม่พบ app\tests - รันไฟล์นี้จากโฟลเดอร์ชุดติดตั้ง
  exit /b 1
)

set "VPY="
if exist "C:\MarkInspect\.venv\Scripts\python.exe" set "VPY=C:\MarkInspect\.venv\Scripts\python.exe"
if not defined VPY set "VPY=python"

set "PYTHONIOENCODING=utf-8"
set "MARKINSPECT_REQUIRE_FIXTURES=1"
if /i "%~1"=="quick" set "MARKINSPECT_REQUIRE_FIXTURES="

pushd "%~dp0app"
echo ==== 1/2 selftest ====
"%VPY%" -B selftest_update.py
set ST=%errorlevel%
echo.
echo ==== 2/2 unit tests (ประมาณ 3-5 นาที) ====
"%VPY%" -B -m unittest discover -s tests -t . -v
set UT=%errorlevel%
popd

echo.
if "%ST%%UT%"=="00" (
  echo [OK] ผ่านทั้งหมด
  exit /b 0
)
echo [X] มีรายการไม่ผ่าน: selftest=%ST% unittest=%UT%  - ดูบรรทัด FAIL / ERROR / [ไม่ผ่าน] ด้านบน
exit /b 1
