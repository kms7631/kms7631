@echo off
chcp 65001 >nul
title 음성 딥페이크 탐지 시스템

echo ╔════════════════════════════════════════════╗
echo ║    🎤 음성 딥페이크 탐지 시스템           ║
echo ╚════════════════════════════════════════════╝
echo.

REM Node.js PATH 추가
set "PATH=C:\Program Files\nodejs;%PATH%"

echo [1/6] 실행 중인 서버 종료...
taskkill /F /IM node.exe >nul 2>&1
taskkill /F /IM python.exe >nul 2>&1
timeout /t 2 /nobreak >nul
echo    ✅ 완료
echo.

echo [2/6] 캐시 삭제...
if exist "frontend\.next" (
    rmdir /s /q "frontend\.next" 2>nul
    echo    ✅ .next 캐시 삭제됨
) else (
    echo    ℹ️  캐시 없음
)
echo.

echo [3/6] 백엔드 가상환경 확인...
if exist "backend\venv\Scripts\python.exe" (
    echo    ✅ 가상환경 존재
) else (
    echo    ❌ 가상환경이 없습니다!
    echo.
    echo    먼저 가상환경을 생성하세요:
    echo    1. backend 폴더로 이동
    echo    2. python -m venv venv
    echo    3. venv\Scripts\activate
    echo    4. pip install -r requirements.txt
    echo.
    pause
    exit /b 1
)
echo.

echo [4/6] 프론트엔드 node_modules 확인...
if exist "frontend\node_modules" (
    echo    ✅ node_modules 존재
) else (
    echo    ❌ node_modules가 없습니다!
    echo.
    echo    먼저 의존성을 설치하세요:
    echo    1. frontend 폴더로 이동
    echo    2. npm install
    echo.
    pause
    exit /b 1
)
echo.

echo [5/6] 백엔드 서버 시작...
start "Backend Server" cmd /k "cd /d %~dp0backend && call venv\Scripts\activate.bat && python run.py"
echo    📡 백엔드 시작됨 (포트 8000)
timeout /t 8 /nobreak >nul
echo.

echo [6/6] 프론트엔드 서버 시작...
start "Frontend Server" cmd /k "cd /d %~dp0frontend && set PATH=C:\Program Files\nodejs;%%PATH%% && npm run dev"
echo    🎨 프론트엔드 시작됨 (포트 3000)
timeout /t 10 /nobreak >nul
echo.

echo ╔════════════════════════════════════════════╗
echo ║        ✅ 시스템 시작 완료!               ║
echo ╚════════════════════════════════════════════╝
echo.
echo 📊 웹 브라우저에서 http://localhost:3000 을 여세요
echo.
echo ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
echo 💡 사용 방법:
echo    1. WAV 또는 FLAC 파일 선택
echo    2. 분석 시작 버튼 클릭
echo    3. 결과 확인
echo ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
echo.

REM 브라우저 자동 열기
timeout /t 3 /nobreak >nul
start http://localhost:3000

echo 🌐 브라우저가 열렸습니다!
echo.
echo 📝 서버 종료 방법: Backend/Frontend 창을 닫거나 Ctrl+C
echo.

pause

