"""
서버 시작 - 딥페이크 탐지 백엔드
"""
import sys
import os

# UTF-8 출력 설정
if sys.platform == 'win32':
    os.system('chcp 65001 > nul 2>&1')

print("\n" + "="*80)
print("딥페이크 탐지 서버 시작")
print("="*80 + "\n")

try:
    print("1. FastAPI app 로딩...")
    from app.main import app
    print("   ✅ FastAPI app 로드 성공\n")
    
    print("2. uvicorn 시작 준비...")
    import uvicorn
    print("   ✅ uvicorn import 성공\n")
    
    print("3. 서버를 시작합니다...")
    print("   - 주소: http://localhost:8000")
    print("   - API 문서: http://localhost:8000/docs")
    print("   - Health Check: http://localhost:8000/health")
    print("   - Ctrl+C로 종료할 수 있습니다.\n")
    print("="*80 + "\n")
    
    # 서버 시작
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        log_level="info"
    )
    
except KeyboardInterrupt:
    print("\n\n서버가 사용자에 의해 중지되었습니다.")
    sys.exit(0)
except Exception as e:
    print(f"\n❌ 서버 시작 실패!")
    print(f"에러: {e}")
    import traceback
    print("\n상세 에러:")
    traceback.print_exc()
    sys.exit(1)

