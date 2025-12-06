"""
FastAPI 서버 실행 스크립트
"""
import uvicorn
from app.config import settings


if __name__ == "__main__":
    uvicorn.run(
        "app.main:app",
        host=settings.host,
        port=settings.port,
        reload=False,  # WatchFiles 무한 루프 방지
        log_level="info"
    )



