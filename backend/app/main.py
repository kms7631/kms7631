import logging
from contextlib import asynccontextmanager
from pathlib import Path
import tempfile
import os

from fastapi import FastAPI, File, UploadFile, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.config import settings
from app.schemas import AnalysisResult, ErrorResponse
from app.model import model_loader
from app.analyzer import audio_analyzer

# 로깅 설정
logging.basicConfig(
    level=logging.DEBUG,  # 디버깅을 위해 DEBUG 레벨 사용
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """애플리케이션 라이프사이클 관리"""
    # 시작 시
    logger.info("Starting application...")
    
    # 모델 디렉토리 생성
    settings.model_dir.mkdir(exist_ok=True)
    
    # 모델 로드
    try:
        model_loader.load_all_models(
            settings.la_model_path,
            settings.df_model_path
        )
        logger.info("Models loaded successfully")
    except Exception as e:
        logger.error(f"Failed to load models: {e}")
        logger.warning("Continuing with uninitialized models")
    
    yield
    
    # 종료 시
    logger.info("Shutting down application...")


app = FastAPI(
    title=settings.app_name,
    version=settings.version,
    lifespan=lifespan
)

# CORS 미들웨어 설정
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health_check():
    """헬스 체크 엔드포인트"""
    return {
        "status": "healthy",
        "models_loaded": model_loader.is_ready
    }


@app.post(
    "/api/analyze",
    response_model=AnalysisResult,
    responses={
        400: {"model": ErrorResponse},
        413: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
    }
)
async def analyze_audio(file: UploadFile = File(...)) -> AnalysisResult:
    """
    음성 파일 딥페이크 분석
    
    Args:
        file: 업로드된 WAV/FLAC 파일 (16kHz 권장)
    
    Returns:
        분석 결과 (verdict, score, segments 등)
    
    Raises:
        HTTPException: 파일 검증 실패 또는 분석 오류
    """
    
    # 파일 확장자 검증
    if not file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="파일명이 없습니다."
        )
    
    file_extension = Path(file.filename).suffix.lower()
    if file_extension not in settings.allowed_extensions:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"지원하지 않는 파일 형식입니다. WAV 또는 FLAC 파일만 업로드 가능합니다."
        )
    
    # 파일 크기 검증
    content = await file.read()
    file_size = len(content)
    
    if file_size > settings.max_upload_size:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"파일 크기가 너무 큽니다. 최대 {settings.max_upload_size // (1024*1024)}MB까지 업로드 가능합니다."
        )
    
    if file_size == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="빈 파일입니다."
        )
    
    # 모델 준비 확인
    if not model_loader.is_ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="모델이 아직 준비되지 않았습니다. 잠시 후 다시 시도해주세요."
        )
    
    # 임시 파일로 저장
    temp_file = None
    try:
        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=file_extension
        ) as temp_file:
            temp_file.write(content)
            temp_path = Path(temp_file.name)
        
        logger.info(f"Analyzing file: {file.filename} ({file_size} bytes)")
        
        # 분석 수행
        result = await audio_analyzer.analyze_file(temp_path, model_type="LA")
        
        logger.info(f"Analysis completed: {result.verdict} (score: {result.score})")
        
        return result
        
    except ValueError as e:
        logger.error(f"Validation error: {e}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e)
        )
    
    except Exception as e:
        logger.error(f"Analysis error: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="파일 분석 중 오류가 발생했습니다."
        )
    
    finally:
        # 임시 파일 삭제
        if temp_file and os.path.exists(temp_path):
            try:
                os.unlink(temp_path)
            except Exception as e:
                logger.warning(f"Failed to delete temporary file: {e}")


@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc: HTTPException):
    """HTTP 예외 핸들러"""
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "detail": exc.detail,
            "status": exc.status_code
        }
    )


@app.exception_handler(Exception)
async def general_exception_handler(request, exc: Exception):
    """일반 예외 핸들러"""
    logger.error(f"Unhandled exception: {exc}", exc_info=True)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "detail": "서버 내부 오류가 발생했습니다.",
            "status": 500
        }
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app.main:app",
        host=settings.host,
        port=settings.port,
        reload=True
    )



