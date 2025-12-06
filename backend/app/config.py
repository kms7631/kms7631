from pydantic_settings import BaseSettings
from pathlib import Path


class Settings(BaseSettings):
    """애플리케이션 설정"""
    
    # 서버 설정
    app_name: str = "음성 딥페이크 탐지 API"
    version: str = "1.0.0"
    host: str = "0.0.0.0"
    port: int = 8000
    
    # CORS 설정
    cors_origins: list[str] = ["http://localhost:3000", "http://localhost:3001"]
    
    # 모델 설정
    model_dir: Path = Path("models")
    la_model_path: Path = model_dir / "LA_model.pth"
    df_model_path: Path = model_dir / "Best_LA_model_for_DF.pth"
    
    # 분석 설정
    sample_rate: int = 16000
    window_size: float = 6.0  # 6초 윈도우
    window_stride: float = 1.0  # 1초 스트라이드 (슬라이딩)
    threshold: float = 0.5  # 표준 threshold (실제 데이터 기반 조정)
    
    # 파일 업로드 설정
    max_upload_size: int = 100 * 1024 * 1024  # 100MB
    allowed_extensions: set[str] = {".wav", ".flac"}
    
    class Config:
        env_file = ".env"
        case_sensitive = False


settings = Settings()



