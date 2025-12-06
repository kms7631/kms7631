from typing import Literal
from pydantic import BaseModel, Field


class Segment(BaseModel):
    """음성 세그먼트 정보"""
    start: float = Field(..., description="시작 시간 (초)")
    end: float = Field(..., description="종료 시간 (초)")
    score: float = Field(..., ge=0.0, le=1.0, description="스푸프 확률 점수")


class EERBenchmark(BaseModel):
    """EER 벤치마크 정보"""
    LA: float = Field(default=0.0082, description="LA 시나리오 EER")
    DF_quick: float = Field(default=0.0457, description="DF 빠른 평가 EER")


class AnalysisResult(BaseModel):
    """분석 결과 스키마"""
    verdict: Literal["bonafide", "spoof"] = Field(..., description="판정 결과")
    score: float = Field(..., ge=0.0, le=1.0, description="전체 스푸프 확률")
    threshold: float = Field(default=0.5, ge=0.0, le=1.0, description="판정 임계값")
    eer_benchmark: EERBenchmark = Field(default_factory=EERBenchmark)
    segments: list[Segment] = Field(default_factory=list, description="세그먼트별 분석 결과")

    class Config:
        json_schema_extra = {
            "example": {
                "verdict": "spoof",
                "score": 0.82,
                "threshold": 0.5,
                "eer_benchmark": {
                    "LA": 0.0082,
                    "DF_quick": 0.0457
                },
                "segments": [
                    {"start": 0.0, "end": 6.0, "score": 0.12},
                    {"start": 5.0, "end": 11.0, "score": 0.83}
                ]
            }
        }


class ErrorResponse(BaseModel):
    """에러 응답 스키마"""
    detail: str = Field(..., description="에러 상세 메시지")
    status: int | None = Field(None, description="HTTP 상태 코드")



