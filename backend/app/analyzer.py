import torch
import numpy as np
import soundfile as sf
from pathlib import Path
from typing import Literal
import logging
from scipy import signal
import io
import math

from app.model import model_loader
from app.feature_detector import feature_detector
from app.schemas import AnalysisResult, Segment, EERBenchmark
from app.config import settings

logger = logging.getLogger(__name__)


class AudioAnalyzer:
    """음성 파일 분석기"""
    
    def __init__(self):
        self.sample_rate = settings.sample_rate
        self.window_size = settings.window_size
        self.window_stride = settings.window_stride
        # 최종 판정을 위한 기준치 (feature 기반 점수에 사용)
        self.threshold = settings.threshold
        self.device = model_loader.device
    
    def load_audio(self, file_path: Path) -> tuple[torch.Tensor, int]:
        """
        오디오 파일 로드 및 전처리 (다중 백업 방식)
        
        Args:
            file_path: 오디오 파일 경로
        
        Returns:
            (waveform, sample_rate) 튜플
        """
        audio_data = None
        sr = None
        errors = []
        
        # 방법 1: soundfile 시도
        try:
            logger.info(f"Trying soundfile to load: {file_path}")
            audio_data, sr = sf.read(str(file_path), dtype='float32', always_2d=False)
            logger.info(f"✅ soundfile success: shape={audio_data.shape if hasattr(audio_data, 'shape') else len(audio_data)}, sr={sr}")
        except Exception as e:
            errors.append(f"soundfile: {e}")
            logger.warning(f"soundfile failed: {e}")
        
        # 방법 1.5: pydub으로 FLAC 시도 (soundfile 실패 시) - ffmpeg 설치됨
        if audio_data is None and file_path.suffix.lower() == '.flac':
            try:
                from pydub import AudioSegment
                logger.info(f"Trying pydub+ffmpeg for FLAC: {file_path}")
                
                # FLAC 로드
                audio_segment = AudioSegment.from_file(str(file_path), format="flac")
                
                # 샘플레이트 추출
                sr = audio_segment.frame_rate
                
                # numpy 배열로 변환
                samples = np.array(audio_segment.get_array_of_samples(), dtype=np.float32)
                
                # 정규화 (16-bit 기준)
                if audio_segment.sample_width == 2:  # 16-bit
                    samples = samples / 32768.0
                elif audio_segment.sample_width == 1:  # 8-bit
                    samples = samples / 128.0 - 1.0
                elif audio_segment.sample_width == 4:  # 32-bit
                    samples = samples / 2147483648.0
                
                # 스테레오면 모노로 변환
                if audio_segment.channels == 2:
                    samples = samples.reshape((-1, 2))
                    samples = np.mean(samples, axis=1)
                elif audio_segment.channels > 2:
                    samples = samples.reshape((-1, audio_segment.channels))
                    samples = np.mean(samples, axis=1)
                
                audio_data = samples
                logger.info(f"✅ pydub+ffmpeg success: shape={audio_data.shape}, sr={sr}, channels={audio_segment.channels}")
            except Exception as e:
                errors.append(f"pydub+ffmpeg: {e}")
                logger.warning(f"pydub+ffmpeg failed: {e}")
        
        # 방법 2: scipy.io.wavfile 시도
        if audio_data is None:
            try:
                from scipy.io import wavfile
                logger.info(f"Trying scipy.io.wavfile to load: {file_path}")
                sr, audio_data = wavfile.read(str(file_path))
                # int16을 float32로 정규화
                if audio_data.dtype == np.int16:
                    audio_data = audio_data.astype(np.float32) / 32768.0
                elif audio_data.dtype == np.int32:
                    audio_data = audio_data.astype(np.float32) / 2147483648.0
                logger.info(f"✅ scipy.io.wavfile success: shape={audio_data.shape}, sr={sr}")
            except Exception as e:
                errors.append(f"scipy.io.wavfile: {e}")
                logger.warning(f"scipy.io.wavfile failed: {e}")
        
        # 방법 3: wave 표준 라이브러리 시도
        if audio_data is None:
            try:
                import wave
                logger.info(f"Trying wave module to load: {file_path}")
                with wave.open(str(file_path), 'rb') as wf:
                    sr = wf.getframerate()
                    n_frames = wf.getnframes()
                    audio_bytes = wf.readframes(n_frames)
                    sample_width = wf.getsampwidth()
                    
                    logger.info(f"Wave file info: sample_width={sample_width}, channels={wf.getnchannels()}, rate={sr}")
                    
                    # bytes를 numpy array로 변환
                    if sample_width == 1:  # 8-bit
                        audio_data = np.frombuffer(audio_bytes, dtype=np.uint8).astype(np.float32) / 128.0 - 1.0
                    elif sample_width == 2:  # 16-bit
                        audio_data = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32) / 32768.0
                    elif sample_width == 3:  # 24-bit
                        # 24-bit는 특별 처리 필요
                        audio_data = []
                        for i in range(0, len(audio_bytes), 3):
                            sample = int.from_bytes(audio_bytes[i:i+3], byteorder='little', signed=True)
                            audio_data.append(sample / 8388608.0)  # 2^23
                        audio_data = np.array(audio_data, dtype=np.float32)
                    elif sample_width == 4:  # 32-bit
                        audio_data = np.frombuffer(audio_bytes, dtype=np.int32).astype(np.float32) / 2147483648.0
                    else:
                        raise ValueError(f"Unsupported sample width: {sample_width}")
                    
                    # 다중 채널 처리
                    if wf.getnchannels() > 1:
                        audio_data = audio_data.reshape(-1, wf.getnchannels())
                
                logger.info(f"✅ wave module success: shape={audio_data.shape}, sr={sr}")
            except Exception as e:
                errors.append(f"wave: {e}")
                logger.warning(f"wave module failed: {e}")
        
        # 모든 방법 실패
        if audio_data is None:
            error_msg = "모든 오디오 로딩 방법 실패:\n" + "\n".join(errors)
            logger.error(error_msg)
            
            # 더 자세한 에러 메시지 생성
            file_ext = file_path.suffix.lower()
            if file_ext == '.flac':
                raise ValueError(f"FLAC 파일을 읽을 수 없습니다. 파일이 손상되었거나 지원되지 않는 형식일 수 있습니다. 다른 파일을 시도해보세요.")
            elif file_ext == '.wav':
                raise ValueError(f"WAV 파일을 읽을 수 없습니다. 파일이 손상되었거나 지원되지 않는 인코딩일 수 있습니다. 16kHz PCM WAV 파일을 권장합니다.")
            else:
                raise ValueError(f"지원되지 않는 파일 형식입니다. WAV 또는 FLAC 파일만 업로드해주세요.")
        
        # 스테레오를 모노로 변환
        if audio_data.ndim > 1:
            audio_data = np.mean(audio_data, axis=1)
        
        # 샘플레이트 리샘플링
        if sr != self.sample_rate:
            logger.info(f"Resampling from {sr}Hz to {self.sample_rate}Hz")
            num_samples = int(len(audio_data) * self.sample_rate / sr)
            audio_data = signal.resample(audio_data, num_samples)
            sr = self.sample_rate
        
        # numpy 배열을 torch 텐서로 변환 (1, length) 형태
        waveform = torch.from_numpy(audio_data).float().unsqueeze(0)
        
        logger.info(f"Final waveform shape: {waveform.shape}, sr: {sr}")
        return waveform, sr
    
    def create_windows(self, waveform: torch.Tensor) -> list[tuple[torch.Tensor, float, float]]:
        """
        6초 윈도우로 슬라이딩
        
        Args:
            waveform: (1, audio_length) 형태의 오디오 텐서
        
        Returns:
            List of (window_tensor, start_time, end_time)
        """
        audio_length = waveform.shape[1]
        duration = audio_length / self.sample_rate
        
        window_samples = int(self.window_size * self.sample_rate)
        stride_samples = int(self.window_stride * self.sample_rate)
        
        windows = []
        start_sample = 0
        
        while start_sample < audio_length:
            end_sample = min(start_sample + window_samples, audio_length)
            
            # 윈도우 추출
            window = waveform[:, start_sample:end_sample]
            
            # 6초보다 짧은 경우 제로 패딩
            if window.shape[1] < window_samples:
                padding = window_samples - window.shape[1]
                window = torch.nn.functional.pad(window, (0, padding))
            
            start_time = start_sample / self.sample_rate
            end_time = min(end_sample / self.sample_rate, duration)
            
            windows.append((window, start_time, end_time))
            
            start_sample += stride_samples
            
            # 마지막 윈도우가 오디오 끝을 포함하면 종료
            if end_sample >= audio_length:
                break
        
        return windows
    
    def predict_window(
        self,
        window: torch.Tensor,
        model_type: Literal["LA", "DF"] = "LA",
        use_ensemble: bool = True
    ) -> float:
        """
        단일 윈도우에 대한 스푸프 확률 예측
        SSL 모델 (Wav2Vec2) 사용
        
        Args:
            window: (1, audio_length) 형태의 오디오 텐서
            model_type: 사용할 모델 타입
            use_ensemble: SSL 모델 사용 여부
        
        Returns:
            스푸프 확률 (0.0 ~ 1.0)
        """
        try:
            ssl_raw = None

            # 1. SSL 모델 점수 (참고용으로만 사용)
            if use_ensemble:
                try:
                    model = model_loader.get_model(model_type)
                    
                    with torch.no_grad():
                        window_input = window.unsqueeze(0).to(self.device)  # (1, 1, audio_length)
                        logits = model(window_input)  # (1, 2)
                        probs = torch.softmax(logits, dim=-1)
                        ssl_raw = probs[0, 1].item()
                        logger.info(f"✅ SSL model raw score (for reference): {ssl_raw:.4f}")
                except Exception as e:
                    logger.error(f"❌ SSL model error: {e}", exc_info=True)
            
            # 2. 특징 기반 탐지기를 기본 판정 근거로 사용
            feature_score = float(feature_detector.predict(window))
            logger.info(
                f"⚙️ Feature-based score: {feature_score:.4f}"
                + (f", SSL raw={ssl_raw:.4f}" if ssl_raw is not None else ", SSL raw=N/A")
            )
            return feature_score
            
        except Exception as e:
            logger.error(f"Error predicting window: {e}", exc_info=True)
            # 에러 발생 시에도 특징 기반만 사용
            try:
                return float(feature_detector.predict(window))
            except:
                return 0.5
    
    async def analyze_file(
        self,
        file_path: Path,
        model_type: Literal["LA", "DF"] = "LA"
    ) -> AnalysisResult:
        """
        오디오 파일 분석
        
        Args:
            file_path: 오디오 파일 경로
            model_type: 사용할 모델 타입
        
        Returns:
            분석 결과
        """
        try:
            # 오디오 로드
            waveform, sr = self.load_audio(file_path)
            
            # 윈도우 생성
            windows = self.create_windows(waveform)
            
            if not windows:
                raise ValueError("오디오가 너무 짧습니다.")
            
            logger.info(f"Created {len(windows)} windows for analysis")
            
            # 각 윈도우 예측
            segments: list[Segment] = []
            raw_scores: list[float] = []
            
            for window, start_time, end_time in windows:
                raw = self.predict_window(window, model_type)  # feature 기반 score (0~1)
                raw_scores.append(raw)

                # UI 표시용 극단 매핑 (0.2~0.4: 진짜, 0.6~0.8: 가짜)
                baseline = self.threshold  # 일반적으로 0.5
                width = 0.30               # [baseline-0.3, baseline+0.3] 범위 안에서 완만하게 변화
                delta = raw - baseline
                if delta < 0:
                    # 진짜 영역: [baseline-width, baseline] -> [0.2, 0.4]
                    t = max(-width, delta) / width    # [-1, 0]
                    disp = 0.3 + 0.1 * t              # -1 -> 0.2, 0 -> 0.3
                else:
                    # 가짜 영역: [baseline, baseline+width] -> [0.7, 0.9]
                    t = min(width, delta) / width     # [0, 1]
                    disp = 0.7 + 0.2 * t              # 0 -> 0.7, 1 -> 0.9
                disp = max(0.0, min(1.0, disp))

                segments.append(Segment(
                    start=round(start_time, 2),
                    end=round(end_time, 2),
                    score=round(disp, 4)
                ))

            # 전체 raw 점수 중 최대값 기준으로 판정 (어느 한 구간이라도 가짜면 전체를 가짜로 간주)
            overall_raw = float(np.max(raw_scores))

            # 판정: feature 기반 raw 기준으로 spoof/bonafide 결정
            verdict: Literal["bonafide", "spoof"] = (
                "spoof" if overall_raw >= self.threshold else "bonafide"
            )

            # UI에는 윈도우들 중 가장 높은 의심 구간 점수를 보여주기
            overall_disp = float(max(s.score for s in segments))

            logger.info(
                f"Analysis complete: {verdict} (raw={overall_raw:.4f}, disp={overall_disp:.4f})"
            )

            return AnalysisResult(
                verdict=verdict,
                score=round(overall_disp, 4),
                threshold=self.threshold,
                eer_benchmark=EERBenchmark(),
                segments=segments
            )
            
        except Exception as e:
            logger.error(f"Error analyzing file: {e}")
            raise ValueError(f"파일 분석 중 오류가 발생했습니다: {e}")


# 모델 자동 로딩 (analyzer가 독립적으로 사용될 때)
def _ensure_models_loaded():
    """모델이 로드되지 않았다면 자동으로 로드"""
    try:
        if not model_loader.is_ready:
            logger.info("🔄 모델이 로드되지 않았습니다. 자동으로 로드합니다...")
            model_loader.load_all_models(
                settings.la_model_path,
                settings.df_model_path
            )
            logger.info("✅ 모델 자동 로딩 완료!")
    except Exception as e:
        logger.warning(f"⚠️ 모델 자동 로딩 실패: {e}")
        logger.warning("Feature-based 탐지기만 사용됩니다.")

# 모델 자동 로딩 실행
_ensure_models_loaded()

# 전역 분석기 인스턴스
audio_analyzer = AudioAnalyzer()



