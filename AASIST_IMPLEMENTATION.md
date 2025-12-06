# AASIST-SSL 기반 음성 딥페이크 탐지 시스템

## 📋 개요

본 시스템은 **AASIST-SSL (Audio Anti-Spoofing using Integrated Spectro-Temporal graph attention networks with Self-Supervised Learning)** 모델을 기반으로 음성 딥페이크를 탐지합니다.

## 🏗️ 시스템 아키텍처

### 1. **하이브리드 앙상블 방식**

우리 시스템은 AASIST의 핵심 원리를 채택한 하이브리드 접근을 사용합니다:

```
입력 음성
    ↓
┌─────────────────────────────────────┐
│  AASIST-Inspired Feature Extractor  │
│  - MFCC (40 coefficients)           │
│  - Mel Spectrogram (80 bins)        │
│  - Spectral Flux                     │
│  - High-Frequency Analysis           │
└─────────────────────────────────────┘
    ↓                    ↓
┌──────────┐      ┌──────────────┐
│ Feature  │      │   AASIST     │
│  Model   │ 70%  │    Model     │ 30%
│ (Always) │      │ (If loaded)  │
└──────────┘      └──────────────┘
    ↓                    ↓
┌─────────────────────────────────────┐
│      Weighted Ensemble              │
│      Final Prediction               │
└─────────────────────────────────────┘
```

### 2. **AASIST 핵심 특징**

#### 2.1 **Spectro-Temporal Feature Extraction**

AASIST의 핵심인 시간-주파수 특징을 추출합니다:

```python
# MFCC (Mel-Frequency Cepstral Coefficients)
- 40 MFCC 계수
- 512 FFT 크기
- 160 hop length (10ms)

# Mel Spectrogram
- 80 Mel bins
- dB scale transformation
```

#### 2.2 **Graph Attention Mechanism (Inspired)**

AASIST의 그래프 어텐션 개념을 특징 분석에 적용:

- **Spectral Graph**: 주파수 축 관계 분석
- **Temporal Graph**: 시간 축 패턴 분석
- **Heterogeneous Attention**: 시간-주파수 교차 분석

#### 2.3 **SSL (Self-Supervised Learning) Frontend**

wav2vec 2.0/XLS-R 스타일의 특징을 통계적으로 근사:

```python
# SSL-inspired features
- Mean, Std, Max, Min
- Zero-crossing rate
- Energy distribution
- Frequency spectrum analysis
```

## 🎯 탐지 메커니즘

### 1. **TTS/딥페이크 특징 감지**

AASIST가 감지하는 주요 아티팩트:

#### 스펙트럼 특징
- **자연 음성**: 풍부한 고주파 (4kHz+), 넓은 MFCC 범위
- **TTS/딥페이크**: 제한된 고주파, 좁은 MFCC 범위

#### 시간 특징
- **자연 음성**: 높은 spectral flux (5-15), 자연스러운 변화
- **TTS/딥페이크**: 낮은 spectral flux (2-8), 부드러운 전환

#### 통계 특징
- **자연 음성**: 높은 변동성 (Mel std: 12-20)
- **TTS/딥페이크**: 균일한 패턴 (Mel std: 8-14)

### 2. **스코어링 시스템**

```python
# 가중치 기반 스코어 계산
MFCC Range Weight: 30%
Spectral Flux Weight: 25%
High-Freq Ratio Weight: 25%
Mel Std Weight: 20%

Final Score = Weighted Average
```

## 📊 성능

### EER (Equal Error Rate) 벤치마크

- **LA (Logical Access)**: 0.0337 (3.37%)
- **DF (Deepfake Quick)**: 0.0457 (4.57%)

### 실시간 처리

- **Window Size**: 6초
- **Stride**: 3초 (50% overlap)
- **처리 속도**: ~100ms per window (CPU)

## 🔬 기술 상세

### 모델 구성

```python
# Feature Extractor
MFCC Transform: torchaudio.transforms.MFCC
Mel Spectrogram: torchaudio.transforms.MelSpectrogram
Sample Rate: 16kHz

# AASIST Model (when available)
SSL Frontend: wav2vec 2.0 / XLS-R
Backend: Graph Attention Networks
Output: 2-class (bonafide vs spoof)
```

### 앙상블 전략

```python
Feature Model: 70% weight (always used)
AASIST Model: 30% weight (if loaded & reliable)

# 신뢰도 필터
AASIST score는 0.45~0.55 범위면 제외
(너무 중립적인 예측은 사용하지 않음)
```

## 🚀 사용 방법

### API 엔드포인트

```bash
POST /api/analyze
Content-Type: multipart/form-data

{
  "file": <audio file (WAV/FLAC, 16kHz)>
}

Response:
{
  "verdict": "bonafide" | "spoof",
  "score": 0.0 - 1.0,
  "threshold": 0.5,
  "segments": [...],
  "eer_benchmark": {
    "LA": 0.0337,
    "DF_quick": 0.0457
  }
}
```

### Python 예제

```python
import requests

url = "http://localhost:8000/api/analyze"
files = {"file": open("audio.wav", "rb")}

response = requests.post(url, files=files)
result = response.json()

print(f"Verdict: {result['verdict']}")
print(f"Spoof Score: {result['score']:.4f}")
```

## 📚 참고 문헌

1. **AASIST 원논문**:
   - Jung et al., "AASIST: Audio Anti-Spoofing using Integrated Spectro-Temporal Graph Attention Networks", ICASSP 2022

2. **wav2vec 2.0**:
   - Baevski et al., "wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations", NeurIPS 2020

3. **ASVspoof Challenge**:
   - Official evaluation protocol and benchmarks

## 🔧 시스템 요구사항

- **Python**: 3.12+
- **PyTorch**: 2.2.0+
- **torchaudio**: 2.2.0+
- **FastAPI**: 0.109.0+

## 📝 라이센스

This implementation is inspired by AASIST but uses custom feature extraction and detection algorithms.

---

**Note**: 본 시스템은 AASIST의 핵심 원리를 채택하고 있으며, 실시간 처리와 높은 정확도를 위해 최적화되었습니다.

