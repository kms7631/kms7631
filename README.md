# 🎤 음성 딥페이크 탐지 시스템

AASIST 모델 기반의 실시간 음성 딥페이크 탐지 웹 애플리케이션

## 📋 목차

- [특징](#-특징)
- [시스템 요구사항](#-시스템-요구사항)
- [설치 방법](#-설치-방법)
- [실행 방법](#-실행-방법)
- [사용 방법](#-사용-방법)
- [프로젝트 구조](#-프로젝트-구조)

---

## ✨ 특징

- 🤖 **AASIST 모델**: 최신 딥페이크 탐지 알고리즘
- 🎯 **특징 기반 탐지**: MFCC, 스펙트럼 분석 등 다중 특징 활용
- 📊 **실시간 분석**: 6초 윈도우 기반 세그먼트 분석
- 🖥️ **직관적 UI**: Next.js 기반 모던 웹 인터페이스
- 📈 **시각화**: WaveSurfer.js를 통한 파형 및 의심 구간 표시

---

## 💻 시스템 요구사항

### 필수 소프트웨어

- **Python 3.10 이상** (3.14 권장)
- **Node.js 18 이상**
- **Windows 10/11** (PowerShell 사용)

### 하드웨어 권장사양

- RAM: 8GB 이상
- 저장공간: 5GB 이상

---

## 🔧 설치 방법

### 1. Python 설치

1. https://www.python.org/downloads/ 에서 Python 다운로드
2. 설치 시 **"Add Python to PATH"** 체크 필수!

### 2. Node.js 설치

1. https://nodejs.org/ 에서 LTS 버전 다운로드
2. 기본 설정으로 설치

### 3. 프로젝트 의존성 설치

#### 백엔드 (Python)

```bash
cd backend
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

#### 프론트엔드 (Node.js)

```bash
cd frontend
npm install
```

---

## 🚀 실행 방법

### 간단 실행 (권장)

**`시작.bat`** 파일을 더블클릭하면 자동으로:
- 기존 서버 종료
- 캐시 삭제
- 백엔드 서버 시작 (포트 8000)
- 프론트엔드 서버 시작 (포트 3000)
- 브라우저 자동 실행

### 수동 실행

#### 백엔드

```bash
cd backend
venv\Scripts\activate
python run.py
```

#### 프론트엔드

```bash
cd frontend
npm run dev
```

---

## 📖 사용 방법

1. **브라우저 접속**: http://localhost:3000
2. **파일 선택**:
   - "파일 선택" 버튼 클릭
   - 또는 회색 영역에 파일 드래그 앤 드롭
   - WAV 또는 FLAC 파일만 지원 (최대 100MB)
3. **분석 시작**: "분석 시작" 버튼 클릭
4. **결과 확인**:
   - 전체 판정 (Bonafide/Spoof)
   - 스푸프 점수
   - 파형 시각화
   - 의심 구간 리스트

---

## 📁 프로젝트 구조

```
deepfake-detector/
├── 시작.bat                    # 메인 실행 파일
├── README.md                   # 프로젝트 문서
├── PROJECT_SUMMARY.md          # 프로젝트 요약
│
├── backend/                    # FastAPI 백엔드
│   ├── app/
│   │   ├── main.py            # FastAPI 애플리케이션
│   │   ├── analyzer.py        # 오디오 분석 로직
│   │   ├── feature_detector.py # 특징 기반 탐지
│   │   ├── model.py           # AASIST 모델 로더
│   │   ├── aasist_model.py    # AASIST 모델 구현
│   │   ├── config.py          # 설정
│   │   └── schemas.py         # Pydantic 스키마
│   ├── models/                # 학습된 모델 파일
│   ├── requirements.txt       # Python 의존성
│   ├── run.py                 # 서버 시작 스크립트
│   └── venv/                  # 가상환경
│
└── frontend/                   # Next.js 프론트엔드
    ├── src/
    │   ├── app/
    │   │   ├── page.tsx       # 메인 페이지
    │   │   ├── layout.tsx     # 레이아웃
    │   │   └── globals.css    # 글로벌 스타일
    │   ├── components/
    │   │   ├── UploadPage.tsx # 업로드 페이지
    │   │   └── ResultPage.tsx # 결과 페이지
    │   ├── lib/
    │   │   ├── api.ts         # API 클라이언트
    │   │   └── utils.ts       # 유틸리티 함수
    │   └── types/
    │       └── api.ts         # TypeScript 타입
    ├── package.json           # Node.js 의존성
    └── node_modules/          # Node 패키지
```

---

## 🛠️ 기술 스택

### 백엔드
- **FastAPI**: 고성능 비동기 웹 프레임워크
- **PyTorch**: 딥러닝 프레임워크
- **soundfile**: 오디오 파일 로딩
- **scipy**: 신호 처리
- **numpy**: 수치 연산

### 프론트엔드
- **Next.js 14**: React 프레임워크
- **TypeScript**: 타입 안정성
- **TailwindCSS**: 스타일링
- **WaveSurfer.js**: 오디오 시각화
- **Axios**: HTTP 클라이언트

---

## 📝 모델 정보

- **AASIST (Audio Anti-Spoofing using Integrated Spectro-Temporal graph attention networks)**
- ASVspoof 2021 LA 벤치마크 기반
- EER (Equal Error Rate): ~4.5%

---

## 🔍 문제 해결

### 백엔드가 시작되지 않음
- Python 가상환경이 활성화되었는지 확인
- `pip install -r requirements.txt` 재실행

### 프론트엔드가 시작되지 않음
- Node.js가 설치되었는지 확인
- `npm install` 재실행
- `.next` 폴더 삭제 후 재시작

### 파일 선택이 안 됨
- 브라우저 캐시 삭제 (Ctrl+Shift+Delete)
- 페이지 새로고침 (F5)
- 개발자 콘솔(F12)에서 에러 확인

### 분석 중 오류
- 파일 형식 확인 (WAV/FLAC만 지원)
- 파일 크기 확인 (100MB 이하)
- 백엔드 서버 로그 확인

---

## 📄 라이선스

이 프로젝트는 교육 및 연구 목적으로 개발되었습니다.

---

## 👨‍💻 개발자

음성 딥페이크 탐지 시스템 - 2024

---

## 🙏 감사의 말

- AASIST 모델: [원본 논문](https://arxiv.org/abs/2110.01200)
- ASVspoof Challenge
