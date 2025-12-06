'use client';

import { useState, useRef, useEffect } from 'react';
import UploadPage from '@/components/UploadPage';
import ResultPage from '@/components/ResultPage';
import { apiClient } from '@/lib/api';
import type { AnalysisResult } from '@/types/api';

export default function Home() {
  const [analysisResult, setAnalysisResult] = useState<AnalysisResult | null>(null);
  const [audioFile, setAudioFile] = useState<File | null>(null);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [error, setError] = useState<string>('');
  const abortControllerRef = useRef<AbortController | null>(null);

  // 컴포넌트 언마운트 시 진행 중인 API 호출 취소
  useEffect(() => {
    return () => {
      if (abortControllerRef.current) {
        abortControllerRef.current.abort();
      }
    };
  }, []);

  const handleAnalyze = async (file: File) => {
    setError('');
    setIsAnalyzing(true);
    setAudioFile(file);

    // 이전 요청이 있다면 취소
    if (abortControllerRef.current) {
      abortControllerRef.current.abort();
    }

    // 새로운 AbortController 생성
    abortControllerRef.current = new AbortController();

    try {
      const result = await apiClient.analyzeAudio(file, abortControllerRef.current.signal);
      setAnalysisResult(result);
    } catch (err) {
      // AbortError는 사용자가 취소한 것이므로 오류 표시하지 않음
      if (err instanceof Error && err.message !== '분석이 취소되었습니다.') {
        setError(err.message);
      }
      setAnalysisResult(null);
    } finally {
      setIsAnalyzing(false);
      abortControllerRef.current = null;
    }
  };

  const handleReset = () => {
    setAnalysisResult(null);
    setAudioFile(null);
    setError('');
  };

  if (error) {
    return (
      <div className="min-h-screen bg-white flex flex-col items-center justify-center px-6">
        <div className="text-center">
          <h1 className="text-4xl font-semibold text-red-600 mb-4">오류 발생</h1>
          <p className="text-2xl text-gray-700 mb-8">{error}</p>
          <button
            onClick={handleReset}
            className="px-8 py-4 bg-primary text-white text-xl rounded-lg hover:bg-primary-dark transition-colors"
          >
            다시 시도
          </button>
        </div>
      </div>
    );
  }

  if (analysisResult && audioFile) {
    return (
      <ResultPage
        result={analysisResult}
        audioFile={audioFile}
        onReset={handleReset}
      />
    );
  }

  return <UploadPage onAnalyze={handleAnalyze} isAnalyzing={isAnalyzing} />;
}



