'use client';

import { useState, useRef, DragEvent, ChangeEvent } from 'react';
import { validateAudioFile, formatDuration, formatFileSize } from '@/lib/utils';
import type { AudioFileInfo } from '@/types/api';

interface UploadPageProps {
  onAnalyze: (file: File) => void;
  isAnalyzing: boolean;
}

export default function UploadPage({ onAnalyze, isAnalyzing }: UploadPageProps) {
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [fileInfo, setFileInfo] = useState<AudioFileInfo | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [error, setError] = useState<string>('');
  const fileInputRef = useRef<HTMLInputElement>(null);

  const handleFileSelect = async (file: File) => {
    console.log('📁 파일 선택됨:', file.name, file.type, file.size);
    setError('');
    
    const validation = validateAudioFile(file);
    if (!validation.valid) {
      setError(validation.error || '');
      console.error('❌ 파일 검증 실패:', validation.error);
      return;
    }

    // 파일 선택 즉시 반영
    setSelectedFile(file);
    console.log('✅ 파일 상태 업데이트 완료');

    // 기본 파일 정보 설정 (메타데이터 읽기 실패해도 표시)
    setFileInfo({
      name: file.name,
      duration: 0,
      sampleRate: 16000, // 기본값
      size: file.size,
    });

    // 오디오 파일 메타데이터 추출 시도 (선택사항)
    let audioContext: AudioContext | null = null;
    
    try {
      audioContext = new AudioContext();
      const arrayBuffer = await file.arrayBuffer();
      const audioBuffer = await audioContext.decodeAudioData(arrayBuffer);
      
      console.log('🎵 오디오 메타데이터:', {
        duration: audioBuffer.duration,
        sampleRate: audioBuffer.sampleRate,
        channels: audioBuffer.numberOfChannels
      });
      
      // 메타데이터 업데이트
      setFileInfo({
        name: file.name,
        duration: audioBuffer.duration,
        sampleRate: audioBuffer.sampleRate,
        size: file.size,
      });
    } catch (err) {
      // 메타데이터 읽기 실패해도 파일은 선택된 상태 유지
      console.warn('⚠️ 오디오 메타데이터를 읽을 수 없습니다:', err);
      // 에러는 표시하지 않고 기본 정보만 사용
    } finally {
      // AudioContext를 안전하게 닫기
      if (audioContext && audioContext.state !== 'closed') {
        try {
          await audioContext.close();
        } catch (e) {
          // close 시 발생하는 오류 무시
        }
      }
    }
  };

  const handleDragOver = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragging(true);
  };

  const handleDragLeave = () => {
    setIsDragging(false);
  };

  const handleDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragging(false);

    const files = e.dataTransfer.files;
    if (files.length > 0) {
      handleFileSelect(files[0]);
    }
  };

  const handleFileInputChange = (e: ChangeEvent<HTMLInputElement>) => {
    const files = e.target.files;
    if (files && files.length > 0) {
      handleFileSelect(files[0]);
    }
  };

  const handleFileButtonClick = () => {
    fileInputRef.current?.click();
  };

  const handleAnalyzeClick = () => {
    if (selectedFile) {
      onAnalyze(selectedFile);
    }
  };

  return (
    <div className="min-h-screen bg-white flex flex-col items-center px-6 py-12">
      <h1 className="text-5xl font-semibold text-center mb-8">
        음성 딥페이크 탐지
      </h1>

      <h2 className="text-5xl font-semibold text-center mb-12">
        음성 파일 업로드
      </h2>

      <p className="text-3xl text-[#76797d] text-center mb-4">
        WAV/FLAC 파일을 끌어놓거나 클릭
      </p>
      <p className="text-xl text-[#9ca3af] text-center mb-8">
        💡 권장: 16kHz PCM WAV | 최대 100MB
      </p>

      {/* 드래그 앤 드롭 영역 */}
      <div
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
        onDrop={handleDrop}
        className={`w-full max-w-[1369px] h-[245px] rounded-[19px] border-2 flex items-center justify-center cursor-pointer transition-colors ${
          isDragging
            ? 'bg-blue-50 border-primary'
            : 'bg-[#f8fafc] border-[#e2e8f0]'
        }`}
        onClick={handleFileButtonClick}
      >
        <p className="text-4xl font-medium text-center">
          여기로 파일을 끌어다 놓기
        </p>
      </div>

      <input
        ref={fileInputRef}
        type="file"
        accept=".wav,.flac"
        onChange={handleFileInputChange}
        className="hidden"
      />

      {error && (
        <p className="mt-4 text-red-600 text-xl">{error}</p>
      )}

      {/* 선택된 파일 정보 */}
      {fileInfo && (
        <div className="w-full max-w-[1366px] mt-12 p-6 bg-white border border-[#e2e8f0] rounded-2xl shadow-sm">
          <div className="space-y-4">
            <h3 className="text-3xl font-semibold text-gray-900">선택된 파일</h3>
            <p className="text-xl text-[#64748b] font-medium">
              📁 파일명: {fileInfo.name}
            </p>
            <p className="text-xl text-[#64748b] font-medium">
              {fileInfo.duration > 0 ? (
                <>⏱️ 길이: {formatDuration(fileInfo.duration)}</>
              ) : (
                <>⏱️ 길이: (분석 시 확인)</>
              )}
              {' | '}
              📊 샘플레이트: {Math.round(fileInfo.sampleRate / 1000)}kHz
              {' | '}
              💾 크기: {formatFileSize(fileInfo.size)}
            </p>
          </div>
        </div>
      )}

      {/* 버튼 */}
      <div className="flex gap-3 mt-12">
        <button
          onClick={handleFileButtonClick}
          disabled={isAnalyzing}
          className="w-[188px] h-[84px] rounded-2xl border-2 border-primary bg-white bg-opacity-50 text-black text-3xl font-semibold hover:bg-opacity-75 transition-all disabled:opacity-50 disabled:cursor-not-allowed"
        >
          파일 선택
        </button>
        <button
          onClick={handleAnalyzeClick}
          disabled={!selectedFile || isAnalyzing}
          className="w-[188px] h-[84px] rounded-2xl bg-primary bg-opacity-50 text-white text-3xl font-semibold hover:bg-opacity-100 transition-all disabled:opacity-50 disabled:cursor-not-allowed"
        >
          {isAnalyzing ? '분석 중...' : '분석 시작'}
        </button>
      </div>
    </div>
  );
}



