'use client';

import { useEffect, useRef, useState } from 'react';
import WaveSurfer from 'wavesurfer.js';
import RegionsPlugin from 'wavesurfer.js/dist/plugins/regions';
import type { AnalysisResult, SuspiciousRegion } from '@/types/api';
import { mergeSuspiciousSegments } from '@/lib/utils';

interface ResultPageProps {
  result: AnalysisResult;
  audioFile: File;
  onReset: () => void;
}

export default function ResultPage({ result, audioFile, onReset }: ResultPageProps) {
  const waveformRef = useRef<HTMLDivElement>(null);
  const wavesurferRef = useRef<WaveSurfer | null>(null);
  const regionsPluginRef = useRef<any>(null);
  const isDestroyingRef = useRef(false);
  const [isPlaying, setIsPlaying] = useState(false);
  const [suspiciousRegions, setSuspiciousRegions] = useState<SuspiciousRegion[]>([]);
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(0);
  const [isWaveSurferReady, setIsWaveSurferReady] = useState(false);
  const threshold = 0.5; // 고정 기준: 0.5 이상이면 가짜(Spoof), 미만이면 진짜(Bonafide)

  useEffect(() => {
    console.log('📊 분석 결과 segments:', result.segments);
    console.log('📏 threshold:', threshold);
    const regions = mergeSuspiciousSegments(result.segments, threshold);
    console.log('🔍 생성된 suspicious regions:', regions);
    setSuspiciousRegions(regions);
  }, [result.segments]);

  // WaveSurfer 초기화 (audioFile이 변경될 때만)
  useEffect(() => {
    if (!waveformRef.current) return;

    isDestroyingRef.current = false;
    setIsWaveSurferReady(false);

    const ws = WaveSurfer.create({
      container: waveformRef.current,
      waveColor: '#94a3b8',
      progressColor: '#2563eb',
      cursorColor: '#2563eb',
      barWidth: 2,
      barGap: 1,
      barRadius: 2,
      height: 160,
      normalize: true,
      plugins: [],
    });

    const regionsPlugin = ws.registerPlugin(RegionsPlugin.create());
    regionsPluginRef.current = regionsPlugin;

    ws.on('ready', () => {
      if (!isDestroyingRef.current) {
        setDuration(ws.getDuration());
        setIsWaveSurferReady(true); // WaveSurfer 준비 완료
      }
    });

    ws.on('play', () => {
      if (!isDestroyingRef.current) setIsPlaying(true);
    });
    
    ws.on('pause', () => {
      if (!isDestroyingRef.current) setIsPlaying(false);
    });
    
    ws.on('timeupdate', (time) => {
      if (!isDestroyingRef.current) setCurrentTime(time);
    });

    // 파일 로드
    const url = URL.createObjectURL(audioFile);
    ws.load(url);

    wavesurferRef.current = ws;

    return () => {
      isDestroyingRef.current = true;
      wavesurferRef.current = null;
      regionsPluginRef.current = null;
      
      // WaveSurfer 정리를 비동기로 지연 처리
      setTimeout(() => {
        try {
          // 재생 중이면 중지
          if (ws && typeof ws.isPlaying === 'function' && ws.isPlaying()) {
            ws.pause();
          }
        } catch (e) {
          // 무시
        }
        
        // destroy는 더 긴 지연 후 호출
        setTimeout(() => {
          try {
            if (ws && typeof ws.destroy === 'function') {
              ws.destroy();
            }
          } catch (e) {
            // 무시
          }
        }, 200);
        
        // URL 해제
        setTimeout(() => {
          try {
            URL.revokeObjectURL(url);
          } catch (e) {
            // 무시
          }
        }, 300);
      }, 0);
    };
  }, [audioFile]);

  // 의심 구간 업데이트 (WaveSurfer 준비 완료 후에만)
  useEffect(() => {
    if (!isWaveSurferReady || !regionsPluginRef.current || !wavesurferRef.current || isDestroyingRef.current) return;

    try {
      // 기존 regions 제거
      regionsPluginRef.current.clearRegions();

      // 새로운 regions 추가
      console.log('🔴 의심 구간 추가:', suspiciousRegions);
      suspiciousRegions.forEach((region) => {
        if (!isDestroyingRef.current && regionsPluginRef.current) {
          regionsPluginRef.current.addRegion({
            start: region.start,
            end: region.end,
            color: 'rgba(220, 38, 38, 0.25)', // 연한 빨강색
            drag: false,
            resize: false,
          });
        }
      });
    } catch (error) {
      console.error('❌ regions 업데이트 오류:', error);
    }
  }, [suspiciousRegions, isWaveSurferReady]);

  const handlePlayPause = () => {
    wavesurferRef.current?.playPause();
  };

  const handleClose = () => {
    window.close();
  };

  return (
    <div className="min-h-screen bg-white flex flex-col items-center px-6 py-12">
      <h1 className="text-5xl font-semibold mb-12">음성 딥페이크 탐지</h1>

      {/* 결과 상태 */}
      <div className="flex items-center gap-6 mb-8">
        <div
          className={`px-6 py-2 rounded-full ${
            result.verdict === 'bonafide'
              ? 'bg-success'
              : 'bg-danger'
          }`}
        >
          <span className="text-white text-xl">
            {result.verdict === 'bonafide' ? 'Bonafide' : 'Spoof'}
          </span>
        </div>

        <div className="flex items-center gap-4 bg-[#f1f5f9] px-6 py-3 rounded-lg">
          <span className="text-3xl font-semibold">변조 탐지 점수</span>
          <span className="text-3xl font-semibold">{result.score.toFixed(2)}</span>
        </div>
      </div>

      {/* 파형 영역 */}
      <div className="w-full max-w-[1276px] bg-[#f8fafc] border border-[#e2e8f0] rounded-2xl p-6 mb-8">
        <div ref={waveformRef} className="mb-4" />
        <div className="flex justify-between text-3xl text-[#334155]">
          <span>{currentTime.toFixed(1)}s</span>
          <span>{duration.toFixed(1)}s</span>
        </div>
      </div>

      {/* 재생 컨트롤 */}
      <div className="mb-8">
        <button
          onClick={handlePlayPause}
          className="w-[120px] h-[120px] bg-primary rounded-full flex items-center justify-center hover:bg-primary-dark transition-colors shadow-lg"
        >
          {isPlaying ? (
            <span className="text-white text-5xl">⏸</span>
          ) : (
            <span className="text-white text-5xl ml-2">▶</span>
          )}
        </button>
      </div>

      {/* 의심 구간 리스트 */}
      <div className="w-full max-w-[1271px] bg-white border border-[#e2e8f0] rounded-2xl p-6 mb-8">
        <h3 className="text-3xl mb-6">의심 구간</h3>
        
        {suspiciousRegions.length === 0 ? (
          <p className="text-2xl text-[#64748b]">의심 구간이 없습니다.</p>
        ) : (
          <div className="space-y-4">
            {suspiciousRegions.map((region, index) => (
              <div key={index} className="border-b border-black pb-4">
                <div className="flex items-center justify-between">
                  <span className="text-2xl">
                    {region.start.toFixed(2)} - {region.end.toFixed(2)}
                  </span>
                  <span className="text-4xl">{region.maxScore.toFixed(2)}</span>
                </div>
              </div>
            ))}
          </div>
        )}
      </div>

      {/* 액션 버튼 */}
      <div className="flex gap-6">
        <button
          onClick={handleClose}
          className="w-[245px] h-[62px] rounded-lg border-2 border-gray-400 bg-white text-gray-700 text-4xl hover:bg-gray-50 transition-colors"
        >
          닫기
        </button>
        <button
          onClick={onReset}
          className="w-[245px] h-[62px] rounded-lg bg-primary text-white text-4xl hover:bg-primary-dark transition-colors"
        >
          다시 업로드
        </button>
      </div>
    </div>
  );
}



