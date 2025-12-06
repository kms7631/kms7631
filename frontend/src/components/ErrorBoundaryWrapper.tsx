'use client';

import { useEffect } from 'react';

export default function ErrorBoundaryWrapper({
  children,
}: {
  children: React.ReactNode;
}) {
  useEffect(() => {
    // 전역 에러 핸들러: AbortError를 무시
    const handleError = (event: ErrorEvent | Event) => {
      const error = (event as ErrorEvent).error;
      const message = (event as ErrorEvent).message;
      
      // AbortError 체크 (다양한 경우 처리)
      if (
        error?.name === 'AbortError' ||
        message?.includes('AbortError') ||
        message?.includes('signal is aborted') ||
        error?.toString().includes('AbortError')
      ) {
        event.preventDefault();
        event.stopPropagation();
        event.stopImmediatePropagation();
        console.log('AbortError caught and suppressed');
        return false;
      }
    };

    // 처리되지 않은 Promise rejection 핸들러
    const handleRejection = (event: PromiseRejectionEvent) => {
      const reason = event.reason;
      
      // AbortError 체크
      if (
        reason?.name === 'AbortError' ||
        reason?.toString().includes('AbortError') ||
        reason?.message?.includes('signal is aborted')
      ) {
        event.preventDefault();
        event.stopPropagation();
        console.log('AbortError in promise caught and suppressed');
        return false;
      }
    };

    // Next.js의 에러 핸들링을 오버라이드
    const originalConsoleError = console.error;
    console.error = (...args: any[]) => {
      const errorMessage = args.join(' ');
      if (
        errorMessage.includes('AbortError') ||
        errorMessage.includes('signal is aborted')
      ) {
        // AbortError는 무시
        return;
      }
      originalConsoleError.apply(console, args);
    };

    // 이벤트 리스너 등록 (capture phase에서 가장 먼저 처리)
    window.addEventListener('error', handleError, true);
    window.addEventListener('unhandledrejection', handleRejection, true);

    // 정리 함수
    return () => {
      window.removeEventListener('error', handleError, true);
      window.removeEventListener('unhandledrejection', handleRejection, true);
      console.error = originalConsoleError;
    };
  }, []);

  return <>{children}</>;
}


