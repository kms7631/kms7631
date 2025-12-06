import type { Segment, SuspiciousRegion } from '@/types/api';

export function formatDuration(seconds: number): string {
  const mins = Math.floor(seconds / 60);
  const secs = Math.floor(seconds % 60);
  return `${mins.toString().padStart(2, '0')}:${secs.toString().padStart(2, '0')}`;
}

export function formatFileSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export function mergeSuspiciousSegments(
  segments: Segment[],
  threshold: number
): SuspiciousRegion[] {
  const suspicious = segments.filter(seg => seg.score >= threshold);
  
  if (suspicious.length === 0) return [];

  const merged: SuspiciousRegion[] = [];
  let current = {
    start: suspicious[0].start,
    end: suspicious[0].end,
    maxScore: suspicious[0].score,
  };

  for (let i = 1; i < suspicious.length; i++) {
    const seg = suspicious[i];
    
    // 겹치거나 인접한 경우 병합
    if (seg.start <= current.end + 0.5) {
      current.end = seg.end;
      current.maxScore = Math.max(current.maxScore, seg.score);
    } else {
      merged.push(current);
      current = {
        start: seg.start,
        end: seg.end,
        maxScore: seg.score,
      };
    }
  }
  
  merged.push(current);
  return merged;
}

export function validateAudioFile(file: File): { valid: boolean; error?: string } {
  const validExtensions = ['.wav', '.flac'];
  const fileName = file.name.toLowerCase();
  const extension = fileName.slice(fileName.lastIndexOf('.'));
  
  // 확장자 검증
  if (!validExtensions.includes(extension)) {
    return {
      valid: false,
      error: `지원되지 않는 파일 형식입니다. WAV 또는 FLAC 파일만 업로드 가능합니다. (현재: ${extension})`,
    };
  }

  // 파일 크기 검증
  const maxSize = 100 * 1024 * 1024; // 100MB
  if (file.size > maxSize) {
    const sizeMB = (file.size / (1024 * 1024)).toFixed(1);
    return {
      valid: false,
      error: `파일 크기가 너무 큽니다. 최대 100MB까지 업로드 가능합니다. (현재: ${sizeMB}MB)`,
    };
  }

  // 최소 크기 검증 (너무 작은 파일은 손상되었을 가능성)
  const minSize = 1024; // 1KB
  if (file.size < minSize) {
    return {
      valid: false,
      error: '파일이 너무 작습니다. 손상된 파일일 수 있습니다.',
    };
  }

  return { valid: true };
}

export function downloadCSV(segments: Segment[], filename: string = 'analysis_result.csv'): void {
  const headers = ['Start (s)', 'End (s)', 'Score'];
  const rows = segments.map(seg => [
    seg.start.toFixed(2),
    seg.end.toFixed(2),
    seg.score.toFixed(4),
  ]);

  const csvContent = [
    headers.join(','),
    ...rows.map(row => row.join(',')),
  ].join('\n');

  const blob = new Blob([csvContent], { type: 'text/csv;charset=utf-8;' });
  const link = document.createElement('a');
  const url = URL.createObjectURL(blob);
  
  link.setAttribute('href', url);
  link.setAttribute('download', filename);
  link.style.visibility = 'hidden';
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  URL.revokeObjectURL(url);
}

export function clsx(...classes: (string | boolean | undefined | null)[]): string {
  return classes.filter(Boolean).join(' ');
}



