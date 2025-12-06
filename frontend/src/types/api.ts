export type Verdict = 'bonafide' | 'spoof';

export interface Segment {
  start: number;
  end: number;
  score: number;
}

export interface EERBenchmark {
  LA: number;
  DF_quick: number;
}

export interface AnalysisResult {
  verdict: Verdict;
  score: number;
  threshold: number;
  eer_benchmark: EERBenchmark;
  segments: Segment[];
}

export interface AudioFileInfo {
  name: string;
  duration: number;
  sampleRate: number;
  size: number;
}

export interface SuspiciousRegion {
  start: number;
  end: number;
  maxScore: number;
}

export interface ApiError {
  detail: string;
  status?: number;
}



