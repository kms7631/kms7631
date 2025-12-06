import axios, { AxiosError } from 'axios';
import type { AnalysisResult, ApiError } from '@/types/api';

const API_BASE_URL = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000';

export class ApiClient {
  private static instance: ApiClient;

  private constructor() {}

  public static getInstance(): ApiClient {
    if (!ApiClient.instance) {
      ApiClient.instance = new ApiClient();
    }
    return ApiClient.instance;
  }

  async analyzeAudio(file: File, signal?: AbortSignal): Promise<AnalysisResult> {
    try {
      const formData = new FormData();
      formData.append('file', file);

      console.log('🚀 API 요청 시작:', `${API_BASE_URL}/api/analyze`);
      
      const response = await axios.post<AnalysisResult>(
        `${API_BASE_URL}/api/analyze`,
        formData,
        {
          headers: {
            'Content-Type': 'multipart/form-data',
          },
          timeout: 120000, // 2분 타임아웃
          signal, // AbortController 지원
        }
      );

      console.log('✅ API 응답 성공:', response.data);
      return response.data;
    } catch (error) {
      // AbortError는 사용자가 취소한 것이므로 별도 처리
      if (axios.isCancel(error) || (error instanceof Error && error.name === 'AbortError')) {
        throw new Error('분석이 취소되었습니다.');
      }
      
      if (axios.isAxiosError(error)) {
        const axiosError = error as AxiosError<ApiError>;
        console.error('❌ API 오류:', {
          status: axiosError.response?.status,
          statusText: axiosError.response?.statusText,
          detail: axiosError.response?.data?.detail,
          fullError: axiosError.response?.data
        });
        
        // 더 자세한 에러 메시지
        let errorMessage = '분석 중 오류가 발생했습니다.';
        
        if (axiosError.response?.status === 400) {
          errorMessage = axiosError.response?.data?.detail || '잘못된 파일 형식입니다. WAV 또는 FLAC 파일을 업로드해주세요.';
        } else if (axiosError.response?.status === 413) {
          errorMessage = '파일 크기가 너무 큽니다. 100MB 이하의 파일을 업로드해주세요.';
        } else if (axiosError.response?.status === 500) {
          errorMessage = axiosError.response?.data?.detail || '서버 오류가 발생했습니다. 다른 파일을 시도해보세요.';
        } else {
          errorMessage = axiosError.response?.data?.detail || axiosError.message || errorMessage;
        }
        
        throw new Error(errorMessage);
      }
      
      console.error('❌ 알 수 없는 오류:', error);
      throw new Error('알 수 없는 오류가 발생했습니다.');
    }
  }

  async healthCheck(): Promise<boolean> {
    try {
      const response = await axios.get(`${API_BASE_URL}/health`);
      return response.status === 200;
    } catch {
      return false;
    }
  }
}

export const apiClient = ApiClient.getInstance();



