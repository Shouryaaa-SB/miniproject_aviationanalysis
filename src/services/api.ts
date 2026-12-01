import axios from 'axios';
import type {
  HealthResponse, MetadataResponse, DashboardOverview, FlightsResponse,
  PredictRequest, PredictResponse, WeatherResponse,
  CongestionResponse, ReportsResponse
} from '../types';

const STORAGE_KEY = 'project131_api_base_url';
export const DEFAULT_API_BASE_URL = import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000/api/v1';

function readStoredBaseUrl(): string {
  try {
    const saved = window.localStorage.getItem(STORAGE_KEY);
    if (saved && saved.trim()) return saved.trim().replace(/\/+$/, '');
  } catch {
    // Ignore storage access errors
  }
  return DEFAULT_API_BASE_URL;
}

export const API_TIMEOUT_MS = 65000;

const client = axios.create({
  baseURL: readStoredBaseUrl(),
  timeout: API_TIMEOUT_MS,
  headers: { 'Content-Type': 'application/json' },
});

function isLocalApiUrl(url: string): boolean {
  return /^https?:\/\/(localhost|127\.0\.0\.1)(:\d+)?(\/|$)/i.test(url.trim());
}

function shouldRetryColdStart(err: any, baseUrl: string): boolean {
  const status = err?.response?.status;
  if (status === 502 || status === 503 || status === 504) return true;
  if (!isLocalApiUrl(baseUrl) && (!err?.response || err?.code === 'ECONNABORTED')) return true;
  return false;
}

client.interceptors.response.use(
  (res) => res,
  (err) => {
    console.error('[API Error]', err.message);
    return Promise.reject(err);
  }
);

export function getApiBaseUrl(): string {
  return client.defaults.baseURL || DEFAULT_API_BASE_URL;
}

export function setApiBaseUrl(url: string): string {
  const cleaned = url.trim().replace(/\/+$/, '') || DEFAULT_API_BASE_URL;
  client.defaults.baseURL = cleaned;
  try {
    window.localStorage.setItem(STORAGE_KEY, cleaned);
  } catch {
    // Ignore storage access errors
  }
  return cleaned;
}

export function resetApiBaseUrl(): string {
  client.defaults.baseURL = DEFAULT_API_BASE_URL;
  try {
    window.localStorage.removeItem(STORAGE_KEY);
  } catch {
    // Ignore storage access errors
  }
  return DEFAULT_API_BASE_URL;
}

export const api = {
  health: async (): Promise<HealthResponse> => {
    const baseUrl = getApiBaseUrl();
    const maxAttempts = 3;
    for (let attempt = 1; attempt <= maxAttempts; attempt++) {
      try {
        const res = await client.get('/health');
        return res.data;
      } catch (err) {
        if (attempt === maxAttempts || !shouldRetryColdStart(err, baseUrl)) {
          throw err;
        }
        await new Promise(resolve => setTimeout(resolve, 3000));
      }
    }
    throw new Error('Backend health check failed');
  },

  getMetadata: (): Promise<MetadataResponse> =>
    client.get('/metadata').then(r => r.data),

  getDashboard: (params?: { date_from?: string; date_to?: string; airline?: string }): Promise<DashboardOverview> =>
    client.get('/dashboard/overview', { params }).then(r => r.data),

  getFlights: (params?: {
    page?: number; page_size?: number; date_from?: string; date_to?: string;
    airline?: string; origin?: string; destination?: string;
    risk_level?: string; sort_by?: string; sort_order?: string; search?: string;
  }): Promise<FlightsResponse> =>
    client.get('/flights', { params }).then(r => r.data),

  predict: (payload: PredictRequest): Promise<PredictResponse> =>
    client.post('/predict', payload).then(r => r.data),

  getWeather: (params?: { airport?: string; date_from?: string; date_to?: string }): Promise<WeatherResponse> =>
    client.get('/weather', { params }).then(r => r.data),

  getCongestion: (params?: { airport?: string; date_from?: string; date_to?: string }): Promise<CongestionResponse> =>
    client.get('/airports/congestion', { params }).then(r => r.data),

  getReports: (params?: {
    date_from?: string; date_to?: string; airline?: string; origin?: string;
    destination?: string; risk_level?: string; search?: string;
    sort_by?: string; sort_order?: string; page?: number; page_size?: number; format?: string;
  }): Promise<ReportsResponse> =>
    client.get('/reports', { params }).then(r => r.data),
};
