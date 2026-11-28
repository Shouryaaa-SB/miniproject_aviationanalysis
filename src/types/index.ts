export type RiskLevel = 'LOW' | 'MODERATE' | 'HIGH';

export interface HealthResponse {
  status: string;
  model_loaded: boolean;
  version: string;
  timestamp: string;
}

export interface ReferenceItem {
  code: string;
  name: string;
}

export interface MetadataResponse {
  airlines: ReferenceItem[];
  airports: ReferenceItem[];
}

export interface KPIs {
  total_flights_analyzed: number;
  predicted_delayed_flights: number;
  average_predicted_delay_minutes: number;
  high_risk_flights: number;
  model_roc_auc: number;
}

export interface DelayTrendPoint {
  date: string;
  delayed: number;
  on_time: number;
}

export interface AirlineComparison {
  airline_code: string;
  airline_name: string;
  delay_rate: number;
}

export interface HourlyTrafficPoint {
  hour: number;
  flight_count: number;
}

export interface HighRiskFlight {
  flight_number: string;
  origin: string;
  destination: string;
  departure_time: string;
  delay_probability: number;
  risk_level: RiskLevel;
  predicted_delay_minutes: number;
}

export interface WeatherAlert {
  airport: string;
  condition: string;
  severity: RiskLevel;
}

export interface CongestionAlert {
  airport: string;
  traffic_volume: number;
  congestion_level: RiskLevel;
}

export interface DashboardOverview {
  kpis: KPIs;
  delay_trend: DelayTrendPoint[];
  airline_comparison: AirlineComparison[];
  hourly_traffic: HourlyTrafficPoint[];
  high_risk_flights: HighRiskFlight[];
  weather_alerts: WeatherAlert[];
  congestion_alerts: CongestionAlert[];
}

export interface Flight {
  flight_number: string;
  airline_code: string;
  airline_name: string;
  origin: string;
  destination: string;
  origin_name?: string;
  destination_name?: string;
  departure_time: string;
  scheduled_duration_minutes: number;
  distance_miles: number;
  delay_probability: number;
  predicted_delay_minutes: number;
  risk_level: RiskLevel;
  major_risk_factors: string[];
  actual_delay_minutes?: number;
  prediction_source?: string;
}

export interface FlightsResponse {
  total: number;
  page: number;
  page_size: number;
  flights: Flight[];
}

export interface PredictRequest {
  airline: string;
  origin: string;
  destination: string;
  departure_hour: number;
  day_of_week: number;
  month: number;
  day?: number;
  date?: string;
  scheduled_duration_minutes?: number;
  distance_miles?: number;
  visibility?: number;
  wind_speed?: number;
  precipitation?: number;
  airport_traffic?: number;
}

export interface FeatureContribution {
  feature: string;
  contribution: number;
  direction: 'increase' | 'decrease';
}

export interface PredictResponse {
  delay_probability: number;
  predicted_delay_minutes: number;
  risk_level: RiskLevel;
  confidence?: number;
  major_risk_factors: string[];
  feature_contributions: FeatureContribution[];
  suggested_actions: string[];
}

export interface WeatherRecord {
  airport: string;
  timestamp: string;
  visibility_miles: number;
  wind_speed_knots: number;
  precipitation_inches: number;
  condition: string;
  delay_risk_contribution: number;
}

export interface AirportWeatherSummary {
  airport: string;
  avg_visibility: number;
  avg_wind_speed: number;
  total_precipitation: number;
  weather_delay_rate: number;
}

export interface WeatherResponse {
  weather_records: WeatherRecord[];
  airport_summary: AirportWeatherSummary[];
}

export interface CongestionRecord {
  airport: string;
  hour: number;
  date: string;
  departure_count: number;
  arrival_count: number;
  total_traffic: number;
  congestion_level: RiskLevel;
  delay_rate: number;
}

export interface AirportCongestionSummary {
  airport: string;
  airport_name: string;
  avg_daily_traffic: number;
  peak_hour: number;
  avg_delay_rate: number;
  congestion_alerts: number;
}

export interface CongestionResponse {
  congestion_records: CongestionRecord[];
  airport_summary: AirportCongestionSummary[];
}

export interface ReportFlight {
  flight_number: string;
  airline_code: string;
  airline_name: string;
  origin: string;
  destination: string;
  origin_name?: string;
  destination_name?: string;
  departure_time: string;
  delay_probability: number;
  predicted_delay_minutes: number;
  risk_level: RiskLevel;
  major_risk_factors: string[];
  actual_delay_minutes?: number;
  prediction_source?: string;
}

export interface AirportRiskSummary {
  airport: string;
  high_risk_count: number;
  moderate_risk_count: number;
  low_risk_count: number;
}

export interface ReportsResponse {
  total: number;
  page: number;
  page_size: number;
  report_generated_at: string;
  reports: ReportFlight[];
  airport_risk_summary: AirportRiskSummary[];
}
