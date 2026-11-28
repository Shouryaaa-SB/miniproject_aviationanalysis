import type {
  DashboardOverview, FlightsResponse, WeatherResponse,
  CongestionResponse, ReportsResponse, PredictResponse
} from '../types';

export const mockDashboardOverview: DashboardOverview = {
  kpis: {
    total_flights_analyzed: 58492,
    predicted_delayed_flights: 14230,
    average_predicted_delay_minutes: 4.4,
    high_risk_flights: 3812,
    model_roc_auc: 0.6227,
  },
  delay_trend: [
    { date: 'Jan', delayed: 2800, on_time: 8200 },
    { date: 'Feb', delayed: 2400, on_time: 7600 },
    { date: 'Mar', delayed: 3100, on_time: 8900 },
    { date: 'Apr', delayed: 2900, on_time: 9100 },
    { date: 'May', delayed: 3400, on_time: 9600 },
    { date: 'Jun', delayed: 3900, on_time: 10100 },
    { date: 'Jul', delayed: 4200, on_time: 10800 },
    { date: 'Aug', delayed: 4100, on_time: 10500 },
    { date: 'Sep', delayed: 3600, on_time: 9800 },
    { date: 'Oct', delayed: 3200, on_time: 9400 },
    { date: 'Nov', delayed: 2800, on_time: 8600 },
    { date: 'Dec', delayed: 3100, on_time: 8900 },
  ],
  airline_comparison: [
    { airline_code: 'NK', airline_name: 'Spirit Air Lines', delay_rate: 0.288 },
    { airline_code: 'WN', airline_name: 'Southwest Airlines', delay_rate: 0.183 },
    { airline_code: 'AA', airline_name: 'American Airlines', delay_rate: 0.176 },
    { airline_code: 'UA', airline_name: 'United Airlines', delay_rate: 0.200 },
    { airline_code: 'DL', airline_name: 'Delta Air Lines', delay_rate: 0.139 },
    { airline_code: 'B6', airline_name: 'JetBlue Airways', delay_rate: 0.219 },
    { airline_code: 'AS', airline_name: 'Alaska Airlines', delay_rate: 0.116 },
    { airline_code: 'HA', airline_name: 'Hawaiian Airlines', delay_rate: 0.098 },
  ],
  hourly_traffic: Array.from({ length: 24 }, (_, i) => ({
    hour: i,
    flight_count: Math.round(
      40 + 120 * Math.max(0, Math.sin(((i - 6) * Math.PI) / 14)) * (i >= 6 && i <= 22 ? 1 : 0.1)
    ),
  })),
  high_risk_flights: [
    { flight_number: 'WN1842', origin: 'ORD', destination: 'LAX', departure_time: '2015-06-15T08:30:00', delay_probability: 0.61, risk_level: 'HIGH', predicted_delay_minutes: 24.0 },
    { flight_number: 'AA0234', origin: 'JFK', destination: 'MIA', departure_time: '2015-06-15T09:15:00', delay_probability: 0.54, risk_level: 'HIGH', predicted_delay_minutes: 18.0 },
    { flight_number: 'UA1120', origin: 'ATL', destination: 'DFW', departure_time: '2015-06-15T10:00:00', delay_probability: 0.49, risk_level: 'HIGH', predicted_delay_minutes: 15.5 },
    { flight_number: 'DL0588', origin: 'DEN', destination: 'SFO', departure_time: '2015-06-15T11:30:00', delay_probability: 0.43, risk_level: 'HIGH', predicted_delay_minutes: 12.0 },
    { flight_number: 'NK2241', origin: 'LAS', destination: 'ORD', departure_time: '2015-06-15T12:45:00', delay_probability: 0.39, risk_level: 'HIGH', predicted_delay_minutes: 10.5 },
    { flight_number: 'B6445', origin: 'BOS', destination: 'JFK', departure_time: '2015-06-15T13:00:00', delay_probability: 0.26, risk_level: 'MODERATE', predicted_delay_minutes: 4.0 },
  ],
  weather_alerts: [
    { airport: 'ORD', condition: 'Demo alert — simulated conditions', severity: 'HIGH' },
    { airport: 'ATL', condition: 'Demo alert — wind gusts', severity: 'MODERATE' },
  ],
  congestion_alerts: [
    { airport: 'ATL', traffic_volume: 166, congestion_level: 'HIGH' },
    { airport: 'ORD', traffic_volume: 142, congestion_level: 'HIGH' },
    { airport: 'DFW', traffic_volume: 121, congestion_level: 'MODERATE' },
  ],
};

export const mockFlightsResponse: FlightsResponse = {
  total: 10,
  page: 1,
  page_size: 50,
  flights: [
    { flight_number: 'WN1842', airline_code: 'WN', airline_name: 'Southwest Airlines', origin: 'ORD', destination: 'LAX', departure_time: '2015-06-15T08:30:00', scheduled_duration_minutes: 240, distance_miles: 1744, delay_probability: 0.61, predicted_delay_minutes: 24.0, risk_level: 'HIGH', major_risk_factors: ['Airport congestion', 'Peak corridor volume'] },
    { flight_number: 'AA0234', airline_code: 'AA', airline_name: 'American Airlines', origin: 'JFK', destination: 'MIA', departure_time: '2015-06-15T09:15:00', scheduled_duration_minutes: 180, distance_miles: 1089, delay_probability: 0.54, predicted_delay_minutes: 20.0, risk_level: 'HIGH', major_risk_factors: ['Destination congestion', 'Peak hour departure'] },
    { flight_number: 'UA1120', airline_code: 'UA', airline_name: 'United Airlines', origin: 'ATL', destination: 'DFW', departure_time: '2015-06-15T10:00:00', scheduled_duration_minutes: 150, distance_miles: 732, delay_probability: 0.49, predicted_delay_minutes: 18.0, risk_level: 'HIGH', major_risk_factors: ['Airport congestion'] },
    { flight_number: 'DL0588', airline_code: 'DL', airline_name: 'Delta Air Lines', origin: 'DEN', destination: 'SFO', departure_time: '2015-06-15T11:30:00', scheduled_duration_minutes: 195, distance_miles: 967, delay_probability: 0.43, predicted_delay_minutes: 15.0, risk_level: 'HIGH', major_risk_factors: ['Route congestion'] },
    { flight_number: 'NK2241', airline_code: 'NK', airline_name: 'Spirit Air Lines', origin: 'LAS', destination: 'ORD', departure_time: '2015-06-15T12:45:00', scheduled_duration_minutes: 210, distance_miles: 1515, delay_probability: 0.39, predicted_delay_minutes: 12.0, risk_level: 'HIGH', major_risk_factors: ['Carrier delay history', 'Airport congestion'] },
    { flight_number: 'B6445', airline_code: 'B6', airline_name: 'JetBlue Airways', origin: 'BOS', destination: 'JFK', departure_time: '2015-06-15T13:00:00', scheduled_duration_minutes: 65, distance_miles: 187, delay_probability: 0.24, predicted_delay_minutes: 4.0, risk_level: 'MODERATE', major_risk_factors: ['Short turnaround corridor'] },
    { flight_number: 'AS0744', airline_code: 'AS', airline_name: 'Alaska Airlines', origin: 'SEA', destination: 'SFO', departure_time: '2015-06-15T07:00:00', scheduled_duration_minutes: 150, distance_miles: 679, delay_probability: 0.18, predicted_delay_minutes: 1.0, risk_level: 'MODERATE', major_risk_factors: ['Morning hub volume'] },
    { flight_number: 'HA0012', airline_code: 'HA', airline_name: 'Hawaiian Airlines', origin: 'LAX', destination: 'HNL', departure_time: '2015-06-15T22:00:00', scheduled_duration_minutes: 330, distance_miles: 2556, delay_probability: 0.11, predicted_delay_minutes: -4.0, risk_level: 'LOW', major_risk_factors: ['Nominal schedule'] },
    { flight_number: 'DL1988', airline_code: 'DL', airline_name: 'Delta Air Lines', origin: 'ATL', destination: 'JFK', departure_time: '2015-06-15T14:00:00', scheduled_duration_minutes: 150, distance_miles: 762, delay_probability: 0.14, predicted_delay_minutes: -2.0, risk_level: 'LOW', major_risk_factors: ['Nominal schedule'] },
    { flight_number: 'UA0881', airline_code: 'UA', airline_name: 'United Airlines', origin: 'SFO', destination: 'LAX', departure_time: '2015-06-15T15:30:00', scheduled_duration_minutes: 75, distance_miles: 337, delay_probability: 0.12, predicted_delay_minutes: -3.0, risk_level: 'LOW', major_risk_factors: ['Nominal schedule'] },
  ],
};

export const mockWeatherResponse: WeatherResponse = {
  weather_records: [
    { airport: 'ORD', timestamp: '2015-06-15T08:00:00', visibility_miles: 3.2, wind_speed_knots: 28, precipitation_inches: 0.8, condition: 'Heavy Rain', delay_risk_contribution: 0.38 },
    { airport: 'ATL', timestamp: '2015-06-15T08:00:00', visibility_miles: 6.5, wind_speed_knots: 34, precipitation_inches: 0.1, condition: 'Windy', delay_risk_contribution: 0.22 },
    { airport: 'DFW', timestamp: '2015-06-15T08:00:00', visibility_miles: 2.1, wind_speed_knots: 18, precipitation_inches: 0.3, condition: 'Fog', delay_risk_contribution: 0.29 },
    { airport: 'JFK', timestamp: '2015-06-15T08:00:00', visibility_miles: 8.5, wind_speed_knots: 12, precipitation_inches: 0.2, condition: 'Light Rain', delay_risk_contribution: 0.14 },
    { airport: 'LAX', timestamp: '2015-06-15T08:00:00', visibility_miles: 9.8, wind_speed_knots: 8, precipitation_inches: 0.0, condition: 'Clear', delay_risk_contribution: 0.03 },
    { airport: 'DEN', timestamp: '2015-06-15T08:00:00', visibility_miles: 7.2, wind_speed_knots: 22, precipitation_inches: 0.0, condition: 'Partly Cloudy', delay_risk_contribution: 0.11 },
  ],
  airport_summary: [
    { airport: 'ORD', avg_visibility: 5.4, avg_wind_speed: 18.2, total_precipitation: 2.4, weather_delay_rate: 0.31 },
    { airport: 'ATL', avg_visibility: 6.8, avg_wind_speed: 16.4, total_precipitation: 1.2, weather_delay_rate: 0.22 },
    { airport: 'DFW', avg_visibility: 7.1, avg_wind_speed: 14.8, total_precipitation: 1.8, weather_delay_rate: 0.19 },
    { airport: 'JFK', avg_visibility: 7.9, avg_wind_speed: 11.2, total_precipitation: 0.9, weather_delay_rate: 0.15 },
    { airport: 'LAX', avg_visibility: 9.2, avg_wind_speed: 7.6, total_precipitation: 0.1, weather_delay_rate: 0.06 },
    { airport: 'DEN', avg_visibility: 8.1, avg_wind_speed: 15.3, total_precipitation: 0.4, weather_delay_rate: 0.09 },
  ],
};

const DEMO_HUBS = [
  { airport: 'ATL', airport_name: 'Hartsfield-Jackson Atlanta', avg_daily_traffic: 1842, peak_hour: 19, avg_delay_rate: 0.14, congestion_alerts: 10 },
  { airport: 'ORD', airport_name: "O'Hare International", avg_daily_traffic: 1624, peak_hour: 17, avg_delay_rate: 0.22, congestion_alerts: 12 },
  { airport: 'DFW', airport_name: 'Dallas/Fort Worth', avg_daily_traffic: 1521, peak_hour: 18, avg_delay_rate: 0.19, congestion_alerts: 9 },
  { airport: 'LAX', airport_name: 'Los Angeles International', avg_daily_traffic: 1398, peak_hour: 11, avg_delay_rate: 0.16, congestion_alerts: 8 },
  { airport: 'DEN', airport_name: 'Denver International', avg_daily_traffic: 1102, peak_hour: 10, avg_delay_rate: 0.15, congestion_alerts: 7 },
];

export const mockCongestionResponse: CongestionResponse = {
  congestion_records: DEMO_HUBS.flatMap((hub, idx) =>
    Array.from({ length: 24 }, (_, h) => {
      const scale = Math.max(0.5, 1 - idx * 0.12);
      const dep = Math.round((25 + 55 * Math.max(0, Math.sin(((h - 6) * Math.PI) / 14))) * scale);
      const arr = Math.round((22 + 50 * Math.max(0, Math.sin(((h - 7) * Math.PI) / 14))) * scale);
      return {
        airport: hub.airport,
        hour: h,
        date: '2015-06-15',
        departure_count: dep,
        arrival_count: arr,
        total_traffic: dep + arr,
        congestion_level: h >= 16 && h <= 20 ? 'HIGH' : h >= 8 && h <= 15 ? 'MODERATE' : 'LOW' as 'HIGH' | 'MODERATE' | 'LOW',
        delay_rate: Number((hub.avg_delay_rate * (h >= 16 ? 1.3 : 0.8)).toFixed(3)),
      };
    })
  ),
  airport_summary: DEMO_HUBS,
};

export const mockReportsResponse: ReportsResponse = {
  total: 10,
  page: 1,
  page_size: 50,
  report_generated_at: '2015-06-15T14:30:00',
  reports: mockFlightsResponse.flights.map(f => ({
    flight_number: f.flight_number,
    airline_code: f.airline_code,
    airline_name: f.airline_name,
    origin: f.origin,
    destination: f.destination,
    departure_time: f.departure_time,
    delay_probability: f.delay_probability,
    predicted_delay_minutes: f.predicted_delay_minutes,
    risk_level: f.risk_level,
    major_risk_factors: f.major_risk_factors,
  })),
  airport_risk_summary: [
    { airport: 'ORD', high_risk_count: 48, moderate_risk_count: 112, low_risk_count: 230 },
    { airport: 'ATL', high_risk_count: 41, moderate_risk_count: 98, low_risk_count: 318 },
    { airport: 'DFW', high_risk_count: 36, moderate_risk_count: 87, low_risk_count: 290 },
    { airport: 'JFK', high_risk_count: 29, moderate_risk_count: 74, low_risk_count: 342 },
    { airport: 'LAX', high_risk_count: 18, moderate_risk_count: 61, low_risk_count: 428 },
  ],
};

export const mockPredictResponse: PredictResponse = {
  delay_probability: 0.42,
  predicted_delay_minutes: 14.0,
  risk_level: 'HIGH',
  confidence: 0.90,
  major_risk_factors: ['Demo Mode — connect backend for live LightGBM prediction'],
  feature_contributions: [
    { feature: 'Origin Hourly Departures', contribution: 0.31, direction: 'increase' },
    { feature: 'Departure Hour', contribution: 0.22, direction: 'increase' },
    { feature: 'Route Historical Delay Rate', contribution: 0.15, direction: 'increase' },
    { feature: 'Operating Carrier', contribution: 0.09, direction: 'decrease' },
    { feature: 'Flight Distance', contribution: 0.04, direction: 'decrease' },
  ],
  suggested_actions: [
    'Connect FastAPI backend on port 8000 for live LightGBM inference and TreeSHAP attributions.',
  ],
};
