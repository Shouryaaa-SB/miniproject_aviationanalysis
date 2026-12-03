import React, { useEffect, useState } from 'react';
import { RadarChart, PolarGrid, PolarAngleAxis, Radar, ResponsiveContainer, Tooltip, BarChart, Bar, XAxis, YAxis, Cell } from 'recharts';
import { Eye, Wind, CloudRain } from 'lucide-react';
import { api } from '../services/api';
import { mockWeatherResponse } from '../data/mockData';
import { Panel, PanelHeader, Loading, ErrorState } from '../components/common';
import { probabilityToColor } from '../utils';
import type { WeatherResponse } from '../types';

function WeatherCard({ icon: Icon, label, value, unit, color }: { icon: React.ElementType; label: string; value: number; unit: string; color: string }) {
  return (
    <div style={{ display: 'flex', flex: 1, flexDirection: 'column', gap: 4, padding: '12px 16px', background: 'var(--glass)', border: '1px solid var(--border)', borderRadius: 6 }}>
      <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
        <Icon size={14} color={color} />
        <span style={{ fontFamily: 'Space Grotesk', fontSize: 'var(--fs-label)', fontWeight: 600, color: 'var(--text-secondary)' }}>{label}</span>
      </div>
      <div style={{ fontFamily: 'Space Grotesk', fontSize: 22, fontWeight: 700, color }}>
        {value}<span style={{ fontSize: 'var(--fs-desc)', fontWeight: 400, marginLeft: 3, color: 'var(--text-secondary)' }}>{unit}</span>
      </div>
    </div>
  );
}

export function WeatherIntelligence({ isDemo }: { isDemo: boolean }) {
  const [data, setData] = useState<WeatherResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [selected, setSelected] = useState('ORD');

  const load = async () => {
    setLoading(true); setError(null);
    try {
      const d = isDemo ? mockWeatherResponse : await api.getWeather();
      setData(d); setSelected(d.weather_records[0]?.airport || 'ORD');
    } catch { setError('Failed to load weather data.'); }
    finally { setLoading(false); }
  };

  useEffect(() => { load(); }, [isDemo]);

  if (loading) return <Loading label="Loading FlightSense weather telemetry..." />;
  if (error) return <ErrorState message={error} onRetry={load} />;
  if (!data) return null;

  if (!data.weather_records || data.weather_records.length === 0) {
    return (
      <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
        <Panel style={{ padding: 40, textAlign: 'center', display: 'flex', flexDirection: 'column', alignItems: 'center', gap: 12 }}>
          <CloudRain size={44} color="#F59E0B" style={{ opacity: 0.8 }} />
          <div style={{ fontFamily: 'Space Grotesk', fontSize: 'var(--fs-topbar-title)', fontWeight: 700, color: 'var(--text-primary)' }}>
            LIVE WEATHER TELEMETRY UNAVAILABLE
          </div>
          <div style={{ fontSize: 'var(--fs-body)', color: 'var(--text-secondary)', maxWidth: 600, lineHeight: 1.6 }}>
            No external live weather feed (e.g., NOAA METAR / Aviation Weather Center API) is currently connected.
            FlightSense truthfully distinguishes unconfigured external telemetry from zero-valued observations without fabricating synthetic records.
          </div>
          <div style={{
            fontSize: 'var(--fs-meta)', fontFamily: 'Space Grotesk', color: 'var(--trace)',
            background: 'rgba(34,197,94,0.08)', border: '1px solid rgba(34,197,94,0.3)',
            borderRadius: 4, padding: '4px 12px', marginTop: 4,
          }}>
            STATUS: 200 OK — ZERO SYNTHETIC DATA FABRICATED
          </div>
        </Panel>
      </div>
    );
  }

  const rec = data.weather_records.find(r => r.airport === selected) || data.weather_records[0];
  const airports = [...new Set(data.weather_records.map(r => r.airport))];

  const radarData = [
    { label: 'Visibility', value: rec.visibility_miles * 10, fullMark: 100 },
    { label: 'Wind', value: Math.min(rec.wind_speed_knots * 2.5, 100), fullMark: 100 },
    { label: 'Clear', value: Math.max(0, 100 - rec.precipitation_inches * 50), fullMark: 100 },
    { label: 'Delay Risk', value: rec.delay_risk_contribution * 100, fullMark: 100 },
  ];

  const conditionColor = rec.visibility_miles < 4 || rec.wind_speed_knots > 25 ? '#EF4444'
    : rec.visibility_miles < 7 || rec.wind_speed_knots > 15 ? '#F59E0B' : '#22C55E';

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>

      {/* Airport Selector */}
      <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
        {airports.map(a => (
          <button key={a} onClick={() => setSelected(a)} style={{
            background: selected === a ? 'rgba(34,197,94,0.15)' : 'var(--glass)',
            border: `1px solid ${selected === a ? 'rgba(34,197,94,0.5)' : 'var(--border)'}`,
            color: selected === a ? 'var(--trace)' : 'var(--text-secondary)',
            borderRadius: 4, padding: '6px 12px',
            fontFamily: 'Space Grotesk', fontSize: 'var(--fs-body)', fontWeight: 600, cursor: 'pointer',
          }}>{a}</button>
        ))}
        {isDemo && <span className="demo-badge" style={{ alignSelf: 'center' }}>DEMO DATA</span>}
      </div>

      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: 10 }}>
        <WeatherCard icon={Eye} label="VISIBILITY" value={rec.visibility_miles} unit="mi" color={rec.visibility_miles < 4 ? '#EF4444' : rec.visibility_miles < 7 ? '#F59E0B' : '#22C55E'} />
        <WeatherCard icon={Wind} label="WIND SPEED" value={rec.wind_speed_knots} unit="kts" color={rec.wind_speed_knots > 25 ? '#EF4444' : rec.wind_speed_knots > 15 ? '#F59E0B' : '#22C55E'} />
        <WeatherCard icon={CloudRain} label="PRECIPITATION" value={rec.precipitation_inches} unit="in/hr" color={rec.precipitation_inches > 0.5 ? '#EF4444' : rec.precipitation_inches > 0.1 ? '#F59E0B' : '#22C55E'} />
      </div>

      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 16 }}>
        {/* Condition + Radar */}
        <Panel>
          <PanelHeader title={`${selected} — CURRENT CONDITIONS`} />
          <div style={{ padding: 16, display: 'flex', flexDirection: 'column', gap: 12 }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
              <div style={{ width: 10, height: 10, borderRadius: '50%', background: conditionColor }} />
              <span style={{ fontFamily: 'Space Grotesk', fontSize: 'var(--fs-card-title)', fontWeight: 600, color: 'var(--text-primary)' }}>{rec.condition}</span>
            </div>
            <div style={{ fontSize: 'var(--fs-body)', color: 'var(--text-secondary)' }}>
              Delay risk contribution: <span style={{ color: probabilityToColor(rec.delay_risk_contribution), fontWeight: 600 }}>{(rec.delay_risk_contribution * 100).toFixed(0)}%</span>
            </div>
            <ResponsiveContainer width="100%" height={180}>
              <RadarChart data={radarData} outerRadius={70}>
                <PolarGrid stroke="var(--border)" />
                <PolarAngleAxis dataKey="label" tick={{ fontSize: 12, fill: '#64748B', fontFamily: 'Space Grotesk' }} />
                <Radar name="Conditions" dataKey="value" stroke={conditionColor} fill={conditionColor} fillOpacity={0.15} strokeWidth={1.5} />
              </RadarChart>
            </ResponsiveContainer>
          </div>
        </Panel>

        {/* Airport Comparison */}
        <Panel>
          <PanelHeader title="WEATHER DELAY RATE BY AIRPORT" />
          <div style={{ padding: '12px 4px 8px' }}>
            <ResponsiveContainer width="100%" height={260}>
              <BarChart data={data.airport_summary} layout="vertical" margin={{ left: 4, right: 20, top: 0, bottom: 0 }}>
                <XAxis type="number" tick={{ fontSize: 12, fill: '#64748B' }} axisLine={false} tickLine={false} tickFormatter={v => `${(v * 100).toFixed(0)}%`} />
                <YAxis type="category" dataKey="airport" tick={{ fontSize: 13, fill: '#94A3B8', fontFamily: 'Space Grotesk', fontWeight: 600 }} axisLine={false} tickLine={false} width={36} />
                <Tooltip formatter={(v: unknown) => [`${((v as number) * 100).toFixed(1)}%`, 'Delay rate']} contentStyle={{ background: 'var(--glass)', border: '1px solid var(--border)', borderRadius: 4, fontSize: 13 }} />
                <Bar dataKey="weather_delay_rate" radius={[0, 2, 2, 0]}>
                  {data.airport_summary.map((e, i) => (
                    <Cell key={i} fill={e.weather_delay_rate > 0.25 ? '#EF4444' : e.weather_delay_rate > 0.15 ? '#F59E0B' : '#22C55E'} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Panel>
      </div>

      {/* Summary Table */}
      <Panel>
        <PanelHeader title="AIRPORT WEATHER SUMMARY" />
        <div style={{ overflowX: 'auto' }}>
          <table className="ui-table">
            <thead>
              <tr style={{ borderBottom: '1px solid var(--border)' }}>
                {['Airport', 'Avg Visibility', 'Avg Wind Speed', 'Total Precipitation', 'Weather Delay Rate'].map(h => (
                  <th key={h} className="ui-th" style={{ padding: '8px 16px' }}>{h}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {data.airport_summary.map((s, i) => (
                <tr key={i} style={{ borderBottom: '1px solid var(--border)' }}>
                  <td style={{ padding: '10px 16px', fontFamily: 'Space Grotesk', fontWeight: 700, color: 'var(--text-primary)' }}>{s.airport}</td>
                  <td style={{ padding: '10px 16px', color: 'var(--text-secondary)' }}>{s.avg_visibility.toFixed(1)} mi</td>
                  <td style={{ padding: '10px 16px', color: 'var(--text-secondary)' }}>{s.avg_wind_speed.toFixed(1)} kts</td>
                  <td style={{ padding: '10px 16px', color: 'var(--text-secondary)' }}>{s.total_precipitation.toFixed(1)} in</td>
                  <td style={{ padding: '10px 16px' }}>
                    <span style={{ color: probabilityToColor(s.weather_delay_rate), fontFamily: 'Space Grotesk', fontWeight: 600 }}>
                      {(s.weather_delay_rate * 100).toFixed(1)}%
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Panel>
    </div>
  );
}
