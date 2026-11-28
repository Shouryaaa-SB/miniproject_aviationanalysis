import React, { useEffect, useState } from 'react';
import {
  AreaChart, Area, BarChart, Bar, XAxis, YAxis,
  Tooltip, ResponsiveContainer, Cell
} from 'recharts';
import { TrendingUp, Clock, AlertTriangle, Activity } from 'lucide-react';
import { api } from '../services/api';
import { mockDashboardOverview } from '../data/mockData';
import { Panel, PanelHeader, Loading, ErrorState, RiskBadge } from '../components/common';
import { formatNumber, formatPercent, formatTime, probabilityToColor, formatSignedDelay, delayColor } from '../utils';
import type { DashboardOverview, ReferenceItem } from '../types';

function RadarScope() {
  return (
    <svg viewBox="0 0 80 80" width={64} height={64} style={{ opacity: 0.6 }}>
      <circle cx="40" cy="40" r="36" fill="none" stroke="#22C55E" strokeWidth="0.5" />
      <circle cx="40" cy="40" r="24" fill="none" stroke="#22C55E" strokeWidth="0.5" />
      <circle cx="40" cy="40" r="12" fill="none" stroke="#22C55E" strokeWidth="0.5" />
      <circle cx="40" cy="40" r="3" fill="#22C55E" />
      <line x1="40" y1="4" x2="40" y2="76" stroke="#22C55E" strokeWidth="0.4" />
      <line x1="4" y1="40" x2="76" y2="40" stroke="#22C55E" strokeWidth="0.4" />
      <g className="radar-sweep" style={{ transformOrigin: '40px 40px' }}>
        <path d="M40 40 L76 40 A36 36 0 0 0 40 4 Z" fill="url(#sweep)" opacity="0.4" />
        <line x1="40" y1="40" x2="76" y2="40" stroke="#22C55E" strokeWidth="1.5" />
        <defs>
          <radialGradient id="sweep" cx="0%" cy="50%">
            <stop offset="0%" stopColor="#22C55E" stopOpacity="0.5" />
            <stop offset="100%" stopColor="#22C55E" stopOpacity="0" />
          </radialGradient>
        </defs>
      </g>
      <circle cx="62" cy="30" r="2" fill="#22C55E" opacity="0.9" />
      <circle cx="28" cy="58" r="1.5" fill="#F59E0B" opacity="0.8" />
      <circle cx="50" cy="52" r="2" fill="#EF4444" opacity="0.9" />
      <circle cx="22" cy="38" r="1.5" fill="#22C55E" opacity="0.7" />
    </svg>
  );
}

function KPICard({ label, value, sub, icon: Icon, accent }: {
  label: string; value: string; sub?: string;
  icon: React.ElementType; accent: string;
}) {
  return (
    <Panel style={{ padding: '14px 16px', display: 'flex', flexDirection: 'column', gap: 8 }}>
      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
        <span style={{ fontFamily: 'Space Grotesk', fontSize: 11, color: 'var(--text-secondary)', fontWeight: 500 }}>{label}</span>
        <Icon size={14} color={accent} strokeWidth={1.5} />
      </div>
      <div style={{ fontFamily: 'Space Grotesk', fontSize: 26, fontWeight: 700, color: 'var(--text-primary)', lineHeight: 1 }}>
        {value}
      </div>
      {sub && <div style={{ fontSize: 11, color: 'var(--text-secondary)' }}>{sub}</div>}
    </Panel>
  );
}

const CustomTooltip = ({ active, payload, label }: any) => {
  if (!active || !payload?.length) return null;
  return (
    <div style={{ background: 'var(--glass)', border: '1px solid var(--border)', borderRadius: 4, padding: '8px 12px', fontSize: 12 }}>
      <div style={{ color: 'var(--text-secondary)', marginBottom: 4, fontFamily: 'Space Grotesk' }}>{label}</div>
      {payload.map((p: any) => (
        <div key={p.name} style={{ color: p.color, display: 'flex', gap: 6 }}>
          <span>{p.name}:</span>
          <span style={{ fontWeight: 600 }}>{formatNumber(p.value)}</span>
        </div>
      ))}
    </div>
  );
};

const DEFAULT_AIRLINES: ReferenceItem[] = [
  { code: 'AA', name: 'American Airlines Inc.' },
  { code: 'AS', name: 'Alaska Airlines Inc.' },
  { code: 'B6', name: 'JetBlue Airways' },
  { code: 'DL', name: 'Delta Air Lines Inc.' },
  { code: 'EV', name: 'Atlantic Southeast Airlines' },
  { code: 'F9', name: 'Frontier Airlines Inc.' },
  { code: 'HA', name: 'Hawaiian Airlines Inc.' },
  { code: 'MQ', name: 'American Eagle Airlines Inc.' },
  { code: 'NK', name: 'Spirit Air Lines' },
  { code: 'OO', name: 'Skywest Airlines Inc.' },
  { code: 'UA', name: 'United Air Lines Inc.' },
  { code: 'US', name: 'US Airways Inc.' },
  { code: 'VX', name: 'Virgin America' },
  { code: 'WN', name: 'Southwest Airlines Co.' },
];

export function CommandCenter({ isDemo }: { isDemo: boolean }) {
  const [data, setData] = useState<DashboardOverview | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [airlineFilter, setAirlineFilter] = useState('');
  const [airlines, setAirlines] = useState<ReferenceItem[]>(DEFAULT_AIRLINES);

  useEffect(() => {
    if (isDemo) {
      setAirlines(DEFAULT_AIRLINES);
      return;
    }
    api.getMetadata()
      .then(meta => {
        if (meta.airlines?.length) setAirlines(meta.airlines);
      })
      .catch(() => {});
  }, [isDemo]);

  const load = async (airline = airlineFilter) => {
    setLoading(true); setError(null);
    try {
      const d = isDemo
        ? mockDashboardOverview
        : await api.getDashboard(airline ? { airline } : undefined);
      setData(d);
    } catch {
      setError('Failed to load dashboard data.');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => { load(airlineFilter); }, [isDemo, airlineFilter]);

  if (loading) return <Loading label="Loading Command Center..." />;
  if (error) return <ErrorState message={error} onRetry={() => load(airlineFilter)} />;
  if (!data) return null;

  const { kpis, delay_trend, airline_comparison, hourly_traffic, high_risk_flights, weather_alerts, congestion_alerts } = data;
  const delayedShare = kpis.total_flights_analyzed > 0
    ? kpis.predicted_delayed_flights / kpis.total_flights_analyzed
    : 0;

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>

      {/* Hero Header */}
      <div style={{
        background: 'var(--glass)',
        border: '1px solid var(--border)',
        borderRadius: 6,
        padding: '16px 20px',
        display: 'flex',
        alignItems: 'center',
        flexWrap: 'wrap',
        gap: 20,
      }}>
        <RadarScope />
        <div style={{ flex: 1, minWidth: 260 }}>
          <h2 style={{ fontFamily: 'Space Grotesk', fontSize: 18, fontWeight: 700, margin: 0, color: 'var(--text-primary)' }}>
            Aviation Operations — Overview
          </h2>
          <p style={{ margin: '4px 0 0', fontSize: 12, color: 'var(--text-secondary)' }}>
            Predictive delay risk assessments across {formatNumber(kpis.total_flights_analyzed)} analyzed flight operations.
            Model ROC-AUC: <span style={{ color: 'var(--trace)', fontWeight: 600 }}>{kpis.model_roc_auc.toFixed(3)}</span>
          </p>
        </div>
        {isDemo ? (
          <div className="demo-badge" style={{ marginLeft: 'auto' }}>DEMO DATA</div>
        ) : (
          <div style={{ marginLeft: 'auto', display: 'flex', alignItems: 'center', gap: 8 }}>
            <label htmlFor="command-center-airline" style={{ fontSize: 11, fontFamily: 'Space Grotesk', color: 'var(--text-secondary)', fontWeight: 600 }}>
              CARRIER FILTER
            </label>
            <select
              id="command-center-airline"
              value={airlineFilter}
              onChange={e => setAirlineFilter(e.target.value)}
              style={{
                background: 'var(--ink)', border: '1px solid var(--border)', borderRadius: 4,
                padding: '6px 10px', fontSize: 12, color: 'var(--text-primary)', outline: 'none',
              }}
            >
              <option value="">All Airlines</option>
              {airlines.map(a => (
                <option key={a.code} value={a.code}>{a.code} — {a.name}</option>
              ))}
            </select>
          </div>
        )}
      </div>

      {/* KPIs */}
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(5, 1fr)', gap: 10 }}>
        <KPICard label="Flights Analyzed" value={formatNumber(kpis.total_flights_analyzed)} icon={Activity} accent="#22C55E" />
        <KPICard label="Predicted Delays" value={formatNumber(kpis.predicted_delayed_flights)} sub={formatPercent(delayedShare) + ' of total'} icon={TrendingUp} accent="#94A3B8" />
        <KPICard label="Avg. Predicted Delay" value={`${kpis.average_predicted_delay_minutes} min`} icon={Clock} accent="#F59E0B" />
        <KPICard label="High-Risk Flights" value={formatNumber(kpis.high_risk_flights)} icon={AlertTriangle} accent="#EF4444" />
        <KPICard label="Model ROC-AUC" value={kpis.model_roc_auc.toFixed(3)} sub="Classifier stability" icon={Activity} accent="#22C55E" />
      </div>

      {/* Charts Row */}
      <div style={{ display: 'grid', gridTemplateColumns: '2fr 1fr', gap: 10 }}>
        {/* Delay Trend */}
        <Panel>
          <PanelHeader title="DELAY TREND — 2015 (Monthly)" />
          <div style={{ padding: '12px 4px 8px' }}>
            <ResponsiveContainer width="100%" height={180}>
              <AreaChart data={delay_trend} margin={{ left: 0, right: 8, top: 4, bottom: 0 }}>
                <defs>
                  <linearGradient id="delayed" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#EF4444" stopOpacity={0.3} />
                    <stop offset="95%" stopColor="#EF4444" stopOpacity={0} />
                  </linearGradient>
                  <linearGradient id="ontime" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#22C55E" stopOpacity={0.2} />
                    <stop offset="95%" stopColor="#22C55E" stopOpacity={0} />
                  </linearGradient>
                </defs>
                <XAxis dataKey="date" tick={{ fontSize: 10, fill: '#64748B', fontFamily: 'Inter' }} axisLine={false} tickLine={false} />
                <YAxis tick={{ fontSize: 10, fill: '#64748B', fontFamily: 'Inter' }} axisLine={false} tickLine={false} width={40} tickFormatter={v => `${(v / 1000).toFixed(0)}k`} />
                <Tooltip content={<CustomTooltip />} />
                <Area type="monotone" dataKey="on_time" name="On Time" stroke="#22C55E" strokeWidth={1.5} fill="url(#ontime)" />
                <Area type="monotone" dataKey="delayed" name="Delayed" stroke="#EF4444" strokeWidth={1.5} fill="url(#delayed)" />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </Panel>

        {/* Airline Delay Rate */}
        <Panel>
          <PanelHeader title="AIRLINE DELAY RATE" />
          <div style={{ padding: '12px 4px 8px' }}>
            <ResponsiveContainer width="100%" height={180}>
              <BarChart data={airline_comparison} layout="vertical" margin={{ left: 4, right: 16, top: 0, bottom: 0 }}>
                <XAxis type="number" tick={{ fontSize: 10, fill: '#64748B' }} axisLine={false} tickLine={false} tickFormatter={v => `${(v * 100).toFixed(0)}%`} />
                <YAxis type="category" dataKey="airline_code" tick={{ fontSize: 10, fill: '#64748B', fontFamily: 'Space Grotesk' }} axisLine={false} tickLine={false} width={28} />
                <Tooltip content={({ active, payload }) => active && payload?.length ? (
                  <div style={{ background: 'var(--glass)', border: '1px solid var(--border)', borderRadius: 4, padding: '6px 10px', fontSize: 11 }}>
                    <div style={{ color: 'var(--text-primary)', fontWeight: 600 }}>{payload[0]?.payload?.airline_name}</div>
                    <div style={{ color: '#94A3B8' }}>Delay rate: {formatPercent(payload[0]?.value as number)}</div>
                  </div>
                ) : null} />
                <Bar dataKey="delay_rate" radius={[0, 2, 2, 0]}>
                  {airline_comparison.map((entry, i) => (
                    <Cell key={i} fill={entry.delay_rate > 0.28 ? '#EF4444' : entry.delay_rate > 0.20 ? '#F59E0B' : '#22C55E'} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Panel>
      </div>

      {/* Hourly Traffic + Alerts row */}
      <div style={{ display: 'grid', gridTemplateColumns: '2fr 1fr', gap: 10 }}>
        {/* Hourly Traffic */}
        <Panel>
          <PanelHeader title="HOURLY AIRPORT TRAFFIC VOLUME" />
          <div style={{ padding: '12px 4px 8px' }}>
            <ResponsiveContainer width="100%" height={140}>
              <BarChart data={hourly_traffic} margin={{ left: 0, right: 8, top: 0, bottom: 0 }}>
                <XAxis dataKey="hour" tick={{ fontSize: 9, fill: '#64748B' }} axisLine={false} tickLine={false} tickFormatter={h => `${h}h`} interval={2} />
                <YAxis tick={{ fontSize: 9, fill: '#64748B' }} axisLine={false} tickLine={false} width={28} />
                <Tooltip content={({ active, payload }) => active && payload?.length ? (
                  <div style={{ background: 'var(--glass)', border: '1px solid var(--border)', borderRadius: 4, padding: '6px 10px', fontSize: 11 }}>
                    <div style={{ color: 'var(--text-secondary)' }}>Hour {payload[0]?.payload?.hour}:00</div>
                    <div style={{ color: 'var(--trace)', fontWeight: 600 }}>{payload[0]?.value} flights</div>
                  </div>
                ) : null} />
                <Bar dataKey="flight_count" fill="#22C55E" opacity={0.6} radius={[2, 2, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Panel>

        {/* Alerts */}
        <Panel style={{ display: 'flex', flexDirection: 'column' }}>
          <PanelHeader title="ACTIVE ALERTS" />
          <div style={{ padding: '8px 0', flex: 1, overflow: 'auto' }}>
            {[...weather_alerts.map(a => ({ ...a, type: 'weather' })), ...congestion_alerts.map(a => ({ ...a, type: 'congestion', condition: `Traffic vol. ${a.traffic_volume}`, severity: a.congestion_level }))].map((a, i) => (
              <div key={i} style={{
                display: 'flex', alignItems: 'flex-start', gap: 10,
                padding: '7px 16px',
                borderBottom: i < 4 ? '1px solid var(--border)' : 'none',
              }}>
                <span style={{
                  fontFamily: 'Space Grotesk', fontWeight: 700, fontSize: 11,
                  color: 'var(--ink)', background: a.severity === 'HIGH' ? '#EF4444' : '#F59E0B',
                  padding: '1px 5px', borderRadius: 2, flexShrink: 0,
                }}>{a.airport}</span>
                <div>
                  <div style={{ fontSize: 11, color: 'var(--text-primary)' }}>{a.condition}</div>
                  <div style={{ fontSize: 10, color: 'var(--text-secondary)', marginTop: 1 }}>
                    {a.type === 'weather' ? 'Weather' : 'Congestion'}
                  </div>
                </div>
              </div>
            ))}
          </div>
        </Panel>
      </div>

      {/* High Risk Flights Table */}
      <Panel>
        <PanelHeader title="HIGH-RISK FLIGHTS" action={
          <span style={{ fontSize: 11, color: 'var(--text-secondary)' }}>Showing top 6 by delay probability</span>
        } />
        <div style={{ overflowX: 'auto' }}>
          <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: 12 }}>
            <thead>
              <tr style={{ borderBottom: '1px solid var(--border)' }}>
                {['Flight', 'Route', 'Departure', 'Delay Prob.', 'Est. Delay', 'Risk'].map(h => (
                  <th key={h} style={{ padding: '8px 16px', textAlign: 'left', fontFamily: 'Space Grotesk', fontSize: 10, fontWeight: 600, color: 'var(--text-secondary)', letterSpacing: '0.04em' }}>{h}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {high_risk_flights.map((f, i) => (
                <tr key={i} style={{ borderBottom: '1px solid var(--border)', transition: 'background 0.1s' }}
                  onMouseEnter={e => (e.currentTarget.style.background = 'rgba(255,255,255,0.03)')}
                  onMouseLeave={e => (e.currentTarget.style.background = 'transparent')}
                >
                  <td style={{ padding: '10px 16px', fontFamily: 'Space Grotesk', fontWeight: 600, color: 'var(--text-primary)' }}>{f.flight_number}</td>
                  <td style={{ padding: '10px 16px', color: 'var(--text-secondary)' }}>
                    <span style={{ color: 'var(--text-primary)' }}>{f.origin}</span>
                    <span style={{ margin: '0 6px', opacity: 0.4 }}>→</span>
                    <span style={{ color: 'var(--text-primary)' }}>{f.destination}</span>
                  </td>
                  <td style={{ padding: '10px 16px', color: 'var(--text-secondary)' }}>{formatTime(f.departure_time)}</td>
                  <td style={{ padding: '10px 16px' }}>
                    <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                      <div style={{ width: 60, height: 4, background: 'var(--border)', borderRadius: 2 }}>
                        <div style={{ width: `${f.delay_probability * 100}%`, height: '100%', background: probabilityToColor(f.delay_probability), borderRadius: 2 }} />
                      </div>
                      <span style={{ color: probabilityToColor(f.delay_probability), fontWeight: 600, fontFamily: 'Space Grotesk', fontSize: 11 }}>
                        {formatPercent(f.delay_probability)}
                      </span>
                    </div>
                  </td>
                  <td style={{ padding: '10px 16px', fontFamily: 'Space Grotesk', color: delayColor(f.predicted_delay_minutes) }}>
                    {formatSignedDelay(f.predicted_delay_minutes)}
                  </td>
                  <td style={{ padding: '10px 16px' }}><RiskBadge level={f.risk_level} /></td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Panel>
    </div>
  );
}
