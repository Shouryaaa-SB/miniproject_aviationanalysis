import React, { useEffect, useState } from 'react';
import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, Cell, LineChart, Line, Legend } from 'recharts';
import { api } from '../services/api';
import { mockCongestionResponse } from '../data/mockData';
import { Panel, PanelHeader, Loading, ErrorState, RiskBadge } from '../components/common';
import { formatNumber } from '../utils';
import type { CongestionResponse } from '../types';

function StatCard({ label, value, sub }: { label: string; value: string; sub?: string }) {
  return (
    <div style={{ flex: 1, background: 'var(--glass)', border: '1px solid var(--border)', borderRadius: 6, padding: '14px 16px' }}>
      <div style={{ fontFamily: 'Space Grotesk', fontSize: 'var(--fs-label)', fontWeight: 600, color: 'var(--text-secondary)', marginBottom: 6 }}>{label}</div>
      <div style={{ fontFamily: 'Space Grotesk', fontSize: 22, fontWeight: 700, color: 'var(--text-primary)' }}>{value}</div>
      {sub && <div style={{ fontSize: 'var(--fs-meta)', color: 'var(--text-secondary)', marginTop: 2 }}>{sub}</div>}
    </div>
  );
}

export function AirportCongestion({ isDemo }: { isDemo: boolean }) {
  const [data, setData] = useState<CongestionResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [selected, setSelected] = useState('ATL');
  const [allAirports, setAllAirports] = useState<{ code: string; name: string }[]>([]);

  useEffect(() => {
    if (isDemo) {
      setAllAirports([]);
      return;
    }
    api.getMetadata()
      .then(meta => {
        if (meta.airports?.length) setAllAirports(meta.airports);
      })
      .catch(() => {});
  }, [isDemo]);

  const load = async () => {
    setLoading(true); setError(null);
    try {
      const d = isDemo ? mockCongestionResponse : await api.getCongestion({ airport: selected });
      setData(d);
    } catch { setError('Failed to load congestion data.'); }
    finally { setLoading(false); }
  };

  useEffect(() => { load(); }, [isDemo, selected]);

  if (loading) return <Loading label="Loading FlightSense congestion analytics..." />;
  if (error) return <ErrorState message={error} onRetry={load} />;
  if (!data) return null;

  const summary = data.airport_summary.find(s => s.airport === selected) || data.airport_summary[0];
  const records = data.congestion_records.filter(r => r.airport === selected);
  const airports = [...new Set(data.airport_summary.map(s => s.airport))];
  const extraAirports = allAirports.filter(a => !airports.includes(a.code));

  const congestionColor = (level: string) =>
    level === 'HIGH' ? '#EF4444' : level === 'MODERATE' ? '#F59E0B' : '#22C55E';

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>

      {/* Airport Selector */}
      <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', alignItems: 'center' }}>
        {airports.map(a => (
          <button key={a} onClick={() => setSelected(a)} style={{
            background: selected === a ? 'rgba(34,197,94,0.15)' : 'var(--glass)',
            border: `1px solid ${selected === a ? 'rgba(34,197,94,0.5)' : 'var(--border)'}`,
            color: selected === a ? 'var(--trace)' : 'var(--text-secondary)',
            borderRadius: 4, padding: '6px 12px',
            fontFamily: 'Space Grotesk', fontSize: 'var(--fs-body)', fontWeight: 600, cursor: 'pointer',
          }}>{a}</button>
        ))}
        {!isDemo && extraAirports.length > 0 && (
          <select
            aria-label="Other Airport"
            value={extraAirports.some(a => a.code === selected) ? selected : ''}
            onChange={e => { if (e.target.value) setSelected(e.target.value); }}
            style={{
              background: 'var(--ink)', border: '1px solid var(--border)', borderRadius: 4,
              padding: '6px 10px', fontSize: 'var(--fs-input)', color: 'var(--text-primary)', outline: 'none',
            }}
          >
            <option value="">Other airport ({extraAirports.length})...</option>
            {extraAirports.map(a => (
              <option key={a.code} value={a.code}>{a.code} — {a.name}</option>
            ))}
          </select>
        )}
        {isDemo && <span className="demo-badge" style={{ marginLeft: 'auto' }}>DEMO DATA</span>}
      </div>

      {/* KPI Strip */}
      {summary && (
        <div style={{ display: 'flex', gap: 10 }}>
          <StatCard label="AIRPORT" value={summary.airport} sub={summary.airport_name} />
          <StatCard label="AVG DAILY TRAFFIC" value={formatNumber(summary.avg_daily_traffic)} sub="flights/day" />
          <StatCard label="PEAK HOUR" value={`${summary.peak_hour}:00`} sub="busiest departure slot" />
          <StatCard label="AVG DELAY RATE" value={`${(summary.avg_delay_rate * 100).toFixed(1)}%`} sub="of departures delayed" />
          <StatCard label="CONGESTION ALERTS" value={String(summary.congestion_alerts)} sub="today" />
        </div>
      )}

      {/* Hourly Traffic Chart */}
      <Panel>
        <PanelHeader title={`${selected} — HOURLY TRAFFIC VOLUME`} />
        <div style={{ padding: '12px 4px 8px' }}>
          <ResponsiveContainer width="100%" height={200}>
            <BarChart data={records} margin={{ left: 0, right: 8, top: 4, bottom: 0 }}>
              <XAxis dataKey="hour" tick={{ fontSize: 11, fill: '#64748B' }} axisLine={false} tickLine={false} tickFormatter={h => `${h}h`} />
              <YAxis tick={{ fontSize: 11, fill: '#64748B' }} axisLine={false} tickLine={false} width={40} />
              <Tooltip
                contentStyle={{ background: 'var(--glass)', border: '1px solid var(--border)', borderRadius: 4, fontSize: 13 }}
                formatter={(v: unknown, name: unknown) => [`${v}`, (name as string) === 'departure_count' ? 'Departures' : 'Arrivals']}
                labelFormatter={l => `Hour ${l}:00`}
              />
              <Legend wrapperStyle={{ fontSize: 12, fontFamily: 'Space Grotesk' }} />
              <Bar dataKey="departure_count" name="Departures" stackId="a" fill="#22C55E" opacity={0.7} radius={[0, 0, 0, 0]}>
                {records.map((r, i) => (
                  <Cell key={i} fill={congestionColor(r.congestion_level)} opacity={0.75} />
                ))}
              </Bar>
              <Bar dataKey="arrival_count" name="Arrivals" stackId="a" fill="#0ea5e9" opacity={0.5} />
            </BarChart>
          </ResponsiveContainer>
        </div>
        <div style={{ display: 'flex', gap: 16, padding: '0 16px 12px', fontSize: 'var(--fs-meta)', color: 'var(--text-secondary)' }}>
          <span style={{ display: 'flex', gap: 5, alignItems: 'center' }}><span style={{ width: 8, height: 8, borderRadius: 1, background: '#EF4444', display: 'inline-block' }} />High congestion</span>
          <span style={{ display: 'flex', gap: 5, alignItems: 'center' }}><span style={{ width: 8, height: 8, borderRadius: 1, background: '#F59E0B', display: 'inline-block' }} />Moderate</span>
          <span style={{ display: 'flex', gap: 5, alignItems: 'center' }}><span style={{ width: 8, height: 8, borderRadius: 1, background: '#22C55E', display: 'inline-block' }} />Low</span>
        </div>
      </Panel>

      {/* Delay Rate by Hour */}
      <div style={{ display: 'grid', gridTemplateColumns: '2fr 1fr', gap: 16 }}>
        <Panel>
          <PanelHeader title={`${selected} — DELAY RATE BY HOUR`} />
          <div style={{ padding: '12px 4px 8px' }}>
            <ResponsiveContainer width="100%" height={160}>
              <LineChart data={records} margin={{ left: 0, right: 8, top: 4, bottom: 0 }}>
                <XAxis dataKey="hour" tick={{ fontSize: 11, fill: '#64748B' }} axisLine={false} tickLine={false} tickFormatter={h => `${h}h`} />
                <YAxis tick={{ fontSize: 11, fill: '#64748B' }} axisLine={false} tickLine={false} width={40} tickFormatter={v => `${(v * 100).toFixed(0)}%`} />
                <Tooltip
                  contentStyle={{ background: 'var(--glass)', border: '1px solid var(--border)', borderRadius: 4, fontSize: 13 }}
                  formatter={(v: unknown) => [`${((v as number) * 100).toFixed(1)}%`, 'Delay rate']}
                  labelFormatter={l => `Hour ${l}:00`}
                />
                <Line type="monotone" dataKey="delay_rate" stroke="#F59E0B" strokeWidth={2} dot={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </Panel>

        {/* Bottleneck Alerts */}
        <Panel>
          <PanelHeader title="PEAK HOUR ALERTS" />
          <div style={{ padding: '8px 0' }}>
            {records
              .filter(r => r.congestion_level !== 'LOW')
              .sort((a, b) => b.total_traffic - a.total_traffic)
              .slice(0, 6)
              .map((r, i) => (
                <div key={i} style={{
                  display: 'flex', alignItems: 'center', justifyContent: 'space-between',
                  padding: '8px 16px',
                  borderBottom: '1px solid var(--border)',
                }}>
                  <div>
                    <div style={{ fontFamily: 'Space Grotesk', fontWeight: 700, fontSize: 'var(--fs-body)', color: 'var(--text-primary)' }}>{r.hour}:00</div>
                    <div style={{ fontSize: 'var(--fs-meta)', color: 'var(--text-secondary)' }}>{r.total_traffic} total movements</div>
                  </div>
                  <RiskBadge level={r.congestion_level} />
                </div>
              ))}
          </div>
        </Panel>
      </div>

      {/* All Airports Summary Table */}
      <Panel>
        <PanelHeader title="ALL AIRPORTS — CONGESTION SUMMARY" />
        <div style={{ overflowX: 'auto' }}>
          <table className="ui-table">
            <thead>
              <tr style={{ borderBottom: '1px solid var(--border)' }}>
                {['Airport', 'Name', 'Avg Daily Traffic', 'Peak Hour', 'Avg Delay Rate', 'Alerts Today'].map(h => (
                  <th key={h} className="ui-th" style={{ padding: '8px 16px' }}>{h}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {data.airport_summary.map((s, i) => (
                <tr
                  key={i}
                  onClick={() => setSelected(s.airport)}
                  style={{ borderBottom: '1px solid var(--border)', cursor: 'pointer', background: selected === s.airport ? 'rgba(34,197,94,0.05)' : 'transparent', transition: 'background 0.1s' }}
                >
                  <td style={{ padding: '10px 16px', fontFamily: 'Space Grotesk', fontWeight: 700, color: selected === s.airport ? 'var(--trace)' : 'var(--text-primary)' }}>{s.airport}</td>
                  <td style={{ padding: '10px 16px', color: 'var(--text-secondary)' }}>{s.airport_name}</td>
                  <td style={{ padding: '10px 16px', color: 'var(--text-primary)' }}>{formatNumber(s.avg_daily_traffic)}</td>
                  <td style={{ padding: '10px 16px', color: 'var(--text-secondary)' }}>{s.peak_hour}:00</td>
                  <td style={{ padding: '10px 16px' }}>
                    <span style={{ color: s.avg_delay_rate > 0.22 ? '#EF4444' : s.avg_delay_rate > 0.15 ? '#F59E0B' : '#22C55E', fontFamily: 'Space Grotesk', fontWeight: 600 }}>
                      {(s.avg_delay_rate * 100).toFixed(1)}%
                    </span>
                  </td>
                  <td style={{ padding: '10px 16px', color: s.congestion_alerts > 15 ? '#EF4444' : 'var(--text-secondary)', fontFamily: 'Space Grotesk', fontWeight: s.congestion_alerts > 15 ? 700 : 400 }}>
                    {s.congestion_alerts}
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
