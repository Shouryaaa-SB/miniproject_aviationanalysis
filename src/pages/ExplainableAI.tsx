import React, { useEffect, useState } from 'react';
import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, Cell } from 'recharts';
import { Info } from 'lucide-react';
import { api } from '../services/api';
import { mockPredictResponse, mockFlightsResponse } from '../data/mockData';
import { Panel, PanelHeader, Loading, ErrorState, RiskBadge } from '../components/common';
import { formatPercent, formatTime, probabilityToColor, formatSignedDelay, delayColor } from '../utils';
import type { Flight, PredictRequest, PredictResponse, ReferenceItem } from '../types';

const FEATURE_LABELS: Record<string, string> = {
  airport_traffic: 'Airport Traffic Volume',
  precipitation: 'Precipitation Level',
  departure_hour: 'Departure Hour',
  wind_speed: 'Wind Speed',
  distance_miles: 'Route Distance',
  visibility: 'Visibility',
  airline: 'Airline Carrier',
  origin: 'Origin Airport',
  month: 'Month',
  day_of_week: 'Day of Week',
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

const DEFAULT_AIRPORTS: ReferenceItem[] = [
  { code: 'ATL', name: 'Atlanta, GA' },
  { code: 'BOS', name: 'Boston, MA' },
  { code: 'DEN', name: 'Denver, CO' },
  { code: 'DFW', name: 'Dallas/Fort Worth, TX' },
  { code: 'EWR', name: 'Newark, NJ' },
  { code: 'IAH', name: 'Houston, TX' },
  { code: 'JFK', name: 'New York, NY' },
  { code: 'LAS', name: 'Las Vegas, NV' },
  { code: 'LAX', name: 'Los Angeles, CA' },
  { code: 'ORD', name: 'Chicago, IL' },
  { code: 'PHX', name: 'Phoenix, AZ' },
  { code: 'SEA', name: 'Seattle, WA' },
  { code: 'SFO', name: 'San Francisco, CA' },
];

function flightToPredictPayload(f: Flight): PredictRequest {
  const m = f.departure_time.match(/^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2})/);
  let month = 10;
  let day = 15;
  let hour = 12;
  let dayOfWeek = 1;
  if (m) {
    const year = Number(m[1]);
    month = Number(m[2]);
    day = Number(m[3]);
    hour = Number(m[4]);
    const jsDay = new Date(year, month - 1, day).getDay();
    dayOfWeek = jsDay === 0 ? 7 : jsDay;
  }
  return {
    airline: f.airline_code,
    origin: f.origin,
    destination: f.destination,
    departure_hour: hour,
    day_of_week: dayOfWeek,
    month,
    day,
    date: `${String(2015)}-${String(month).padStart(2, '0')}-${String(day).padStart(2, '0')}`,
    scheduled_duration_minutes: f.scheduled_duration_minutes,
    distance_miles: f.distance_miles,
  };
}

function ContributionBar({
  feature,
  contribution,
  direction,
  maxContribution,
  totalContribution,
}: {
  feature: string;
  contribution: number;
  direction: string;
  maxContribution: number;
  totalContribution: number;
}) {
  const isIncrease = direction === 'increase';
  const color = isIncrease ? '#EF4444' : '#22C55E';
  const label = FEATURE_LABELS[feature] || feature;
  const absVal = Math.abs(contribution);
  const barWidth = Math.min(100, (absVal / Math.max(maxContribution, 0.001)) * 100);
  const sharePct = totalContribution > 0 ? (absVal / totalContribution) * 100 : 0;

  return (
    <div style={{ display: 'flex', alignItems: 'center', gap: 12, padding: '8px 0', borderBottom: '1px solid var(--border)' }}>
      <div style={{ width: 245, fontSize: 'var(--fs-shap-label)', color: 'var(--text-primary)', flexShrink: 0 }}>{label}</div>
      <div style={{ flex: 1, display: 'flex', alignItems: 'center', gap: 8 }}>
        <div style={{ flex: 1, height: 8, background: 'var(--border)', borderRadius: 4, overflow: 'hidden' }}>
          <div style={{
            width: `${barWidth}%`,
            height: '100%',
            background: color,
            borderRadius: 4,
            transition: 'width 0.5s ease',
          }} />
        </div>
        <div style={{ width: 82, textAlign: 'right', fontFamily: 'Space Grotesk', fontWeight: 700, fontSize: 'var(--fs-label)', color }}>
          {sharePct.toFixed(0)}% ({isIncrease ? '+' : '-'}{absVal.toFixed(2)})
        </div>
        <div style={{
          width: 88, fontSize: 'var(--fs-meta)', fontFamily: 'Space Grotesk', fontWeight: 600,
          color: isIncrease ? '#EF4444' : '#22C55E',
          background: isIncrease ? 'rgba(239,68,68,0.1)' : 'rgba(34,197,94,0.1)',
          border: `1px solid ${isIncrease ? 'rgba(239,68,68,0.3)' : 'rgba(34,197,94,0.3)'}`,
          borderRadius: 3, padding: '1px 6px', textAlign: 'center',
        }}>
          {isIncrease ? '▲ RAISES' : '▼ LOWERS'}
        </div>
      </div>
    </div>
  );
}

export function ExplainableAI({ isDemo }: { isDemo: boolean }) {
  const [flights, setFlights] = useState<Flight[]>(mockFlightsResponse.flights.slice(0, 6));
  const [selectedKey, setSelectedKey] = useState(mockFlightsResponse.flights[0].flight_number);
  const [result, setResult] = useState<PredictResponse | null>(isDemo ? mockPredictResponse : null);
  const [customSummary, setCustomSummary] = useState<{ label: string; route: string; airline: string } | null>(null);
  const [loadingList, setLoadingList] = useState(!isDemo);
  const [loadingExplain, setLoadingExplain] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const [airlines, setAirlines] = useState<ReferenceItem[]>(DEFAULT_AIRLINES);
  const [airports, setAirports] = useState<ReferenceItem[]>(DEFAULT_AIRPORTS);
  const [customReq, setCustomReq] = useState<PredictRequest>({
    airline: 'UA',
    origin: 'ORD',
    destination: 'SFO',
    departure_hour: 18,
    day_of_week: 5,
    month: 7,
    day: 15,
  });

  const explainFlight = async (f: Flight) => {
    setSelectedKey(`${f.flight_number}|${f.departure_time}`);
    setCustomSummary(null);
    if (isDemo) {
      setResult(mockPredictResponse);
      return;
    }
    setLoadingExplain(true);
    setError(null);
    try {
      const res = await api.predict(flightToPredictPayload(f));
      setResult(res);
    } catch {
      setError('Failed to compute TreeSHAP explanation for selected flight.');
    } finally {
      setLoadingExplain(false);
    }
  };

  const explainCustom = async () => {
    if (customReq.origin === customReq.destination) {
      setError('Origin and destination airports must be different.');
      return;
    }
    setSelectedKey('CUSTOM');
    setCustomSummary({
      label: `Custom (${customReq.airline})`,
      route: `${customReq.origin} → ${customReq.destination}`,
      airline: airlines.find(a => a.code === customReq.airline)?.name || customReq.airline,
    });
    if (isDemo) {
      setResult(mockPredictResponse);
      return;
    }
    setLoadingExplain(true);
    setError(null);
    try {
      const res = await api.predict(customReq);
      setResult(res);
    } catch (err: any) {
      const detail = err?.response?.data?.detail;
      setError(typeof detail === 'string' ? detail : 'Failed to compute TreeSHAP explanation.');
    } finally {
      setLoadingExplain(false);
    }
  };

  const loadInitial = async () => {
    if (isDemo) {
      const demoFlights = mockFlightsResponse.flights.slice(0, 6);
      setFlights(demoFlights);
      setSelectedKey(`${demoFlights[0].flight_number}|${demoFlights[0].departure_time}`);
      setCustomSummary(null);
      setResult(mockPredictResponse);
      setError(null);
      setLoadingList(false);
      return;
    }
    setLoadingList(true);
    setError(null);
    try {
      const [flightsRes, metaRes] = await Promise.all([
        api.getFlights({ page_size: 12 }),
        api.getMetadata().catch(() => null),
      ]);
      if (metaRes?.airlines?.length) setAirlines(metaRes.airlines);
      if (metaRes?.airports?.length) setAirports(metaRes.airports);
      const picked: Flight[] = [];
      const seenCarriers = new Set<string>();
      for (const f of flightsRes.flights) {
        if (!seenCarriers.has(f.airline_code) && picked.length < 6) {
          picked.push(f);
          seenCarriers.add(f.airline_code);
        }
      }
      for (const f of flightsRes.flights) {
        if (picked.length >= 6) break;
        if (!picked.includes(f)) picked.push(f);
      }
      setFlights(picked);
      if (picked.length > 0) {
        setSelectedKey(`${picked[0].flight_number}|${picked[0].departure_time}`);
        setCustomSummary(null);
        const explainRes = await api.predict(flightToPredictPayload(picked[0]));
        setResult(explainRes);
      }
    } catch {
      setError('Failed to load flight explanations from backend.');
    } finally {
      setLoadingList(false);
    }
  };

  useEffect(() => { loadInitial(); }, [isDemo]);

  if (loadingList) return <Loading label="Loading FlightSense TreeSHAP explanations..." />;
  if (error && !result) return <ErrorState message={error} onRetry={loadInitial} />;

  const activeFlight = flights.find(f => `${f.flight_number}|${f.departure_time}` === selectedKey) || flights[0];
  const activeResult = result || mockPredictResponse;
  const contributions = activeResult.feature_contributions || [];
  const totalContribution = contributions.reduce((acc, fc) => acc + Math.abs(fc.contribution), 0);
  const maxContribution = Math.max(...contributions.map(fc => Math.abs(fc.contribution)), 0.001);

  const chartData = contributions.map(fc => ({
    name: FEATURE_LABELS[fc.feature] || fc.feature,
    value: totalContribution > 0 ? (Math.abs(fc.contribution) / totalContribution) * 100 : 0,
    raw: fc.contribution,
    direction: fc.direction,
  }));

  const displayFlightNo = customSummary ? customSummary.label : activeFlight.flight_number;
  const displayRoute = customSummary ? customSummary.route : `${activeFlight.origin} → ${activeFlight.destination}`;
  const displayAirline = customSummary ? customSummary.airline : activeFlight.airline_name;
  const displayProb = customSummary ? activeResult.delay_probability : (isDemo ? activeFlight.delay_probability : activeResult.delay_probability);
  const displayRisk = customSummary ? activeResult.risk_level : (isDemo ? activeFlight.risk_level : activeResult.risk_level);
  const displayDelay = customSummary ? activeResult.predicted_delay_minutes : (isDemo ? activeFlight.predicted_delay_minutes : activeResult.predicted_delay_minutes);
  const displayFactors = customSummary ? activeResult.major_risk_factors : (isDemo ? activeFlight.major_risk_factors : activeResult.major_risk_factors);

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>

      {/* Info banner */}
      <div style={{
        display: 'flex', alignItems: 'flex-start', gap: 12,
        background: 'rgba(14,165,233,0.07)', border: '1px solid rgba(14,165,233,0.2)',
        borderRadius: 6, padding: '12px 16px',
      }}>
        <Info size={16} color="#0ea5e9" style={{ flexShrink: 0, marginTop: 1 }} />
        <div style={{ fontSize: 'var(--fs-body)', color: 'var(--text-secondary)', lineHeight: 1.6 }}>
          <strong style={{ color: 'var(--text-primary)' }}>FlightSense Explainable AI (TreeSHAP)</strong> — This module computes live LightGBM TreeSHAP feature attributions from the prediction engine.
          Values show each feature&apos;s normalized share and log-odds contribution to the calibrated delay probability.
          {isDemo && <span style={{ color: 'var(--amber)' }}> Values shown are demonstration placeholders — connect the backend to inspect live SHAP attributions.</span>}
        </div>
      </div>

      {/* Flight Selector */}
      <Panel>
        <PanelHeader title="SELECT FLIGHT OR CUSTOM SCENARIO FOR EXPLANATION" action={isDemo ? <span className="demo-badge">DEMO DATA</span> : undefined} />
        <div style={{ padding: 16, display: 'flex', flexDirection: 'column', gap: 12 }}>
          <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
            {flights.map(f => {
              const key = `${f.flight_number}|${f.departure_time}`;
              const isSelected = selectedKey === key;
              return (
                <button key={key} onClick={() => explainFlight(f)} style={{
                  background: isSelected ? 'rgba(34,197,94,0.1)' : 'var(--ink)',
                  border: `1px solid ${isSelected ? 'rgba(34,197,94,0.4)' : 'var(--border)'}`,
                  borderRadius: 4, padding: '6px 12px', cursor: 'pointer',
                  fontFamily: 'Space Grotesk', fontSize: 'var(--fs-body)', fontWeight: 600,
                  color: isSelected ? 'var(--trace)' : 'var(--text-secondary)',
                }}>
                  {f.flight_number}
                  <span style={{ marginLeft: 6, fontSize: 'var(--fs-meta)', opacity: 0.7 }}>{f.origin}→{f.destination}</span>
                </button>
              );
            })}
          </div>

          <div style={{ borderTop: '1px solid var(--border)', paddingTop: 12, display: 'flex', gap: 8, flexWrap: 'wrap', alignItems: 'center' }}>
            <span style={{ fontSize: 'var(--fs-label)', fontFamily: 'Space Grotesk', color: 'var(--text-secondary)', fontWeight: 600 }}>CUSTOM:</span>
            <select value={customReq.airline} onChange={e => setCustomReq(r => ({ ...r, airline: e.target.value }))}
              style={{ background: 'var(--ink)', border: '1px solid var(--border)', borderRadius: 4, padding: '6px 9px', fontSize: 'var(--fs-input)', color: 'var(--text-primary)' }}>
              {airlines.map(a => <option key={a.code} value={a.code}>{a.code}</option>)}
            </select>
            <select value={customReq.origin} onChange={e => setCustomReq(r => ({ ...r, origin: e.target.value }))}
              style={{ background: 'var(--ink)', border: '1px solid var(--border)', borderRadius: 4, padding: '6px 9px', fontSize: 'var(--fs-input)', color: 'var(--text-primary)' }}>
              {airports.map(a => <option key={a.code} value={a.code}>{a.code}</option>)}
            </select>
            <span style={{ fontSize: 'var(--fs-body)', color: 'var(--text-secondary)' }}>→</span>
            <select value={customReq.destination} onChange={e => setCustomReq(r => ({ ...r, destination: e.target.value }))}
              style={{ background: 'var(--ink)', border: '1px solid var(--border)', borderRadius: 4, padding: '6px 9px', fontSize: 'var(--fs-input)', color: 'var(--text-primary)' }}>
              {airports.map(a => <option key={a.code} value={a.code}>{a.code}</option>)}
            </select>
            <input type="number" min={0} max={23} value={customReq.departure_hour} onChange={e => setCustomReq(r => ({ ...r, departure_hour: +e.target.value }))}
              title="Departure Hour (0-23)"
              style={{ width: 72, background: 'var(--ink)', border: '1px solid var(--border)', borderRadius: 4, padding: '6px 9px', fontSize: 'var(--fs-input)', color: 'var(--text-primary)' }} />
            <input type="number" min={1} max={12} value={customReq.month} onChange={e => setCustomReq(r => ({ ...r, month: +e.target.value }))}
              title="Month (1-12)"
              style={{ width: 64, background: 'var(--ink)', border: '1px solid var(--border)', borderRadius: 4, padding: '6px 9px', fontSize: 'var(--fs-input)', color: 'var(--text-primary)' }} />
            <input type="number" min={1} max={31} value={customReq.day ?? 15} onChange={e => setCustomReq(r => ({ ...r, day: +e.target.value }))}
              title="Day of Month (1-31)"
              style={{ width: 64, background: 'var(--ink)', border: '1px solid var(--border)', borderRadius: 4, padding: '6px 9px', fontSize: 'var(--fs-input)', color: 'var(--text-primary)' }} />
            <button onClick={explainCustom} disabled={loadingExplain} style={{
              background: 'rgba(34,197,94,0.12)', border: '1px solid rgba(34,197,94,0.4)', borderRadius: 4,
              padding: '6px 13px', cursor: 'pointer', fontFamily: 'Space Grotesk', fontSize: 'var(--fs-label)', fontWeight: 700, color: 'var(--trace)',
            }}>
              {loadingExplain ? 'Computing...' : 'Explain Scenario'}
            </button>
          </div>
          {error && <div style={{ fontSize: 'var(--fs-body)', color: 'var(--risk)' }}>{error}</div>}
        </div>
      </Panel>

      {/* Flight Summary + overall probability */}
      <div style={{ display: 'grid', gridTemplateColumns: '1fr 2fr', gap: 16 }}>
        <Panel style={{ padding: 20, display: 'flex', flexDirection: 'column', gap: 12 }}>
          <div style={{ fontFamily: 'Space Grotesk', fontSize: 'var(--fs-page-title)', fontWeight: 700, color: 'var(--text-primary)' }}>{displayFlightNo}</div>
          <div style={{ fontSize: 'var(--fs-body)', color: 'var(--text-secondary)' }}>{displayRoute}</div>
          <div style={{ display: 'flex', gap: 8, alignItems: 'center' }}>
            <RiskBadge level={displayRisk} />
            <span style={{ fontFamily: 'Space Grotesk', fontSize: 'var(--fs-body)', fontWeight: 700, color: probabilityToColor(displayProb) }}>
              {formatPercent(displayProb)}
            </span>
          </div>
          <div style={{ borderTop: '1px solid var(--border)', paddingTop: 10, fontSize: 'var(--fs-body)', color: 'var(--text-secondary)' }}>
            Predicted delay: <span style={{ color: delayColor(displayDelay), fontWeight: 600 }}>
              {formatSignedDelay(displayDelay)}
            </span>
          </div>
          <div style={{ fontSize: 'var(--fs-body)', color: 'var(--text-secondary)' }}>
            Airline: <span style={{ color: 'var(--text-primary)' }}>{displayAirline}</span>
          </div>
          {!customSummary && (
            <>
              <div style={{ fontSize: 'var(--fs-body)', color: 'var(--text-secondary)' }}>
                Departure: <span style={{ color: 'var(--text-primary)' }}>{formatTime(activeFlight.departure_time)}</span>
              </div>
              <div style={{ fontSize: 'var(--fs-body)', color: 'var(--text-secondary)' }}>
                Distance: <span style={{ color: 'var(--text-primary)' }}>{activeFlight.distance_miles.toLocaleString()} mi</span>
              </div>
            </>
          )}
        </Panel>

        {/* Waterfall Chart */}
        <Panel>
          <PanelHeader title="FEATURE CONTRIBUTION CHART" />
          <div style={{ padding: '12px 4px 8px' }}>
            <ResponsiveContainer width="100%" height={220}>
              <BarChart data={chartData} layout="vertical" margin={{ left: 16, right: 20, top: 0, bottom: 0 }}>
                <XAxis type="number" tick={{ fontSize: 12, fill: '#64748B' }} axisLine={false} tickLine={false} tickFormatter={v => `${v.toFixed(0)}%`} />
                <YAxis type="category" dataKey="name" tick={{ fontSize: 12, fill: '#94A3B8', fontFamily: 'Inter' }} axisLine={false} tickLine={false} width={195} />
                <Tooltip
                  contentStyle={{ background: 'var(--glass)', border: '1px solid var(--border)', borderRadius: 4, fontSize: 13 }}
                  formatter={(v: unknown, _: unknown, props: any) => [
                    `${(v as number).toFixed(1)}% share (SHAP ${props.payload.direction === 'increase' ? '+' : '-'}${Math.abs(props.payload.raw).toFixed(3)}) — ${props.payload.direction === 'increase' ? 'raises delay risk' : 'lowers delay risk'}`,
                    'Contribution',
                  ]}
                />
                <Bar dataKey="value" radius={[0, 2, 2, 0]}>
                  {chartData.map((entry, i) => (
                    <Cell key={i} fill={entry.direction === 'increase' ? '#EF4444' : '#22C55E'} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Panel>
      </div>

      {/* Contribution Bars */}
      <Panel>
        <PanelHeader title="FEATURE CONTRIBUTIONS — DETAIL" />
        <div style={{ padding: '8px 20px 12px' }}>
          {contributions.map((fc, i) => (
            <ContributionBar
              key={i}
              {...fc}
              maxContribution={maxContribution}
              totalContribution={totalContribution}
            />
          ))}
        </div>
      </Panel>

      {/* Route + Historical */}
      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 16 }}>
        <Panel style={{ padding: 20 }}>
          <div style={{ fontFamily: 'Space Grotesk', fontSize: 'var(--fs-section)', fontWeight: 600, color: 'var(--text-secondary)', marginBottom: 12 }}>MAJOR RISK FACTORS</div>
          {displayFactors.length > 0 ? displayFactors.map((f, i) => (
            <div key={i} style={{ display: 'flex', gap: 8, padding: '6px 0', borderBottom: i < displayFactors.length - 1 ? '1px solid var(--border)' : 'none' }}>
              <span style={{ color: 'var(--risk)', fontSize: 'var(--fs-meta)', marginTop: 2 }}>■</span>
              <span style={{ fontSize: 'var(--fs-body)', color: 'var(--text-primary)' }}>{f}</span>
            </div>
          )) : <div style={{ fontSize: 'var(--fs-body)', color: 'var(--text-secondary)' }}>No significant risk factors identified.</div>}
        </Panel>

        <Panel style={{ padding: 20 }}>
          <div style={{ fontFamily: 'Space Grotesk', fontSize: 'var(--fs-section)', fontWeight: 600, color: 'var(--text-secondary)', marginBottom: 12 }}>INTERPRETATION GUIDE</div>
          <div style={{ fontSize: 'var(--fs-body)', color: 'var(--text-secondary)', lineHeight: 1.7 }}>
            <div style={{ marginBottom: 8 }}>
              <span style={{ color: '#EF4444', fontWeight: 600 }}>▲ RAISES</span> — This feature value pushes delay probability upward relative to the model baseline.
            </div>
            <div>
              <span style={{ color: '#22C55E', fontWeight: 600 }}>▼ LOWERS</span> — This feature value reduces delay probability below the model baseline.
            </div>
            <div style={{ marginTop: 10, fontSize: 'var(--fs-meta)', color: 'var(--text-secondary)', opacity: 0.7 }}>
              Share percentages normalize each feature&apos;s absolute TreeSHAP log-odds contribution against the top returned drivers.
            </div>
          </div>
        </Panel>
      </div>
    </div>
  );
}
