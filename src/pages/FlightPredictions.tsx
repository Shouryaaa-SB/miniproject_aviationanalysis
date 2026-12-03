import React, { useEffect, useState } from 'react';
import { Send, AlertCircle } from 'lucide-react';
import { api } from '../services/api';
import { mockPredictResponse } from '../data/mockData';
import { Panel, PanelHeader, Loading, RiskBadge } from '../components/common';
import { formatPercent, probabilityToColor, formatSignedDelay, delayColor } from '../utils';
import type { PredictRequest, PredictResponse, ReferenceItem } from '../types';

const FALLBACK_AIRLINES: ReferenceItem[] = [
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

const FALLBACK_AIRPORTS: ReferenceItem[] = [
  { code: 'ATL', name: 'Atlanta, GA (Hartsfield-Jackson)' },
  { code: 'BOS', name: 'Boston, MA (Logan)' },
  { code: 'DEN', name: 'Denver, CO (Denver Intl)' },
  { code: 'DFW', name: 'Dallas/Fort Worth, TX' },
  { code: 'EWR', name: 'Newark, NJ (Newark Liberty)' },
  { code: 'IAH', name: 'Houston, TX (George Bush)' },
  { code: 'JFK', name: 'New York, NY (John F. Kennedy)' },
  { code: 'LAS', name: 'Las Vegas, NV (McCarran)' },
  { code: 'LAX', name: 'Los Angeles, CA (LAX)' },
  { code: 'MCO', name: 'Orlando, FL (Orlando Intl)' },
  { code: 'MIA', name: 'Miami, FL (Miami Intl)' },
  { code: 'ORD', name: 'Chicago, IL (O\'Hare)' },
  { code: 'PHX', name: 'Phoenix, AZ (Sky Harbor)' },
  { code: 'SEA', name: 'Seattle, WA (Seattle-Tacoma)' },
  { code: 'SFO', name: 'San Francisco, CA (SFO)' },
];
const DAYS = ['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday'];
const MONTHS = ['January','February','March','April','May','June','July','August','September','October','November','December'];

function ProbabilityGauge({ value }: { value: number }) {
  const pct = value * 100;
  const r = 54;
  const circ = 2 * Math.PI * r;
  const arc = circ * 0.75;
  const filled = arc * value;
  const color = probabilityToColor(value);
  const rotation = -225;

  return (
    <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', padding: 24 }}>
      <svg viewBox="0 0 140 110" width={180} height={140}>
        <circle cx="70" cy="80" r={r} fill="none" stroke="var(--border)" strokeWidth="8"
          strokeDasharray={`${arc} ${circ - arc}`} strokeDashoffset={0}
          strokeLinecap="round" transform={`rotate(${rotation} 70 80)`} />
        <circle cx="70" cy="80" r={r} fill="none" stroke={color} strokeWidth="8"
          strokeDasharray={`${filled} ${circ - filled}`} strokeDashoffset={0}
          strokeLinecap="round" transform={`rotate(${rotation} 70 80)`}
          style={{ transition: 'stroke-dasharray 0.6s ease, stroke 0.4s ease' }}
        />
        <text x="70" y="74" textAnchor="middle" fontFamily="Space Grotesk" fontWeight="700" fontSize="22" fill={color}>
          {pct.toFixed(1)}%
        </text>
        <text x="70" y="92" textAnchor="middle" fontFamily="Inter" fontSize="12" fill="var(--text-secondary)">
          delay probability
        </text>
      </svg>
    </div>
  );
}

function FieldRow({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
      <label style={{ fontFamily: 'Space Grotesk', fontSize: 'var(--fs-label)', fontWeight: 600, color: 'var(--text-secondary)', letterSpacing: '0.03em' }}>{label}</label>
      {children}
    </div>
  );
}

const inputStyle: React.CSSProperties = {
  background: 'var(--ink)',
  border: '1px solid var(--border)',
  borderRadius: 4,
  padding: '7px 10px',
  fontSize: 'var(--fs-input)',
  color: 'var(--text-primary)',
  outline: 'none',
  fontFamily: 'Inter',
  width: '100%',
  boxSizing: 'border-box',
};

const selectStyle: React.CSSProperties = { ...inputStyle, appearance: 'none' };

export function FlightPredictions({ isDemo }: { isDemo: boolean }) {
  const [airlines, setAirlines] = useState<ReferenceItem[]>(FALLBACK_AIRLINES);
  const [airports, setAirports] = useState<ReferenceItem[]>(FALLBACK_AIRPORTS);
  const [form, setForm] = useState<Partial<PredictRequest>>({
    departure_hour: 10,
    day_of_week: 1,
    month: 6,
  });
  const [result, setResult] = useState<PredictResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (isDemo) {
      setAirlines(FALLBACK_AIRLINES);
      setAirports(FALLBACK_AIRPORTS);
      return;
    }
    api.getMetadata()
      .then(meta => {
        if (meta.airlines?.length) setAirlines(meta.airlines);
        if (meta.airports?.length) setAirports(meta.airports);
      })
      .catch(() => {});
  }, [isDemo]);

  const set = (k: keyof PredictRequest, v: any) => setForm(f => ({ ...f, [k]: v }));

  const submit = async () => {
    if (!form.airline || !form.origin || !form.destination) {
      setError('Please fill in Airline, Origin, and Destination.');
      return;
    }
    if (form.origin.trim().toUpperCase() === form.destination.trim().toUpperCase()) {
      setError('Origin and destination airports must be different.');
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const payload: PredictRequest = {
        airline: form.airline,
        origin: form.origin,
        destination: form.destination,
        departure_hour: form.departure_hour ?? 10,
        day_of_week: form.day_of_week ?? 1,
        month: form.month ?? 6,
        ...(form.day !== undefined ? { day: form.day } : {}),
        ...(form.date ? { date: form.date } : {}),
        ...(form.scheduled_duration_minutes !== undefined ? { scheduled_duration_minutes: form.scheduled_duration_minutes } : {}),
        ...(form.distance_miles !== undefined ? { distance_miles: form.distance_miles } : {}),
        ...(form.airport_traffic !== undefined ? { airport_traffic: form.airport_traffic } : {}),
      };
      const res = isDemo ? mockPredictResponse : await api.predict(payload);
      setResult(res);
    } catch (err: any) {
      const detail = err?.response?.data?.detail;
      const message = Array.isArray(detail)
        ? detail.map((d: any) => d?.msg || String(d)).join('; ')
        : (typeof detail === 'string' && detail.trim()
          ? detail
          : 'Prediction request failed. Check backend connection.');
      setError(message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 16, alignItems: 'start' }}>
      {/* Input Panel */}
      <Panel>
        <PanelHeader title="FLIGHT PARAMETERS" />
        <div style={{ padding: 20, display: 'flex', flexDirection: 'column', gap: 16 }}>

          <div style={{ fontSize: 'var(--fs-body)', color: 'var(--text-secondary)', fontStyle: 'italic' }}>
            Enter flight parameters to generate a delay risk prediction from the ML model.
          </div>

          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(175px, 1fr))', gap: 12, alignItems: 'end' }}>
            <FieldRow label="AIRLINE">
              <select style={selectStyle} value={form.airline || ''} onChange={e => set('airline', e.target.value)}>
                <option value="">Select airline</option>
                {airlines.map(a => <option key={a.code} value={a.code}>{a.code} — {a.name}</option>)}
              </select>
            </FieldRow>
            <FieldRow label="DEPARTURE MONTH">
              <select style={selectStyle} value={form.month || 1} onChange={e => set('month', +e.target.value)}>
                {MONTHS.map((m, i) => <option key={i} value={i + 1}>{m}</option>)}
              </select>
            </FieldRow>
            <FieldRow label="DAY OF MONTH (1–31)">
              <input type="number" min={1} max={31} placeholder="e.g. 25 (optional)" style={inputStyle} value={form.day ?? ''} onChange={e => set('day', e.target.value ? +e.target.value : undefined)} />
            </FieldRow>
            <FieldRow label="ORIGIN">
              <select style={selectStyle} value={form.origin || ''} onChange={e => set('origin', e.target.value)}>
                <option value="">Select airport</option>
                {airports.map(a => <option key={a.code} value={a.code}>{a.code} — {a.name}</option>)}
              </select>
            </FieldRow>
            <FieldRow label="DESTINATION">
              <select style={selectStyle} value={form.destination || ''} onChange={e => set('destination', e.target.value)}>
                <option value="">Select airport</option>
                {airports.map(a => <option key={a.code} value={a.code}>{a.code} — {a.name}</option>)}
              </select>
            </FieldRow>
            <FieldRow label="DEPARTURE HOUR (0–23)">
              <input type="number" min={0} max={23} style={inputStyle} value={form.departure_hour} onChange={e => set('departure_hour', +e.target.value)} />
            </FieldRow>
            <FieldRow label="DAY OF WEEK">
              <select style={selectStyle} value={form.day_of_week || 1} onChange={e => set('day_of_week', +e.target.value)}>
                {DAYS.map((d, i) => <option key={i} value={i + 1}>{d}</option>)}
              </select>
            </FieldRow>
          </div>

          <div style={{ borderTop: '1px solid var(--border)', paddingTop: 12 }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 12 }}>
              <span style={{ fontFamily: 'Space Grotesk', fontSize: 'var(--fs-section)', fontWeight: 600, color: 'var(--text-secondary)' }}>WEATHER CONDITIONS</span>
              <span style={{ fontSize: 'var(--fs-meta)', color: 'var(--amber)', background: 'rgba(245,158,11,0.1)', border: '1px solid rgba(245,158,11,0.25)', borderRadius: 4, padding: '2px 7px' }}>
                Inactive — live NOAA feed unconfigured
              </span>
            </div>
            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(125px, 1fr))', gap: 10, alignItems: 'end', opacity: 0.55 }}>
              <FieldRow label="VISIBILITY (mi)">
                <input type="number" disabled placeholder="Unavailable" title="Weather feed unconfigured in baseline model" style={{ ...inputStyle, cursor: 'not-allowed' }} value="" readOnly />
              </FieldRow>
              <FieldRow label="WIND SPEED (kts)">
                <input type="number" disabled placeholder="Unavailable" title="Weather feed unconfigured in baseline model" style={{ ...inputStyle, cursor: 'not-allowed' }} value="" readOnly />
              </FieldRow>
              <FieldRow label="PRECIPITATION (in)">
                <input type="number" disabled placeholder="Unavailable" title="Weather feed unconfigured in baseline model" style={{ ...inputStyle, cursor: 'not-allowed' }} value="" readOnly />
              </FieldRow>
            </div>
          </div>

          <div style={{ borderTop: '1px solid var(--border)', paddingTop: 12 }}>
            <div style={{ fontFamily: 'Space Grotesk', fontSize: 'var(--fs-section)', fontWeight: 600, color: 'var(--text-secondary)', marginBottom: 12 }}>AIRPORT CONDITIONS</div>
            <FieldRow label="AIRPORT TRAFFIC (flights/hour, optional)">
              <input
                type="number"
                min={1}
                placeholder="Auto from origin baseline"
                style={inputStyle}
                value={form.airport_traffic ?? ''}
                onChange={e => set('airport_traffic', e.target.value === '' ? undefined : Number(e.target.value))}
              />
            </FieldRow>
          </div>

          {error && (
            <div style={{ display: 'flex', gap: 8, alignItems: 'center', color: 'var(--risk)', fontSize: 'var(--fs-body)', background: 'rgba(239,68,68,0.08)', border: '1px solid rgba(239,68,68,0.2)', borderRadius: 4, padding: '8px 12px' }}>
              <AlertCircle size={14} />
              {error}
            </div>
          )}

          <button
            onClick={submit}
            disabled={loading}
            style={{
              display: 'flex', alignItems: 'center', justifyContent: 'center', gap: 8,
              background: 'var(--trace)', color: '#000',
              border: 'none', borderRadius: 4, padding: '10px 16px',
              fontFamily: 'Space Grotesk', fontWeight: 700, fontSize: 'var(--fs-input)',
              cursor: loading ? 'not-allowed' : 'pointer',
              opacity: loading ? 0.6 : 1,
              transition: 'opacity 0.15s',
            }}
          >
            {loading ? 'Predicting...' : <><Send size={14} /> Predict Flight Delay</>}
          </button>
        </div>
      </Panel>

      {/* Results Panel */}
      <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
        {loading && <Panel><Loading label="Running FlightSense delay inference..." /></Panel>}

        {!loading && !result && (
          <Panel style={{ padding: 32, textAlign: 'center' }}>
            <div style={{ color: 'var(--text-secondary)', fontSize: 'var(--fs-body)', lineHeight: 1.6 }}>
              Enter flight parameters and click<br />
              <strong style={{ color: 'var(--text-primary)' }}>Predict Flight Delay</strong> to run FlightSense risk predictions & TreeSHAP insights.
            </div>
          </Panel>
        )}

        {!loading && result && (
          <>
            {/* Gauge */}
            <Panel>
              <PanelHeader title="DELAY RISK ASSESSMENT" action={isDemo ? <span className="demo-badge">DEMO</span> : undefined} />
              <ProbabilityGauge value={result.delay_probability} />
              <div style={{ padding: '0 20px 16px', display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                <div>
                  <div style={{ fontFamily: 'Space Grotesk', fontSize: 'var(--fs-label)', color: 'var(--text-secondary)' }}>RISK LEVEL</div>
                  <RiskBadge level={result.risk_level} />
                </div>
                <div style={{ textAlign: 'right' }}>
                  <div style={{ fontFamily: 'Space Grotesk', fontSize: 'var(--fs-label)', color: 'var(--text-secondary)' }}>EST. DELAY</div>
                  <div style={{
                    fontFamily: 'Space Grotesk', fontSize: 21, fontWeight: 700,
                    color: delayColor(result.predicted_delay_minutes),
                  }}>
                    {formatSignedDelay(result.predicted_delay_minutes)}
                  </div>
                </div>
                {result.confidence != null && (
                  <div style={{ textAlign: 'right' }}>
                    <div style={{ fontFamily: 'Space Grotesk', fontSize: 'var(--fs-label)', color: 'var(--text-secondary)' }}>CONFIDENCE</div>
                    <div style={{ fontFamily: 'Space Grotesk', fontSize: 19, fontWeight: 700, color: 'var(--trace)' }}>
                      {formatPercent(result.confidence)}
                    </div>
                  </div>
                )}
              </div>
            </Panel>

            {/* TreeSHAP Feature Contributions */}
            {result.feature_contributions && result.feature_contributions.length > 0 && (() => {
              const maxContrib = Math.max(
                ...result.feature_contributions.map(c => Math.abs(c.contribution)),
                0.001
              );
              return (
                <Panel>
                  <PanelHeader title="FEATURE CONTRIBUTIONS (TREESHAP)" action={
                    <span style={{ fontSize: 'var(--fs-meta)', color: 'var(--text-secondary)' }}>Log-odds impact</span>
                  } />
                  <div style={{ padding: '12px 16px', display: 'flex', flexDirection: 'column', gap: 10 }}>
                    {result.feature_contributions.map((fc, i) => {
                      const pct = Math.min(100, (Math.abs(fc.contribution) / maxContrib) * 100);
                      const isRisk = fc.direction === 'increase';
                      return (
                        <div key={i}>
                          <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 4, fontSize: 'var(--fs-shap-label)' }}>
                            <span style={{ color: 'var(--text-primary)' }}>{fc.feature}</span>
                            <span style={{ fontFamily: 'Space Grotesk', fontWeight: 600, fontSize: 'var(--fs-label)', color: isRisk ? 'var(--risk)' : 'var(--trace)' }}>
                              {isRisk ? '+' : '-'}{Math.abs(fc.contribution).toFixed(3)}
                            </span>
                          </div>
                          <div style={{ height: 5, background: 'var(--border)', borderRadius: 3, overflow: 'hidden' }}>
                            <div style={{ width: `${pct}%`, height: '100%', background: isRisk ? 'var(--risk)' : 'var(--trace)', borderRadius: 3 }} />
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </Panel>
              );
            })()}

            {/* Risk Factors */}
            <Panel>
              <PanelHeader title="CONTRIBUTING FACTORS" />
              <div style={{ padding: '10px 16px' }}>
                {result.major_risk_factors.map((f, i) => (
                  <div key={i} style={{ display: 'flex', alignItems: 'center', gap: 8, padding: '5px 0', borderBottom: i < result.major_risk_factors.length - 1 ? '1px solid var(--border)' : 'none' }}>
                    <div style={{ width: 6, height: 6, borderRadius: '50%', background: 'var(--risk)', flexShrink: 0 }} />
                    <span style={{ fontSize: 'var(--fs-body)', color: 'var(--text-primary)' }}>{f}</span>
                  </div>
                ))}
              </div>
            </Panel>

            {/* Actions */}
            <Panel>
              <PanelHeader title="SUGGESTED ACTIONS" />
              <div style={{ padding: '10px 16px' }}>
                {result.suggested_actions.map((a, i) => (
                  <div key={i} style={{ display: 'flex', alignItems: 'flex-start', gap: 8, padding: '6px 0', borderBottom: i < result.suggested_actions.length - 1 ? '1px solid var(--border)' : 'none' }}>
                    <span style={{ fontFamily: 'Space Grotesk', fontSize: 'var(--fs-label)', fontWeight: 700, color: 'var(--trace)', marginTop: 1, flexShrink: 0 }}>→</span>
                    <span style={{ fontSize: 'var(--fs-body)', color: 'var(--text-secondary)', lineHeight: 1.4 }}>{a}</span>
                  </div>
                ))}
              </div>
            </Panel>
          </>
        )}
      </div>
    </div>
  );
}
