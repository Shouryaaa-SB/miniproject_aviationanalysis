import React, { useEffect, useMemo, useState } from 'react';
import { useSearchParams } from 'react-router-dom';
import { Search, Download, ChevronUp, ChevronDown } from 'lucide-react';
import { api, getApiBaseUrl } from '../services/api';
import { mockReportsResponse } from '../data/mockData';
import { Panel, PanelHeader, Loading, ErrorState, RiskBadge } from '../components/common';
import { formatPercent, formatTime, formatNumber, probabilityToColor, formatSignedDelay, delayColor } from '../utils';
import type { ReportsResponse, ReportFlight, RiskLevel } from '../types';

const DEFAULT_AIRLINES = ['', 'AA', 'AS', 'B6', 'DL', 'EV', 'F9', 'HA', 'MQ', 'NK', 'OO', 'UA', 'US', 'VX', 'WN'];
const DEFAULT_AIRPORTS = ['', 'ATL', 'BOS', 'CLT', 'DEN', 'DFW', 'DTW', 'EWR', 'FLL', 'IAH', 'JFK', 'LAS', 'LAX', 'LGA', 'MCO', 'MIA', 'MSP', 'ORD', 'PHL', 'PHX', 'SEA', 'SFO', 'SLC'];
const RISK_LEVELS: ('' | RiskLevel)[] = ['', 'HIGH', 'MODERATE', 'LOW'];
const PAGE_SIZE = 50;

type SortKey = keyof ReportFlight;

function FilterSelect({ label, value, onChange, options }: { label: string; value: string; onChange: (v: string) => void; options: string[] }) {
  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
      <label style={{ fontFamily: 'Space Grotesk', fontSize: 'var(--fs-label)', fontWeight: 600, color: 'var(--text-secondary)' }}>{label}</label>
      <select value={value} onChange={e => onChange(e.target.value)} style={{
        background: 'var(--ink)', border: '1px solid var(--border)', borderRadius: 4,
        padding: '6px 10px', fontSize: 'var(--fs-input)', color: 'var(--text-primary)',
        outline: 'none', fontFamily: 'Inter',
      }}>
        {options.map(o => <option key={o} value={o}>{o || 'All'}</option>)}
      </select>
    </div>
  );
}

function SortIcon({ field, sortKey, sortDir }: { field: string; sortKey: string; sortDir: 'asc' | 'desc' }) {
  if (field !== sortKey) return <span style={{ opacity: 0.25, fontSize: 'var(--fs-meta)' }}>↕</span>;
  return sortDir === 'asc' ? <ChevronUp size={13} /> : <ChevronDown size={13} />;
}

function exportToCSV(reports: ReportFlight[]) {
  const headers = ['Flight', 'Airline', 'Origin', 'Destination', 'Departure', 'Delay Prob', 'Est. Delay (min)', 'Risk', 'Factors'];
  const esc = (v: unknown) => {
    const s = String(v ?? '');
    return /[,"\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
  };
  const rows = reports.map(r => [
    r.flight_number, r.airline_code, r.origin, r.destination,
    r.departure_time,
    (r.delay_probability * 100).toFixed(1) + '%',
    r.predicted_delay_minutes,
    r.risk_level,
    r.major_risk_factors.join('; '),
  ]);
  const csv = [headers, ...rows].map(r => r.map(esc).join(',')).join('\n');
  const blob = new Blob([csv], { type: 'text/csv;charset=utf-8' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url; a.download = 'flightsense_report.csv'; a.click();
  URL.revokeObjectURL(url);
}

export function OperationalReports({ isDemo }: { isDemo: boolean }) {
  const [searchParams] = useSearchParams();
  const [data, setData] = useState<ReportsResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [search, setSearch] = useState(() => searchParams.get('search') || '');
  const [airline, setAirline] = useState('');
  const [origin, setOrigin] = useState('');
  const [riskFilter, setRiskFilter] = useState('');
  const [sortKey, setSortKey] = useState<SortKey>('departure_time');
  const [sortDir, setSortDir] = useState<'asc' | 'desc'>('asc');
  const [page, setPage] = useState(1);
  const [airlineOptions, setAirlineOptions] = useState<string[]>(DEFAULT_AIRLINES);
  const [airportOptions, setAirportOptions] = useState<string[]>(DEFAULT_AIRPORTS);

  useEffect(() => {
    const q = searchParams.get('search') || '';
    if (q) {
      setSearch(q);
      setPage(1);
    }
  }, [searchParams]);

  useEffect(() => {
    if (isDemo) {
      setAirlineOptions(DEFAULT_AIRLINES);
      setAirportOptions(DEFAULT_AIRPORTS);
      return;
    }
    api.getMetadata()
      .then(meta => {
        if (meta.airlines?.length) setAirlineOptions(['', ...meta.airlines.map(a => a.code)]);
        if (meta.airports?.length) setAirportOptions(['', ...meta.airports.map(a => a.code)]);
      })
      .catch(() => {});
  }, [isDemo]);

  const toBackendSortBy = (key: SortKey) => {
    if (key === 'risk_level') return 'delay_probability';
    if (
      key === 'flight_number' || key === 'airline_code' || key === 'origin' || key === 'destination' ||
      key === 'departure_time' || key === 'delay_probability' || key === 'predicted_delay_minutes'
    ) {
      return key;
    }
    return 'departure_time';
  };

  const load = async () => {
    setLoading(true); setError(null);
    try {
      const d = isDemo
        ? mockReportsResponse
        : await api.getReports({
            page,
            page_size: PAGE_SIZE,
            ...(search.trim() ? { search: search.trim() } : {}),
            ...(airline ? { airline } : {}),
            ...(origin ? { origin } : {}),
            ...(riskFilter ? { risk_level: riskFilter } : {}),
            sort_by: toBackendSortBy(sortKey),
            sort_order: sortDir,
          });
      setData(d);
    } catch { setError('Failed to load reports.'); }
    finally { setLoading(false); }
  };

  useEffect(() => {
    const timer = setTimeout(() => { load(); }, isDemo ? 0 : 180);
    return () => clearTimeout(timer);
  }, [isDemo, search, airline, origin, riskFilter, sortKey, sortDir, page]);

  const handleSort = (key: SortKey) => {
    setPage(1);
    if (sortKey === key) setSortDir(d => d === 'asc' ? 'desc' : 'asc');
    else { setSortKey(key); setSortDir('asc'); }
  };

  const handleExport = async () => {
    if (isDemo) {
      exportToCSV(rowsToRender);
      return;
    }
    try {
      const qs = new URLSearchParams({
        format: 'csv',
        page: '1',
        page_size: '200',
        sort_by: toBackendSortBy(sortKey),
        sort_order: sortDir,
      });
      if (search.trim()) qs.set('search', search.trim());
      if (airline) qs.set('airline', airline);
      if (origin) qs.set('origin', origin);
      if (riskFilter) qs.set('risk_level', riskFilter);
      const resp = await fetch(`${getApiBaseUrl()}/reports?${qs.toString()}`);
      if (!resp.ok) throw new Error('CSV export failed');
      const blob = await resp.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = 'flightsense_report.csv';
      a.click();
      URL.revokeObjectURL(url);
    } catch {
      exportToCSV(rowsToRender);
    }
  };

  const rowsToRender = useMemo(() => {
    if (!data) return [];
    if (!isDemo) return data.reports;
    return data.reports
      .filter(r =>
        (!search || r.flight_number.toLowerCase().includes(search.toLowerCase()) || r.origin.toLowerCase().includes(search.toLowerCase()) || r.destination.toLowerCase().includes(search.toLowerCase())) &&
        (!airline || r.airline_code === airline) &&
        (!origin || r.origin === origin) &&
        (!riskFilter || r.risk_level === riskFilter)
      )
      .sort((a, b) => {
        const av = a[sortKey] ?? '';
        const bv = b[sortKey] ?? '';
        const cmp = av < bv ? -1 : av > bv ? 1 : 0;
        return sortDir === 'asc' ? cmp : -cmp;
      });
  }, [data, isDemo, search, airline, origin, riskFilter, sortKey, sortDir]);

  const thStyle = (_key: SortKey): React.CSSProperties => ({
    padding: '8px 14px', textAlign: 'left',
    fontFamily: 'Space Grotesk', fontSize: 'var(--fs-table-head)', fontWeight: 600, color: 'var(--text-secondary)',
    cursor: 'pointer', userSelect: 'none', whiteSpace: 'nowrap',
  });

  if (loading && !data) return <Loading label="Loading FlightSense operational reports..." />;
  if (error && !data) return <ErrorState message={error} onRetry={load} />;
  if (!data) return null;

  const highCount = rowsToRender.filter(r => r.risk_level === 'HIGH').length;
  const modCount = rowsToRender.filter(r => r.risk_level === 'MODERATE').length;
  const lowCount = rowsToRender.filter(r => r.risk_level === 'LOW').length;
  const totalMatches = isDemo ? rowsToRender.length : data.total;
  const pageSize = data.page_size || PAGE_SIZE;
  const totalPages = isDemo ? 1 : Math.max(1, Math.ceil(data.total / pageSize));

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>

      {/* Summary Strip */}
      <div style={{ display: 'flex', gap: 10 }}>
        {[
          { label: 'TOTAL MATCHING', value: formatNumber(totalMatches), color: 'var(--text-primary)' },
          { label: 'HIGH RISK (PAGE)', value: formatNumber(highCount), color: '#EF4444' },
          { label: 'MODERATE RISK (PAGE)', value: formatNumber(modCount), color: '#F59E0B' },
          { label: 'LOW RISK (PAGE)', value: formatNumber(lowCount), color: '#22C55E' },
        ].map(({ label, value, color }) => (
          <div key={label} style={{ flex: 1, background: 'var(--glass)', border: '1px solid var(--border)', borderRadius: 6, padding: '12px 16px' }}>
            <div style={{ fontFamily: 'Space Grotesk', fontSize: 'var(--fs-label)', fontWeight: 600, color: 'var(--text-secondary)', marginBottom: 4 }}>{label}</div>
            <div style={{ fontFamily: 'Space Grotesk', fontSize: 22, fontWeight: 700, color }}>{value}</div>
          </div>
        ))}
      </div>

      {/* Filters */}
      <Panel style={{ padding: 16 }}>
        <div style={{ display: 'flex', gap: 12, alignItems: 'flex-end', flexWrap: 'wrap' }}>
          <div style={{ flex: 2, minWidth: 160 }}>
            <label style={{ fontFamily: 'Space Grotesk', fontSize: 'var(--fs-label)', fontWeight: 600, color: 'var(--text-secondary)', display: 'block', marginBottom: 4 }}>SEARCH</label>
            <div style={{ position: 'relative' }}>
              <Search size={14} color="var(--text-secondary)" style={{ position: 'absolute', left: 9, top: 10 }} />
              <input value={search} onChange={e => { setSearch(e.target.value); setPage(1); }} placeholder="Flight number, carrier, airport..."
                style={{ background: 'var(--ink)', border: '1px solid var(--border)', borderRadius: 4, padding: '6px 10px 6px 30px', fontSize: 'var(--fs-input)', color: 'var(--text-primary)', outline: 'none', width: '100%', boxSizing: 'border-box', fontFamily: 'Inter' }} />
            </div>
          </div>
          <FilterSelect label="AIRLINE" value={airline} onChange={v => { setAirline(v); setPage(1); }} options={airlineOptions} />
          <FilterSelect label="ORIGIN" value={origin} onChange={v => { setOrigin(v); setPage(1); }} options={airportOptions} />
          <FilterSelect label="RISK LEVEL" value={riskFilter} onChange={v => { setRiskFilter(v); setPage(1); }} options={RISK_LEVELS} />
          <button onClick={handleExport} style={{
            display: 'flex', alignItems: 'center', gap: 6,
            background: 'var(--glass)', border: '1px solid var(--border)',
            borderRadius: 4, padding: '7px 14px', cursor: 'pointer',
            fontFamily: 'Space Grotesk', fontSize: 'var(--fs-body)', fontWeight: 600, color: 'var(--trace)',
          }}>
            <Download size={14} /> Export CSV
          </button>
          {isDemo && <span className="demo-badge">DEMO DATA</span>}
        </div>
      </Panel>

      {/* Table */}
      <Panel>
        <PanelHeader
          title={`FLIGHT DELAY PREDICTIONS (${formatNumber(rowsToRender.length)} shown of ${formatNumber(totalMatches)})`}
          action={loading ? <span style={{ fontSize: 'var(--fs-meta)', color: 'var(--text-secondary)' }}>Updating...</span> : undefined}
        />
        <div style={{ overflowX: 'auto' }}>
          <table className="ui-table">
            <thead>
              <tr style={{ borderBottom: '1px solid var(--border)' }}>
                {([
                  ['flight_number', 'Flight'],
                  ['airline_code', 'Airline'],
                  ['origin', 'Origin'],
                  ['destination', 'Dest.'],
                  ['departure_time', 'Departure'],
                  ['delay_probability', 'Delay Prob.'],
                  ['predicted_delay_minutes', 'Est. Delay'],
                  ['risk_level', 'Risk'],
                ] as [SortKey, string][]).map(([key, label]) => (
                  <th key={key} style={thStyle(key)} onClick={() => handleSort(key)}>
                    <span style={{ display: 'flex', alignItems: 'center', gap: 4 }}>
                      {label} <SortIcon field={key} sortKey={sortKey} sortDir={sortDir} />
                    </span>
                  </th>
                ))}
                <th style={{ padding: '8px 14px', textAlign: 'left', fontFamily: 'Space Grotesk', fontSize: 'var(--fs-table-head)', fontWeight: 600, color: 'var(--text-secondary)' }}>Factors</th>
              </tr>
            </thead>
            <tbody>
              {rowsToRender.map((r, i) => (
                <tr key={i}
                  style={{ borderBottom: '1px solid var(--border)', transition: 'background 0.1s' }}
                  onMouseEnter={e => (e.currentTarget.style.background = 'rgba(255,255,255,0.025)')}
                  onMouseLeave={e => (e.currentTarget.style.background = 'transparent')}
                >
                  <td style={{ padding: '9px 14px', fontFamily: 'Space Grotesk', fontWeight: 700, color: 'var(--text-primary)', whiteSpace: 'nowrap' }}>{r.flight_number}</td>
                  <td style={{ padding: '9px 14px', color: 'var(--text-secondary)', fontFamily: 'Space Grotesk', fontWeight: 600 }}>{r.airline_code}</td>
                  <td style={{ padding: '9px 14px', color: 'var(--text-primary)' }}>{r.origin}</td>
                  <td style={{ padding: '9px 14px', color: 'var(--text-primary)' }}>{r.destination}</td>
                  <td style={{ padding: '9px 14px', color: 'var(--text-secondary)', whiteSpace: 'nowrap' }}>{formatTime(r.departure_time)}</td>
                  <td style={{ padding: '9px 14px' }}>
                    <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                      <div style={{ width: 48, height: 3, background: 'var(--border)', borderRadius: 2 }}>
                        <div style={{ width: `${Math.min(100, r.delay_probability * 100)}%`, height: '100%', background: probabilityToColor(r.delay_probability), borderRadius: 2 }} />
                      </div>
                      <span style={{ fontFamily: 'Space Grotesk', fontWeight: 600, fontSize: 'var(--fs-desc)', color: probabilityToColor(r.delay_probability) }}>
                        {formatPercent(r.delay_probability)}
                      </span>
                    </div>
                  </td>
                  <td style={{ padding: '9px 14px', fontFamily: 'Space Grotesk', color: delayColor(r.predicted_delay_minutes), whiteSpace: 'nowrap' }}>
                    {formatSignedDelay(r.predicted_delay_minutes)}
                  </td>
                  <td style={{ padding: '9px 14px' }}><RiskBadge level={r.risk_level} /></td>
                  <td style={{ padding: '9px 14px', maxWidth: 260 }}>
                    <div style={{ fontSize: 'var(--fs-desc)', color: 'var(--text-secondary)', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                      {r.major_risk_factors.join(', ') || '—'}
                    </div>
                  </td>
                </tr>
              ))}
              {rowsToRender.length === 0 && (
                <tr><td colSpan={9} style={{ padding: 32, textAlign: 'center', color: 'var(--text-secondary)' }}>No FlightSense flight records match your filters.</td></tr>
              )}
            </tbody>
          </table>
        </div>
        {!isDemo && totalPages > 1 && (
          <div style={{
            display: 'flex', alignItems: 'center', justifyContent: 'space-between',
            padding: '10px 16px', borderTop: '1px solid var(--border)', fontSize: 'var(--fs-desc)', color: 'var(--text-secondary)',
          }}>
            <span>Page {page} of {totalPages} ({formatNumber(totalMatches)} total flights)</span>
            <div style={{ display: 'flex', gap: 8 }}>
              <button
                disabled={page <= 1}
                onClick={() => setPage(p => Math.max(1, p - 1))}
                style={{
                  background: 'var(--ink)', border: '1px solid var(--border)', borderRadius: 4,
                  padding: '5px 12px', fontSize: 'var(--fs-label)', fontFamily: 'Space Grotesk', fontWeight: 600,
                  color: page <= 1 ? 'var(--slate)' : 'var(--text-primary)', cursor: page <= 1 ? 'not-allowed' : 'pointer',
                }}
              >
                Prev
              </button>
              <button
                disabled={page >= totalPages}
                onClick={() => setPage(p => Math.min(totalPages, p + 1))}
                style={{
                  background: 'var(--ink)', border: '1px solid var(--border)', borderRadius: 4,
                  padding: '5px 12px', fontSize: 'var(--fs-label)', fontFamily: 'Space Grotesk', fontWeight: 600,
                  color: page >= totalPages ? 'var(--slate)' : 'var(--text-primary)', cursor: page >= totalPages ? 'not-allowed' : 'pointer',
                }}
              >
                Next
              </button>
            </div>
          </div>
        )}
      </Panel>

      {/* Airport Risk Summary */}
      <Panel>
        <PanelHeader title="AIRPORT RISK SUMMARY" />
        <div style={{ overflowX: 'auto' }}>
          <table className="ui-table">
            <thead>
              <tr style={{ borderBottom: '1px solid var(--border)' }}>
                {['Airport', 'High Risk', 'Moderate Risk', 'Low Risk', 'Total', 'Risk Profile'].map(h => (
                  <th key={h} className="ui-th" style={{ padding: '8px 16px' }}>{h}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {data.airport_risk_summary.map((s, i) => {
                const total = s.high_risk_count + s.moderate_risk_count + s.low_risk_count;
                return (
                  <tr key={i} style={{ borderBottom: '1px solid var(--border)' }}>
                    <td style={{ padding: '10px 16px', fontFamily: 'Space Grotesk', fontWeight: 700, color: 'var(--text-primary)' }}>{s.airport}</td>
                    <td style={{ padding: '10px 16px', color: '#EF4444', fontFamily: 'Space Grotesk', fontWeight: 600 }}>{formatNumber(s.high_risk_count)}</td>
                    <td style={{ padding: '10px 16px', color: '#F59E0B', fontFamily: 'Space Grotesk', fontWeight: 600 }}>{formatNumber(s.moderate_risk_count)}</td>
                    <td style={{ padding: '10px 16px', color: '#22C55E', fontFamily: 'Space Grotesk', fontWeight: 600 }}>{formatNumber(s.low_risk_count)}</td>
                    <td style={{ padding: '10px 16px', color: 'var(--text-secondary)' }}>{formatNumber(total)}</td>
                    <td style={{ padding: '10px 16px', width: 160 }}>
                      <div style={{ display: 'flex', height: 6, borderRadius: 3, overflow: 'hidden', gap: 1 }}>
                        <div style={{ flex: s.high_risk_count, background: '#EF4444' }} />
                        <div style={{ flex: s.moderate_risk_count, background: '#F59E0B' }} />
                        <div style={{ flex: s.low_risk_count, background: '#22C55E' }} />
                      </div>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </Panel>
    </div>
  );
}
