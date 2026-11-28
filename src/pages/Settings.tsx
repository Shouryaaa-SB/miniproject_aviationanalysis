import React, { useState } from 'react';
import { getApiBaseUrl, setApiBaseUrl, resetApiBaseUrl } from '../services/api';
import { RefreshCw, CheckCircle } from 'lucide-react';
import { Panel, PanelHeader } from '../components/common';

function SettingRow({ label, description, children }: { label: string; description?: string; children: React.ReactNode }) {
  return (
    <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', padding: '14px 20px', borderBottom: '1px solid var(--border)' }}>
      <div>
        <div style={{ fontFamily: 'Space Grotesk', fontSize: 13, fontWeight: 500, color: 'var(--text-primary)', marginBottom: 2 }}>{label}</div>
        {description && <div style={{ fontSize: 11, color: 'var(--text-secondary)', maxWidth: 400 }}>{description}</div>}
      </div>
      {children}
    </div>
  );
}

export function Settings({ isDemo, onRetry, checking }: { isDemo: boolean; onRetry: () => void; checking: boolean }) {
  const [apiUrl, setApiUrl] = useState(() => getApiBaseUrl());

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 20, maxWidth: 720 }}>

      {/* Backend Connection */}
      <Panel>
        <PanelHeader title="BACKEND CONNECTION" />
        <SettingRow label="API Base URL" description="FastAPI backend endpoint. Persists in browser storage or defaults to VITE_API_BASE_URL.">
          <div style={{ display: 'flex', gap: 8, alignItems: 'center', flexWrap: 'wrap' }}>
            <input value={apiUrl} onChange={e => setApiUrl(e.target.value)} style={{
              background: 'var(--ink)', border: '1px solid var(--border)', borderRadius: 4,
              padding: '6px 10px', fontSize: 12, color: 'var(--text-primary)', outline: 'none',
              fontFamily: 'Inter', width: 260,
            }} />
            <button
              onClick={() => {
                const updated = setApiBaseUrl(apiUrl);
                setApiUrl(updated);
                onRetry();
              }}
              style={{
                background: 'rgba(34,197,94,0.12)', border: '1px solid rgba(34,197,94,0.4)', borderRadius: 4,
                padding: '6px 12px', fontSize: 11, fontFamily: 'Space Grotesk', fontWeight: 700,
                color: 'var(--trace)', cursor: 'pointer',
              }}
            >
              Apply & Test
            </button>
            <button
              onClick={() => {
                const reset = resetApiBaseUrl();
                setApiUrl(reset);
                onRetry();
              }}
              style={{
                background: 'var(--ink)', border: '1px solid var(--border)', borderRadius: 4,
                padding: '6px 10px', fontSize: 11, fontFamily: 'Space Grotesk', fontWeight: 600,
                color: 'var(--text-secondary)', cursor: 'pointer',
              }}
            >
              Reset
            </button>
          </div>
        </SettingRow>
        <SettingRow label="Connection Status" description="Current connection state between this frontend and the FastAPI backend.">
          <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
            <div style={{
              display: 'flex', alignItems: 'center', gap: 6,
              background: isDemo ? 'rgba(245,158,11,0.1)' : 'rgba(34,197,94,0.1)',
              border: `1px solid ${isDemo ? 'rgba(245,158,11,0.3)' : 'rgba(34,197,94,0.3)'}`,
              borderRadius: 4, padding: '5px 12px',
              fontFamily: 'Space Grotesk', fontSize: 12, fontWeight: 600,
              color: isDemo ? 'var(--amber)' : 'var(--trace)',
            }}>
              {isDemo ? '● Demo Mode' : <><CheckCircle size={12} /> Connected</>}
            </div>
            <button onClick={onRetry} style={{
              display: 'flex', alignItems: 'center', gap: 5,
              background: 'var(--glass)', border: '1px solid var(--border)',
              borderRadius: 4, padding: '5px 10px', cursor: 'pointer',
              fontFamily: 'Space Grotesk', fontSize: 11, color: 'var(--text-secondary)',
            }}>
              <RefreshCw size={11} style={{ animation: checking ? 'radar-rotate 1s linear infinite' : 'none' }} />
              Retry
            </button>
          </div>
        </SettingRow>
      </Panel>

      {/* API Endpoints */}
      <Panel>
        <PanelHeader title="API ENDPOINTS" />
        <div style={{ padding: 20, display: 'flex', flexDirection: 'column', gap: 8 }}>
          {[
            ['GET', '/health', 'Backend health + model status'],
            ['GET', '/dashboard/overview', 'Command Center KPIs and charts'],
            ['GET', '/flights', 'Paginated flight listing with predictions'],
            ['POST', '/predict', 'Single flight delay prediction'],
            ['GET', '/weather', 'Airport weather conditions'],
            ['GET', '/airports/congestion', 'Hourly traffic and congestion data'],
            ['GET', '/reports', 'Operational reports with CSV export'],
          ].map(([method, path, desc]) => (
            <div key={path} style={{ display: 'flex', alignItems: 'center', gap: 10, padding: '6px 0', borderBottom: '1px solid var(--border)' }}>
              <span style={{
                fontFamily: 'Space Grotesk', fontSize: 10, fontWeight: 700,
                color: method === 'POST' ? '#F59E0B' : '#22C55E',
                background: method === 'POST' ? 'rgba(245,158,11,0.1)' : 'rgba(34,197,94,0.1)',
                border: `1px solid ${method === 'POST' ? 'rgba(245,158,11,0.3)' : 'rgba(34,197,94,0.3)'}`,
                padding: '1px 6px', borderRadius: 3, minWidth: 36, textAlign: 'center',
              }}>{method}</span>
              <code style={{ fontSize: 12, color: 'var(--text-primary)', fontFamily: 'monospace' }}>
                {apiUrl}{path}
              </code>
              <span style={{ fontSize: 11, color: 'var(--text-secondary)', marginLeft: 'auto' }}>{desc}</span>
            </div>
          ))}
        </div>
      </Panel>

      {/* Demo Mode */}
      <Panel>
        <PanelHeader title="DEMO MODE" />
        <SettingRow label="Current Mode" description="When the backend is unreachable, the frontend automatically switches to Demo Mode. All data shown is simulated and clearly labelled.">
          <span style={{ fontFamily: 'Space Grotesk', fontSize: 12, color: isDemo ? 'var(--amber)' : 'var(--trace)' }}>
            {isDemo ? 'Active (Backend Offline)' : 'Inactive (Backend Connected)'}
          </span>
        </SettingRow>
        <SettingRow label="Mock Data Source" description="Demo data is served from src/data/mockData.ts and is never presented as real ML predictions.">
          <code style={{ fontSize: 11, color: 'var(--text-secondary)', fontFamily: 'monospace' }}>src/data/mockData.ts</code>
        </SettingRow>
      </Panel>

      {/* Tech Stack */}
      <Panel>
        <PanelHeader title="TECHNOLOGY STACK" />
        <div style={{ padding: 20, display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 10 }}>
          {[
            ['Frontend', 'React 19 + Vite + TypeScript'],
            ['Styling', 'Tailwind CSS v4'],
            ['Charts', 'Recharts'],
            ['Icons', 'Lucide React'],
            ['HTTP Client', 'Axios'],
            ['Routing', 'React Router v7'],
            ['Backend', 'FastAPI + Python'],
            ['ML Models', 'LightGBM (Classifier + L1 Regressor)'],
          ].map(([label, value]) => (
            <div key={label} style={{ padding: '10px 0', borderBottom: '1px solid var(--border)' }}>
              <div style={{ fontFamily: 'Space Grotesk', fontSize: 10, fontWeight: 600, color: 'var(--text-secondary)', marginBottom: 3 }}>{label}</div>
              <div style={{ fontSize: 12, color: 'var(--text-primary)' }}>{value}</div>
            </div>
          ))}
        </div>
      </Panel>

      {/* About */}
      <Panel style={{ padding: 20 }}>
        <div style={{ fontFamily: 'Space Grotesk', fontSize: 15, fontWeight: 700, color: 'var(--text-primary)', marginBottom: 6 }}>Project 131</div>
        <div style={{ fontSize: 12, color: 'var(--text-secondary)', lineHeight: 1.7 }}>
          Predictive Aviation Analytics & Flight Delay Mitigation Engine — developed as part of the AIML course at GLA University.
          The system fuses historical on-time performance data with weather telemetry and airport traffic logs to predict delay risk before escalation.
        </div>
      </Panel>
    </div>
  );
}
