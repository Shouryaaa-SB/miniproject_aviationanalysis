import React, { useState, useEffect } from 'react';
import { useLocation, useNavigate } from 'react-router-dom';
import { Search, Bell, RefreshCw, AlertTriangle } from 'lucide-react';
import { api } from '../../services/api';
import { mockDashboardOverview } from '../../data/mockData';
import type { CongestionAlert, WeatherAlert } from '../../types';

const PAGE_TITLES: Record<string, string> = {
  '/': 'Command Center',
  '/predictions': 'Flight Predictions',
  '/weather': 'Weather Intelligence',
  '/congestion': 'Airport Congestion',
  '/explainability': 'Explainable AI',
  '/reports': 'Operational Reports',
  '/settings': 'Settings',
};

interface TopbarProps {
  isDemo: boolean;
  onRetry: () => void;
  checking: boolean;
}

export function Topbar({ isDemo, onRetry, checking }: TopbarProps) {
  const location = useLocation();
  const navigate = useNavigate();
  const title = PAGE_TITLES[location.pathname] || 'FlightSense';
  const [now, setNow] = useState(new Date());
  const [search, setSearch] = useState('');
  const [alertsOpen, setAlertsOpen] = useState(false);
  const [congestionAlerts, setCongestionAlerts] = useState<CongestionAlert[]>([]);
  const [weatherAlerts, setWeatherAlerts] = useState<WeatherAlert[]>([]);

  useEffect(() => {
    const t = setInterval(() => setNow(new Date()), 1000);
    return () => clearInterval(t);
  }, []);

  useEffect(() => {
    if (isDemo) {
      setCongestionAlerts(mockDashboardOverview.congestion_alerts);
      setWeatherAlerts(mockDashboardOverview.weather_alerts);
      return;
    }
    api.getDashboard()
      .then(d => {
        setCongestionAlerts(d.congestion_alerts || []);
        setWeatherAlerts(d.weather_alerts || []);
      })
      .catch(() => {});
  }, [isDemo]);

  const handleSearchKeyDown = (e: React.KeyboardEvent<HTMLInputElement>) => {
    if (e.key === 'Enter') {
      const q = search.trim();
      navigate(q ? `/reports?search=${encodeURIComponent(q)}` : '/reports');
    }
  };

  const hasAlerts = congestionAlerts.length > 0 || weatherAlerts.length > 0;

  return (
    <header style={{
      height: 56,
      background: 'var(--glass)',
      borderBottom: '1px solid var(--border)',
      display: 'flex',
      alignItems: 'center',
      padding: '0 18px',
      gap: 12,
      flexShrink: 0,
      position: 'relative',
      zIndex: 30,
    }}>
      <h1 style={{
        fontFamily: 'Space Grotesk',
        fontSize: 'var(--fs-topbar-title)',
        fontWeight: 600,
        color: 'var(--text-primary)',
        margin: 0,
        letterSpacing: '-0.01em',
        whiteSpace: 'nowrap',
        flexShrink: 0,
      }}>
        {title}
      </h1>

      <div style={{ flex: 1 }} />

      {/* Search */}
      <div style={{ position: 'relative', display: 'flex', alignItems: 'center', flex: '0 1 295px', minWidth: 190 }}>
        <Search size={14} color="var(--text-secondary)" style={{ position: 'absolute', left: 10 }} />
        <input
          value={search}
          onChange={e => setSearch(e.target.value)}
          onKeyDown={handleSearchKeyDown}
          placeholder="Search flights, airports... (Enter)"
          aria-label="Global flight search"
          style={{
            background: 'var(--ink)',
            border: '1px solid var(--border)',
            borderRadius: 4,
            padding: '6px 12px 6px 32px',
            fontSize: 'var(--fs-input)',
            color: 'var(--text-primary)',
            width: '100%',
            boxSizing: 'border-box',
            outline: 'none',
            fontFamily: 'Inter',
          }}
        />
      </div>

      {/* API Status */}
      <button
        onClick={onRetry}
        title="Retry backend connection"
        style={{
          display: 'flex',
          alignItems: 'center',
          gap: 6,
          background: isDemo ? 'rgba(245,158,11,0.1)' : 'rgba(34,197,94,0.1)',
          border: `1px solid ${isDemo ? 'rgba(245,158,11,0.3)' : 'rgba(34,197,94,0.3)'}`,
          borderRadius: 4,
          padding: '4px 10px',
          cursor: 'pointer',
          fontSize: 'var(--fs-meta)',
          whiteSpace: 'nowrap',
          fontFamily: 'Space Grotesk',
          fontWeight: 600,
          color: isDemo ? 'var(--amber)' : 'var(--trace)',
        }}
      >
        <RefreshCw size={11} style={{ animation: checking ? 'radar-rotate 1s linear infinite' : 'none' }} />
        {checking && isDemo ? 'Connecting...' : (isDemo ? 'Demo Mode' : 'API Connected')}
      </button>

      {/* Notifications */}
      <div style={{ position: 'relative' }}>
        <button
          onClick={() => setAlertsOpen(o => !o)}
          aria-label="System alerts"
          title="Operational alerts & telemetry status"
          style={{
            background: 'none', border: 'none', cursor: 'pointer',
            color: alertsOpen ? 'var(--text-primary)' : 'var(--slate)', position: 'relative', padding: 4,
          }}
        >
          <Bell size={16} />
          {hasAlerts && (
            <span style={{
              position: 'absolute', top: 2, right: 2,
              width: 6, height: 6, borderRadius: '50%',
              background: 'var(--risk)',
            }} />
          )}
        </button>

        {alertsOpen && (
          <div style={{
            position: 'absolute',
            right: 0,
            top: 34,
            width: 340,
            background: 'var(--panel)',
            border: '1px solid var(--border)',
            borderRadius: 6,
            padding: 12,
            boxShadow: '0 10px 30px rgba(0,0,0,0.5)',
            zIndex: 50,
            display: 'flex',
            flexDirection: 'column',
            gap: 8,
          }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', borderBottom: '1px solid var(--border)', paddingBottom: 6 }}>
              <span style={{ fontFamily: 'Space Grotesk', fontSize: 'var(--fs-label)', fontWeight: 700, color: 'var(--text-primary)' }}>
                OPERATIONAL ALERTS ({isDemo ? 'DEMO' : 'LIVE'})
              </span>
              <span style={{ fontSize: 'var(--fs-meta)', color: isDemo ? 'var(--amber)' : 'var(--trace)' }}>
                {isDemo ? 'Offline Fallback' : 'Backend Online'}
              </span>
            </div>

            {congestionAlerts.length > 0 ? congestionAlerts.slice(0, 4).map((a, idx) => (
              <button
                key={idx}
                onClick={() => { setAlertsOpen(false); navigate('/congestion'); }}
                style={{
                  display: 'flex', alignItems: 'center', justifyContent: 'space-between',
                  background: 'var(--ink)', border: '1px solid var(--border)', borderRadius: 4,
                  padding: '6px 8px', cursor: 'pointer', textAlign: 'left',
                }}
              >
                <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                  <AlertTriangle size={12} color={a.congestion_level === 'HIGH' ? 'var(--risk)' : 'var(--amber)'} />
                  <span style={{ fontFamily: 'Space Grotesk', fontSize: 'var(--fs-body)', fontWeight: 700, color: 'var(--text-primary)' }}>{a.airport}</span>
                  <span style={{ fontSize: 'var(--fs-meta)', color: 'var(--text-secondary)' }}>{a.traffic_volume.toLocaleString()} flights</span>
                </div>
                <span style={{ fontSize: 'var(--fs-meta)', fontFamily: 'Space Grotesk', fontWeight: 700, color: a.congestion_level === 'HIGH' ? 'var(--risk)' : 'var(--amber)' }}>
                  {a.congestion_level}
                </span>
              </button>
            )) : (
              <div style={{ fontSize: 'var(--fs-desc)', color: 'var(--text-secondary)' }}>No active congestion alerts.</div>
            )}

            <div style={{ borderTop: '1px solid var(--border)', paddingTop: 6, fontSize: 'var(--fs-meta)', color: 'var(--text-secondary)' }}>
              {weatherAlerts.length > 0
                ? `${weatherAlerts.length} active weather alert(s).`
                : 'Weather feed: unconfigured in baseline mode.'}
            </div>
          </div>
        )}
      </div>

      {/* Clock */}
      <div style={{
        fontFamily: 'Space Grotesk',
        fontSize: 'var(--fs-label)',
        color: 'var(--text-secondary)',
        letterSpacing: '0.03em',
        minWidth: 100,
      }}>
        {now.toLocaleTimeString('en-US', { hour12: false })}
        <div style={{ fontSize: 'var(--fs-meta)', color: 'var(--text-secondary)', opacity: 0.6 }}>
          {now.toLocaleDateString('en-US', { month: 'short', day: 'numeric' })}
        </div>
      </div>
    </header>
  );
}
