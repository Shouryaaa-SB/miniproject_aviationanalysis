import React, { useState } from 'react';
import { NavLink } from 'react-router-dom';
import {
  Radar, Plane, CloudRain, Building2, Brain,
  FileBarChart, Settings, ChevronRight, Circle
} from 'lucide-react';

const NAV = [
  { to: '/', icon: Radar, label: 'Command Center' },
  { to: '/predictions', icon: Plane, label: 'Flight Predictions' },
  { to: '/weather', icon: CloudRain, label: 'Weather Intelligence' },
  { to: '/congestion', icon: Building2, label: 'Airport Congestion' },
  { to: '/explainability', icon: Brain, label: 'Explainable AI' },
  { to: '/reports', icon: FileBarChart, label: 'Operational Reports' },
  { to: '/settings', icon: Settings, label: 'Settings' },
];

interface SidebarProps {
  isDemo: boolean;
  systemOk: boolean;
}

export function Sidebar({ isDemo, systemOk }: SidebarProps) {
  const [expanded, setExpanded] = useState(false);

  return (
    <aside
      style={{
        width: expanded ? 242 : 58,
        background: 'var(--glass)',
        borderRight: '1px solid var(--border)',
        display: 'flex',
        flexDirection: 'column',
        transition: 'width 0.2s ease',
        flexShrink: 0,
        zIndex: 20,
        overflow: 'hidden',
      }}
      onMouseEnter={() => setExpanded(true)}
      onMouseLeave={() => setExpanded(false)}
    >
      {/* Logo */}
      <div style={{
        height: 56,
        display: 'flex',
        alignItems: 'center',
        padding: '0 16px',
        borderBottom: '1px solid var(--border)',
        gap: 10,
        flexShrink: 0,
      }}>
        <div style={{
          width: 24,
          height: 24,
          flexShrink: 0,
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'center',
        }}>
          <svg viewBox="0 0 24 24" width="22" height="22">
            <circle cx="12" cy="12" r="10" fill="none" stroke="#22C55E" strokeWidth="1" opacity="0.4"/>
            <circle cx="12" cy="12" r="6" fill="none" stroke="#22C55E" strokeWidth="1" opacity="0.6"/>
            <circle cx="12" cy="12" r="2" fill="#22C55E"/>
            <line x1="12" y1="2" x2="12" y2="22" stroke="#22C55E" strokeWidth="0.5" opacity="0.3"/>
            <line x1="2" y1="12" x2="22" y2="12" stroke="#22C55E" strokeWidth="0.5" opacity="0.3"/>
          </svg>
        </div>
        {expanded && (
          <div style={{ whiteSpace: 'nowrap', overflow: 'hidden' }}>
            <div style={{ fontFamily: 'Space Grotesk', fontWeight: 700, fontSize: 15, color: 'var(--text-primary)', letterSpacing: '-0.01em' }}>FlightSense</div>
            <div style={{ fontSize: 'var(--fs-meta)', color: 'var(--text-secondary)', marginTop: 0 }}>Predict Smarter. Fly Better.</div>
          </div>
        )}
      </div>

      {/* Nav */}
      <nav style={{ flex: 1, padding: '8px 0', overflowY: 'auto' }}>
        {NAV.map(({ to, icon: Icon, label }) => (
          <NavLink
            key={to}
            to={to}
            end={to === '/'}
            style={({ isActive }) => ({
              display: 'flex',
              alignItems: 'center',
              gap: 10,
              padding: '8px 16px',
              textDecoration: 'none',
              color: isActive ? 'var(--trace)' : 'var(--slate)',
              background: isActive ? 'rgba(34,197,94,0.07)' : 'transparent',
              borderRight: isActive ? '2px solid var(--trace)' : '2px solid transparent',
              transition: 'all 0.15s ease',
              marginBottom: 2,
              minHeight: 36,
              whiteSpace: 'nowrap',
            })}
          >
            {({ isActive }) => (
              <>
                <Icon size={18} style={{ flexShrink: 0 }} strokeWidth={isActive ? 2 : 1.5} />
                {expanded && (
                  <span style={{ fontFamily: 'Space Grotesk', fontSize: 'var(--fs-nav)', fontWeight: isActive ? 600 : 400 }}>
                    {label}
                  </span>
                )}
              </>
            )}
          </NavLink>
        ))}
      </nav>

      {/* Status + Profile */}
      <div style={{ borderTop: '1px solid var(--border)', padding: '12px 16px', flexShrink: 0 }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: expanded ? 10 : 0 }}>
          <Circle
            size={8}
            fill={systemOk ? '#22C55E' : '#EF4444'}
            color={systemOk ? '#22C55E' : '#EF4444'}
            style={{ flexShrink: 0 }}
          />
          {expanded && (
            <span style={{ fontSize: 'var(--fs-meta)', color: 'var(--text-secondary)', fontFamily: 'Space Grotesk' }}>
              {isDemo ? 'Demo Mode' : 'Live Backend'}
            </span>
          )}
        </div>
        {expanded && (
          <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
            <div style={{
              width: 26, height: 26, borderRadius: '50%',
              background: 'linear-gradient(135deg, #22C55E 0%, #0ea5e9 100%)',
              display: 'flex', alignItems: 'center', justifyContent: 'center',
              fontSize: 11, fontWeight: 700, color: '#000',
              flexShrink: 0,
            }}>FS</div>
            <div>
              <div style={{ fontSize: 'var(--fs-body)', fontWeight: 500, color: 'var(--text-primary)' }}>FlightSense</div>
              <div style={{ fontSize: 'var(--fs-meta)', color: 'var(--text-secondary)' }}>Aviation Intelligence</div>
            </div>
            <ChevronRight size={12} color="var(--text-secondary)" style={{ marginLeft: 'auto' }} />
          </div>
        )}
      </div>
    </aside>
  );
}
