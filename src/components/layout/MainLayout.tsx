import React from 'react';
import { Outlet } from 'react-router-dom';
import { Sidebar } from './Sidebar';
import { Topbar } from './Topbar';

interface MainLayoutProps {
  isDemo: boolean;
  checking: boolean;
  onRetry: () => void;
}

export function MainLayout({ isDemo, checking, onRetry }: MainLayoutProps) {
  return (
    <div style={{ display: 'flex', height: '100vh', overflow: 'hidden', background: 'var(--ink)' }}>
      <Sidebar isDemo={isDemo} systemOk={!isDemo} />
      <div style={{ flex: 1, display: 'flex', flexDirection: 'column', overflow: 'hidden' }}>
        <Topbar isDemo={isDemo} onRetry={onRetry} checking={checking} />
        {isDemo && (
          <div style={{
            background: 'rgba(245,158,11,0.08)',
            borderBottom: '1px solid rgba(245,158,11,0.2)',
            padding: '6px 20px',
            display: 'flex',
            alignItems: 'center',
            gap: 8,
            fontSize: 'var(--fs-desc)',
            color: 'var(--amber)',
            fontFamily: 'Space Grotesk',
            fontWeight: 500,
          }}>
            <span style={{ fontWeight: 700 }}>{checking ? 'CONNECTING' : 'DEMO MODE'}</span>
            <span style={{ opacity: 0.7 }}>
              {checking
                ? '— Checking backend API availability (hosted free-tier instances may take ~30–60s to wake up)...'
                : '— Backend not connected. All data shown is simulated for demonstration purposes and does not represent real ML predictions.'}
            </span>
          </div>
        )}
        <main style={{ flex: 1, overflow: 'auto', padding: 20, display: 'flex', flexDirection: 'column' }}>
          <div style={{ flex: 1 }}>
            <Outlet />
          </div>
          <footer style={{
            marginTop: 24,
            paddingTop: 12,
            borderTop: '1px solid var(--border)',
            display: 'flex',
            justifyContent: 'space-between',
            alignItems: 'center',
            flexWrap: 'wrap',
            gap: 8,
            fontSize: 'var(--fs-meta)',
            color: 'var(--text-secondary)',
          }}>
            <span>
              <strong style={{ color: 'var(--text-primary)', fontFamily: 'Space Grotesk', fontWeight: 600 }}>FlightSense</strong>
              {' '}— Predict Smarter. Fly Better.
            </span>
            <span>AI-Powered Aviation Intelligence Platform</span>
          </footer>
        </main>
      </div>
    </div>
  );
}
