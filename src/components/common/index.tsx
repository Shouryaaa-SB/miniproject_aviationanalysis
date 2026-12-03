import React from 'react';
import { RefreshCw, AlertCircle } from 'lucide-react';
import type { RiskLevel } from '../../types';
import { riskClass } from '../../utils';

export function Loading({ label = 'Loading FlightSense...' }: { label?: string }) {
  return (
    <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', padding: 48, gap: 10, color: 'var(--text-secondary)' }}>
      <RefreshCw size={16} style={{ animation: 'radar-rotate 1s linear infinite' }} />
      <span style={{ fontFamily: 'Space Grotesk', fontSize: 'var(--fs-body)' }}>{label}</span>
    </div>
  );
}

export function ErrorState({ message, onRetry }: { message: string; onRetry?: () => void }) {
  return (
    <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', padding: 48, gap: 12, color: 'var(--risk)' }}>
      <AlertCircle size={24} />
      <p style={{ margin: 0, fontSize: 'var(--fs-body)', color: 'var(--text-secondary)', textAlign: 'center', maxWidth: 340 }}>{message}</p>
      {onRetry && (
        <button onClick={onRetry} style={{
          background: 'var(--glass)', border: '1px solid var(--border)',
          borderRadius: 4, padding: '6px 14px', cursor: 'pointer',
          fontSize: 'var(--fs-label)', color: 'var(--text-primary)', fontFamily: 'Space Grotesk',
        }}>Retry</button>
      )}
    </div>
  );
}

export function RiskBadge({ level }: { level: RiskLevel }) {
  return (
    <span className={riskClass(level)} style={{
      display: 'inline-flex', alignItems: 'center',
      padding: '3px 8px', borderRadius: 3,
      fontSize: 'var(--fs-meta)', fontWeight: 700, fontFamily: 'Space Grotesk',
      letterSpacing: '0.03em', whiteSpace: 'nowrap',
    }}>
      {level}
    </span>
  );
}

export function Panel({ children, style }: { children: React.ReactNode; style?: React.CSSProperties }) {
  return (
    <div className="panel" style={{ borderRadius: 6, ...style }}>
      {children}
    </div>
  );
}

export function PanelHeader({ title, action }: { title: string; action?: React.ReactNode }) {
  return (
    <div style={{
      padding: '12px 16px',
      borderBottom: '1px solid var(--border)',
      display: 'flex', alignItems: 'center', justifyContent: 'space-between',
    }}>
      <span style={{ fontFamily: 'Space Grotesk', fontSize: 'var(--fs-section)', fontWeight: 600, color: 'var(--text-secondary)', letterSpacing: '0.04em' }}>
        {title}
      </span>
      {action}
    </div>
  );
}

export function EmptyState({ message }: { message: string }) {
  return (
    <div style={{ padding: 32, textAlign: 'center', color: 'var(--text-secondary)', fontSize: 'var(--fs-body)' }}>
      {message}
    </div>
  );
}
