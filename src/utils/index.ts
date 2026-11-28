import type { RiskLevel } from '../types';

export function formatPercent(value: number): string {
  return `${(value * 100).toFixed(1)}%`;
}

export function formatTime(iso: string): string {
  const m = iso.match(/T(\d{2}:\d{2})/);
  if (m) return m[1];
  return new Date(iso).toLocaleTimeString('en-US', { hour: '2-digit', minute: '2-digit', hour12: false });
}

export function formatDate(iso: string): string {
  const m = iso.match(/^(\d{4})-(\d{2})-(\d{2})/);
  if (m) {
    const dt = new Date(Number(m[1]), Number(m[2]) - 1, Number(m[3]));
    return dt.toLocaleDateString('en-US', { month: 'short', day: 'numeric', year: 'numeric' });
  }
  return new Date(iso).toLocaleDateString('en-US', { month: 'short', day: 'numeric', year: 'numeric' });
}

export function riskClass(level: RiskLevel): string {
  return level === 'HIGH' ? 'risk-badge-high' : level === 'MODERATE' ? 'risk-badge-moderate' : 'risk-badge-low';
}

export function riskColor(level: RiskLevel): string {
  return level === 'HIGH' ? '#EF4444' : level === 'MODERATE' ? '#F59E0B' : '#22C55E';
}

export function formatNumber(n: number): string {
  return n.toLocaleString('en-US');
}

export function probabilityToColor(p: number): string {
  if (p >= 0.30) return '#EF4444';
  if (p >= 0.15) return '#F59E0B';
  return '#22C55E';
}

export function formatSignedDelay(minutes: number): string {
  if (minutes > 0) return `+${minutes} min`;
  if (minutes < 0) return `${minutes} min`;
  return '0 min';
}

export function delayColor(minutes: number): string {
  if (minutes > 15) return '#EF4444';
  if (minutes > 0) return '#F59E0B';
  return '#22C55E';
}
