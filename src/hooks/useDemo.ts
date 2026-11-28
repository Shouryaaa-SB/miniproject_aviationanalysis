import { useState, useEffect, useCallback } from 'react';
import { api } from '../services/api';

export function useDemoMode() {
  const [isDemo, setIsDemo] = useState(true);
  const [checking, setChecking] = useState(true);

  const checkBackend = useCallback(async () => {
    setChecking(true);
    try {
      await api.health();
      setIsDemo(false);
    } catch {
      setIsDemo(true);
    } finally {
      setChecking(false);
    }
  }, []);

  useEffect(() => { checkBackend(); }, [checkBackend]);

  return { isDemo, checking, retry: checkBackend };
}
