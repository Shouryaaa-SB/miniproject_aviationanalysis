import React from 'react';
import { BrowserRouter, Routes, Route } from 'react-router-dom';
import { MainLayout } from './components/layout/MainLayout';
import { CommandCenter } from './pages/CommandCenter';
import { FlightPredictions } from './pages/FlightPredictions';
import { WeatherIntelligence } from './pages/WeatherIntelligence';
import { AirportCongestion } from './pages/AirportCongestion';
import { ExplainableAI } from './pages/ExplainableAI';
import { OperationalReports } from './pages/OperationalReports';
import { Settings } from './pages/Settings';
import { useDemoMode } from './hooks/useDemo';

export default function App() {
  const { isDemo, checking, retry } = useDemoMode();

  return (
    <BrowserRouter>
      <Routes>
        <Route element={<MainLayout isDemo={isDemo} checking={checking} onRetry={retry} />}>
          <Route path="/" element={<CommandCenter isDemo={isDemo} />} />
          <Route path="/predictions" element={<FlightPredictions isDemo={isDemo} />} />
          <Route path="/weather" element={<WeatherIntelligence isDemo={isDemo} />} />
          <Route path="/congestion" element={<AirportCongestion isDemo={isDemo} />} />
          <Route path="/explainability" element={<ExplainableAI isDemo={isDemo} />} />
          <Route path="/reports" element={<OperationalReports isDemo={isDemo} />} />
          <Route path="/settings" element={<Settings isDemo={isDemo} onRetry={retry} checking={checking} />} />
        </Route>
      </Routes>
    </BrowserRouter>
  );
}
