/**
 * App — Root layout for the AETHER Orbital Insight Dashboard.
 * Grid layout: StatusBar (top) + GroundTrackMap (center) + FleetPanel (right)
 *              BullseyePlot + FuelGauges/EfficiencyChart + ManeuverTimeline (bottom)
 */

import React, { useState, useCallback } from 'react';
import { useSnapshot } from './hooks/useSnapshot';
import StatusBar from './components/StatusBar';
import GroundTrackMap from './components/GroundTrackMap';
import FleetPanel from './components/FleetPanel';
import BullseyePlot from './components/BullseyePlot';
import FuelGauges from './components/FuelGauges';
import EfficiencyChart from './components/EfficiencyChart';
import ManeuverTimeline from './components/ManeuverTimeline';

export default function App() {
  const { data, error, loading, interpRef } = useSnapshot(2000);
  const [selectedSatId, setSelectedSatId] = useState(null);

  const handleSelectSat = useCallback((id) => {
    setSelectedSatId(prev => prev === id ? null : id);
  }, []);

  if (loading && !data) {
    return (
      <div style={{
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'center',
        height: '100vh',
        background: '#0B0E14',
        color: '#00D4FF',
        fontFamily: '"JetBrains Mono", monospace',
        fontSize: '14px',
        flexDirection: 'column',
        gap: '16px',
      }}>
        <div style={{
          width: '40px', height: '40px', border: '2px solid #2A3142',
          borderTopColor: '#00D4FF', borderRadius: '50%',
          animation: 'spin 1s linear infinite',
        }} />
        <style>{`@keyframes spin { to { transform: rotate(360deg); } }`}</style>
        AETHER · Establishing Uplink...
      </div>
    );
  }

  if (error && !data) {
    return (
      <div style={{
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'center',
        height: '100vh',
        background: '#0B0E14',
        color: '#FF3D5A',
        fontFamily: '"JetBrains Mono", monospace',
        fontSize: '13px',
        flexDirection: 'column',
        gap: '12px',
      }}>
        <span style={{ fontSize: '24px' }}>⚠</span>
        UPLINK FAILURE: {error}
        <span style={{ color: '#5A6478', fontSize: '11px' }}>
          Ensure backend is running on 127.0.0.1:8000
        </span>
      </div>
    );
  }

  return (
    <div className="app-root">
      <StatusBar data={data} fps={60} />

      <GroundTrackMap
        data={data}
        selectedId={selectedSatId}
        onSelect={handleSelectSat}
        interpRef={interpRef}
      />

      <FleetPanel
        satellites={data?.satellites}
        selectedId={selectedSatId}
        onSelect={handleSelectSat}
      />

      <div className="bottom-area">
        <BullseyePlot
          satellites={data?.satellites}
          debrisCloud={data?.debris_cloud}
          selectedId={selectedSatId}
        />
        <div style={{ display: 'grid', gridTemplateRows: '1fr 1fr', gap: '1px', background: 'var(--border)' }}>
          <FuelGauges satellites={data?.satellites} />
          <EfficiencyChart satellites={data?.satellites} timestamp={data?.timestamp} />
        </div>
        <ManeuverTimeline satellites={data?.satellites} timestamp={data?.timestamp} />
      </div>
    </div>
  );
}
