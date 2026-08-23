import React from "react";
import type { FlowData, StatsData, HealthData, WSSourceMode } from "../types";
import ControlPanel from "./ControlPanel";
import FlowFeed from "./FlowFeed";
import AlertList from "./AlertList";
import StatsPanel from "./StatsPanel";
import ProbabilityView from "./ProbabilityView";

interface DashboardProps {
  connected: boolean;
  autoRunning: boolean;
  speed: number;
  showProbability: boolean;
  sourceMode: WSSourceMode;
  health: HealthData | null;
  flows: FlowData[];
  alerts: FlowData[];
  stats: StatsData;
  selectedFlow: FlowData | null;
  onSelectFlow: (flow: FlowData | null) => void;
  onStartAuto: (speed: number) => void;
  onStopAuto: () => void;
  onTriggerAttack: (className: string) => void;
  onSetSpeed: (speed: number) => void;
  onToggleProbability: () => void;
  onSetMode: (mode: WSSourceMode) => void;
}

const Dashboard: React.FC<DashboardProps> = ({
  connected,
  autoRunning,
  speed,
  showProbability,
  sourceMode,
  health,
  flows,
  alerts,
  stats,
  selectedFlow,
  onSelectFlow,
  onStartAuto,
  onStopAuto,
  onTriggerAttack,
  onSetSpeed,
  onToggleProbability,
  onSetMode,
}) => {
  const attackClasses = health?.simulator_classes || [];
  const allClasses = health?.classes || [];
  const threshold = health?.threshold || 0.7;
  const hasLive = !!health?.live_iface;

  return (
    <div className="dashboard">
      <header className="dashboard-header">
        <h1>🛡️ ML-IDS Attack Simulator</h1>
        <span className="header-subtitle">
          {health
            ? `${health.feature_count} features · ${allClasses.length} classes`
              + (hasLive ? ` · ${health.live_iface}` : "")
            : "Connecting..."}
        </span>
      </header>

      <div className="dashboard-grid">
        <div className="grid-left">
          <ControlPanel
            connected={connected}
            autoRunning={autoRunning}
            speed={speed}
            showProbability={showProbability}
            sourceMode={sourceMode}
            hasLive={hasLive}
            attackClasses={attackClasses}
            onStartAuto={onStartAuto}
            onStopAuto={onStopAuto}
            onTriggerAttack={onTriggerAttack}
            onSetSpeed={onSetSpeed}
            onToggleProbability={onToggleProbability}
            onSetMode={onSetMode}
          />
          <StatsPanel stats={stats} allClasses={allClasses} sourceMode={sourceMode} />
        </div>

        <div className="grid-center">
          <FlowFeed
            flows={flows}
            selectedFlow={selectedFlow}
            onSelectFlow={onSelectFlow}
          />
          {showProbability && selectedFlow && (
            <ProbabilityView
              flow={selectedFlow}
              allClasses={allClasses}
              threshold={threshold}
            />
          )}
        </div>

        <div className="grid-right">
          <AlertList alerts={alerts} />
        </div>
      </div>
    </div>
  );
};

export default Dashboard;
