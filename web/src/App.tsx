import { useState, useCallback } from "react";
import Dashboard from "./components/Dashboard";
import { useWebSocket } from "./hooks/useWebSocket";
import type { FlowData, StatsData, WSMessage, HealthData, WSSourceMode } from "./types";
import "./App.css";

const MAX_FLOWS = 500;
const MAX_ALERTS = 200;

function App() {
  const [health, setHealth] = useState<HealthData | null>(null);
  const [flows, setFlows] = useState<FlowData[]>([]);
  const [alerts, setAlerts] = useState<FlowData[]>([]);
  const [stats, setStats] = useState<StatsData>({
    total_flows: 0,
    normal_flows: 0,
    attack_flows: 0,
    alerts_fired: 0,
    alert_counts: {},
  });
  const [autoRunning, setAutoRunning] = useState(false);
  const [speed, setSpeed] = useState(1.0);
  const [showProbability, setShowProbability] = useState(false);
  const [selectedFlow, setSelectedFlow] = useState<FlowData | null>(null);
  const [sourceMode, setSourceMode] = useState<WSSourceMode>("both");

  const handleMessage = useCallback((msg: WSMessage) => {
    switch (msg.type) {
      case "health":
        setHealth(msg.data);
        if (msg.data.auto_running !== undefined) {
          setAutoRunning(msg.data.auto_running);
        }
        if (msg.data.speed !== undefined) {
          setSpeed(msg.data.speed);
        }
        break;

      case "flow": {
        // Attach source from WS message envelope to data for filtering
        const flowData: FlowData = { ...msg.data, source: (msg.source as "live" | "synthetic") || "synthetic" };
        setFlows((prev) => [...prev.slice(-(MAX_FLOWS - 1)), flowData]);
        break;
      }

      case "alert": {
        const alertData: FlowData = { ...msg.data, source: (msg.source as "live" | "synthetic") || "synthetic" };
        setAlerts((prev) => [...prev.slice(-(MAX_ALERTS - 1)), alertData]);
        break;
      }

      case "stats":
        setStats(msg.data);
        break;

      case "control_ack": {
        const ack = msg.data;
        if (ack.action === "start_auto") {
          setAutoRunning(true);
        } else if (ack.action === "stop_auto") {
          setAutoRunning(false);
        }
        if (typeof ack.speed === "number") {
          setSpeed(ack.speed);
        }
        if (ack.action === "set_mode" && typeof ack.mode === "string") {
          setSourceMode(ack.mode as WSSourceMode);
        }
        break;
      }

      case "error":
        console.warn("Server error:", msg.data.message);
        break;
    }
  }, []);

  const { connected, send } = useWebSocket(handleMessage);

  const handleStartAuto = useCallback(
    (s: number) => {
      setStats({
        total_flows: 0,
        normal_flows: 0,
        attack_flows: 0,
        alerts_fired: 0,
        alert_counts: {},
      });
      setFlows([]);
      setAlerts([]);
      send("start_auto", { speed: s });
    },
    [send]
  );

  const handleStopAuto = useCallback(() => {
    send("stop_auto");
  }, [send]);

  const handleSetMode = useCallback(
    (mode: WSSourceMode) => {
      setSourceMode(mode);
      send("set_mode", { mode });
    },
    [send]
  );

  const handleTriggerAttack = useCallback(
    (className: string) => {
      send("trigger_attack", { class: className });
    },
    [send]
  );

  const handleSetSpeed = useCallback(
    (s: number) => {
      setSpeed(s);
      send("set_speed", { speed: s });
    },
    [send]
  );

  const handleToggleProbability = useCallback(() => {
    setShowProbability((prev) => !prev);
  }, []);

  // Filter flows and alerts by sourceMode (belt + suspenders with server-side filter)
  const filteredFlows =
    sourceMode === "both"
      ? flows
      : flows.filter((f) => f.source === sourceMode);

  const filteredAlerts =
    sourceMode === "both"
      ? alerts
      : alerts.filter((a) => a.source === sourceMode);

  return (
    <Dashboard
      connected={connected}
      autoRunning={autoRunning}
      speed={speed}
      showProbability={showProbability}
      sourceMode={sourceMode}
      health={health}
      flows={filteredFlows}
      alerts={filteredAlerts}
      stats={stats}
      selectedFlow={selectedFlow}
      onSelectFlow={setSelectedFlow}
      onStartAuto={handleStartAuto}
      onStopAuto={handleStopAuto}
      onTriggerAttack={handleTriggerAttack}
      onSetSpeed={handleSetSpeed}
      onToggleProbability={handleToggleProbability}
      onSetMode={handleSetMode}
    />
  );
}

export default App;
