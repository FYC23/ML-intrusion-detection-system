import React from "react";
import type { WSSourceMode } from "../types";

interface ControlPanelProps {
  connected: boolean;
  autoRunning: boolean;
  speed: number;
  showProbability: boolean;
  sourceMode: WSSourceMode;
  hasLive: boolean;
  attackClasses: string[];
  onStartAuto: (speed: number) => void;
  onStopAuto: () => void;
  onTriggerAttack: (className: string) => void;
  onSetSpeed: (speed: number) => void;
  onToggleProbability: () => void;
  onSetMode: (mode: WSSourceMode) => void;
}

const ControlPanel: React.FC<ControlPanelProps> = ({
  connected,
  autoRunning,
  speed,
  showProbability,
  sourceMode,
  hasLive,
  attackClasses,
  onStartAuto,
  onStopAuto,
  onTriggerAttack,
  onSetSpeed,
  onToggleProbability,
  onSetMode,
}) => {
  return (
    <div className="panel control-panel">
      <div className="control-header">
        <h2>Controls</h2>
        <span className={`status-dot ${connected ? "connected" : "disconnected"}`}>
          {connected ? "● Connected" : "○ Disconnected"}
        </span>
      </div>

      {/* Source mode toggle (only when live capture is available) */}
      {hasLive && (
        <div className="control-group">
          <label className="section-label">Source</label>
          <div className="mode-toggle">
            {(["both", "live", "synthetic"] as WSSourceMode[]).map((mode) => (
              <button
                key={mode}
                className={`btn-mode ${sourceMode === mode ? "mode-active" : ""}`}
                onClick={() => onSetMode(mode)}
                disabled={!connected}
              >
                {mode === "live" ? "🔴 Live" : mode === "synthetic" ? "🟡 Synth" : "Both"}
              </button>
            ))}
          </div>
        </div>
      )}

      {/* Auto-mix toggle */}
      <div className="control-group">
        <button
          className={`btn-auto ${autoRunning ? "btn-stop" : "btn-start"}`}
          onClick={() =>
            autoRunning ? onStopAuto() : onStartAuto(speed)
          }
          disabled={!connected}
        >
          {autoRunning ? "⏸ Stop Auto-Mix" : "▶ Auto-Mix"}
        </button>
      </div>

      {/* Speed slider */}
      <div className="control-group">
        <label className="speed-label">
          Speed: {speed.toFixed(1)}x
          <input
            type="range"
            min="0.5"
            max="5"
            step="0.5"
            value={speed}
            onChange={(e) => onSetSpeed(parseFloat(e.target.value))}
            className="speed-slider"
          />
        </label>
      </div>

      {/* Manual attack buttons */}
      <div className="control-group">
        <label className="section-label">Manual Trigger</label>
        <div className="attack-buttons">
          {attackClasses
            .filter((c) => c !== "normal")
            .map((cls) => (
              <button
                key={cls}
                className="btn-attack"
                onClick={() => onTriggerAttack(cls)}
                disabled={!connected}
              >
                {cls}
              </button>
            ))}
        </div>
      </div>

      {/* ML probability toggle */}
      <div className="control-group">
        <label className="toggle-label">
          <input
            type="checkbox"
            checked={showProbability}
            onChange={onToggleProbability}
          />
          Show ML Probabilities
        </label>
      </div>
    </div>
  );
};

export default ControlPanel;
