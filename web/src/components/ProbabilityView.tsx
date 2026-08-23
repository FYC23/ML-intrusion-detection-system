import React from "react";
import type { FlowData } from "../types";

interface ProbabilityViewProps {
  flow: FlowData;
  allClasses: string[];
  threshold: number;
}

const THREAT_COLORS: Record<string, string> = {
  normal: "#22c55e",
  fuzzers: "#f97316",
  analysis: "#94a3b8",
  backdoor: "#94a3b8",
  dos: "#ef4444",
  exploits: "#e11d48",
  generic: "#f59e0b",
  reconnaissance: "#3b82f6",
  shellcode: "#94a3b8",
  worms: "#94a3b8",
};

const ProbabilityView: React.FC<ProbabilityViewProps> = ({
  flow,
  allClasses,
  threshold,
}) => {
  const { result } = flow;
  const maxProb = Math.max(...result.all_probas);

  return (
    <div className="panel probability-view">
      <h2>🔬 ML Probability Breakdown</h2>
      <p className="prob-subtitle">
        Click a flow row to inspect model confidence across all 10 classes
      </p>

      <div className="prob-bars">
        {allClasses.map((cls, i) => {
          const prob = result.all_probas[i] || 0;
          const pct = (prob * 100).toFixed(1);
          const isMax = prob === maxProb;
          const isNormal = cls === "normal";
          const isAlerted = result.alert && result.class_name === cls;
          const barColor =
            isAlerted
              ? "#ef4444"
              : isNormal
                ? "#22c55e"
                : isMax
                  ? THREAT_COLORS[cls] || "#94a3b8"
                  : "#e2e8f0";

          return (
            <div key={cls} className="prob-row">
              <div className="prob-label">
                <span className="prob-class-name">{cls}</span>
                {isMax && <span className="prob-marker">← predicted</span>}
                {isAlerted && <span className="prob-marker alert">⚠ alert</span>}
              </div>
              <div className="prob-bar-wrapper">
                <div
                  className="prob-bar"
                  style={{
                    width: `${prob * 100}%`,
                    backgroundColor: barColor,
                  }}
                />
                <span className="prob-value">{pct}%</span>
              </div>
            </div>
          );
        })}
      </div>

      {/* Threshold indicator line */}
      <div className="threshold-line" style={{ left: `${threshold * 100}%` }}>
        <div className="threshold-label">
          Threshold ({threshold * 100}%)
        </div>
      </div>

      <div className="prob-legend">
        <span className="legend-item">
          <span className="legend-swatch" style={{ background: "#22c55e" }} />
          Normal
        </span>
        <span className="legend-item">
          <span className="legend-swatch" style={{ background: "#ef4444" }} />
          Alerted
        </span>
        <span className="legend-item">
          <span className="legend-swatch" style={{ background: "#e2e8f0" }} />
          Other
        </span>
      </div>
    </div>
  );
};

export default ProbabilityView;
