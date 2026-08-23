import React from "react";
import { PieChart, Pie, Cell, Tooltip, ResponsiveContainer, BarChart, Bar, XAxis, YAxis } from "recharts";
import type { StatsData, WSSourceMode } from "../types";

const COLORS = {
  normal: "#22c55e",
  attack: "#ef4444",
  alert: "#f59e0b",
  live: "#ef4444",
  synthetic: "#f59e0b",
};

interface StatsPanelProps {
  stats: StatsData;
  allClasses: string[];
  sourceMode?: WSSourceMode;
}

function getFlatStats(stats: StatsData) {
  // Merge live + synthetic for combined total, or fall back to flat fields
  const live = stats.live || { total_flows: 0, normal_flows: 0, attack_flows: 0, alerts_fired: 0, alert_counts: {} };
  const synth = stats.synthetic || stats; // fallback: treat whole stats as synthetic
  const synthetic = (stats.synthetic ? synth : {
    total_flows: stats.total_flows || 0,
    normal_flows: stats.normal_flows || 0,
    attack_flows: stats.attack_flows || 0,
    alerts_fired: stats.alerts_fired || 0,
    alert_counts: stats.alert_counts || {},
  }) as { total_flows: number; normal_flows: number; attack_flows: number; alerts_fired: number; alert_counts: Record<string, number> };

  return {
    total_flows: live.total_flows + synthetic.total_flows,
    normal_flows: live.normal_flows + synthetic.normal_flows,
    attack_flows: live.attack_flows + synthetic.attack_flows,
    alerts_fired: live.alerts_fired + synthetic.alerts_fired,
    alert_counts: { ...synthetic.alert_counts, ...live.alert_counts },
  };
}

const StatsPanel: React.FC<StatsPanelProps> = ({ stats, allClasses }) => {
  const merged = getFlatStats(stats);
  const hasSplit = !!stats.live && !!stats.synthetic;

  const pieData = [
    { name: "Normal", value: merged.normal_flows, color: COLORS.normal },
    { name: "Attack", value: merged.attack_flows, color: COLORS.attack },
  ].filter((d) => d.value > 0);

  // Build alert count bar data from the alert_counts map
  const alertBarData = allClasses
    .filter((c) => c !== "normal")
    .map((cls) => ({
      name: cls,
      alerts: merged.alert_counts?.[cls] || 0,
    }))
    .filter((d) => d.alerts > 0);

  const attackPct =
    merged.total_flows > 0
      ? ((merged.attack_flows / merged.total_flows) * 100).toFixed(1)
      : "0";

  return (
    <div className="panel stats-panel">
      <h2>Statistics</h2>

      {/* Split live/synthetic view when both are active */}
      {hasSplit && (
        <div className="stats-split">
          <div className="stats-split-col">
            <h3 className="split-label live">🔴 Live</h3>
            <div className="stats-grid stats-grid-compact">
              <div className="stat-card">
                <div className="stat-value">{stats.live!.total_flows.toLocaleString()}</div>
                <div className="stat-label">Flows</div>
              </div>
              <div className="stat-card stat-attack">
                <div className="stat-value">{stats.live!.attack_flows.toLocaleString()}</div>
                <div className="stat-label">Attacks</div>
              </div>
              <div className="stat-card stat-alert">
                <div className="stat-value">{stats.live!.alerts_fired.toLocaleString()}</div>
                <div className="stat-label">Alerts</div>
              </div>
            </div>
          </div>
          <div className="stats-split-col">
            <h3 className="split-label synth">🟡 Synthetic</h3>
            <div className="stats-grid stats-grid-compact">
              <div className="stat-card">
                <div className="stat-value">{stats.synthetic!.total_flows.toLocaleString()}</div>
                <div className="stat-label">Flows</div>
              </div>
              <div className="stat-card stat-attack">
                <div className="stat-value">{stats.synthetic!.attack_flows.toLocaleString()}</div>
                <div className="stat-label">Attacks</div>
              </div>
              <div className="stat-card stat-alert">
                <div className="stat-value">{stats.synthetic!.alerts_fired.toLocaleString()}</div>
                <div className="stat-label">Alerts</div>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Combined totals */}
      <div className="stats-grid">
        <div className="stat-card">
          <div className="stat-value">{merged.total_flows.toLocaleString()}</div>
          <div className="stat-label">Total Flows</div>
        </div>
        <div className="stat-card stat-attack">
          <div className="stat-value">{attackPct}%</div>
          <div className="stat-label">Attack Rate</div>
        </div>
        <div className="stat-card stat-alert">
          <div className="stat-value">{merged.alerts_fired.toLocaleString()}</div>
          <div className="stat-label">Alerts</div>
        </div>
      </div>

      {pieData.length > 0 && (
        <div className="chart-container">
          <h3>Flow Breakdown</h3>
          <ResponsiveContainer width="100%" height={180}>
            <PieChart>
              <Pie
                data={pieData}
                cx="50%"
                cy="50%"
                innerRadius={40}
                outerRadius={70}
                dataKey="value"
                label={({ name, value }) =>
                  `${name}: ${value.toLocaleString()}`
                }
              >
                {pieData.map((entry, i) => (
                  <Cell key={i} fill={entry.color} />
                ))}
              </Pie>
              <Tooltip />
            </PieChart>
          </ResponsiveContainer>
        </div>
      )}

      {alertBarData.length > 0 && (
        <div className="chart-container">
          <h3>Alerts by Attack Type</h3>
          <ResponsiveContainer width="100%" height={150}>
            <BarChart data={alertBarData} layout="vertical">
              <XAxis type="number" />
              <YAxis type="category" dataKey="name" width={100} />
              <Bar dataKey="alerts" fill={COLORS.alert} radius={[0, 4, 4, 0]} />
              <Tooltip />
            </BarChart>
          </ResponsiveContainer>
        </div>
      )}
    </div>
  );
};

export default StatsPanel;
