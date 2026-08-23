import React from "react";
import type { FlowData } from "../types";

const PROTO_NAMES: Record<number, string> = { 1: "ICMP", 6: "TCP", 17: "UDP" };

function formatBytes(n: number): string {
  if (n >= 1048576) return `${(n / 1048576).toFixed(1)}MB`;
  if (n >= 1024) return `${Math.round(n / 1024)}KB`;
  return `${n}B`;
}

function formatDuration(ms: number): string {
  if (ms >= 1000) return `${(ms / 1000).toFixed(1)}s`;
  return `${ms}ms`;
}

interface FlowFeedProps {
  flows: FlowData[];
  selectedFlow: FlowData | null;
  onSelectFlow: (flow: FlowData | null) => void;
}

const FlowFeed: React.FC<FlowFeedProps> = ({ flows, selectedFlow, onSelectFlow }) => {
  // Show newest at top, max 200
  const visible = flows.slice(-200).reverse();

  return (
    <div className="panel flow-feed">
      <h2>Live Flow Feed</h2>
      <div className="flow-table-wrapper">
        <table className="flow-table">
          <thead>
            <tr>
              <th>Time</th>
              <th>Proto</th>
              <th>Source → Destination</th>
              <th>Bytes</th>
              <th>Dur</th>
              <th>Verdict</th>
              <th>Conf</th>
            </tr>
          </thead>
          <tbody>
            {visible.map((flow, i) => {
              const { result, flow_info: info } = flow;
              const isAlert = result.alert;
              const isAttack = result.is_attack;
              const isSelected = selectedFlow === flow;
              const time = new Date().toLocaleTimeString();

              return (
                <tr
                  key={visible.length - i}
                  className={`
                    ${isAlert ? "row-alert" : ""}
                    ${isAttack && !isAlert ? "row-attack" : ""}
                    ${isSelected ? "row-selected" : ""}
                    flow-row
                  `}
                  onClick={() => onSelectFlow(isSelected ? null : flow)}
                >
                  <td className="col-time">
                    {flow.source && (
                      <span className={`source-badge source-${flow.source}`}>
                        {flow.source === "live" ? "LIVE" : "SYN"}
                      </span>
                    )}
                    {time}
                  </td>
                  <td>{PROTO_NAMES[info.protocol] || `P${info.protocol}`}</td>
                  <td className="col-addr">
                    {info.src_ip}:{info.src_port} → {info.dst_ip}:{info.dst_port}
                  </td>
                  <td>{formatBytes(Math.max(info.src2dst_bytes, info.dst2src_bytes))}</td>
                  <td>{formatDuration(info.bidirectional_duration_ms)}</td>
                  <td className={`col-verdict ${isAttack ? "attack-text" : "normal-text"}`}>
                    {isAlert && <span className="bell">🔔 </span>}
                    {result.class_name}
                  </td>
                  <td className={isAlert ? "conf-high" : ""}>
                    {result.alert && "⚠️ "}
                    {(result.confidence * 100).toFixed(0)}%
                  </td>
                </tr>
              );
            })}
            {visible.length === 0 && (
              <tr>
                <td colSpan={7} className="empty-message">
                  Waiting for flows... Start Auto-Mix or trigger an attack.
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
    </div>
  );
};

export default FlowFeed;
