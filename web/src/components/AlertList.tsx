import React from "react";
import type { FlowData } from "../types";

const PROTO_NAMES: Record<number, string> = { 1: "ICMP", 6: "TCP", 17: "UDP" };

interface AlertListProps {
  alerts: FlowData[];
}

const AlertList: React.FC<AlertListProps> = ({ alerts }) => {
  return (
    <div className="panel alert-list">
      <h2>🚨 Alerts ({alerts.length})</h2>
      <div className="alert-items">
        {alerts.map((alert, i) => {
          const { result, flow_info: info } = alert;
          const confPct = (result.confidence * 100).toFixed(0);

          return (
            <div key={i} className="alert-item">
              <div className="alert-header">
                <span className="alert-class">{result.class_name}</span>
                <span className="alert-conf">{confPct}%</span>
              </div>
              <div className="alert-bar-wrapper">
                <div
                  className="alert-bar"
                  style={{ width: `${confPct}%` }}
                />
              </div>
              <div className="alert-detail">
                {info.src_ip}:{info.src_port} → {info.dst_ip}:{info.dst_port}
                {" · "}
                {PROTO_NAMES[info.protocol] || `P${info.protocol}`}
              </div>
            </div>
          );
        })}
        {alerts.length === 0 && (
          <p className="empty-message">No alerts yet.</p>
        )}
      </div>
    </div>
  );
};

export default AlertList;
