/** Type definitions for WebSocket messages and dashboard data. */

export interface FlowInfo {
  src_ip: string;
  dst_ip: string;
  src_port: number;
  dst_port: number;
  protocol: number;
  src2dst_bytes: number;
  dst2src_bytes: number;
  bidirectional_duration_ms: number;
}

export interface PredictionResult {
  class_id: number;
  class_name: string;
  confidence: number;
  all_probas: number[];
  is_attack: boolean;
  alert: boolean;
}

export interface FlowData {
  result: PredictionResult;
  features: Record<string, number | string>;
  flow_info: FlowInfo;
  source?: "live" | "synthetic";
}

export interface SourceStats {
  total_flows: number;
  normal_flows: number;
  attack_flows: number;
  alerts_fired: number;
  alert_counts: Record<string, number>;
}

export interface StatsData {
  live?: SourceStats;
  synthetic?: SourceStats;
  // Backward compat: flat fields from old format
  total_flows?: number;
  normal_flows?: number;
  attack_flows?: number;
  alerts_fired?: number;
  alert_counts?: Record<string, number>;
}

export interface HealthData {
  status: string;
  model: string;
  classes: string[];
  threshold: number;
  simulator_classes: string[];
  feature_count: number;
  auto_running?: boolean;
  speed?: number;
  live_iface?: string;
  live_active?: boolean;
  mode?: string;
}

export type WSSourceMode = "live" | "synthetic" | "both";

export type WSMessage =
  | { type: "flow"; source?: string; data: FlowData }
  | { type: "alert"; source?: string; data: FlowData }
  | { type: "stats"; source?: string; data: StatsData }
  | { type: "health"; data: HealthData }
  | { type: "control_ack"; data: Record<string, unknown> }
  | { type: "error"; data: { message: string } };
