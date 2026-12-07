export interface GuardEvent {
  timestamp: string;
  type: string;
  detail: string;
}

export interface StatsSnapshot {
  started_at: string;
  uptime_seconds: number;
  guard_enabled: boolean;
  active_model: string;
  backend?: string;
  backend_detail?: string;
  compact_at: number;
  ctx: number;
  runtime_state: string;
  active_requests: number;
  active_phase: string;
  active_prompt_tokens: number;
  live_decode_tps: number;
  live_prompt_tps: number;
  last_prompt_tokens: number;
  total_requests: number;
  compactions: number;
  tool_trims: number;
  loop_breaks: number;
  validation_retries: number;
  cloud_escalations: number;
  last_decode_tps: number;
  peak_decode_tps: number;
  last_prompt_tps: number;
  last_ttft_ms: number;
  events: GuardEvent[];
}

export interface PowerInfo {
  source: string;
  ac_online: boolean;
  battery_pct: number;
  battery_status?: string;
  profile: string;
  mode_key: string;
  mode_label: string;
  governor?: string;
  optimal_for_llm: boolean;
}

export interface GPUStatus {
  available: boolean;
  name?: string;
  vram_used_mib: number;
  vram_total_mib: number;
  gpu_util_pct: number;
  temp_c: number;
  power_w: number;
  power_limit_w: number;
  sm_clock_mhz: number;
  pstate?: string;
}

export interface MemoryStatus {
  mem_total_mib: number;
  mem_used_mib: number;
  mem_available_mib: number;
  swap_total_mib: number;
  swap_used_mib: number;
  swappiness: number;
}

export interface CPUStatus {
  cpu_percent: number;
  per_core_cpu: number[];
  cpu_governor: string;
  cpu_cores: number;
  thread_mask?: string;
}

export interface LlamaMetrics {
  available: boolean;
  predicted_tps: number;
  prompt_tps: number;
}

export interface ModelStatus {
  id: string;
  status: string;
}

export interface StatusResponse {
  guard: StatsSnapshot;
  gpu: GPUStatus;
  memory: MemoryStatus;
  cpu: CPUStatus;
  power?: PowerInfo;
  metrics: LlamaMetrics;
  models: ModelStatus[];
}

export interface ProjectMemory {
  key: string;
  project_id: string;
  summary: string;
  updated_at: string;
  size_bytes?: number;
}

export interface TraceSummary {
  total_turns: number;
  p50_ttft_ms: number;
  p95_ttft_ms: number;
  avg_kv_hit_ratio: number;
  avg_decode_tps: number;
}
