import React, { useEffect, useRef, useState } from "react";
import {
  Activity,
  BatteryCharging,
  Cpu,
  Database,
  Flame,
  HardDrive,
  Palette,
  Play,
  Plug,
  RefreshCw,
  RotateCcw,
  Server,
  Shield,
  ShieldOff,
  Sliders,
  Terminal,
  Trash2,
  Zap,
} from "lucide-react";
import type { ProjectMemory, StatusResponse, TraceSummary } from "./types";

type TabId = "telemetry" | "controls" | "logs" | "memories";
interface HistPoint {
  tps: number;
  vram: number;
  cpu: number;
  ts: string;
}

interface ThemePreset {
  id: string;
  label: string;
  bg: string; // 60%
  text: string; // 25%
  accent: string; // 10%
  accentFg: string;
  surface: string; // 5%
  surfaceAlt: string;
  muted: string;
  border: string;
  isDark: boolean;
}

const THEMES: ThemePreset[] = [
  {
    id: "indigo-cloud",
    label: "Indigo Cloud",
    bg: "#FFFFFF",
    text: "#0F172A",
    accent: "#4F46E5",
    accentFg: "#FFFFFF",
    surface: "#EEF2FF",
    surfaceAlt: "#FFFFFF",
    muted: "#475569",
    border: "rgba(15, 23, 42, 0.12)",
    isDark: false,
  },
  {
    id: "arctic-teal",
    label: "Arctic Teal",
    bg: "#FFFFFF",
    text: "#0F2A3D",
    accent: "#0E7C86",
    accentFg: "#FFFFFF",
    surface: "#E6F4F5",
    surfaceAlt: "#FFFFFF",
    muted: "#475569",
    border: "rgba(15, 42, 61, 0.12)",
    isDark: false,
  },
  {
    id: "emerald-vault",
    label: "Emerald Vault",
    bg: "#F7F9FC",
    text: "#0B1F3A",
    accent: "#0F7A55",
    accentFg: "#FFFFFF",
    surface: "#DCE3EE",
    surfaceAlt: "#FFFFFF",
    muted: "#334155",
    border: "rgba(11, 31, 58, 0.14)",
    isDark: false,
  },
  {
    id: "crimson-ember",
    label: "Crimson Ember",
    bg: "#FFF8F0",
    text: "#2B1A12",
    accent: "#C0391B",
    accentFg: "#FFFFFF",
    surface: "#FDEFD9",
    surfaceAlt: "#FFFFFF",
    muted: "#6B442E",
    border: "rgba(192, 57, 27, 0.18)",
    isDark: false,
  },
  {
    id: "warm-bronze",
    label: "Warm Bronze",
    bg: "#FAF8F4",
    text: "#1E2A32",
    accent: "#8C6B38",
    accentFg: "#FFFFFF",
    surface: "#EFECE4",
    surfaceAlt: "#FFFFFF",
    muted: "#525E66",
    border: "rgba(216, 210, 196, 0.9)",
    isDark: false,
  },
  {
    id: "rose-quartz",
    label: "Rose Quartz",
    bg: "#FBF6F3",
    text: "#3A2E2B",
    accent: "#A65E4C",
    accentFg: "#FFFFFF",
    surface: "#EAD7CF",
    surfaceAlt: "#FFFFFF",
    muted: "#6E5852",
    border: "rgba(166, 94, 76, 0.20)",
    isDark: false,
  },
  {
    id: "volt-obsidian",
    label: "Volt Obsidian",
    bg: "#0D0D0D",
    text: "#F5F5F5",
    accent: "#D4FF3A",
    accentFg: "#111111",
    surface: "#1A1A1A",
    surfaceAlt: "#262626",
    muted: "#A1A1AA",
    border: "rgba(255, 255, 255, 0.10)",
    isDark: true,
  },
  {
    id: "amber-scholar",
    label: "Amber Scholar",
    bg: "#FFFFFF",
    text: "#1F2A44",
    accent: "#F59E0B",
    accentFg: "#111111",
    surface: "#E8F0FE",
    surfaceAlt: "#FFFFFF",
    muted: "#475569",
    border: "rgba(31, 42, 68, 0.12)",
    isDark: false,
  },
  {
    id: "oxblood-parchment",
    label: "Oxblood Parchment",
    bg: "#F5F3EF",
    text: "#1A1F2B",
    accent: "#7A1F2B",
    accentFg: "#FFFFFF",
    surface: "#EAE4D8",
    surfaceAlt: "#FFFFFF",
    muted: "#4B5563",
    border: "rgba(160, 140, 107, 0.45)",
    isDark: false,
  },
  {
    id: "forest-oat",
    label: "Forest Oat",
    bg: "#F5F1E6",
    text: "#24331F",
    accent: "#3F6E31",
    accentFg: "#FFFFFF",
    surface: "#EAE2CE",
    surfaceAlt: "#FFFFFF",
    muted: "#4D5E47",
    border: "rgba(201, 168, 106, 0.55)",
    isDark: false,
  },
];

const MAX_PTS = 90;
const ROUTER_MODELS = ["Qwen 4 - 35B", "Spark X - 4B", "MiniCPM - 2B", "LFM 2.5 - 1.7B"];
const POWER_MODES = [
  { key: "ac_performance", source: "AC", label: "Performance" },
  { key: "ac_balanced", source: "AC", label: "Balanced" },
  { key: "ac_power_saver", source: "AC", label: "Power Saver" },
  { key: "battery_performance", source: "Battery", label: "Performance" },
  { key: "battery_balanced", source: "Battery", label: "Balanced" },
  { key: "battery_power_saver", source: "Battery", label: "Power Saver" },
] as const;

function runtimeBadgeMeta(state: string | undefined) {
  switch (state) {
    case "generating":
      return { label: "GENERATING", bg: "#10b981", fg: "#ffffff", pulse: true };
    case "prefilling":
      return { label: "PREFILLING", bg: "#06b6d4", fg: "#0f172a", pulse: true };
    case "loading":
      return { label: "LOADING", bg: "#f59e0b", fg: "#111111", pulse: true };
    case "loaded_idle":
      return { label: "LOADED · IDLE", bg: "#475569", fg: "#ffffff", pulse: false };
    default:
      return { label: "UNLOADED", bg: "#e11d48", fg: "#ffffff", pulse: false };
  }
}

function RadialGauge({
  label,
  valueText,
  subText,
  centerText,
  pct,
  strokeColor,
  trackColor,
  icon,
}: {
  label: string;
  valueText: string;
  subText: string;
  centerText: string;
  pct: number;
  strokeColor: string;
  trackColor: string;
  icon: React.ReactNode;
}) {
  const circ = 238.76;
  const clamped = Math.max(0, Math.min(100, pct));
  const offset = circ * (1 - clamped / 100);
  return (
    <div className="theme-card flex items-center gap-4 p-4">
      <div className="relative h-20 w-20 flex-shrink-0">
        <svg viewBox="0 0 100 100" className="h-20 w-20 -rotate-90">
          <circle cx="50" cy="50" r="38" fill="none" stroke={trackColor} strokeWidth="7" />
          <circle
            cx="50"
            cy="50"
            r="38"
            fill="none"
            stroke={strokeColor}
            strokeWidth="7"
            strokeLinecap="round"
            strokeDasharray={circ}
            strokeDashoffset={offset}
            style={{ transition: "stroke-dashoffset 0.35s ease" }}
          />
        </svg>
        <div className="mono-num absolute inset-0 flex items-center justify-center text-xs font-bold">
          {centerText}
        </div>
      </div>
      <div className="min-w-0 flex-1">
        <div className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider" style={{ color: "var(--muted)" }}>
          {icon}
          <span>{label}</span>
        </div>
        <div className="mono-num mt-1 truncate text-base font-bold">{valueText}</div>
        <div className="mono-num mt-0.5 truncate text-xs" style={{ color: "var(--muted)" }}>{subText}</div>
      </div>
    </div>
  );
}

export default function App() {
  const [themeId, setThemeId] = useState<string>(() => localStorage.getItem("qwen4ctl_theme") || "indigo-cloud");
  const theme = THEMES.find((t) => t.id === themeId) || THEMES[0];

  const [tab, setTab] = useState<TabId>("telemetry");
  const [status, setStatus] = useState<StatusResponse | null>(null);
  const [sseConnected, setSseConnected] = useState(false);
  const [locked, setLocked] = useState(false);
  const [keyInput, setKeyInput] = useState("");
  const [hist, setHist] = useState<HistPoint[]>([]);
  const [hoverIdx, setHoverIdx] = useState<number>(-1);
  const [pingText, setPingText] = useState("");
  const [pingBusy, setPingBusy] = useState(false);

  const [compactInput, setCompactInput] = useState(40000);
  const [switchStatus, setSwitchStatus] = useState("");
  const [evFilter, setEvFilter] = useState("all");

  const [logs, setLogs] = useState<string[]>([]);
  const [memories, setMemories] = useState<ProjectMemory[]>([]);
  const [traceSummary, setTraceSummary] = useState<TraceSummary | null>(null);

  const [prompt, setPrompt] = useState("Write a 1-line Go function to reverse a slice of ints.");
  const [pgOutput, setPgOutput] = useState("");
  const [pgStats, setPgStats] = useState("");
  const [pgBusy, setPgBusy] = useState(false);

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const logsEndRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    localStorage.setItem("qwen4ctl_theme", theme.id);
    const root = document.documentElement.style;
    root.setProperty("--bg", theme.bg);
    root.setProperty("--surface", theme.surface);
    root.setProperty("--surface-alt", theme.surfaceAlt);
    root.setProperty("--text", theme.text);
    root.setProperty("--muted", theme.muted);
    root.setProperty("--accent", theme.accent);
    root.setProperty("--accent-fg", theme.accentFg);
    root.setProperty("--border", theme.border);
  }, [theme]);

  useEffect(() => {
    let disposed = false;
    let es: EventSource | null = null;
    let fallbackTimer: number | null = null;
    let reconnectTimer: number | null = null;
    let retryDelayMs = 1000;

    const stopFallback = () => {
      if (fallbackTimer !== null) {
        clearInterval(fallbackTimer);
        fallbackTimer = null;
      }
    };

    const startFallback = () => {
      if (fallbackTimer !== null) return;
      fallbackTimer = window.setInterval(async () => {
        try {
          const r = await fetch("/api/guard/status", { cache: "no-store" });
          if (r.status === 401) {
            setLocked(true);
            stopFallback();
            return;
          }
          if (r.ok) ingest((await r.json()) as StatusResponse);
        } catch {
          // ignore
        }
      }, 2000);
    };

    // Probe once on mount so an API-key-protected guard shows the unlock form
    // instead of a permanently empty dashboard.
    void (async () => {
      try {
        const r = await fetch("/api/guard/status", { cache: "no-store" });
        if (r.status === 401) setLocked(true);
      } catch {
        // ignore
      }
    })();

    const ingest = (d: StatusResponse) => {
      setStatus(d);
      setCompactInput((prev) =>
        document.activeElement?.id === "compact-num" || document.activeElement?.id === "compact-rng"
          ? prev
          : d.guard.compact_at
      );
      const liveTPS =
        (d.guard.live_decode_tps || 0) > 0
          ? d.guard.live_decode_tps
          : d.metrics.available && d.metrics.predicted_tps > 0
            ? d.metrics.predicted_tps
            : 0;
      const vTotal = d.gpu.vram_total_mib || 8151;
      const vPct = (d.gpu.vram_used_mib / vTotal) * 100;
      setHist((prev) => {
        const next = [
          ...prev,
          { tps: liveTPS, vram: vPct, cpu: d.cpu.cpu_percent || 0, ts: new Date().toLocaleTimeString() },
        ];
        return next.length > MAX_PTS ? next.slice(next.length - MAX_PTS) : next;
      });
    };

    const connectSSE = () => {
      if (disposed) return;
      es = new EventSource("/api/guard/stream");
      es.onopen = () => {
        setSseConnected(true);
        retryDelayMs = 1000;
        stopFallback();
      };
      es.onmessage = (ev) => {
        try {
          ingest(JSON.parse(ev.data) as StatusResponse);
        } catch {
          // ignore
        }
      };
      es.onerror = () => {
        setSseConnected(false);
        es?.close();
        es = null;
        if (disposed) return;
        startFallback();
        if (reconnectTimer === null) {
          const delay = retryDelayMs;
          retryDelayMs = Math.min(retryDelayMs * 2, 30000);
          reconnectTimer = window.setTimeout(() => {
            reconnectTimer = null;
            connectSSE();
          }, delay);
        }
      };
    };

    connectSSE();
    return () => {
      disposed = true;
      es?.close();
      if (reconnectTimer !== null) clearTimeout(reconnectTimer);
      stopFallback();
    };
  }, []);

  useEffect(() => {
    let disposed = false;
    const loadTraces = async () => {
      try {
        const r = await fetch("/api/guard/traces?limit=100", { cache: "no-store" });
        if (r.ok && !disposed) {
          const d = (await r.json()) as { summary?: TraceSummary };
          if (d.summary) setTraceSummary(d.summary);
        }
      } catch {
        // ignore
      }
    };
    void loadTraces();
    const id = window.setInterval(() => void loadTraces(), 5000);
    return () => {
      disposed = true;
      clearInterval(id);
    };
  }, []);

  useEffect(() => {
    const draw = () => {
      const c = canvasRef.current;
      if (!c) return;
      const rect = c.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return;
      const dpr = window.devicePixelRatio || 1;
      c.width = Math.round(rect.width * dpr);
      c.height = Math.round(rect.height * dpr);
      const ctx = c.getContext("2d");
      if (!ctx) return;
      ctx.save();
      ctx.scale(dpr, dpr);
      const w = rect.width;
      const h = rect.height;
      const padL = 38;
      const padR = 12;
      const padT = 14;
      const padB = 22;
      const pw = w - padL - padR;
      const ph = h - padT - padB;
      ctx.clearRect(0, 0, w, h);

      ctx.strokeStyle = theme.isDark ? "rgba(255,255,255,0.08)" : "rgba(15,23,42,0.08)";
      ctx.setLineDash([3, 4]);
      ctx.fillStyle = theme.muted;
      ctx.font = "10px ui-monospace, monospace";
      for (let i = 0; i <= 4; i++) {
        const y = padT + (ph * i) / 4;
        ctx.beginPath();
        ctx.moveTo(padL, y);
        ctx.lineTo(w - padR, y);
        ctx.stroke();
        ctx.fillText(`${100 - i * 25}%`, 4, y + 3);
      }
      ctx.setLineDash([]);

      const plot = (getter: (p: HistPoint) => number, maxV: number, stroke: string, fillTop: string) => {
        if (hist.length < 2) return;
        ctx.beginPath();
        hist.forEach((pt, i) => {
          const x = padL + (i / (MAX_PTS - 1)) * pw;
          const y = padT + ph - Math.min(1, Math.max(0, getter(pt) / maxV)) * ph;
          if (i === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        });
        ctx.strokeStyle = stroke;
        ctx.lineWidth = 2;
        ctx.stroke();

        const lastX = padL + ((hist.length - 1) / (MAX_PTS - 1)) * pw;
        ctx.lineTo(lastX, padT + ph);
        ctx.lineTo(padL, padT + ph);
        ctx.closePath();
        const grad = ctx.createLinearGradient(0, padT, 0, padT + ph);
        grad.addColorStop(0, fillTop);
        grad.addColorStop(1, "rgba(0,0,0,0)");
        ctx.fillStyle = grad;
        ctx.fill();
      };

      plot((p) => p.vram, 100, "#f59e0b", "rgba(245,158,11,0.14)");
      plot((p) => p.cpu, 100, "#0ea5e9", "rgba(14,165,233,0.14)");
      plot((p) => p.tps, 60, theme.accent, theme.isDark ? "rgba(212,255,58,0.18)" : "rgba(79,70,229,0.18)");

      if (hoverIdx >= 0 && hoverIdx < hist.length) {
        const x = padL + (hoverIdx / (MAX_PTS - 1)) * pw;
        ctx.strokeStyle = theme.accent;
        ctx.beginPath();
        ctx.moveTo(x, padT);
        ctx.lineTo(x, padT + ph);
        ctx.stroke();
      }
      ctx.restore();
    };
    draw();
  }, [hist, hoverIdx, tab, theme]);

  const loadMemories = async () => {
    try {
      const r = await fetch("/api/guard/memories", { cache: "no-store" });
      if (r.ok) {
        const d = (await r.json()) as { memories: ProjectMemory[] };
        setMemories(d.memories || []);
      }
    } catch {
      // ignore
    }
  };

  const loadLogs = async () => {
    try {
      const r = await fetch("/api/guard/logs?lines=100", { cache: "no-store" });
      if (r.ok) {
        const d = (await r.json()) as { lines: string[] };
        setLogs(d.lines || []);
        setTimeout(() => logsEndRef.current?.scrollIntoView({ behavior: "smooth" }), 50);
      }
    } catch {
      // ignore
    }
  };

  useEffect(() => {
    if (tab === "memories") void loadMemories();
    if (tab === "logs") {
      void loadLogs();
      const id = window.setInterval(() => void loadLogs(), 3000);
      return () => clearInterval(id);
    }
  }, [tab]);

  const runSpeedTest = async () => {
    setPingBusy(true);
    setPingText("Testing...");
    try {
      const r = await fetch("/api/guard/test-ping", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
      });
      const d = (await r.json()) as { decode_tps?: number; ttft_ms?: number; error?: string };
      setPingText(r.ok ? `${(d.decode_tps || 0).toFixed(1)} tok/s · ${(d.ttft_ms || 0).toFixed(0)}ms` : d.error || "Failed");
    } catch {
      setPingText("Error");
    } finally {
      setPingBusy(false);
    }
  };

  const toggleGuard = async () => {
    if (!status) return;
    await fetch("/api/guard/config", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ guard_enabled: !status.guard.guard_enabled }),
    });
  };

  const applyCompact = async () => {
    await fetch("/api/guard/config", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ compact_at: compactInput }),
    });
  };

  const resetStats = async () => {
    try {
      const r = await fetch("/api/guard/reset-stats", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: "{}",
      });
      if (r.ok) {
        setHist([]);
        setPingText("");
      }
    } catch {
      // ignore
    }
  };

  const switchModel = async (name: string) => {
    setSwitchStatus(`Switching to ${name}...`);
    try {
      const r = await fetch("/v1/chat/completions", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model: name, max_tokens: 1, messages: [{ role: "user", content: "hi" }] }),
      });
      setSwitchStatus(r.ok ? `Active: ${name}` : `Switch failed (HTTP ${r.status})`);
    } catch (e) {
      setSwitchStatus(`Error: ${String(e)}`);
    }
  };

  const clearMemory = async (target: string) => {
    await fetch(`/api/guard/memories?project=${encodeURIComponent(target)}`, { method: "DELETE" });
    await loadMemories();
  };

  const runPlayground = async () => {
    if (!prompt.trim() || pgBusy) return;
    setPgBusy(true);
    setPgOutput("");
    setPgStats("Streaming...");
    const t0 = performance.now();
    let firstTok = 0;
    let chunks = 0;
    try {
      const r = await fetch("/v1/chat/completions", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          model: status?.guard.active_model || "Qwen 4 - 35B",
          stream: true,
          max_tokens: 256,
          messages: [{ role: "user", content: prompt }],
        }),
      });
      if (!r.ok || !r.body) {
        setPgStats(`HTTP ${r.status}`);
        setPgBusy(false);
        return;
      }
      const reader = r.body.getReader();
      const dec = new TextDecoder();
      let buf = "";
      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buf += dec.decode(value, { stream: true });
        const parts = buf.split("\n");
        buf = parts.pop() || "";
        for (const line of parts) {
          if (!line.startsWith("data:")) continue;
          const payload = line.slice(5).trim();
          if (payload === "[DONE]") continue;
          try {
            const obj = JSON.parse(payload) as { choices?: Array<{ delta?: { content?: string } }> };
            const txt = obj.choices?.[0]?.delta?.content;
            if (txt) {
              if (!firstTok) firstTok = performance.now();
              chunks++;
              setPgOutput((prev) => prev + txt);
            }
          } catch {
            // ignore
          }
        }
      }
      const tEnd = performance.now();
      const ttft = firstTok ? firstTok - t0 : 0;
      const genS = firstTok ? (tEnd - firstTok) / 1000 : 0;
      const tps = genS > 0 && chunks > 1 ? (chunks - 1) / genS : 0;
      setPgStats(`${chunks} chunks · ${tps.toFixed(1)} tok/s · TTFT ${ttft.toFixed(0)}ms`);
    } catch (e) {
      setPgStats(`Error: ${String(e)}`);
    } finally {
      setPgBusy(false);
    }
  };

  const unlock = (e: React.FormEvent) => {
    e.preventDefault();
    if (!keyInput.trim()) return;
    // The server mints an HttpOnly session cookie from ?key= and redirects to /dashboard.
    window.location.replace(`/dashboard?key=${encodeURIComponent(keyInput.trim())}`);
  };

  const g = status?.guard;
  const gpu = status?.gpu;
  const mem = status?.memory;
  const cpu = status?.cpu;
  const pwr = status?.power;
  const met = status?.metrics;

  const runtimeState = g?.runtime_state || (g?.active_requests ? "prefilling" : "unloaded");
  const badge = runtimeBadgeMeta(runtimeState);
  const isActivelyRunning = runtimeState === "generating" || runtimeState === "prefilling";
  const liveTPS =
    (g?.live_decode_tps || 0) > 0
      ? g!.live_decode_tps
      : met?.available && (met.predicted_tps || 0) > 0
        ? met.predicted_tps
        : 0;
  const activeTokens = g?.active_prompt_tokens || 0;
  const vTotal = gpu?.vram_total_mib || 8151;
  const vUsed = gpu?.vram_used_mib || 0;
  const vPct = (vUsed / vTotal) * 100;
  const pLim = gpu?.power_limit_w && gpu.power_limit_w > 0 ? gpu.power_limit_w : 55;
  const tempC = gpu?.temp_c || 0;
  const ctxLimit = g?.ctx && g.ctx > 0 ? g.ctx : 80000;
  const modelMap = Object.fromEntries((status?.models || []).map((m) => [m.id, m.status]));
  const events = (g?.events || []).filter((e) => evFilter === "all" || e.type === evFilter).slice().reverse();

  const trackColor = theme.isDark ? "rgba(255,255,255,0.1)" : "rgba(15,23,42,0.08)";
  const vramColor = vPct > 95 ? "#e11d48" : vPct > 85 ? "#f59e0b" : theme.accent;
  const tempColor = tempC > 85 ? "#e11d48" : tempC > 75 ? "#f59e0b" : theme.accent;

  if (locked) {
    return (
      <div
        className="flex min-h-screen w-full items-center justify-center p-4"
        style={{ backgroundColor: "var(--bg)", color: "var(--text)" }}
      >
        <form onSubmit={unlock} className="theme-card flex w-full max-w-sm flex-col gap-3 p-6">
          <div className="flex items-center gap-2">
            <Shield className="h-4 w-4" style={{ color: "var(--accent)" }} />
            <h1 className="text-sm font-bold">qwen4ctl dashboard is locked</h1>
          </div>
          <p className="text-xs" style={{ color: "var(--muted)" }}>
            This guard requires QWEN4_API_KEY. Enter it once; the server keeps the session in an HttpOnly cookie.
          </p>
          <input
            type="password"
            autoFocus
            value={keyInput}
            onChange={(e) => setKeyInput(e.target.value)}
            placeholder="API key"
            className="theme-surface w-full p-2.5 font-mono text-sm focus:outline-none"
          />
          <button
            type="submit"
            disabled={!keyInput.trim()}
            className="inline-flex items-center justify-center gap-1.5 rounded-lg px-4 py-1.5 text-xs font-semibold disabled:opacity-50"
            style={{ backgroundColor: "var(--accent)", color: "var(--accent-fg)" }}
          >
            Unlock
          </button>
        </form>
      </div>
    );
  }

  return (
    <div className="min-h-screen w-full p-4 md:p-6 flex flex-col gap-4" style={{ backgroundColor: "var(--bg)", color: "var(--text)" }}>
      <header className="theme-card flex flex-wrap items-center justify-between gap-3 px-4 py-3">
        <div className="flex items-center gap-3">
          <div
            className="flex h-8 w-8 items-center justify-center rounded-lg text-xs font-extrabold tracking-tight"
            style={{ backgroundColor: "var(--accent)", color: "var(--accent-fg)" }}
          >
            Q4
          </div>
          <div>
            <div className="flex items-center gap-2">
              <h1 className="text-sm font-bold tracking-tight">qwen4ctl</h1>
              <span className="theme-surface px-1.5 py-0.5 font-mono text-[10px]" style={{ color: "var(--muted)" }}>
                v6.0.0
              </span>
              <span className="theme-surface px-2 py-0.5 font-mono text-[10px] font-semibold" style={{ color: "var(--accent)" }}>
                {g?.backend_detail || "PolyStrata · UD-Q3_K_XL"}
              </span>
              <span
                className="inline-flex items-center gap-1.5 rounded-full px-2.5 py-0.5 text-[11px] font-bold tracking-wide"
                style={{ backgroundColor: badge.bg, color: badge.fg }}
              >
                <span className={`h-1.5 w-1.5 rounded-full bg-current ${badge.pulse ? "animate-pulse" : ""}`} />
                {badge.label}
              </span>
              <span
                className="inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 text-[11px] font-semibold"
                style={{
                  backgroundColor: g?.guard_enabled ? "var(--accent)" : "#e11d48",
                  color: g?.guard_enabled ? "var(--accent-fg)" : "#ffffff",
                }}
              >
                {g?.guard_enabled ? <Shield className="h-3 w-3" /> : <ShieldOff className="h-3 w-3" />}
                {g?.guard_enabled ? "Guard Active" : "Guard Bypassed"}
              </span>
            </div>
            <div className="mono-num text-[11px]" style={{ color: "var(--muted)" }}>
              {sseConnected ? "SSE 1s stream" : "Polling"} · uptime {g?.uptime_seconds || 0}s
            </div>
          </div>
        </div>

        <nav className="flex flex-wrap items-center gap-1.5">
          {(
            [
              ["telemetry", "Telemetry", Activity],
              ["controls", "Controls & Router", Sliders],
              ["logs", "Logs & Playground", Terminal],
              ["memories", "Project Memories", Database],
            ] as const
          ).map(([id, label, Icon]) => (
            <button
              key={id}
              onClick={() => setTab(id)}
              className="inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold transition"
              style={
                tab === id
                  ? { backgroundColor: "var(--accent)", color: "var(--accent-fg)" }
                  : { backgroundColor: "var(--surface-alt)", color: "var(--text)", border: "1px solid var(--border)" }
              }
            >
              <Icon className="h-3.5 w-3.5" />
              {label}
            </button>
          ))}
          <div className="mx-1 hidden h-4 w-px sm:block" style={{ backgroundColor: "var(--border)" }} />
          <label className="theme-surface inline-flex items-center gap-1.5 px-2.5 py-1 text-xs">
            <Palette className="h-3.5 w-3.5" style={{ color: "var(--accent)" }} />
            <select
              aria-label="Theme Palette"
              value={theme.id}
              onChange={(e) => setThemeId(e.target.value)}
              className="bg-transparent text-xs font-semibold focus:outline-none"
              style={{ color: "var(--text)" }}
            >
              {THEMES.map((t) => (
                <option key={t.id} value={t.id} style={{ backgroundColor: theme.bg, color: theme.text }}>
                  {t.label}
                </option>
              ))}
            </select>
          </label>
          <button
            onClick={runSpeedTest}
            disabled={pingBusy}
            className="inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold disabled:opacity-50"
            style={{ backgroundColor: "var(--accent)", color: "var(--accent-fg)" }}
          >
            <Zap className="h-3.5 w-3.5" />
            {pingBusy ? "Testing..." : "Speed Test"}
          </button>
          {pingText && <span className="mono-num text-xs font-semibold" style={{ color: "var(--accent)" }}>{pingText}</span>}
        </nav>
      </header>

      {tab === "telemetry" && (
        <div className="flex flex-col gap-4">
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
            <div className="theme-card p-4">
              <div className="flex items-center justify-between text-[11px] font-semibold uppercase tracking-wider" style={{ color: "var(--muted)" }}>
                <span>Active Model</span>
                <span
                  className="inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[10px] font-bold"
                  style={{ backgroundColor: badge.bg, color: badge.fg }}
                >
                  {badge.label}
                </span>
              </div>
              <div className="mt-1.5 truncate text-base font-bold">{g?.active_model || "Qwen 4 - 35B"}</div>
              <div className="mono-num mt-1 text-xs" style={{ color: "var(--muted)" }}>
                active {g?.active_requests || 0} · total {g?.total_requests || 0} · p-state {gpu?.pstate || "--"}
              </div>
            </div>

            <div className="theme-card p-4">
              <div className="flex items-center justify-between text-[11px] font-semibold uppercase tracking-wider" style={{ color: "var(--muted)" }}>
                <span>Decode Throughput</span>
                <Zap className="h-3.5 w-3.5" style={{ color: "var(--accent)" }} />
              </div>
              <div className="mono-num mt-1.5 text-2xl font-bold" style={{ color: isActivelyRunning || liveTPS > 0 ? "var(--accent)" : "var(--muted)" }}>
                {isActivelyRunning || liveTPS > 0 ? `${liveTPS.toFixed(1)} tok/s` : "0.0 tok/s · IDLE"}
              </div>
              <div className="mono-num mt-1 text-xs" style={{ color: "var(--muted)" }}>
                Last: {(g?.last_decode_tps || 0).toFixed(1)} · Peak: {(g?.peak_decode_tps || 0).toFixed(1)} · ttft{" "}
                {(g?.last_ttft_ms || 0).toFixed(0)}ms
              </div>
              {traceSummary && (
                <div className="mono-num mt-1.5 flex flex-wrap gap-1.5 text-[10px]" style={{ color: "var(--muted)" }}>
                  <span className="theme-surface px-1.5 py-0.5">
                    p50/p95 {traceSummary.p50_ttft_ms.toFixed(0)}/{traceSummary.p95_ttft_ms.toFixed(0)}ms
                  </span>
                  <span className="theme-surface px-1.5 py-0.5">
                    KV {(traceSummary.avg_kv_hit_ratio * 100).toFixed(0)}% · {traceSummary.total_turns} turns
                  </span>
                </div>
              )}
            </div>

            <div className="theme-card p-4">
              <div className="flex items-center justify-between text-[11px] font-semibold uppercase tracking-wider" style={{ color: "var(--muted)" }}>
                <span>CPU &amp; Governor</span>
                <Cpu className="h-3.5 w-3.5" />
              </div>
              <div className="mono-num mt-1.5 text-2xl font-bold">{(cpu?.cpu_percent || 0).toFixed(1)}%</div>
              <div className="mono-num mt-1 truncate text-xs" style={{ color: "var(--muted)" }}>
                {cpu?.cpu_governor || "--"} · {cpu?.thread_mask || `${cpu?.cpu_cores || 0} threads`}
              </div>
            </div>

            <div className="theme-card p-4">
              <div className="flex items-center justify-between text-[11px] font-semibold uppercase tracking-wider" style={{ color: "var(--muted)" }}>
                <span>Swap &amp; Kernel</span>
                <HardDrive className="h-3.5 w-3.5" />
              </div>
              <div className="mono-num mt-1.5 text-2xl font-bold">
                {mem?.swap_used_mib || 0} <span className="text-sm font-normal" style={{ color: "var(--muted)" }}>/ {mem?.swap_total_mib || 0} MiB</span>
              </div>
              <div className="mono-num mt-1 text-xs" style={{ color: "var(--muted)" }}>
                vm.swappiness={mem && mem.swappiness >= 0 ? mem.swappiness : "--"}
              </div>
            </div>
          </div>

          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
            <RadialGauge
              label="VRAM"
              valueText={`${vUsed} / ${vTotal} MiB`}
              subText={gpu?.available ? gpu.name || "NVIDIA GPU" : "GPU unavailable"}
              centerText={`${vPct.toFixed(0)}%`}
              pct={vPct}
              strokeColor={vramColor}
              trackColor={trackColor}
              icon={<Server className="h-3.5 w-3.5" />}
            />
            <RadialGauge
              label="System RAM"
              valueText={`${(mem?.mem_used_mib || 0).toLocaleString()} / ${(mem?.mem_total_mib || 0).toLocaleString()} MiB`}
              subText={`${(mem?.mem_available_mib || 0).toLocaleString()} MiB avail`}
              centerText={`${(((mem?.mem_used_mib || 0) / (mem?.mem_total_mib || 1)) * 100).toFixed(0)}%`}
              pct={((mem?.mem_used_mib || 0) / (mem?.mem_total_mib || 1)) * 100}
              strokeColor="#0ea5e9"
              trackColor={trackColor}
              icon={<HardDrive className="h-3.5 w-3.5" />}
            />
            <RadialGauge
              label="Context Depth (Live)"
              valueText={`${activeTokens.toLocaleString()} / ${ctxLimit.toLocaleString()}`}
              subText={`Last turn: ${(g?.last_prompt_tokens || 0).toLocaleString()} · compact @ ${(g?.compact_at || 30000).toLocaleString()}`}
              centerText={`${Math.min(100, (activeTokens / ctxLimit) * 100).toFixed(0)}%`}
              pct={(activeTokens / ctxLimit) * 100}
              strokeColor={theme.accent}
              trackColor={trackColor}
              icon={<Database className="h-3.5 w-3.5" />}
            />
            <RadialGauge
              label="Thermal & Power"
              valueText={`${(gpu?.power_w || 0).toFixed(1)} W / ${pLim.toFixed(0)} W`}
              subText={`SM ${gpu?.sm_clock_mhz || 0} MHz · util ${gpu?.gpu_util_pct || 0}%`}
              centerText={gpu?.available ? `${tempC.toFixed(0)}°C` : "--"}
              pct={((gpu?.power_w || 0) / pLim) * 100}
              strokeColor={tempColor}
              trackColor={trackColor}
              icon={<Flame className="h-3.5 w-3.5" />}
            />
          </div>

          <div className="theme-card p-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2 text-[11px] font-semibold uppercase tracking-wider" style={{ color: "var(--muted)" }}>
                {pwr?.ac_online ? <Plug className="h-3.5 w-3.5" style={{ color: "var(--accent)" }} /> : <BatteryCharging className="h-3.5 w-3.5 text-amber-500" />}
                <span>6-Mode Power Matrix</span>
                <span className="theme-surface mono-num px-2 py-0.5 text-[10px] font-bold" style={{ color: "var(--text)" }}>
                  {pwr ? (pwr.ac_online ? "AC Plugged" : "On Battery") : "Detecting..."}
                  {pwr && pwr.battery_pct >= 0 ? ` · ${pwr.battery_pct}%${pwr.battery_status ? ` (${pwr.battery_status})` : ""}` : ""}
                </span>
              </div>
              {pwr && !pwr.optimal_for_llm && (
                <span className="rounded-full bg-amber-500/15 px-2.5 py-0.5 text-[11px] font-semibold text-amber-500">
                  Not AC · Performance — throughput throttled
                </span>
              )}
              {pwr && pwr.optimal_for_llm && (
                <span className="rounded-full bg-emerald-500/15 px-2.5 py-0.5 text-[11px] font-semibold text-emerald-500">
                  Optimal for LLM ({pwr.mode_label})
                </span>
              )}
            </div>
            <div className="mt-3 grid grid-cols-2 gap-2 sm:grid-cols-3 lg:grid-cols-6">
              {POWER_MODES.map((m) => {
                const active = pwr?.mode_key === m.key;
                return (
                  <div
                    key={m.key}
                    className="rounded-lg px-3 py-2 text-xs transition"
                    style={
                      active
                        ? { backgroundColor: "var(--accent)", color: "var(--accent-fg)", fontWeight: 700 }
                        : { backgroundColor: "var(--surface-alt)", color: "var(--muted)", border: "1px solid var(--border)" }
                    }
                  >
                    <div className="text-[10px] uppercase tracking-wider opacity-80">{m.source}</div>
                    <div className="truncate font-semibold">{m.label}</div>
                  </div>
                );
              })}
            </div>
          </div>

          <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
            <div className="theme-card p-4 lg:col-span-2">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <div className="text-[11px] font-semibold uppercase tracking-wider" style={{ color: "var(--muted)" }}>
                    90-Sample Rolling Telemetry
                  </div>
                  <button
                    onClick={() => void resetStats()}
                    title="Reset historical counters and rolling chart"
                    className="theme-surface inline-flex items-center gap-1 px-2 py-0.5 text-[10px] font-semibold hover:opacity-80"
                    style={{ color: "var(--text)" }}
                  >
                    <RotateCcw className="h-3 w-3" /> Reset
                  </button>
                </div>
                <div className="flex gap-4 text-xs font-semibold">
                  <span className="inline-flex items-center gap-1.5" style={{ color: "var(--accent)" }}>
                    <span className="h-2 w-2 rounded-full" style={{ backgroundColor: "var(--accent)" }} /> Decode TPS
                  </span>
                  <span className="inline-flex items-center gap-1.5 text-sky-500">
                    <span className="h-2 w-2 rounded-full bg-sky-500" /> CPU %
                  </span>
                  <span className="inline-flex items-center gap-1.5 text-amber-500">
                    <span className="h-2 w-2 rounded-full bg-amber-500" /> VRAM %
                  </span>
                </div>
              </div>
              <div className="relative mt-3 h-64 w-full">
                <canvas
                  ref={canvasRef}
                  onMouseMove={(e) => {
                    if (!canvasRef.current || hist.length === 0) return;
                    const rect = canvasRef.current.getBoundingClientRect();
                    const idx = Math.round(((e.clientX - rect.left - 38) / Math.max(1, rect.width - 50)) * (MAX_PTS - 1));
                    setHoverIdx(idx >= 0 && idx < hist.length ? idx : -1);
                  }}
                  onMouseLeave={() => setHoverIdx(-1)}
                  className="theme-surface h-full w-full"
                />
                {hoverIdx >= 0 && hist[hoverIdx] && (
                  <div className="theme-card pointer-events-none absolute left-12 top-3 px-3 py-2 text-xs shadow-lg">
                    <div className="mono-num" style={{ color: "var(--muted)" }}>{hist[hoverIdx].ts}</div>
                    <div className="mono-num font-bold" style={{ color: "var(--accent)" }}>Decode: {hist[hoverIdx].tps.toFixed(1)} tok/s</div>
                    <div className="mono-num font-semibold text-sky-500">CPU: {hist[hoverIdx].cpu.toFixed(1)}%</div>
                    <div className="mono-num font-semibold text-amber-500">VRAM: {hist[hoverIdx].vram.toFixed(1)}%</div>
                  </div>
                )}
              </div>
            </div>

            <div className="theme-card p-4">
              <div className="flex items-center justify-between text-[11px] font-semibold uppercase tracking-wider" style={{ color: "var(--muted)" }}>
                <span>CPU Threads ({cpu?.cpu_cores || 0})</span>
                <span className="mono-num font-bold" style={{ color: "var(--accent)" }}>{(cpu?.cpu_percent || 0).toFixed(0)}%</span>
              </div>
              <div className="mt-3 grid grid-cols-2 gap-x-3 gap-y-2 sm:grid-cols-4 lg:grid-cols-2">
                {(cpu?.per_core_cpu || []).map((pct, idx) => (
                  <div key={idx} className="theme-surface px-2.5 py-1.5">
                    <div className="mono-num flex justify-between text-[11px]">
                      <span style={{ color: "var(--muted)" }}>c{idx}</span>
                      <span className="font-semibold">{pct.toFixed(0)}%</span>
                    </div>
                    <div className="mt-1 h-1.5 w-full overflow-hidden rounded-full" style={{ backgroundColor: trackColor }}>
                      <div
                        className="h-full rounded-full transition-all duration-300"
                        style={{
                          width: `${Math.min(100, pct)}%`,
                          backgroundColor: pct > 85 ? "#e11d48" : pct > 65 ? "#f59e0b" : "var(--accent)",
                        }}
                      />
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </div>
      )}

      {tab === "controls" && (
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
          <div className="theme-card flex flex-col gap-5 p-5">
            <div className="text-xs font-semibold uppercase tracking-wider" style={{ color: "var(--muted)" }}>Guard Controls &amp; Router</div>
            <div className="theme-surface flex items-center justify-between px-4 py-3">
              <div>
                <div className="text-sm font-semibold">Guard Proxy Rules</div>
                <div className="text-xs" style={{ color: "var(--muted)" }}>Compaction, loop breaker, tool trim, self-heal</div>
              </div>
              <button
                onClick={toggleGuard}
                className="rounded-lg px-3 py-1.5 text-xs font-semibold"
                style={{ backgroundColor: "var(--accent)", color: "var(--accent-fg)" }}
              >
                {g?.guard_enabled ? "Disable" : "Enable"}
              </button>
            </div>

            <div className="theme-surface flex flex-wrap items-center justify-between gap-3 px-4 py-3">
              <div>
                <div className="text-sm font-semibold">Auto-Compact Threshold</div>
                <div className="text-xs" style={{ color: "var(--muted)" }}>16,000 – 60,000 tokens</div>
              </div>
              <div className="flex flex-1 items-center justify-end gap-2">
                <input
                  id="compact-rng"
                  type="range"
                  min={16000}
                  max={60000}
                  step={1000}
                  value={compactInput}
                  onChange={(e) => setCompactInput(Number(e.target.value))}
                  className="w-32"
                  style={{ accentColor: "var(--accent)" }}
                />
                <input
                  id="compact-num"
                  type="number"
                  min={16000}
                  max={60000}
                  step={1000}
                  value={compactInput}
                  onChange={(e) => setCompactInput(Number(e.target.value))}
                  className="theme-surface mono-num w-24 px-2.5 py-1 text-xs"
                />
                <button
                  onClick={applyCompact}
                  className="rounded-lg px-3 py-1 text-xs font-semibold"
                  style={{ backgroundColor: "var(--accent)", color: "var(--accent-fg)" }}
                >
                  Apply
                </button>
              </div>
            </div>

            <div>
              <div className="text-xs font-semibold uppercase tracking-wider" style={{ color: "var(--muted)" }}>Router Models</div>
              <div className="mt-2 grid grid-cols-1 gap-2 sm:grid-cols-2">
                {ROUTER_MODELS.map((name) => {
                  const loaded = (modelMap[name] || (name === g?.active_model ? "loaded" : "unloaded")) === "loaded";
                  return (
                    <button
                      key={name}
                      onClick={() => switchModel(name)}
                      className="theme-surface flex items-center justify-between px-3 py-2.5 text-left text-xs"
                    >
                      <span className="font-semibold">{name}</span>
                      <span
                        className="rounded-full px-2 py-0.5 text-[10px] font-bold"
                        style={
                          loaded
                            ? { backgroundColor: "var(--accent)", color: "var(--accent-fg)" }
                            : { backgroundColor: trackColor, color: "var(--muted)" }
                        }
                      >
                        {loaded ? "LOADED" : "UNLOADED"}
                      </span>
                    </button>
                  );
                })}
              </div>
              {switchStatus && <div className="mono-num mt-2 text-xs font-semibold" style={{ color: "var(--accent)" }}>{switchStatus}</div>}
            </div>
          </div>

          <div className="theme-card flex flex-col gap-3 p-5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="text-xs font-semibold uppercase tracking-wider" style={{ color: "var(--muted)" }}>Guard Event Feed</div>
              <div className="mono-num flex flex-wrap gap-1.5 text-[11px]" style={{ color: "var(--muted)" }}>
                <span className="theme-surface px-2 py-0.5">compact:{g?.compactions || 0}</span>
                <span className="theme-surface px-2 py-0.5">trim:{g?.tool_trims || 0}</span>
                <span className="theme-surface px-2 py-0.5">loop:{g?.loop_breaks || 0}</span>
                <span className="theme-surface px-2 py-0.5">heal:{g?.validation_retries || 0}</span>
                <span className="theme-surface px-2 py-0.5">cloud:{g?.cloud_escalations || 0}</span>
              </div>
            </div>
            <div className="flex flex-wrap gap-1.5">
              {[
                ["all", "All"],
                ["compaction", "Compaction"],
                ["validation_retry", "Self-Heal"],
                ["loop_break", "Loop"],
                ["tool_trim", "Tool Trim"],
                ["cloud_escalation", "Cloud"],
              ].map(([id, lbl]) => (
                <button
                  key={id}
                  onClick={() => setEvFilter(id)}
                  className="rounded-md px-2.5 py-1 text-xs font-semibold"
                  style={
                    evFilter === id
                      ? { backgroundColor: "var(--accent)", color: "var(--accent-fg)" }
                      : { backgroundColor: "var(--surface-alt)", color: "var(--muted)", border: "1px solid var(--border)" }
                  }
                >
                  {lbl}
                </button>
              ))}
            </div>
            <div className="max-h-72 overflow-y-auto pt-2 font-mono text-xs" style={{ borderTop: "1px solid var(--border)" }}>
              {events.length === 0 ? (
                <div className="py-4" style={{ color: "var(--muted)" }}>No matching guard events.</div>
              ) : (
                events.map((e, i) => (
                  <div key={i} className="flex gap-3 py-1.5" style={{ borderBottom: "1px solid var(--border)" }}>
                    <span className="mono-num shrink-0" style={{ color: "var(--muted)" }}>{new Date(e.timestamp).toLocaleTimeString()}</span>
                    <span className="w-28 shrink-0 font-semibold" style={{ color: "var(--accent)" }}>{e.type}</span>
                    <span>{e.detail}</span>
                  </div>
                ))
              )}
            </div>
          </div>
        </div>
      )}

      {tab === "logs" && (
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
          <div className="theme-card flex flex-col gap-3 p-5">
            <div className="flex items-center justify-between">
              <div className="text-xs font-semibold uppercase tracking-wider" style={{ color: "var(--muted)" }}>Live Service Logs</div>
              <button
                onClick={() => void loadLogs()}
                className="theme-surface inline-flex items-center gap-1.5 px-2.5 py-1 text-xs font-semibold"
              >
                <RefreshCw className="h-3 w-3" /> Refresh
              </button>
            </div>
            <div className="theme-surface h-96 overflow-y-auto p-3 font-mono text-xs">
              {logs.map((l, i) => (
                <div key={i} className="whitespace-pre-wrap py-0.5" style={{ borderBottom: "1px solid var(--border)" }}>
                  {l}
                </div>
              ))}
              <div ref={logsEndRef} />
            </div>
          </div>

          <div className="theme-card flex flex-col gap-3 p-5">
            <div className="flex items-center justify-between">
              <div className="text-xs font-semibold uppercase tracking-wider" style={{ color: "var(--muted)" }}>Streaming Prompt Playground</div>
              {pgStats && <span className="mono-num text-xs font-semibold" style={{ color: "var(--accent)" }}>{pgStats}</span>}
            </div>
            <textarea
              rows={3}
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
              className="theme-surface w-full p-3 text-sm focus:outline-none"
            />
            <div className="flex justify-end">
              <button
                onClick={runPlayground}
                disabled={pgBusy}
                className="inline-flex items-center gap-1.5 rounded-lg px-4 py-1.5 text-xs font-semibold disabled:opacity-50"
                style={{ backgroundColor: "var(--accent)", color: "var(--accent-fg)" }}
              >
                <Play className="h-3 w-3" /> {pgBusy ? "Streaming..." : "Send Prompt"}
              </button>
            </div>
            <pre className="theme-surface h-64 overflow-y-auto whitespace-pre-wrap p-3 font-mono text-xs">
              {pgOutput || "Output will stream here..."}
            </pre>
          </div>
        </div>
      )}

      {tab === "memories" && (
        <div className="theme-card p-5">
          <div className="flex items-center justify-between">
            <div className="text-xs font-semibold uppercase tracking-wider" style={{ color: "var(--muted)" }}>Saved Project Memories</div>
            <button
              onClick={() => void clearMemory("all")}
              className="inline-flex items-center gap-1.5 rounded-lg px-3 py-1 text-xs font-semibold text-white bg-rose-600 hover:bg-rose-700"
            >
              <Trash2 className="h-3.5 w-3.5" /> Clear All
            </button>
          </div>
          <div className="mt-3">
            {memories.length === 0 ? (
              <div className="py-6 text-sm" style={{ color: "var(--muted)" }}>No saved project memories.</div>
            ) : (
              memories.map((m) => (
                <div key={m.key} className="flex items-start justify-between gap-4 py-3" style={{ borderTop: "1px solid var(--border)" }}>
                  <div className="min-w-0">
                    <div className="font-mono text-xs font-bold" style={{ color: "var(--accent)" }}>{m.project_id}</div>
                    <div className="mono-num mt-0.5 text-xs" style={{ color: "var(--muted)" }}>
                      key {m.key} · ~{Math.round((m.summary || "").length / 3.4)} tok · {new Date(m.updated_at).toLocaleString()}
                    </div>
                    <div className="mt-1.5 line-clamp-2 text-xs">{m.summary}</div>
                  </div>
                  <button
                    onClick={() => void clearMemory(m.key)}
                    className="shrink-0 rounded-lg border border-rose-500/40 px-2.5 py-1 text-xs font-semibold text-rose-500 hover:bg-rose-500/10"
                  >
                    Clear
                  </button>
                </div>
              ))
            )}
          </div>
        </div>
      )}
    </div>
  );
}
