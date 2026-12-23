"use client";

import { useState, useEffect, useCallback, useRef } from "react";
import {
  Thermometer, Droplets, Wind, FlaskConical, CircleDot,
  RefreshCw, MapPin, Activity, AlertCircle, Gauge, Brain,
  Loader2, Clock, TrendingUp, Download, Sparkles,
} from "lucide-react";
import {
  LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip,
  ResponsiveContainer,
} from "recharts";
import { formatNumber } from "@/lib/data";
import { COLORS, VOTE_COLORS, VOTE_LABELS } from "@/lib/colors";
import { predictThermal, type ThermalPrediction } from "@/lib/api";
import {
  forecastNext24Hours, buildBatchPredictionInputs,
  type HourlyForecast,
} from "@/lib/awair-forecast";
import { ForecastChart, PredictionTimeline } from "@/components/awair/forecast-chart";
import { airmindContext } from "@/lib/airmind-context";
import { useStudyMe } from "@/lib/use-study";
import { Bc1ComingSoon } from "@/components/bc1-coming-soon";
import type { AwairDataPoint } from "@/lib/awair";

interface IEQResult {
  thermal_source: string; thermal_value: number; thermal_compliance: boolean;
  thermal_score: number; iaq_score: number; acoustic_score: number; visual_score: number;
  global_ieq: number; co2_level: string; pm25_level: string; tvoc_level: string;
  noise_level: string; illuminance_level: string; icl_estimated: number | null;
}

interface AwairSensor { comp: string; value: number; }
interface AwairIndex { comp: string; value: number; }
interface AwairDevice {
  name: string; deviceId: number; deviceType: string; deviceUUID: string;
  latitude: number; longitude: number; preference: string; locationName: string;
  roomType: string; spaceType: string; macAddress: string; timezone: string;
}
interface AwairResponse {
  devices: AwairDevice[];
  latest: { [deviceUUID: string]: AwairDataPoint[] };
  error?: string;
}
interface HistoryResponse {
  devices: AwairDevice[];
  history: { [deviceUUID: string]: AwairDataPoint[] };
  error?: string;
}
interface WeatherData {
  current: { temperature: number; humidity: number; apparent_temp: number; timestamp: string };
  hourly: { time: string[]; temperature: number[]; humidity: number[]; apparent_temp: number[] };
  latitude: number;
  longitude: number;
  timezone: string;
}

const SENSOR_CONFIG = [
  { comp: "temp", label: "Indoor Temperature", icon: Thermometer, unit: "°C", color: COLORS.indoor },
  { comp: "humid", label: "Indoor Humidity", icon: Droplets, unit: "%", color: COLORS.comfort },
  { comp: "co2", label: "CO₂", icon: Wind, unit: "ppm", color: COLORS.balanced },
  { comp: "voc", label: "TVOC", icon: FlaskConical, unit: "ppb", color: "#AB47BC" },
  { comp: "pm25", label: "PM2.5", icon: CircleDot, unit: "µg/m³", color: "#EF5350" },
  { comp: "pm10", label: "PM10", icon: CircleDot, unit: "µg/m³", color: "#FF7043" },
] as const;

const REFRESH_MS = 15 * 60 * 1000;
const COOLDOWN_MS = 60 * 1000;
const FIXED_VOTES = [-2, -1, 0, 1, 2, 3];

function normalizeVoteLabel(label: string) {
  return label.toLowerCase().replace(/[_-]/g, " ");
}

function fixedProbabilityRows(probabilities: Record<string, number>) {
  const rows = FIXED_VOTES.map((vote) => {
    const label = VOTE_LABELS[vote];
    const match = Object.entries(probabilities).find(
      ([key]) => normalizeVoteLabel(key) === normalizeVoteLabel(label)
    );
    return { vote, label, probability: match?.[1] ?? 0 };
  });
  const ranks = new Map(
    [...rows]
      .sort((a, b) => b.probability - a.probability)
      .map((row, index) => [row.label, index + 1])
  );
  return rows.map((row) => ({ ...row, rank: ranks.get(row.label) ?? 0 }));
}

function scoreColor(score: number): string {
  if (score >= 80) return "#4CAF50";
  if (score >= 60) return "#FF9800";
  return "#F44336";
}

function extractSensor(point: AwairDataPoint | undefined, comp: string): number | undefined {
  if (!point) return undefined;
  return point.sensors.find((s) => s.comp === comp)?.value;
}

function getSeasonCode(month: number): number {
  if (month === 12 || month <= 2) return 0;
  if (month <= 5) return 1;
  if (month <= 8) return 2;
  return 3;
}

function MetricCard({ icon: Icon, label, value, unit, color }: {
  icon: typeof Thermometer; label: string; value: number | undefined; unit: string; color: string;
}) {
  const hasValue = value !== undefined && value !== null;
  return (
    <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
      <div className="flex items-center gap-2 text-slate-500">
        <Icon className="h-5 w-5" style={{ color }} />
        <span className="text-sm">{label}</span>
      </div>
      <p className="metric-value mt-2 text-slate-800">{hasValue ? formatNumber(value!) : "—"}</p>
      <p className="text-xs text-slate-400">{unit}</p>
    </div>
  );
}

function IndexBadge({ comp, value }: { comp: string; value: number }) {
  const absVal = Math.abs(value);
  const color = absVal <= 1 ? "#4CAF50" : absVal <= 2 ? "#FF9800" : "#F44336";
  return (
    <div className="flex items-center gap-1.5 rounded-lg bg-slate-50 px-2.5 py-1.5">
      <span className="text-xs text-slate-500">{comp}</span>
      <span className="text-xs font-semibold" style={{ color }}>
        {value > 0 ? "+" : ""}{value}
      </span>
    </div>
  );
}

export default function AwairPage() {
  const [data, setData] = useState<AwairResponse | null>(null);
  const [history, setHistory] = useState<HistoryResponse | null>(null);
  const [weather, setWeather] = useState<WeatherData | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [lastFetch, setLastFetch] = useState<Date | null>(null);
  const [countdown, setCountdown] = useState(REFRESH_MS / 1000);
  const [lastRefreshTime, setLastRefreshTime] = useState<Date | null>(null);

  const [predLoading, setPredLoading] = useState(false);
  const [predResult, setPredResult] = useState<ThermalPrediction | null>(null);
  const [predError, setPredError] = useState<string | null>(null);

  const [forecastSensor, setForecastSensor] = useState<string>("temp");
  const [forecast, setForecast] = useState<HourlyForecast[]>([]);
  const [batchPredLoading, setBatchPredLoading] = useState(false);
  const [batchPredictions, setBatchPredictions] = useState<{ hour: number; label: string; vote: number; vote_label: string }[]>([]);
  const [batchError, setBatchError] = useState<string | null>(null);

  const [ieq, setIEQ] = useState<IEQResult | null>(null);
  const [ieqLoading, setIeqLoading] = useState(false);

  const cooldownRef = useRef<number>(0);
  const batchAutoRef = useRef(false);
  const { me } = useStudyMe();
  const bc1Scoped = !!me && me.bc === "BC1" && !me.roles.includes("admin");

  const fetchData = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await fetch("/api/awair", { cache: "no-store" });
      const json = await res.json();
      if (!res.ok) setError(json.error || "Failed to fetch Awair data");
      setData(json);
      setLastFetch(new Date());
      setLastRefreshTime(new Date());
      setCountdown(REFRESH_MS / 1000);
      fetch("/api/awair/log", { cache: "no-store" }).catch(() => {});
    } catch (err) {
      setError(err instanceof Error ? err.message : "Unknown error");
    } finally {
      setLoading(false);
    }
  }, []);

  const fetchHistory = useCallback(async () => {
    try {
      const res = await fetch("/api/awair/history", { cache: "no-store" });
      const json = await res.json();
      if (res.ok) setHistory(json);
    } catch { }
  }, []);

  const fetchWeather = useCallback(async (lat: number, lon: number) => {
    try {
      const res = await fetch(`/api/weather?lat=${lat}&lon=${lon}`, { cache: "no-store" });
      const json = await res.json();
      if (res.ok) setWeather(json);
    } catch { }
  }, []);

  useEffect(() => {
    fetchData();
    fetchHistory();
    const interval = setInterval(fetchData, REFRESH_MS);
    return () => clearInterval(interval);
  }, [fetchData, fetchHistory]);

  useEffect(() => {
    if (!lastRefreshTime) return;
    const tick = setInterval(() => {
      const elapsed = Date.now() - lastRefreshTime.getTime();
      const remaining = Math.max(0, Math.ceil((REFRESH_MS - elapsed) / 1000));
      setCountdown(remaining);
    }, 1000);
    return () => clearInterval(tick);
  }, [lastRefreshTime]);

  const devices = data?.devices || [];
  const hasDevices = devices.length > 0;

  useEffect(() => {
    if (hasDevices && devices[0]) {
      fetchWeather(devices[0].latitude, devices[0].longitude);
    }
  }, [hasDevices, devices, fetchWeather]);

  useEffect(() => {
    if (history?.history && devices.length > 0) {
      const hist = history.history[devices[0].deviceUUID] || [];
      if (hist.length > 0) {
        const result = forecastNext24Hours(hist);
        setForecast(result.forecast);
      }
    }
  }, [history, devices]);

  const fetchIEQ = useCallback(async (tsv?: number) => {
    if (!devices.length || !data) return;
    const points = data.latest?.[devices[0].deviceUUID] || [];
    const latest = points[0];
    if (!latest) return;

    const temp = extractSensor(latest, "temp");
    const humid = extractSensor(latest, "humid");
    const co2 = extractSensor(latest, "co2");
    const pm25 = extractSensor(latest, "pm25");
    const voc = extractSensor(latest, "voc");
    if (temp == null || humid == null || co2 == null) return;

    const outdoorTemp = weather?.current.temperature ?? 20;

    setIeqLoading(true);
    try {
      const res = await fetch("/api/evaluate/ieq", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          indoor_temp: temp,
          indoor_rh: humid,
          outdoor_temp: outdoorTemp,
          co2,
          pm25: pm25 ?? 0,
          tvoc: voc ?? 0,
          ...(tsv != null ? { tsv } : {}),
        }),
      });
      if (res.ok) setIEQ(await res.json());
    } catch {
      // IEQ is optional, fail silently
    } finally {
      setIeqLoading(false);
    }
  }, [data, devices, weather]);

  useEffect(() => {
    if (hasDevices && data && weather) handlePredictLive();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [hasDevices, data, weather]);

  // Auto-run the 24h batch prediction once the forecast inputs and weather
  // are both available — results are ready without a manual click. The
  // button remains as a manual re-run.
  useEffect(() => {
    if (batchAutoRef.current) return;
    if (forecast.length > 0 && weather) {
      batchAutoRef.current = true;
      handleBatchPredict();
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [forecast, weather]);

  function handleManualRefresh() {
    if (Date.now() < cooldownRef.current) return;
    cooldownRef.current = Date.now() + COOLDOWN_MS;
    fetchData();
  }

  async function handlePredictLive() {
    if (!devices.length || !data) return;
    const points = data.latest?.[devices[0].deviceUUID] || [];
    const latest = points[0];
    if (!latest) return;

    const indoorTemp = extractSensor(latest, "temp") ?? 22;
    const indoorRh = extractSensor(latest, "humid") ?? 45;
    const outdoorTemp = weather?.current.temperature ?? 20;
    const now = new Date();
    const hour = now.getHours();
    const dow = now.getDay();
    const seasonCode = getSeasonCode(now.getMonth() + 1);

    setPredLoading(true);
    setPredError(null);
    setPredResult(null);
    try {
      const res = await predictThermal({
        indoor_temp: indoorTemp, indoor_rh: indoorRh, outdoor_temp: outdoorTemp,
        hour, day_of_week: dow, season_code: seasonCode,
      });
      setPredResult(res);
      // Re-evaluate IEQ with the predicted TSV (TSV-first)
      fetchIEQ(res.predicted_vote);
    } catch (err) {
      setPredError(err instanceof Error ? err.message : "Prediction failed. Is the ML API running on port 8000?");
    } finally {
      setPredLoading(false);
    }
  }

  async function handleBatchPredict() {
    if (forecast.length === 0 || !weather) return;
    setBatchPredLoading(true);
    setBatchError(null);
    setBatchPredictions([]);

    try {
      const tomorrow = new Date();
      tomorrow.setDate(tomorrow.getDate() + 1);
      const inputs = buildBatchPredictionInputs(forecast, weather.hourly, tomorrow);
      const results: { hour: number; label: string; vote: number; vote_label: string }[] = [];

      for (const input of inputs) {
        try {
          const res = await predictThermal(input);
          results.push({
            hour: input.hour,
            label: `${input.hour.toString().padStart(2, "0")}:00`,
            vote: res.predicted_vote,
            vote_label: res.vote_label,
          });
        } catch {
          results.push({
            hour: input.hour,
            label: `${input.hour.toString().padStart(2, "0")}:00`,
            vote: -99,
            vote_label: "N/A",
          });
        }
      }
      setBatchPredictions(results);
    } catch (err) {
      setBatchError(err instanceof Error ? err.message : "Batch prediction failed");
    } finally {
      setBatchPredLoading(false);
    }
  }

  function buildChatContext(): string {
    const lines: string[] = [];

    if (data?.devices && data.devices.length > 0) {
      const dev = data.devices[0];
      const latest = data.latest?.[dev.deviceUUID]?.[0];
      lines.push(`DEVICE: ${dev.name} (${dev.deviceType} #${dev.deviceId}) at ${dev.locationName}`);
      lines.push(`Room: ${dev.roomType}, Space: ${dev.spaceType}`);

      if (latest) {
        lines.push(`CURRENT READINGS (timestamp: ${latest.timestamp}):`);
        lines.push(`  Awair Score: ${latest.score}`);
        for (const s of latest.sensors) {
          lines.push(`  ${s.comp}: ${s.value}`);
        }
        if (latest.indices.length > 0) {
          lines.push(`  Indices: ${latest.indices.map((i) => `${i.comp}=${i.value}`).join(", ")}`);
        }
      }
    }

    if (weather) {
      lines.push(`OUTDOOR WEATHER: ${weather.current.temperature}°C, ${weather.current.humidity}% humidity (feels like ${weather.current.apparent_temp}°C)`);
      lines.push(`Location: ${weather.latitude}, ${weather.longitude} (${weather.timezone})`);
    }

    if (predResult) {
      lines.push(`LIVE THERMAL COMFORT PREDICTION (ML model):`);
      lines.push(`  Predicted vote: ${predResult.predicted_vote} (${predResult.vote_label})`);
      if (predResult.probabilities) {
        const probs = Object.entries(predResult.probabilities)
          .map(([k, v]) => `${k}: ${(v * 100).toFixed(1)}%`)
          .join(", ");
        lines.push(`  Probabilities: ${probs}`);
      }
      lines.push(`  Model: ${predResult.model}`);
    }

    if (ieq) {
      lines.push(`INDOOR ENVIRONMENTAL QUALITY (TSV + IAQ):`);
      lines.push(`  Thermal source: ${ieq.thermal_source === "tsv" ? "TSV (occupant ML prediction)" : "sPMVopt (Morresi 2026 fallback)"}`);
      lines.push(`  Thermal value: ${ieq.thermal_value} (${ieq.thermal_compliance ? "within comfort band" : "outside comfort band"})`);
      lines.push(`  Thermal score: ${ieq.thermal_score}/100, IAQ score: ${ieq.iaq_score}/100, Acoustic score: ${ieq.acoustic_score}/100, Visual score: ${ieq.visual_score}/100`);
      lines.push(`  Global IEQ index: ${ieq.global_ieq}/100`);
      lines.push(`  CO2 level: ${ieq.co2_level}, PM2.5 level: ${ieq.pm25_level}, TVOC level: ${ieq.tvoc_level}`);
    }

    if (forecast.length > 0) {
      lines.push(`24-HOUR AIR QUALITY FORECAST (tomorrow):`);
      const summaries: Record<string, { min: number; max: number }> = {};
      for (const f of forecast) {
        for (const key of ["temp", "humid", "co2", "voc", "pm25", "pm10"]) {
          const val = (f as unknown as Record<string, number>)[key];
          if (!summaries[key]) summaries[key] = { min: val, max: val };
          summaries[key].min = Math.min(summaries[key].min, val);
          summaries[key].max = Math.max(summaries[key].max, val);
        }
      }
      for (const [key, vals] of Object.entries(summaries)) {
        lines.push(`  ${key}: ${vals.min.toFixed(1)} - ${vals.max.toFixed(1)}`);
      }
    }

    if (batchPredictions.length > 0) {
      const voteCounts: Record<string, number> = {};
      for (const p of batchPredictions) {
        voteCounts[p.vote_label] = (voteCounts[p.vote_label] || 0) + 1;
      }
      lines.push(`24-HOUR THERMAL COMFORT PREDICTIONS (tomorrow):`);
      lines.push(`  Distribution: ${Object.entries(voteCounts).map(([k, v]) => `${k}=${v}h`).join(", ")}`);
      const dominant = Object.entries(voteCounts).sort((a, b) => b[1] - a[1])[0];
      lines.push(`  Dominant comfort: ${dominant[0]} (${dominant[1]} out of 24 hours)`);
    }

    if (history?.history) {
      for (const [key, points] of Object.entries(history.history)) {
        if (points.length > 0) {
          lines.push(`HISTORICAL DATA: ${points.length} data points over last 7 days for ${key}`);
          const scores = points.map((p) => p.score);
          const avgScore = scores.reduce((a, b) => a + b, 0) / scores.length;
          lines.push(`  Average score: ${avgScore.toFixed(1)}, Min: ${Math.min(...scores).toFixed(1)}, Max: ${Math.max(...scores).toFixed(1)}`);
        }
      }
    }

    return lines.length > 0 ? `--- LIVE DATA CONTEXT ---\n${lines.join("\n")}\n--- END CONTEXT ---` : "";
  }

  // Feed this page's live readings to the global AirMind chat
  useEffect(() => {
    airmindContext.get = buildChatContext;
    return () => { airmindContext.get = () => ""; };
  });

  const cooldownActive = Date.now() < cooldownRef.current;
  const countdownMin = Math.floor(countdown / 60);
  const countdownSec = countdown % 60;

  if (bc1Scoped) return <Bc1ComingSoon feature="Comfort Forecast" />;

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-slate-800">Indoor Air & Comfort</h1>
          <p className="mt-1 text-slate-500">
            Real-time indoor air quality and comfort insights from your Awair device.
          </p>
        </div>
        <div className="flex items-center gap-3">
          {lastFetch && (
            <span className="flex items-center gap-1 text-xs text-slate-400">
              <Clock className="h-3.5 w-3.5" />
              Next refresh in {countdownMin}:{countdownSec.toString().padStart(2, "0")}
            </span>
          )}
          <button
            onClick={handleManualRefresh}
            disabled={loading || cooldownActive}
            className="btn flex items-center gap-2 rounded-lg border border-slate-200 bg-white px-4 py-2 text-slate-600 transition-colors hover:border-[var(--c-comfort)] hover:text-[var(--c-comfort)] disabled:opacity-50"
          >
            <RefreshCw className={`h-4 w-4 ${loading ? "animate-spin" : ""}`} />
            Refresh
          </button>
          <a
            href="/api/awair/csv"
            className="btn flex items-center gap-2 rounded-lg border border-slate-200 bg-white px-4 py-2 text-slate-600 transition-colors hover:border-[var(--c-comfort)] hover:text-[var(--c-comfort)]"
          >
            <Download className="h-4 w-4" />
            Export CSV
          </a>
        </div>
      </div>

      {error && (
        <div className="flex items-center gap-3 rounded-xl border border-amber-200 bg-amber-50 p-4 text-amber-700">
          <AlertCircle className="h-5 w-5 shrink-0" />
          <div>
            <p className="text-sm font-medium">Environmental sensors are being connected. Service will be available soon.</p>
            <p className="text-xs text-amber-600 mt-1">{error}</p>
          </div>
        </div>
      )}

      {loading && !hasDevices && (
        <div className="flex items-center justify-center py-20">
          <div className="h-8 w-8 animate-spin rounded-full border-4 border-slate-200 border-t-[var(--c-comfort)]" />
        </div>
      )}

      {!loading && !hasDevices && !error && (
        <div className="flex flex-col items-center justify-center rounded-xl border-2 border-dashed border-slate-200 p-16 text-center">
          <Activity className="h-16 w-16 text-slate-300" />
          <h3 className="mt-4 text-slate-500">No Awair devices found</h3>
        </div>
      )}

      {hasDevices && devices.map((device) => {
        const points = data?.latest?.[device.deviceUUID] || [];
        const latest = points[0];
        const timeStr = latest
          ? new Date(latest.timestamp).toLocaleString("en-US", {
              month: "short", day: "numeric", hour: "2-digit", minute: "2-digit",
            })
          : "—";

        return (
          <div key={device.deviceUUID} className="space-y-6">
            {/* Device header + score */}
            <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
              <div className="flex flex-wrap items-center justify-between gap-4">
                <div>
                  <h2 className="flex items-center gap-2 text-slate-800">
                    <Activity className="h-6 w-6 text-[var(--c-comfort)]" />
                    {device.name}
                  </h2>
                  <div className="mt-2 flex flex-wrap items-center gap-4 text-sm text-slate-500">
                    <span className="flex items-center gap-1">
                      <MapPin className="h-4 w-4" /> {device.locationName}
                    </span>
                    {weather && (
                      <span className="flex items-center gap-1 text-[var(--c-outdoor)]">
                        <Thermometer className="h-4 w-4" /> Outdoor: {formatNumber(weather.current.temperature)}°C
                      </span>
                    )}
                    <span className="text-xs text-slate-400">Last reading: {timeStr}</span>
                  </div>
                </div>
                {latest && (
                  <div className="flex items-center gap-3">
                    <div className="text-right">
                      <p className="text-xs text-slate-400">Awair Score</p>
                      <p className="text-3xl font-bold" style={{ color: scoreColor(latest.score) }}>
                        {latest.score}
                      </p>
                    </div>
                    <Gauge className="h-12 w-12" style={{ color: scoreColor(latest.score) }} />
                  </div>
                )}
              </div>
            </div>

            {/* Sensor metric cards */}
            <div>
              <h3 className="mb-3 text-slate-700">Sensor Readings</h3>
              <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-6">
                {SENSOR_CONFIG.map((s) => {
                  const val = extractSensor(latest, s.comp);
                  return <MetricCard key={s.comp} icon={s.icon} label={s.label} value={val} unit={s.unit} color={s.color} />;
                })}
              </div>
            </div>

            {/* Air quality indices */}
            {latest && latest.indices.length > 0 && (
              <div>
                <h3 className="mb-3 text-slate-700">Air Quality Indices</h3>
                <div className="flex flex-wrap gap-2">
                  {latest.indices.map((idx) => (
                    <IndexBadge key={idx.comp} comp={idx.comp} value={idx.value} />
                  ))}
                </div>
                <p className="mt-2 text-xs text-slate-400">
                  Indices range from -4 to +4. Values closer to 0 indicate better air quality.
                </p>
              </div>
            )}

            {/* IEQ comfort card */}
            {ieq && (
              <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
                <h3 className="flex items-center gap-2 text-slate-700">
                  <Sparkles className="h-5 w-5 text-[var(--c-comfort)]" />
                  Indoor Environmental Quality (TSV + IAQ)
                </h3>
                <div className="mt-4 grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
                  <div className="rounded-lg bg-slate-50 p-3">
                    <p className="text-xs text-slate-400">Global IEQ Index</p>
                    <p className="text-2xl font-bold" style={{ color: ieq.global_ieq >= 80 ? "#4CAF50" : ieq.global_ieq >= 60 ? "#FF9800" : "#F44336" }}>
                      {ieq.global_ieq}<span className="text-sm text-slate-400">/100</span>
                    </p>
                  </div>
                  <div className="rounded-lg bg-slate-50 p-3">
                    <p className="text-xs text-slate-400">
                      {ieq.thermal_source === "tsv" ? "TSV (occupant)" : "sPMVopt (fallback)"}
                    </p>
                    <p className="text-2xl font-bold text-slate-700">
                      {ieq.thermal_value > 0 ? "+" : ""}{ieq.thermal_value}
                    </p>
                    <p className="text-[10px] text-slate-400">
                      {ieq.thermal_compliance ? "Within comfort band ✓" : "Outside comfort band"} · Score {ieq.thermal_score}/100
                    </p>
                  </div>
                  <div className="rounded-lg bg-slate-50 p-3">
                    <p className="text-xs text-slate-400">IAQ Score (CO₂+PM2.5+TVOC)</p>
                    <p className="text-2xl font-bold text-slate-700">{ieq.iaq_score}<span className="text-sm text-slate-400">/100</span></p>
                    <p className="text-[10px] capitalize text-slate-400">CO₂: {ieq.co2_level} · PM2.5: {ieq.pm25_level}</p>
                  </div>
                  <div className="rounded-lg bg-slate-50 p-3">
                    <p className="text-xs text-slate-400">Acoustic / Visual</p>
                    <p className="text-2xl font-bold text-slate-700">{ieq.acoustic_score}<span className="text-sm text-slate-400">/100</span></p>
                    <p className="text-[10px] capitalize text-slate-400">Noise: {ieq.noise_level} · Light: {ieq.illuminance_level}</p>
                  </div>
                </div>
                {ieq.thermal_source === "spmvopt" && ieq.icl_estimated != null && (
                  <p className="mt-2 text-xs text-slate-400">
                    sPMVopt fallback used (Morresi et al. 2026) — estimated clothing insulation: {ieq.icl_estimated} clo
                  </p>
                )}
              </div>
            )}

            {/* Daily report card */}
            {history?.history && devices.length > 0 && (() => {
              const hist = history.history[devices[0].deviceUUID] || [];
              const today = new Date().toDateString();
              const todayPoints = hist.filter((p) => new Date(p.timestamp).toDateString() === today);
              const scores = todayPoints.map((p) => p.score);
              const avgScore = scores.length > 0 ? scores.reduce((a, b) => a + b, 0) / scores.length : 0;
              const goodHours = scores.filter((s) => s >= 80).length;
              const pctGood = scores.length > 0 ? (goodHours / scores.length) * 100 : 0;
              const co2Vals = todayPoints.map((p) => extractSensor(p, "co2")).filter((v): v is number => v != null);
              const peakCo2 = co2Vals.length > 0 ? Math.max(...co2Vals) : 0;
              const peakCo2Point = todayPoints.find((p) => extractSensor(p, "co2") === peakCo2);
              const pm25Vals = todayPoints.map((p) => extractSensor(p, "pm25")).filter((v): v is number => v != null);
              const peakPm25 = pm25Vals.length > 0 ? Math.max(...pm25Vals) : 0;

              return (
                <div className="rounded-xl border border-slate-200 bg-gradient-to-br from-white to-slate-50 p-6 shadow-sm">
                  <h3 className="flex items-center gap-2 text-slate-700">
                    <Sparkles className="h-5 w-5 text-amber-400" />
                    Today&apos;s Air Quality Report
                  </h3>
                  <div className="mt-4 grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
                    <div className="rounded-lg bg-white p-3 shadow-sm">
                      <p className="text-xs text-slate-400">Avg Awair Score</p>
                      <p className="text-2xl font-bold" style={{ color: scoreColor(avgScore) }}>
                        {avgScore.toFixed(0)}
                      </p>
                    </div>
                    <div className="rounded-lg bg-white p-3 shadow-sm">
                      <p className="text-xs text-slate-400">% Time Good (80+)</p>
                      <p className="text-2xl font-bold text-emerald-500">{pctGood.toFixed(0)}%</p>
                    </div>
                    <div className="rounded-lg bg-white p-3 shadow-sm">
                      <p className="text-xs text-slate-400">Peak CO₂</p>
                      <p className="text-2xl font-bold text-slate-700">{peakCo2.toFixed(0)} <span className="text-sm text-slate-400">ppm</span></p>
                      {peakCo2Point && (
                        <p className="text-[10px] text-slate-400">
                          at {new Date(peakCo2Point.timestamp).toLocaleTimeString("en-US", { hour: "2-digit", minute: "2-digit" })}
                        </p>
                      )}
                    </div>
                    <div className="rounded-lg bg-white p-3 shadow-sm">
                      <p className="text-xs text-slate-400">Peak PM2.5</p>
                      <p className="text-2xl font-bold text-slate-700">{peakPm25.toFixed(1)} <span className="text-sm text-slate-400">µg/m³</span></p>
                    </div>
                  </div>
                  <p className="mt-3 text-xs text-slate-400">
                    Based on {todayPoints.length} readings today
                  </p>
                </div>
              );
            })()}

            {/* Score history sparkline */}
            {history?.history && devices.length > 0 && (() => {
              const hist = history.history[devices[0].deviceUUID] || [];
              const sparkData = hist.slice(-96).map((p) => ({
                time: new Date(p.timestamp).toLocaleTimeString("en-US", { hour: "2-digit" }),
                score: p.score,
              }));
              if (sparkData.length === 0) return null;
              return (
                <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
                  <h3 className="mb-2 text-sm font-medium text-slate-600">Score History (Last 24h)</h3>
                  <ResponsiveContainer width="100%" height={60}>
                    <LineChart data={sparkData}>
                      <Line type="monotone" dataKey="score" stroke="#4CAF50" strokeWidth={2} dot={false} />
                      <XAxis dataKey="time" hide />
                      <YAxis domain={[60, 100]} hide />
                      <Tooltip
                        contentStyle={{ borderRadius: "8px", border: "1px solid #e2e8f0", fontSize: "12px" }}
                        formatter={(v) => [`${Number(v).toFixed(0)}`, "Score"]}
                        labelStyle={{ fontSize: "11px" }}
                      />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              );
            })()}

            {/* Indoor vs Outdoor overlay */}
            {weather && latest && (() => {
              const indoorTemp = extractSensor(latest, "temp");
              const indoorHumid = extractSensor(latest, "humid");
              if (indoorTemp == null || indoorHumid == null) return null;
              const outTemp = weather.current.temperature;
              const outHumid = weather.current.humidity;
              const tempDelta = (indoorTemp - outTemp).toFixed(1);
              const humidDelta = (indoorHumid - outHumid).toFixed(0);
              return (
                <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
                  <h3 className="flex items-center gap-2 text-slate-700">
                    <TrendingUp className="h-5 w-5 text-[var(--c-comfort)]" />
                    Indoor vs Outdoor
                  </h3>
                  <div className="mt-4 grid gap-4 sm:grid-cols-2">
                    {/* Temperature card */}
                    <div className="rounded-lg border border-slate-100 bg-slate-50 p-4">
                      <p className="text-xs font-semibold uppercase tracking-widest text-slate-400">Temperature</p>
                      <div className="mt-3 flex items-end justify-between">
                        <div>
                          <p className="text-xs text-slate-400">Indoor</p>
                          <p className="text-2xl font-bold text-slate-800">{indoorTemp.toFixed(1)}°C</p>
                        </div>
                        <div className="text-right">
                          <p className="text-xs text-slate-400">Outdoor</p>
                          <p className="text-2xl font-bold text-slate-600">{outTemp.toFixed(1)}°C</p>
                        </div>
                      </div>
                      <div className="mt-2 flex items-center gap-1.5 text-xs">
                        <span className={`font-semibold ${Number(tempDelta) > 0 ? "text-[var(--c-alert)]" : "text-[var(--c-comfort)]"}`}>
                          {Number(tempDelta) > 0 ? "↑" : "↓"} {Math.abs(Number(tempDelta))}°C
                        </span>
                        <span className="text-slate-400">{Number(tempDelta) > 0 ? "warmer inside" : "cooler inside"}</span>
                      </div>
                    </div>
                    {/* Humidity card */}
                    <div className="rounded-lg border border-slate-100 bg-slate-50 p-4">
                      <p className="text-xs font-semibold uppercase tracking-widest text-slate-400">Humidity</p>
                      <div className="mt-3 flex items-end justify-between">
                        <div>
                          <p className="text-xs text-slate-400">Indoor</p>
                          <p className="text-2xl font-bold text-slate-800">{indoorHumid.toFixed(0)}%</p>
                        </div>
                        <div className="text-right">
                          <p className="text-xs text-slate-400">Outdoor</p>
                          <p className="text-2xl font-bold text-slate-600">{outHumid.toFixed(0)}%</p>
                        </div>
                      </div>
                      <div className="mt-2 flex items-center gap-1.5 text-xs">
                        <span className={`font-semibold ${Number(humidDelta) > 0 ? "text-[var(--c-alert)]" : "text-[var(--c-comfort)]"}`}>
                          {Number(humidDelta) > 0 ? "↑" : "↓"} {Math.abs(Number(humidDelta))}%
                        </span>
                        <span className="text-slate-400">{Number(humidDelta) > 0 ? "more humid inside" : "drier inside"}</span>
                      </div>
                    </div>
                  </div>
                  <div className="mt-3 flex gap-4 text-xs">
                    <span className="flex items-center gap-1.5">
                      <span className="h-3 w-3 rounded-full" style={{ background: COLORS.indoor }} />
                      Indoor (Awair)
                    </span>
                    <span className="flex items-center gap-1.5">
                      <span className="h-3 w-3 rounded-full" style={{ background: COLORS.outdoor }} />
                      Outdoor (Open-Meteo)
                    </span>
                  </div>
                </div>
              );
            })()}

            {/* Live prediction */}
            <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
              <div className="flex items-center justify-between">
                <h3 className="flex items-center gap-2 text-slate-700">
                  <Brain className="h-5 w-5 text-[var(--c-comfort)]" />
                  Live Thermal Comfort Prediction
                </h3>
                <button
                  onClick={handlePredictLive}
                  disabled={predLoading || !latest}
                  className="btn flex items-center gap-2 rounded-lg bg-[var(--c-comfort)] px-4 py-2 text-sm font-medium text-white transition-colors hover:bg-blue-600 disabled:opacity-50"
                >
                  {predLoading ? (
                    <><Loader2 className="h-4 w-4 animate-spin" /> Predicting...</>
                  ) : (
                    <><Brain className="h-4 w-4" /> Predict from live data</>
                  )}
                </button>
              </div>
              <div className="mt-2 flex flex-wrap items-center gap-x-4 gap-y-1 text-sm text-slate-500">
                <p>Uses current indoor Awair sensors and outdoor temperature from the weather API.</p>
                <a
                  href="https://digibuild-demo.eu/livebetter/"
                  target="_blank"
                  rel="noreferrer"
                  className="font-medium text-[var(--c-comfort)] hover:underline"
                >
                  Record your real-time sensation →
                </a>
              </div>

              {predError && (
                <div className="mt-4 flex items-center gap-3 rounded-lg border border-red-200 bg-red-50 p-3 text-red-700">
                  <AlertCircle className="h-4 w-4 shrink-0" />
                  <span className="text-sm">{predError}</span>
                </div>
              )}

              {predResult && (
                <div className="mt-4">
                  <div className="mb-4 flex items-center gap-4">
                    <div
                      className="flex h-16 w-16 items-center justify-center rounded-2xl text-white"
                      style={{ background: VOTE_COLORS[predResult.predicted_vote] || "#9E9E9E" }}
                    >
                      <p className="text-2xl font-bold">{predResult.predicted_vote}</p>
                    </div>
                    <div>
                      <p className="text-xl font-bold text-slate-800">{predResult.vote_label}</p>
                      <p className="text-xs text-slate-400">Model: {predResult.model}</p>
                    </div>
                  </div>
                  <div className="space-y-2">
                    {fixedProbabilityRows(predResult.probabilities).map(({ vote, label, probability, rank }) => {
                      const isTopClass = rank === 1;
                      return (
                        <div
                          key={label}
                          className={`flex items-center gap-3 rounded-lg px-2 py-1 ${
                            isTopClass ? "bg-slate-50 ring-1 ring-slate-200" : ""
                          }`}
                        >
                          <span className="w-20 text-sm text-slate-600">{label}</span>
                          <span className={`w-8 text-xs ${isTopClass ? "font-bold text-slate-700" : "text-slate-400"}`}>
                            #{rank}
                          </span>
                          <div className="flex-1 overflow-hidden rounded-full bg-slate-100">
                            <div
                              className="h-5 rounded-full transition-all"
                              style={{
                                width: `${probability * 100}%`,
                                background: VOTE_COLORS[vote] || "#9E9E9E",
                              }}
                            />
                          </div>
                          <span className={`w-12 text-right text-sm ${isTopClass ? "font-bold text-slate-800" : "font-medium text-slate-700"}`}>
                            {(probability * 100).toFixed(1)}%
                          </span>
                        </div>
                      );
                    })}
                  </div>
                </div>
              )}
            </div>

            {/* 7-day history chart */}
            {history?.history?.[device.deviceUUID] && history.history[device.deviceUUID].length > 0 && (
              <div>
                <h3 className="mb-3 flex items-center gap-2 text-slate-700">
                  <TrendingUp className="h-5 w-5 text-[var(--c-comfort)]" />
                  7-Day Historical Data
                </h3>
                <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
                  <div className="mb-3 flex flex-wrap gap-2">
                    {SENSOR_CONFIG.map((s) => (
                      <button
                        key={s.comp}
                        onClick={() => setForecastSensor(s.comp)}
                        className={`rounded-lg px-3 py-1 text-xs transition-colors ${
                          forecastSensor === s.comp
                            ? "bg-[var(--c-comfort)] text-white"
                            : "bg-slate-100 text-slate-600 hover:bg-slate-200"
                        }`}
                      >
                        {s.label}
                      </button>
                    ))}
                  </div>
                  <ResponsiveContainer width="100%" height={280}>
                    <LineChart
                      data={history.history[device.deviceUUID].slice().reverse().map((p) => ({
                        time: new Date(p.timestamp).toLocaleString("en-US", {
                          month: "short", day: "numeric", hour: "2-digit",
                        }),
                        value: extractSensor(p, forecastSensor),
                      }))}
                      margin={{ top: 5, right: 20, bottom: 5, left: 0 }}
                    >
                      <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                      <XAxis dataKey="time" tick={{ fontSize: 10 }} interval={Math.floor(history.history[device.deviceUUID].length / 8)} />
                      <YAxis tick={{ fontSize: 11 }} />
                      <Tooltip
                        formatter={(v) => Number(v).toFixed(1)}
                        contentStyle={{ borderRadius: "8px", border: "1px solid #e2e8f0" }}
                      />
                      <Line
                        type="monotone"
                        dataKey="value"
                        stroke={SENSOR_CONFIG.find((s) => s.comp === forecastSensor)?.color || COLORS.indoor}
                        strokeWidth={1.5}
                        dot={false}
                        connectNulls
                      />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </div>
            )}

            {/* Tomorrow's forecast */}
            {forecast.length > 0 && (
              <div>
                <h3 className="mb-3 flex items-center gap-2 text-slate-700">
                  <TrendingUp className="h-5 w-5 text-[var(--c-comfort)]" />
                  Tomorrow&apos;s Air Quality Forecast
                </h3>
                <div className="mb-3 flex flex-wrap gap-2">
                  {SENSOR_CONFIG.map((s) => (
                    <button
                      key={s.comp}
                      onClick={() => setForecastSensor(s.comp)}
                      className={`rounded-lg px-3 py-1 text-xs transition-colors ${
                        forecastSensor === s.comp
                          ? "bg-[var(--c-comfort)] text-white"
                          : "bg-slate-100 text-slate-600 hover:bg-slate-200"
                      }`}
                    >
                      {s.label}
                    </button>
                  ))}
                </div>
                <ForecastChart forecast={forecast} sensorKey={forecastSensor} />
              </div>
            )}

            {/* Batch thermal comfort prediction for tomorrow */}
            {forecast.length > 0 && (
              <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
                <div className="flex items-center justify-between">
                  <h3 className="flex items-center gap-2 text-slate-700">
                    <Brain className="h-5 w-5 text-[var(--c-comfort)]" />
                    Tomorrow&apos;s Thermal Comfort Prediction (24h)
                  </h3>
                  <button
                    onClick={handleBatchPredict}
                    disabled={batchPredLoading}
                    className="btn flex items-center gap-2 rounded-lg bg-[var(--c-comfort)] px-4 py-2 text-sm font-medium text-white transition-colors hover:bg-blue-600 disabled:opacity-50"
                  >
                    {batchPredLoading ? (
                      <><Loader2 className="h-4 w-4 animate-spin" /> Predicting 24h...</>
                    ) : (
                      <><Brain className="h-4 w-4" /> Run 24h prediction</>
                    )}
                  </button>
                </div>
                <p className="mt-2 text-sm text-slate-500">
                  Batch-predicts thermal comfort for each hour of tomorrow using Awair forecast + weather API outdoor temps.
                </p>

                {batchError && (
                  <div className="mt-4 flex items-center gap-3 rounded-lg border border-red-200 bg-red-50 p-3 text-red-700">
                    <AlertCircle className="h-4 w-4 shrink-0" />
                    <span className="text-sm">{batchError}</span>
                  </div>
                )}

                {batchPredictions.length > 0 && (
                  <div className="mt-4">
                    <PredictionTimeline predictions={batchPredictions} />
                  </div>
                )}

                {!batchPredLoading && batchPredictions.length === 0 && !batchError && (
                  <div className="mt-4 flex flex-col items-center justify-center rounded-lg border-2 border-dashed border-slate-200 p-8 text-center">
                    <Brain className="h-10 w-10 text-slate-300" />
                    <p className="mt-3 text-sm text-slate-400">
                      The 24h prediction runs automatically once sensor history and weather data are loaded.
                    </p>
                  </div>
                )}
              </div>
            )}
          </div>
        );
      })}
    </div>
  );
}
