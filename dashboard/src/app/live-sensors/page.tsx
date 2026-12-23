"use client";

import { useState, useEffect, useCallback, useMemo } from "react";
import {
  Thermometer, Droplets, Wind, Volume2, Gauge, Activity, CloudSun,
  RefreshCw, MapPin, AlertCircle, Radio, Leaf, Sun, LogIn,
} from "lucide-react";
import Link from "next/link";
import {
  LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip,
  ResponsiveContainer,
} from "recharts";
import { formatNumber } from "@/lib/data";
import { COLORS } from "@/lib/colors";
import { BCTabs } from "@/components/bc-tabs";
import { Bc4HistoryExplorer } from "@/components/sensors/bc4-history-explorer";
import { useStudyMe } from "@/lib/use-study";
import { formatCET } from "@/lib/tz";

interface SensorRow {
  site: string;
  ts_utc: number;
  source: string;
  temperature_c: number | null;
  humidity_pct: number | null;
  co2_ppm: number | null;
  tvoc_ppb: number | null;
  pm25_ugm3: number | null;
  pm10_ugm3: number | null;
  noise_db: number | null;
  pressure_hpa: number | null;
  score: number | null;
  outdoor_temp_c: number | null;
  outdoor_humidity_pct: number | null;
  outdoor_weather_code: number | null;
}

interface SiteData {
  latest: SensorRow | null;
  history: SensorRow[];
  stale?: boolean;
  estimated?: boolean;
  estimates?: Record<string, number>;
}

interface DeviceMeta {
  label: string | null;
  room: string | null;
  apartment: string | null;
  occupants: { username: string; display_name: string; participant_no: number | null }[];
}

// Snapshot keys are site ids: "bc4" for the Awair apartment and
// "bc1/<device>" for each Netatmo Home Coach device.
type SitesResponse = Record<string, SiteData | string | number | Record<string, DeviceMeta> | undefined> & {
  exported_at?: number;
  devices?: Record<string, DeviceMeta>;
  error?: string;
};

const SITES = {
  bc1: {
    name: "BC1 — HelloParks PT3",
    place: "Páty, Hungary",
    device: "Netatmo Home Coach",
    source: "netatmo",
  },
  bc4: {
    name: "BC4 — Residential Apartment",
    place: "Valencia, Spain",
    device: "Awair Element",
    source: "awair",
  },
} as const;

type SiteKey = keyof typeof SITES;

function siteMeta(site: string) {
  const base = (site.includes("/") ? site.split("/", 1)[0] : site) as SiteKey;
  const meta = SITES[base] ?? SITES.bc4;
  if (!site.includes("/")) return meta;
  const device = site.slice(site.indexOf("/") + 1);
  return { ...meta, name: `BC1 — ${device}`, device: "Netatmo Home Coach" };
}

const METRICS = [
  { key: "temperature_c", label: "Indoor Temperature", icon: Thermometer, unit: "°C", color: COLORS.indoor },
  { key: "humidity_pct", label: "Indoor Humidity", icon: Droplets, unit: "%", color: COLORS.comfort },
  { key: "co2_ppm", label: "CO₂", icon: Wind, unit: "ppm", color: COLORS.balanced },
  { key: "noise_db", label: "Noise", icon: Volume2, unit: "dB", color: COLORS.savings },
  { key: "tvoc_ppb", label: "TVOC", icon: Leaf, unit: "ppb", color: COLORS.warn },
  { key: "pm25_ugm3", label: "PM2.5", icon: Activity, unit: "µg/m³", color: COLORS.alert },
  { key: "pressure_hpa", label: "Pressure", icon: Gauge, unit: "hPa", color: COLORS.neutral },
] as const;

type MetricKey = (typeof METRICS)[number]["key"];

function MetricCard({
  icon: Icon, label, value, unit, color, estimated,
}: {
  icon: typeof Thermometer; label: string; value: number | null | undefined;
  unit: string; color: string; estimated?: boolean;
}) {
  const hasValue = value !== undefined && value !== null;
  return (
    <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
      <div className="flex items-center gap-2 text-slate-500">
        <Icon className="h-5 w-5" style={{ color }} />
        <span className="text-sm">{label}</span>
        {estimated && (
          <span className="ml-auto rounded-full bg-amber-100 px-1.5 py-0.5 text-[10px] font-medium text-amber-700">
            estimated
          </span>
        )}
      </div>
      <p className="metric-value mt-2 text-slate-800">
        {hasValue ? formatNumber(value!) : "—"}
      </p>
      <p className="text-xs text-slate-400">{unit}</p>
    </div>
  );
}

function occupantLabel(o: DeviceMeta["occupants"][number]): string {
  return o.participant_no ? `P${String(o.participant_no).padStart(2, "0")}` : o.username;
}

function deviceOptionLabel(site: string, meta?: DeviceMeta): string {
  const base = meta?.label || siteMeta(site).name;
  const occ = meta?.occupants?.map(occupantLabel).join(", ");
  return occ ? `${base} — ${occ}` : base;
}

function SitePanel({ site, data, deviceInfo }: { site: string; data: SiteData; deviceInfo?: DeviceMeta }) {
  const [metric, setMetric] = useState<MetricKey>("temperature_c");
  const meta = siteMeta(site);
  const latest = data.latest;
  const cfg = METRICS.find((m) => m.key === metric)!;

  const chartData = data.history.map((r) => ({
    t: new Date(r.ts_utc * 1000).toLocaleTimeString("en-US", {
      hour: "2-digit", minute: "2-digit",
    }),
    v: r[metric],
    outdoor: metric === "temperature_c" ? r.outdoor_temp_c : undefined,
  }));

  const lastSeen = latest?.ts_utc ? formatCET(latest.ts_utc) : "—";

  if (!latest) {
    return (
      <div className="flex flex-col items-center justify-center rounded-xl border-2 border-dashed border-slate-200 p-16 text-center">
        <Radio className="h-16 w-16 text-slate-300" />
        <h3 className="mt-4 text-slate-500">No readings collected yet</h3>
        <p className="mt-2 max-w-md text-sm text-slate-400">
          The collector records this site's sensor every 5 minutes. Data will
          appear here as soon as the first sample arrives.
        </p>
      </div>
    );
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center gap-x-6 gap-y-1 text-sm text-slate-500">
        <span className="flex items-center gap-1.5">
          <MapPin className="h-4 w-4" /> {meta.place}
        </span>
        <span>{meta.device}</span>
        {deviceInfo?.room && (
          <span>
            {deviceInfo.apartment ? `${deviceInfo.apartment} · ` : ""}{deviceInfo.room}
            {deviceInfo.occupants.length > 0 &&
              ` — ${deviceInfo.occupants.map(occupantLabel).join(", ")}`}
          </span>
        )}
        <span className="text-xs text-slate-400">Last reading: {lastSeen}</span>
        {data.stale && (
          <span className="flex items-center gap-1 rounded-full bg-amber-100 px-2 py-0.5 text-xs font-medium text-amber-700">
            <AlertCircle className="h-3 w-3" /> Stale data
          </span>
        )}
        {latest.score !== null && (
          <span className="rounded-full bg-green-100 px-2 py-0.5 text-xs font-medium text-green-700">
            Score {latest.score}
          </span>
        )}
      </div>

      {data.stale && (
        <div className="flex items-center gap-3 rounded-xl border border-amber-200 bg-amber-50 p-3 text-sm text-amber-700">
          <AlertCircle className="h-4 w-4 shrink-0" />
          <p>
            No new readings for over 30 minutes — showing the last known values.
            {data.estimated &&
              " Cards marked “estimated” show this sensor's typical median for the current hour instead."}
          </p>
        </div>
      )}

      <div className="grid grid-cols-2 gap-4 sm:grid-cols-3 lg:grid-cols-4 xl:grid-cols-7">
        {METRICS.map((m) => {
          const estVal = data.estimated ? data.estimates?.[m.key] : undefined;
          return (
            <MetricCard
              key={m.key}
              icon={m.icon}
              label={m.label}
              value={estVal !== undefined ? estVal : latest[m.key]}
              unit={m.unit}
              color={m.color}
              estimated={estVal !== undefined}
            />
          );
        })}
      </div>

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
          <div className="flex items-center gap-2 text-slate-500">
            <CloudSun className="h-5 w-5" style={{ color: COLORS.outdoor }} />
            <span className="text-sm">Outdoor Temperature</span>
          </div>
          <p className="metric-value mt-2 text-slate-800">
            {latest.outdoor_temp_c !== null ? formatNumber(latest.outdoor_temp_c) : "—"}
          </p>
          <p className="text-xs text-slate-400">°C — Open-Meteo</p>
        </div>
        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
          <div className="flex items-center gap-2 text-slate-500">
            <Droplets className="h-5 w-5" style={{ color: COLORS.outdoor }} />
            <span className="text-sm">Outdoor Humidity</span>
          </div>
          <p className="metric-value mt-2 text-slate-800">
            {latest.outdoor_humidity_pct !== null
              ? formatNumber(latest.outdoor_humidity_pct)
              : "—"}
          </p>
          <p className="text-xs text-slate-400">% — Open-Meteo</p>
        </div>
        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
          <div className="flex items-center gap-2 text-slate-500">
            <Sun className="h-5 w-5" style={{ color: COLORS.warn }} />
            <span className="text-sm">Sampling</span>
          </div>
          <p className="metric-value mt-2 text-slate-800">5 min</p>
          <p className="text-xs text-slate-400">{data.history.length} points / 24 h</p>
        </div>
      </div>

      <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
          <h3 className="text-slate-700">Last 24 hours — {cfg.label}</h3>
          <div className="flex flex-wrap gap-1.5">
            {METRICS.filter((m) =>
              data.history.some((r) => r[m.key] !== null)
            ).map((m) => (
              <button
                key={m.key}
                onClick={() => setMetric(m.key)}
                className={`rounded-full px-3 py-1 text-xs transition-colors ${
                  metric === m.key
                    ? "bg-slate-800 text-white"
                    : "bg-slate-100 text-slate-600 hover:bg-slate-200"
                }`}
              >
                {m.label}
              </button>
            ))}
          </div>
        </div>
        <div className="h-64">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={chartData}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
              <XAxis dataKey="t" tick={{ fontSize: 11 }} interval="preserveStartEnd" minTickGap={40} />
              <YAxis tick={{ fontSize: 11 }} domain={["auto", "auto"]} />
              <Tooltip />
              <Line
                type="monotone" dataKey="v" stroke={cfg.color}
                dot={false} strokeWidth={2} name={`Indoor ${cfg.label}`}
                connectNulls
              />
              {metric === "temperature_c" && (
                <Line
                  type="monotone" dataKey="outdoor" stroke={COLORS.outdoor}
                  dot={false} strokeWidth={1.5} strokeDasharray="5 5"
                  name="Outdoor"
                  connectNulls
                />
              )}
            </LineChart>
          </ResponsiveContainer>
        </div>
      </div>
    </div>
  );
}

export default function LiveSensorsPage() {
  const { me, checked: meChecked } = useStudyMe();
  const [tab, setTab] = useState<SiteKey>("bc4");
  const [device, setDevice] = useState<string | null>(null);
  const [bc4Device, setBc4Device] = useState<string | null>(null);
  const [data, setData] = useState<SitesResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [lastFetch, setLastFetch] = useState<Date | null>(null);
  const [unauthorized, setUnauthorized] = useState(false);

  // Default to the business case the account belongs to.
  useEffect(() => {
    if (me?.bc === "BC1") setTab("bc1");
    else if (me?.bc === "BC4") setTab("bc4");
  }, [me]);

  const fetchData = useCallback(async () => {
    try {
      const res = await fetch("/api/live-sensors");
      if (res.status === 401 || res.status === 403) {
        setUnauthorized(true);
        setData(null);
        return;
      }
      setUnauthorized(false);
      const json = await res.json();
      setData(json);
      setLastFetch(new Date());
    } catch {
      setData({ bc1: { latest: null, history: [] }, bc4: { latest: null, history: [] }, error: "fetch failed" });
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    fetchData();
    const id = setInterval(fetchData, 60_000);
    return () => clearInterval(id);
  }, [fetchData]);

  const bc1Sites = useMemo(() => {
    if (!data) return [] as string[];
    return Object.keys(data)
      .filter((k) => k === "bc1" || k.startsWith("bc1/"))
      .sort((a, b) => a.localeCompare(b, undefined, { sensitivity: "base" }));
  }, [data]);

  const bc4Sites = useMemo(() => {
    if (!data) return [] as string[];
    return Object.keys(data)
      .filter((k) => k === "bc4" || k.startsWith("bc4/"))
      .sort((a, b) => a.localeCompare(b, undefined, { sensitivity: "base" }));
  }, [data]);

  const hasBc4 = bc4Sites.length > 0;
  const showTabs = bc1Sites.length > 0 && hasBc4;

  const activeSite = useMemo(() => {
    if (tab === "bc4") {
      if (bc4Device && bc4Sites.includes(bc4Device)) return bc4Device;
      return bc4Sites[0] ?? "bc4";
    }
    if (device && bc1Sites.includes(device)) return device;
    return bc1Sites[0] ?? "bc1";
  }, [tab, device, bc4Device, bc1Sites, bc4Sites]);

  const deviceMeta = data?.devices?.[activeSite];

  const siteData = (data?.[activeSite] ?? { latest: null, history: [] }) as SiteData;

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-slate-800">Live Sensors</h1>
          <p className="mt-1 text-slate-500">
            Real-time environmental readings for both business cases,
            sampled every 5 minutes and stored in the sensor database.
          </p>
        </div>
        <div className="flex items-center gap-3">
          {lastFetch && (
            <span className="text-xs text-slate-400">
              Updated {lastFetch.toLocaleTimeString("en-US", { hour: "2-digit", minute: "2-digit" })}
            </span>
          )}
          <button
            onClick={fetchData}
            disabled={loading}
            className="btn flex items-center gap-2 rounded-lg border border-slate-200 bg-white px-4 py-2 text-slate-600 transition-colors hover:border-[var(--c-comfort)] hover:text-[var(--c-comfort)] disabled:opacity-50"
          >
            <RefreshCw className={`h-4 w-4 ${loading ? "animate-spin" : ""}`} />
            Refresh
          </button>
        </div>
      </div>

      {unauthorized && meChecked ? (
        <div className="mx-auto max-w-md rounded-2xl border border-slate-200 bg-white p-8 text-center shadow-sm">
          <LogIn className="mx-auto h-8 w-8 text-[var(--c-comfort)]" />
          <h2 className="mt-3 text-lg font-bold text-slate-800">Sign in required</h2>
          <p className="mt-2 text-sm text-slate-500">
            Sensor data is only visible to study accounts. Sign in with your
            participant access code to see the devices available to you.
          </p>
          <Link
            href="/"
            className="mt-4 inline-block rounded-lg bg-[var(--c-comfort)] px-4 py-2 text-sm font-semibold text-white hover:opacity-90"
          >
            Go to sign in
          </Link>
        </div>
      ) : showTabs ? (
        <BCTabs value={tab} onChange={setTab} />
      ) : (
        <div className="inline-flex rounded-lg border border-slate-200 bg-slate-50 px-3 py-1.5 text-sm font-medium text-slate-600">
          {tab === "bc1" ? "BC1 — Hungary" : "BC4 — Spain"}
        </div>
      )}

      {tab === "bc1" && bc1Sites.length > 1 && (
        <div className="flex items-center gap-3">
          <label htmlFor="bc1-device" className="text-sm font-medium text-slate-600">
            Netatmo device
          </label>
          <select
            id="bc1-device"
            value={activeSite}
            onChange={(e) => setDevice(e.target.value)}
            className="rounded-lg border border-slate-200 bg-white px-3 py-2 text-sm text-slate-700 shadow-sm focus:border-[var(--c-comfort)] focus:outline-none"
          >
            {bc1Sites.map((k) => (
              <option key={k} value={k}>
                {k === "bc1" ? "BC1 (all devices)" : deviceOptionLabel(k, data?.devices?.[k])}
              </option>
            ))}
          </select>
          <span className="text-xs text-slate-400">{bc1Sites.length} devices</span>
        </div>
      )}

      {tab === "bc4" && bc4Sites.length > 1 && (
        <div className="flex items-center gap-3">
          <label htmlFor="bc4-device" className="text-sm font-medium text-slate-600">
            Awair device
          </label>
          <select
            id="bc4-device"
            value={activeSite}
            onChange={(e) => setBc4Device(e.target.value)}
            className="rounded-lg border border-slate-200 bg-white px-3 py-2 text-sm text-slate-700 shadow-sm focus:border-[var(--c-comfort)] focus:outline-none"
          >
            {bc4Sites.map((k) => (
              <option key={k} value={k}>
                {deviceOptionLabel(k, data?.devices?.[k])}
              </option>
            ))}
          </select>
          <span className="text-xs text-slate-400">{bc4Sites.length} devices</span>
        </div>
      )}

      {data?.error && (
        <div className="flex items-center gap-3 rounded-xl border border-amber-200 bg-amber-50 p-4 text-amber-700">
          <AlertCircle className="h-5 w-5 shrink-0" />
          <p className="text-sm font-medium">{data.error}</p>
        </div>
      )}

      {loading && !data ? (
        <div className="flex items-center justify-center p-16 text-slate-400">
          <RefreshCw className="h-6 w-6 animate-spin" />
        </div>
      ) : (
        data && <SitePanel site={activeSite} data={siteData} deviceInfo={deviceMeta} />
      )}

      {/* Historical dataset — deep BC4 explorer / BC1 note */}
      {!unauthorized && data && tab === "bc4" && hasBc4 && (
        <div className="pt-4">
          <h2 className="mb-1 text-lg font-semibold text-slate-700">Historical dataset</h2>
          <p className="mb-4 text-sm text-slate-500">
            Long-term BC4 sensor records with thermal-comfort vote overlays.
          </p>
          <Bc4HistoryExplorer me={me} />
        </div>
      )}
      {!unauthorized && data && tab === "bc1" && (
        <div className="rounded-xl border border-slate-200 bg-white p-6 text-sm text-slate-500 shadow-sm">
          <h2 className="mb-1 font-semibold text-slate-700">Historical dataset</h2>
          <p>
            BC1 history accumulates through the collector — the chart above shows
            the last 24 hours per device. Longer ranges will be available as the
            campaign progresses.
          </p>
        </div>
      )}
    </div>
  );
}
