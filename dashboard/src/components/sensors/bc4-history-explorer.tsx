"use client";

import { useState, useMemo, useEffect } from "react";
import {
  LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip,
  ResponsiveContainer, BarChart, Bar, Cell, Brush,
} from "recharts";
import { Thermometer, Droplets, Wind, Volume2, Sun, Activity } from "lucide-react";
import { loadCsv, formatNumber } from "@/lib/data";
import { COLORS, VOTE_COLORS, VOTE_LABELS, APARTMENTS } from "@/lib/colors";
import type { StudyMe } from "@/lib/use-study";

interface SensorRow {
  timestamp: string;
  apartment: string;
  room: string;
  sensor_type: string;
  temp_c: number | null;
  rh_pct: number | null;
  co2_ppm: number | null;
  tvoc_ppb: number | null;
  noise_db: number | null;
  illuminance_lux: number | null;
  pm25_ugm3: number | null;
}

interface VoteRow {
  apartment: string;
  room: string;
  thermal: number;
  created_at: string;
}

const SENSOR_TABS = [
  { key: "temp_c", label: "Indoor Temperature", icon: Thermometer, unit: "°C", color: COLORS.indoor },
  { key: "rh_pct", label: "Indoor Humidity", icon: Droplets, unit: "%", color: COLORS.comfort },
  { key: "co2_ppm", label: "CO₂", icon: Wind, unit: "ppm", color: COLORS.balanced },
  { key: "noise_db", label: "Noise", icon: Volume2, unit: "dB", color: COLORS.savings },
  { key: "illuminance_lux", label: "Illuminance", icon: Sun, unit: "lux", color: COLORS.warn },
  { key: "pm25_ugm3", label: "PM2.5", icon: Activity, unit: "µg/m³", color: COLORS.alert },
];

const QUICK_WINDOWS = [
  { label: "All", hours: 0 },
  { label: "24h", hours: 24 },
  { label: "7d", hours: 168 },
  { label: "30d", hours: 720 },
  { label: "90d", hours: 2160 },
];

function toDatetimeLocal(ms: number): string {
  const d = new Date(ms);
  const pad = (n: number) => String(n).padStart(2, "0");
  return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}T${pad(d.getHours())}:${pad(d.getMinutes())}`;
}

function fromDatetimeLocal(s: string): number | null {
  if (!s) return null;
  const t = new Date(s).getTime();
  return isNaN(t) ? null : t;
}

function formatChartTime(value: number): string {
  return new Date(value).toLocaleString("en-US", { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" });
}

export function Bc4HistoryExplorer({ me }: { me: StudyMe | null }) {
  const [sensorData, setSensorData] = useState<SensorRow[]>([]);
  const [voteData, setVoteData] = useState<VoteRow[]>([]);
  const [loading, setLoading] = useState(true);
  const [apartment, setApartment] = useState<string>("all");
  const [room, setRoom] = useState<string>("all");

  // Occupants are locked to their own apartment; FM/admin see everything.
  const privileged = !!me && (me.roles.includes("admin") || me.roles.includes("facility_manager"));
  const lockedApartment = !privileged && me ? me.rooms[0]?.apartment ?? null : null;
  const effectiveApartment = lockedApartment ?? apartment;
  const [sensorTab, setSensorTab] = useState(SENSOR_TABS[0]);
  const [zoomHours, setZoomHours] = useState(0);
  const [customStart, setCustomStart] = useState("");
  const [customEnd, setCustomEnd] = useState("");
  const [dateError, setDateError] = useState("");
  const [appliedStart, setAppliedStart] = useState<number | null>(null);
  const [appliedEnd, setAppliedEnd] = useState<number | null>(null);
  const [brushSelection, setBrushSelection] = useState<{ startIndex: number; endIndex: number } | null>(null);

  useEffect(() => {
    Promise.all([
      loadCsv<SensorRow>("/api/bc4-history?type=sensors"),
      loadCsv<VoteRow>("/api/bc4-history?type=votes"),
    ]).then(([s, v]) => {
      setSensorData(s);
      setVoteData(v);
      setLoading(false);
    }).catch(() => setLoading(false));
  }, []);

  useEffect(() => {
    setBrushSelection(null);
  }, [sensorTab.key, apartment, room, appliedStart, appliedEnd, zoomHours]);

  const rooms = useMemo(() => {
    const base = effectiveApartment === "all"
      ? ["Bedroom", "Office", "Living Room", "Kitchen"]
      : (APARTMENTS.find((a) => a.code === effectiveApartment)?.rooms ?? []);
    if (!lockedApartment || !me) return base;
    const mine = new Set(me.rooms.map(r => r.name));
    return base.filter(r => mine.has(r));
  }, [effectiveApartment, lockedApartment, me]);

  const dateRange = useMemo(() => {
    if (sensorData.length === 0) return null;
    const dates = sensorData.map((r) => new Date(r.timestamp).getTime());
    return { min: Math.min(...dates), max: Math.max(...dates) };
  }, [sensorData]);

  // Full filtered rows — used for statistics. Never subsampled: min/max/mean
  // must reflect every raw row, not just the chart-rendering subset.
  const filteredFull = useMemo(() => {
    let data = sensorData;
    if (effectiveApartment !== "all") data = data.filter((r) => r.apartment === effectiveApartment);
    if (room !== "all") data = data.filter((r) => r.room === room);

    if (appliedStart !== null || appliedEnd !== null) {
      data = data.filter((r) => {
        const t = new Date(r.timestamp).getTime();
        if (appliedStart !== null && t < appliedStart) return false;
        if (appliedEnd !== null && t > appliedEnd) return false;
        return true;
      });
    }
    return data;
  }, [sensorData, effectiveApartment, room, appliedStart, appliedEnd]);

  // Chart-rendering subset only — uniform stride sampling to cap point count.
  const filteredSensor = useMemo(() => {
    const step = Math.max(1, Math.floor(filteredFull.length / 2000));
    return filteredFull.filter((_, i) => i % step === 0).slice(0, 2000);
  }, [filteredFull]);

  const chartData = useMemo(() => {
    return filteredSensor
      .filter((r) => r[sensorTab.key as keyof SensorRow] !== null && r[sensorTab.key as keyof SensorRow] !== undefined)
      .map((r) => {
        const d = new Date(r.timestamp);
        return {
          time: d.toLocaleString("en-US", { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" }),
          sortKey: d.getTime(),
          value: r[sensorTab.key as keyof SensorRow] as number,
        };
      })
      .sort((a, b) => a.sortKey - b.sortKey);
  }, [filteredSensor, sensorTab]);

  const brushRange = useMemo(() => {
    if (chartData.length === 0 || zoomHours === 0) return null;
    const maxTime = chartData[chartData.length - 1].sortKey;
    const cutoff = maxTime - zoomHours * 3600000;
    const startIdx = chartData.findIndex((d) => d.sortKey >= cutoff);
    return { start: Math.max(0, startIdx), end: chartData.length - 1 };
  }, [chartData, zoomHours]);

  const visibleTimeRange = useMemo(() => {
    if (chartData.length === 0) return null;
    const startIndex = brushSelection?.startIndex ?? brushRange?.start ?? 0;
    const endIndex = brushSelection?.endIndex ?? brushRange?.end ?? chartData.length - 1;
    return {
      start: chartData[startIndex]?.sortKey,
      end: chartData[endIndex]?.sortKey,
    };
  }, [brushRange, brushSelection, chartData]);

  const allVoteTimeline = useMemo(() => {
    return voteData
      .filter((v) => {
        if (effectiveApartment !== "all" && v.apartment !== effectiveApartment) return false;
        if (room !== "all" && v.room !== room) return false;
        return true;
      })
      .map((v) => {
        const date = new Date(v.created_at);
        return {
          time: date.toLocaleString("en-US", { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" }),
          sortKey: date.getTime(),
          vote: v.thermal,
        };
      })
      .sort((a, b) => a.sortKey - b.sortKey);
  }, [effectiveApartment, room, voteData]);

  const voteTimeline = useMemo(() => {
    if (!visibleTimeRange) return allVoteTimeline;
    return allVoteTimeline.filter((vote) => vote.sortKey >= visibleTimeRange.start && vote.sortKey <= visibleTimeRange.end);
  }, [allVoteTimeline, visibleTimeRange]);

  const voteDistribution = useMemo(() => {
    const dist: Record<number, number> = {};
    voteTimeline.forEach((v) => {
      dist[v.vote] = (dist[v.vote] || 0) + 1;
    });
    return Object.entries(dist)
      .map(([vote, count]) => ({ vote: parseInt(vote), count }))
      .sort((a, b) => a.vote - b.vote);
  }, [voteTimeline]);

  const stats = useMemo(() => {
    const values = filteredFull
      .map((r) => r[sensorTab.key as keyof SensorRow] as number)
      .filter((v) => v !== null && v !== undefined && !isNaN(v));
    if (values.length === 0) return null;
    return {
      mean: values.reduce((a, b) => a + b, 0) / values.length,
      min: Math.min(...values),
      max: Math.max(...values),
      count: values.length,
    };
  }, [filteredFull, sensorTab]);

  if (loading) {
    return (
      <div className="flex items-center justify-center py-20">
        <div className="h-8 w-8 animate-spin rounded-full border-4 border-slate-200 border-t-[var(--c-comfort)]" />
      </div>
    );
  }

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-slate-800">BC4 Sensor Explorer</h1>
        <p className="mt-1 text-slate-500">Environmental sensor data from 4 Valencia apartments. Quick buttons set the zoom window; date pickers filter the data.</p>
      </div>

      {/* Filters */}
      <div className="flex flex-wrap gap-4 rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
        <div>
          <label className="mb-1 block text-sm font-medium text-slate-600">Apartment</label>
          {lockedApartment ? (
            <div className="rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-sm text-slate-600">
              {lockedApartment}
            </div>
          ) : (
            <select
              value={apartment}
              onChange={(e) => { setApartment(e.target.value); setRoom("all"); }}
              className="rounded-lg border border-slate-200 px-3 py-2 text-sm focus:border-[var(--c-comfort)] focus:outline-none"
            >
              <option value="all">All Apartments</option>
              {APARTMENTS.map((a) => (
                <option key={a.code} value={a.code}>{a.code}</option>
              ))}
            </select>
          )}
        </div>
        <div>
          <label className="mb-1 block text-sm font-medium text-slate-600">Room</label>
          <select
            value={room}
            onChange={(e) => setRoom(e.target.value)}
            className="rounded-lg border border-slate-200 px-3 py-2 text-sm focus:border-[var(--c-comfort)] focus:outline-none"
          >
            <option value="all">All Rooms</option>
            {rooms.map((r) => (
              <option key={r} value={r}>{r}</option>
            ))}
          </select>
        </div>
      </div>

      {/* Zoom + Date range controls */}
      <div className="flex flex-wrap items-end gap-3 rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
        <div>
          <label className="mb-1 block text-sm font-medium text-slate-600">Zoom window</label>
          <div className="flex gap-1">
            {QUICK_WINDOWS.map((w) => (
              <button
                key={w.hours}
                onClick={() => setZoomHours(w.hours)}
                className={`rounded-lg px-3 py-2 text-sm font-medium transition-colors ${
                  zoomHours === w.hours
                    ? "bg-[var(--c-comfort)] text-white"
                    : "bg-white text-slate-600 border border-slate-200 hover:border-[var(--c-comfort)]"
                }`}
              >
                {w.label}
              </button>
            ))}
          </div>
        </div>

        <div className="mx-2 h-8 w-px bg-slate-200" />

        <div>
          <label className="mb-1 block text-sm font-medium text-slate-600">Start</label>
          <input
            type="datetime-local"
            value={customStart}
            max={customEnd || undefined}
            onChange={(e) => setCustomStart(e.target.value)}
            className="rounded-lg border border-slate-200 px-3 py-2 text-sm focus:border-[var(--c-comfort)] focus:outline-none"
          />
        </div>
        <div>
          <label className="mb-1 block text-sm font-medium text-slate-600">End</label>
          <input
            type="datetime-local"
            value={customEnd}
            min={customStart || undefined}
            onChange={(e) => setCustomEnd(e.target.value)}
            className="rounded-lg border border-slate-200 px-3 py-2 text-sm focus:border-[var(--c-comfort)] focus:outline-none"
          />
        </div>
        <button
          onClick={() => {
            const s = fromDatetimeLocal(customStart);
            const e = fromDatetimeLocal(customEnd);
            if (customStart && s === null) { setDateError("Invalid start date"); return; }
            if (customEnd && e === null) { setDateError("Invalid end date"); return; }
            if (s !== null && e !== null && s > e) { setDateError("Start must be before end"); return; }
            if (s === null && e === null) { setDateError("Pick at least one date"); return; }
            setDateError("");
            setAppliedStart(s);
            setAppliedEnd(e);
          }}
          className="rounded-lg bg-[var(--c-comfort)] px-4 py-2 text-sm font-medium text-white transition-colors hover:opacity-90"
        >
          Apply
        </button>
        <button
          onClick={() => {
            setCustomStart("");
            setCustomEnd("");
            setAppliedStart(null);
            setAppliedEnd(null);
            setDateError("");
          }}
          className="rounded-lg border border-slate-200 px-4 py-2 text-sm font-medium text-slate-600 transition-colors hover:border-slate-300"
        >
          Reset
        </button>
        {dateError && (
          <span className="text-sm text-[var(--c-alert)]">{dateError}</span>
        )}
        {appliedStart !== null && appliedEnd !== null && (
          <span className="text-xs text-slate-400">
            {new Date(appliedStart).toLocaleString()} → {new Date(appliedEnd).toLocaleString()}
          </span>
        )}
      </div>

      {/* Sensor tabs */}
      <div className="flex flex-wrap gap-2">
        {SENSOR_TABS.map((tab) => {
          const Icon = tab.icon;
          return (
            <button
              key={tab.key}
              onClick={() => setSensorTab(tab)}
              className={`flex items-center gap-2 rounded-lg px-4 py-2 text-sm font-medium transition-colors ${
                sensorTab.key === tab.key
                  ? "bg-[var(--c-comfort)] text-white"
                  : "bg-white text-slate-600 border border-slate-200 hover:border-[var(--c-comfort)]"
              }`}
            >
              <Icon className="h-4 w-4" />
              {tab.label}
            </button>
          );
        })}
      </div>

      {/* Stats cards */}
      {stats && (
        <div className="grid grid-cols-4 gap-4">
          <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
            <p className="text-sm text-slate-500">Mean {sensorTab.unit}</p>
            <p className="metric-value text-slate-800">{formatNumber(stats.mean)}</p>
          </div>
          <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
            <p className="text-sm text-slate-500">Min {sensorTab.unit}</p>
            <p className="metric-value text-slate-800">{formatNumber(stats.min)}</p>
          </div>
          <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
            <p className="text-sm text-slate-500">Max {sensorTab.unit}</p>
            <p className="metric-value text-slate-800">{formatNumber(stats.max)}</p>
          </div>
          <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
            <p className="text-sm text-slate-500">Readings</p>
            <p className="metric-value text-slate-800">{formatNumber(stats.count, 0)}</p>
          </div>
        </div>
      )}

      {/* Time series chart */}
      <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
        <div className="mb-4 flex items-center justify-between">
          <h3 className="text-slate-700">{sensorTab.label} Over Time</h3>
          <span className="text-xs text-slate-400">Drag the slider below to zoom · {chartData.length} points</span>
        </div>
        <ResponsiveContainer width="100%" height={400}>
          <LineChart data={chartData}>
            <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
            <XAxis
              type="number"
              dataKey="sortKey"
              domain={[visibleTimeRange?.start ?? "dataMin", visibleTimeRange?.end ?? "dataMax"]}
              tickFormatter={formatChartTime}
              tick={{ fontSize: 12 }}
              interval="preserveStartEnd"
            />
            <YAxis tick={{ fontSize: 12 }} />
            <Tooltip
              contentStyle={{ borderRadius: 8, border: "1px solid #e2e8f0", fontSize: 13 }}
              labelFormatter={(value) => typeof value === "number" ? formatChartTime(value) : String(value)}
            />
            <Line
              type="monotone"
              dataKey="value"
              stroke={sensorTab.color}
              strokeWidth={2}
              dot={false}
              name={`${sensorTab.label} (${sensorTab.unit})`}
              isAnimationActive={false}
            />
            <Brush
              key={`brush-${zoomHours}-${chartData.length}`}
              dataKey="time"
              height={30}
              stroke={sensorTab.color}
              fill="#f8fafc"
              travellerWidth={8}
              startIndex={brushSelection?.startIndex ?? brushRange?.start ?? 0}
              endIndex={brushSelection?.endIndex ?? brushRange?.end ?? chartData.length - 1}
              onChange={(selection) => {
                if (selection.startIndex == null || selection.endIndex == null) return;
                setBrushSelection({ startIndex: selection.startIndex, endIndex: selection.endIndex });
              }}
            />
          </LineChart>
        </ResponsiveContainer>
      </div>

      <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
        <div className="mb-4 flex items-center justify-between">
          <h3 className="text-slate-700">Thermal Comfort Votes Over Time</h3>
          <span className="text-xs text-slate-400">Synced to the sensor chart zoom · {voteTimeline.length} votes</span>
        </div>
        {voteTimeline.length > 0 ? (
          <ResponsiveContainer width="100%" height={220}>
            <LineChart data={voteTimeline}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
              <XAxis
                type="number"
                dataKey="sortKey"
                domain={[visibleTimeRange?.start ?? "dataMin", visibleTimeRange?.end ?? "dataMax"]}
                tickFormatter={formatChartTime}
                tick={{ fontSize: 12 }}
                interval="preserveStartEnd"
              />
              <YAxis domain={[-2, 2]} allowDecimals={false} tick={{ fontSize: 12 }} />
              <Tooltip
                contentStyle={{ borderRadius: 8, border: "1px solid #e2e8f0", fontSize: 13 }}
                labelFormatter={(value) => typeof value === "number" ? formatChartTime(value) : String(value)}
              />
              <Line
                type="linear"
                dataKey="vote"
                stroke={COLORS.comfort}
                strokeWidth={2}
                dot={{ r: 4, fill: COLORS.comfort }}
                name="Thermal vote"
                isAnimationActive={false}
              />
            </LineChart>
          </ResponsiveContainer>
        ) : (
          <div className="flex h-[220px] items-center justify-center rounded-lg bg-slate-50 text-sm text-slate-400">
            No thermal comfort votes were recorded in the selected time range.
          </div>
        )}
      </div>

      <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
        <h3 className="mb-4 text-slate-700">Thermal Comfort Vote Distribution</h3>
        <ResponsiveContainer width="100%" height={250}>
          <BarChart data={voteDistribution}>
            <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
            <XAxis dataKey="vote" tick={{ fontSize: 12 }} />
            <YAxis tick={{ fontSize: 12 }} />
            <Tooltip
              contentStyle={{ borderRadius: 8, border: "1px solid #e2e8f0", fontSize: 13 }}
            />
            <Bar dataKey="count" radius={[8, 8, 0, 0]}>
              {voteDistribution.map((entry, idx) => (
                <Cell key={idx} fill={VOTE_COLORS[entry.vote] || COLORS.neutral} />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
        <div className="mt-3 flex flex-wrap gap-3">
          {voteDistribution.map((v) => (
            <span key={v.vote} className="flex items-center gap-1.5 text-sm text-slate-600">
              <span className="h-3 w-3 rounded-full" style={{ background: VOTE_COLORS[v.vote] || COLORS.neutral }} />
              {VOTE_LABELS[v.vote] || `Vote ${v.vote}`}: {v.count}
            </span>
          ))}
        </div>
      </div>
    </div>
  );
}
