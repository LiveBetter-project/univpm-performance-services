"use client";

import {
  LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip,
  ResponsiveContainer, Legend, ReferenceLine,
} from "recharts";
import { COLORS } from "@/lib/colors";
import { VOTE_COLORS, VOTE_LABELS } from "@/lib/colors";
import type { HourlyForecast } from "@/lib/awair-forecast";

interface ForecastChartProps {
  forecast: HourlyForecast[];
  sensorKey: string;
}

const SENSOR_META: Record<string, { label: string; unit: string; color: string }> = {
  temp: { label: "Indoor Temperature", unit: "°C", color: COLORS.indoor },
  humid: { label: "Indoor Humidity", unit: "%", color: COLORS.comfort },
  co2: { label: "CO₂", unit: "ppm", color: COLORS.balanced },
  voc: { label: "TVOC", unit: "ppb", color: "#AB47BC" },
  pm25: { label: "PM2.5", unit: "µg/m³", color: "#EF5350" },
  pm10: { label: "PM10", unit: "µg/m³", color: "#FF7043" },
  score: { label: "Awair Score", unit: "/100", color: "#4CAF50" },
};

export function ForecastChart({ forecast, sensorKey }: ForecastChartProps) {
  const meta = SENSOR_META[sensorKey] || SENSOR_META.temp;
  const data = forecast.map((f) => ({
    label: f.label,
    value: f[sensorKey as keyof HourlyForecast] as number | undefined,
  }));

  return (
    <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
      <h4 className="mb-3 text-slate-700">
        Tomorrow&apos;s {meta.label} Forecast
      </h4>
      <ResponsiveContainer width="100%" height={250}>
        <LineChart data={data} margin={{ top: 5, right: 20, bottom: 5, left: 0 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
          <XAxis dataKey="label" tick={{ fontSize: 11 }} interval={2} />
          <YAxis tick={{ fontSize: 11 }} />
          <Tooltip
            formatter={(v) => [`${Number(v).toFixed(1)} ${meta.unit}`, meta.label]}
            contentStyle={{ borderRadius: "8px", border: "1px solid #e2e8f0" }}
          />
          <Line
            type="monotone"
            dataKey="value"
            stroke={meta.color}
            strokeWidth={2}
            dot={{ r: 3 }}
            connectNulls
          />
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}

interface PredictionTimelineProps {
  predictions: { hour: number; label: string; vote: number; vote_label: string }[];
}

export function PredictionTimeline({ predictions }: PredictionTimelineProps) {
  return (
    <div>
      {/* Single-row colored timeline bar */}
      <div className="flex w-full overflow-hidden rounded-lg" style={{ height: 36 }}>
        {predictions.map((p) => {
          const color = VOTE_COLORS[p.vote] || "#9E9E9E";
          const isNA = p.vote === -99;
          return (
            <div
              key={p.hour}
              className="flex flex-1 items-center justify-center border-r border-white/30 last:border-r-0"
              style={{ background: isNA ? "#E2E8F0" : color }}
              title={`${p.label} — ${p.vote_label}`}
            >
              <span className="text-[10px] font-medium text-white/90">
                {p.hour % 3 === 0 ? p.label : ""}
              </span>
            </div>
          );
        })}
      </div>

      {/* Hour labels row */}
      <div className="flex w-full" style={{ height: 18 }}>
        {predictions.map((p) => (
          <div key={p.hour} className="flex flex-1 items-start justify-center">
            <span className="text-[9px] text-slate-400">
              {p.hour % 6 === 0 ? p.label : ""}
            </span>
          </div>
        ))}
      </div>

      {/* Legend */}
      <div className="mt-2 flex flex-wrap gap-3">
        {Object.entries(VOTE_LABELS).map(([vote, label]) => (
          <div key={vote} className="flex items-center gap-1.5">
            <div
              className="h-3 w-3 rounded"
              style={{ background: VOTE_COLORS[parseInt(vote)] || "#9E9E9E" }}
            />
            <span className="text-xs text-slate-500">{label}</span>
          </div>
        ))}
      </div>
    </div>
  );
}
