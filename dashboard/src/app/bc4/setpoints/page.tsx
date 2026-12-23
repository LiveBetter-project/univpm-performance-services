"use client";

import { useState } from "react";
import {
  SlidersHorizontal,
  Loader2,
  AlertCircle,
  Thermometer,
  Droplets,
  Gauge,
  Sun,
  Brain,
} from "lucide-react";
import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ResponsiveContainer,
  ReferenceLine,
} from "recharts";
import {
  recommendSetpoints,
  type SetpointResult,
} from "@/lib/api";
import { SEASONS } from "@/lib/colors";
import { useStudyMe } from "@/lib/use-study";
import { Bc1ComingSoon } from "@/components/bc1-coming-soon";

const DAYS = [
  "Monday",
  "Tuesday",
  "Wednesday",
  "Thursday",
  "Friday",
  "Saturday",
  "Sunday",
];

const STRATEGY_META = {
  S1: { label: "S1 — Max Comfort", color: "#f44336" },
  S2: { label: "S2 — Balanced", color: "#ff9800" },
  S3: { label: "S3 — Min Energy", color: "#4caf50" },
};

const BLOCK_ORDER = ["Morning", "Noon", "Late Afternoon", "Night"];
const KEY_HOURS = [0, 6, 12, 18, 23];

function HelpTip({ text }: { text: string }) {
  return (
    <span
      className="ml-1 inline-flex h-4 w-4 cursor-help items-center justify-center rounded-full border border-slate-300 text-[10px] font-semibold text-slate-400"
      title={text}
      aria-label={text}
    >
      ?
    </span>
  );
}

function interpolateTemps(values: number[]) {
  return Array.from({ length: 24 }, (_, hour) => {
    const nextKeyIndex = KEY_HOURS.findIndex((keyHour) => keyHour >= hour);
    const endIndex = nextKeyIndex === -1 ? KEY_HOURS.length - 1 : nextKeyIndex;
    const startIndex = Math.max(0, endIndex - 1);
    const startHour = KEY_HOURS[startIndex];
    const endHour = KEY_HOURS[endIndex];
    if (hour <= startHour) return values[startIndex];
    if (endHour === startHour) return values[endIndex];
    const ratio = (hour - startHour) / (endHour - startHour);
    return +(values[startIndex] + ratio * (values[endIndex] - values[startIndex])).toFixed(1);
  });
}

function sameTemps(a: number[], b: number[]) {
  return a.length === b.length && a.every((value, index) => Math.abs(value - b[index]) < 0.01);
}

function TempCurvePreview({ temps }: { temps: number[] }) {
  const min = Math.min(...temps);
  const max = Math.max(...temps);
  const span = Math.max(1, max - min);
  const points = temps
    .map((temp, hour) => {
      const x = 4 + (hour / 23) * 232;
      const y = 44 - ((temp - min) / span) * 36;
      return `${x},${y}`;
    })
    .join(" ");

  return (
    <svg viewBox="0 0 240 52" className="h-16 w-full rounded-lg bg-slate-50" role="img" aria-label="24-hour outdoor temperature curve">
      <polyline points={points} fill="none" stroke="var(--c-comfort)" strokeWidth="2" strokeLinejoin="round" strokeLinecap="round" />
      {temps.map((temp, hour) => {
        const x = 4 + (hour / 23) * 232;
        const y = 44 - ((temp - min) / span) * 36;
        return <circle key={hour} cx={x} cy={y} r="2" fill="var(--c-comfort)" />;
      })}
    </svg>
  );
}

// 24h outdoor temp presets (Valencia-ish)
const TEMP_PRESETS: Record<string, number[]> = {
  "Spring day": [12, 11, 10, 10, 9, 9, 10, 12, 14, 16, 18, 20, 22, 23, 23, 22, 21, 19, 17, 16, 15, 14, 13, 12],
  "Summer day": [22, 21, 20, 19, 19, 19, 20, 22, 25, 28, 31, 33, 35, 36, 36, 35, 33, 30, 28, 26, 25, 24, 23, 22],
  "Winter day": [5, 4, 3, 3, 2, 2, 3, 4, 6, 8, 10, 11, 12, 13, 13, 12, 11, 9, 8, 7, 6, 6, 5, 5],
  "Autumn day": [14, 13, 12, 12, 11, 11, 12, 13, 15, 17, 19, 20, 21, 22, 22, 21, 19, 18, 16, 15, 15, 14, 14, 13],
};

const PRESET_SEASONS: Record<string, number> = {
  "Spring day": 1,
  "Summer day": 2,
  "Winter day": 0,
  "Autumn day": 3,
};

const LOADING_STEPS = [
  "Building temperature × humidity grid…",
  "Predicting TSV for all grid points…",
  "Running Optuna multi-objective optimization…",
  "Extracting Pareto front…",
  "Selecting S1 (max comfort), S3 (min energy), S2 (balanced)…",
  "Computing 24-hour energy profile…",
];

export default function SetpointAdvisorPage() {
  const [seasonCode, setSeasonCode] = useState(1);
  const [dayOfWeek, setDayOfWeek] = useState(2);
  const [alpha, setAlpha] = useState(0.5);
  const [comfortTsvTol, setComfortTsvTol] = useState(1.0);
  const [tRange, setTRange] = useState<[number, number]>([18, 30]);
  const [rhRange, setRhRange] = useState<[number, number]>([40, 70]);
  const [step, setStep] = useState(1.0);
  const [nTrials, setNTrials] = useState(80);
  const [outdoorTemps, setOutdoorTemps] = useState<number[]>(TEMP_PRESETS["Spring day"]);
  const [advancedOpen, setAdvancedOpen] = useState(false);
  const [tempEditorMode, setTempEditorMode] = useState<"simple" | "advanced">("simple");
  const [expandedStrategies, setExpandedStrategies] = useState<Record<string, boolean>>({});

  const [loading, setLoading] = useState(false);
  const [loadingStep, setLoadingStep] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<SetpointResult | null>(null);
  const { me } = useStudyMe();
  const bc1Scoped = !!me && me.bc === "BC1" && !me.roles.includes("admin");

  const activePreset = Object.keys(TEMP_PRESETS).find(
    (name) => seasonCode === PRESET_SEASONS[name] && sameTemps(outdoorTemps, TEMP_PRESETS[name])
  ) ?? "";

  function applyPreset(name: string) {
    setOutdoorTemps([...TEMP_PRESETS[name]]);
    setSeasonCode(PRESET_SEASONS[name]);
  }

  function updateTemp(idx: number, val: number) {
    const next = [...outdoorTemps];
    next[idx] = val;
    setOutdoorTemps(next);
  }

  function updateKeyTemp(keyIndex: number, val: number) {
    const keyValues = KEY_HOURS.map((hour) => outdoorTemps[hour]);
    keyValues[keyIndex] = val;
    setOutdoorTemps(interpolateTemps(keyValues));
  }

  const optimizationFocus = alpha >= 0.65 ? "comfort" : alpha <= 0.35 ? "energy savings" : "balanced comfort and energy";
  const configSummary = `Optimizing for ${optimizationFocus} on ${DAYS[dayOfWeek]} in ${SEASONS[seasonCode]} over the next 24 hours, with a ±${comfortTsvTol.toFixed(1)} TSV comfort band, using ${nTrials} Optuna trials at ${step.toFixed(1)} °C resolution.`;

  async function handleRecommend() {
    setLoading(true);
    setError(null);
    setResult(null);
    setLoadingStep(0);

    // Animate loading steps while waiting for the API
    const stepTimer = setInterval(() => {
      setLoadingStep((prev) => (prev < LOADING_STEPS.length - 1 ? prev + 1 : prev));
    }, 1500);

    try {
      const res = await recommendSetpoints({
        outdoor_temps: outdoorTemps,
        day_of_week: dayOfWeek,
        season_code: seasonCode,
        alpha,
        comfort_tsv_tol: comfortTsvTol,
        t_r_min: tRange[0],
        t_r_max: tRange[1],
        rh_min: rhRange[0],
        rh_max: rhRange[1],
        step,
        n_trials: nTrials,
      });
      setResult(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Unknown error");
    } finally {
      clearInterval(stepTimer);
      setLoading(false);
    }
  }

  // Build chart data for 4-block setpoints
  const blockChartData = result
    ? BLOCK_ORDER.map((period) => {
          const row: Record<string, string | number> = { period };
          for (const s of ["S1", "S2", "S3"] as const) {
            const block = result.blocks[s]?.find((b) => b.period === period);
            if (block) {
              row[`${s}_t_r`] = +block.t_r.toFixed(1);
              row[`${s}_rh`] = +block.rh_r.toFixed(0);
              row[`${s}_comfort`] = +block.comfort_index.toFixed(3);
              row[`${s}_tsv`] = block.tsv;
            }
          }
          const tOutIdx = BLOCK_ORDER.indexOf(period);
          row.t_out = result.block_t_out[tOutIdx] ?? 0;
          return row;
        })
    : [];

  // Build chart data for 24h energy
  const energyChartData = result
    ? Array.from({ length: 24 }, (_, h) => {
          const row: Record<string, string | number> = { hour: h };
          for (const s of ["S1", "S2", "S3"] as const) {
            const pt = result.energy_24h[s]?.find((p) => p.hour === h);
            if (pt) row[s] = +pt.energy_estimate.toFixed(2);
          }
          const basePt = result.baseline_24h.find((p) => p.hour === h);
          if (basePt) row.t_out = +basePt.energy_estimate.toFixed(1);
          return row;
        })
    : [];

  const strategySummaries = result
    ? (["S1", "S2", "S3"] as const).map((s) => {
        const blocks = result.blocks[s] || [];
        const avgTr = blocks.length ? blocks.reduce((a, b) => a + b.t_r, 0) / blocks.length : 0;
        const avgRh = blocks.length ? blocks.reduce((a, b) => a + b.rh_r, 0) / blocks.length : 0;
        const avgComfort = blocks.length ? blocks.reduce((a, b) => a + b.comfort_index, 0) / blocks.length : 0;
        const totalEnergy = (result.energy_24h[s] || []).reduce((a, p) => a + p.energy_estimate, 0);
        return { key: s, avgTr, avgRh, avgComfort, totalEnergy, meta: STRATEGY_META[s] };
      })
    : [];
  const lowestEnergy = strategySummaries.length
    ? strategySummaries.reduce((best, item) => (item.totalEnergy < best.totalEnergy ? item : best), strategySummaries[0])
    : null;
  const highestComfort = strategySummaries.length
    ? strategySummaries.reduce((best, item) => (item.avgComfort > best.avgComfort ? item : best), strategySummaries[0])
    : null;

  const tooltipStyle = {
    background: "#fff",
    border: "1px solid #e2e8f0",
    borderRadius: 8,
    color: "#1e293b",
  };

  if (bc1Scoped) return <Bc1ComingSoon feature="Setpoint Advisor" />;

  return (
    <div className="space-y-6">
      {/* Header */}
      <div>
        <h1 className="text-slate-800">Setpoint Advisor</h1>
        <p className="mt-1 text-slate-500">
          Multi-objective HVAC setpoint recommendation.
        </p>
      </div>

      {/* Controls */}
      <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
        <h3 className="mb-4 flex items-center gap-2 text-slate-700">
          <SlidersHorizontal className="h-5 w-5 text-[var(--c-comfort)]" />
          Configuration
        </h3>

        {/* Weather presets */}
        <div className="mb-5 border-b border-slate-100 pb-4">
          <label className="mb-2 block text-sm font-medium text-slate-600">
            Weather preset
            <HelpTip text="Load a typical 24-hour outdoor temperature curve and its matching season. Editing the curve or season automatically deselects the preset." />
          </label>
          <div className="flex flex-wrap gap-2">
            {Object.keys(TEMP_PRESETS).map((name) => (
              <button
                key={name}
                type="button"
                onClick={() => applyPreset(name)}
                className={`rounded-lg border px-3 py-1.5 text-sm transition-colors ${
                  activePreset === name
                    ? "border-[var(--c-comfort)] bg-[var(--c-comfort)] text-white"
                    : "border-slate-200 bg-white text-slate-600 hover:border-[var(--c-comfort)] hover:text-[var(--c-comfort)]"
                }`}
              >
                {name}
              </button>
            ))}
          </div>
        </div>

        <div className="grid gap-4 md:grid-cols-2">
          <div>
            <label className="mb-1 block text-sm font-medium text-slate-600">
              Day of week
              <HelpTip text="Choose the weekday being optimized. This affects occupancy and energy-use patterns in the model." />
            </label>
            <select
              value={dayOfWeek}
              onChange={(e) => setDayOfWeek(+e.target.value)}
              className="w-full rounded-lg border border-slate-200 px-3 py-2 text-sm text-slate-700 focus:border-[var(--c-comfort)] focus:outline-none"
            >
              {DAYS.map((d, i) => (
                <option key={d} value={i}>{d}</option>
              ))}
            </select>
          </div>

          <div>
            <label className="mb-1 block text-sm font-medium text-slate-600">
              Season
              <HelpTip text="Choose winter, spring, summer, or autumn. Changing it after selecting a weather preset deselects that preset." />
            </label>
            <select
              value={seasonCode}
              onChange={(e) => setSeasonCode(+e.target.value)}
              className="w-full rounded-lg border border-slate-200 px-3 py-2 text-sm text-slate-700 focus:border-[var(--c-comfort)] focus:outline-none"
            >
              {SEASONS.map((s, i) => (
                <option key={s} value={i}>{s}</option>
              ))}
            </select>
          </div>
        </div>

        {/* 24h outdoor temp editor */}
        <div className="mt-5 rounded-lg bg-slate-50 p-4">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <label className="block text-sm font-medium text-slate-600">
              24-hour outdoor temperature (°C)
              <HelpTip text="Outdoor temperature for each hour of the day, from 0:00 to 23:00. Values below -10 °C or above 45 °C are outside the supported range." />
            </label>
            <div className="flex rounded-lg border border-slate-200 bg-white p-0.5 text-xs">
              {(["simple", "advanced"] as const).map((mode) => (
                <button
                  key={mode}
                  type="button"
                  onClick={() => setTempEditorMode(mode)}
                  className={`rounded-md px-2 py-1 capitalize transition-colors ${
                    tempEditorMode === mode ? "bg-[var(--c-comfort)] text-white" : "text-slate-500 hover:text-slate-700"
                  }`}
                >
                  {mode}
                </button>
              ))}
            </div>
          </div>

          <TempCurvePreview temps={outdoorTemps} />

          {tempEditorMode === "simple" ? (
            <div className="mt-3 grid gap-3 md:grid-cols-5">
              {KEY_HOURS.map((hour, keyIndex) => (
                <div key={hour}>
                  <label className="mb-1 flex justify-between text-xs font-medium text-slate-500">
                    <span>{hour}:00</span>
                    <span className="text-[var(--c-comfort)]">{outdoorTemps[hour].toFixed(1)} °C</span>
                  </label>
                  <input
                    type="range" min={-10} max={45} step={0.5}
                    value={outdoorTemps[hour]}
                    onChange={(e) => updateKeyTemp(keyIndex, +e.target.value)}
                    className="w-full accent-[var(--c-comfort)]"
                    title={`Key hour ${hour}:00. Moving this point reshapes the curve by interpolation.`}
                  />
                </div>
              ))}
            </div>
          ) : (
            <div className="mt-3 grid gap-x-4 gap-y-2 md:grid-cols-2">
              {outdoorTemps.map((temp, hour) => (
                <div key={hour} className="flex items-center gap-2">
                  <span className="w-10 text-xs text-slate-500">{hour}:00</span>
                  <input
                    type="range" min={-10} max={45} step={0.5}
                    value={temp}
                    onChange={(e) => updateTemp(hour, +e.target.value)}
                    className="min-w-0 flex-1 accent-[var(--c-comfort)]"
                    title={`Outdoor temperature at ${hour}:00`}
                  />
                  <span className="w-12 text-right text-xs font-medium text-slate-600">{temp.toFixed(1)}°</span>
                </div>
              ))}
            </div>
          )}
        </div>

        {/* Advanced options */}
        <div className="mt-5 rounded-lg border border-slate-200">
          <button
            type="button"
            onClick={() => setAdvancedOpen((open) => !open)}
            className="flex w-full items-center justify-between px-4 py-3 text-left text-sm font-medium text-slate-700"
            aria-expanded={advancedOpen}
          >
            <span>Advanced options</span>
            <span className="text-slate-400">{advancedOpen ? "▾" : "▸"}</span>
          </button>

          {advancedOpen && (
            <div className="grid gap-4 border-t border-slate-100 p-4 md:grid-cols-3">
          {/* Alpha */}
          <div>
            <label className="mb-1 flex justify-between text-sm font-medium text-slate-600">
              <span>
                Comfort vs energy weight
                <HelpTip text="Range 0–1. Lower values favor energy savings; higher values favor comfort in the balanced S2 strategy." />
              </span>
              <span className="text-[var(--c-comfort)]">{alpha.toFixed(2)}</span>
            </label>
            <input
              type="range" min={0} max={1} step={0.05}
              value={alpha}
              onChange={(e) => setAlpha(+e.target.value)}
              className="w-full accent-[var(--c-comfort)]"
            />
          </div>

          {/* TSV tolerance */}
          <div>
            <label className="mb-1 flex justify-between text-sm font-medium text-slate-600">
              <span>
                Comfort band |TSV| &le;
                <HelpTip text="Range 0–3. This is the acceptable distance from neutral thermal sensation; smaller bands are stricter and usually cost more energy." />
              </span>
              <span className="text-[var(--c-comfort)]">{comfortTsvTol.toFixed(1)}</span>
            </label>
            <input
              type="range" min={0} max={3} step={0.5}
              value={comfortTsvTol}
              onChange={(e) => setComfortTsvTol(+e.target.value)}
              className="w-full accent-[var(--c-comfort)]"
            />
          </div>

          {/* Optuna trials */}
          <div>
            <label className="mb-1 flex justify-between text-sm font-medium text-slate-600">
              <span>
                Optuna trials
                <HelpTip text="Range 20–200. More trials search more candidate setpoints and can improve results, but take longer." />
              </span>
              <span className="text-[var(--c-comfort)]">{nTrials}</span>
            </label>
            <input
              type="range" min={20} max={200} step={10}
              value={nTrials}
              onChange={(e) => setNTrials(+e.target.value)}
              className="w-full accent-[var(--c-comfort)]"
            />
          </div>

          {/* Temp range */}
          <div>
            <label className="mb-1 block text-sm font-medium text-slate-600">
              Indoor temp range: {tRange[0]}–{tRange[1]} °C
              <HelpTip text="Range 10–35 °C. Candidate temperature setpoints are searched only inside these bounds." />
            </label>
            <div className="flex gap-2">
              <input
                type="number" min={10} max={35}
                value={tRange[0]}
                onChange={(e) => setTRange([+e.target.value, tRange[1]])}
                className="w-20 rounded-lg border border-slate-200 px-2 py-1.5 text-sm text-slate-700"
              />
              <span className="self-center text-slate-400">–</span>
              <input
                type="number" min={10} max={35}
                value={tRange[1]}
                onChange={(e) => setTRange([tRange[0], +e.target.value])}
                className="w-20 rounded-lg border border-slate-200 px-2 py-1.5 text-sm text-slate-700"
              />
            </div>
          </div>

          {/* Humidity range */}
          <div>
            <label className="mb-1 block text-sm font-medium text-slate-600">
              Indoor humidity range: {rhRange[0]}–{rhRange[1]} %
              <HelpTip text="Range 10–90%. Candidate humidity setpoints are searched only inside these bounds." />
            </label>
            <div className="flex gap-2">
              <input
                type="number" min={10} max={90}
                value={rhRange[0]}
                onChange={(e) => setRhRange([+e.target.value, rhRange[1]])}
                className="w-20 rounded-lg border border-slate-200 px-2 py-1.5 text-sm text-slate-700"
              />
              <span className="self-center text-slate-400">–</span>
              <input
                type="number" min={10} max={90}
                value={rhRange[1]}
                onChange={(e) => setRhRange([rhRange[0], +e.target.value])}
                className="w-20 rounded-lg border border-slate-200 px-2 py-1.5 text-sm text-slate-700"
              />
            </div>
          </div>

          {/* Step */}
          <div>
            <label className="mb-1 flex justify-between text-sm font-medium text-slate-600">
              <span>
                Grid resolution
                <HelpTip text="Range 0.5–2 °C. Finer resolution checks more temperature points; coarser resolution is faster but less precise." />
              </span>
              <span className="text-[var(--c-comfort)]">{step.toFixed(1)} °C</span>
            </label>
            <input
              type="range" min={0.5} max={2} step={0.5}
              value={step}
              onChange={(e) => setStep(+e.target.value)}
              className="w-full accent-[var(--c-comfort)]"
            />
          </div>
            </div>
          )}
        </div>

        <button
          onClick={handleRecommend}
          disabled={loading}
          className="btn mt-4 flex items-center gap-2 rounded-lg bg-[var(--c-comfort)] px-6 py-3 font-medium text-white transition-colors hover:bg-blue-600 disabled:opacity-50"
        >
          {loading ? (
            <><Loader2 className="h-5 w-5 animate-spin" /> Optimizing…</>
          ) : (
            <><SlidersHorizontal className="h-5 w-5" /> Generate Recommendations</>
          )}
        </button>
      </div>

      <div className="rounded-xl border border-blue-100 bg-blue-50 px-4 py-3 text-sm text-slate-700">
        {configSummary}
      </div>

      {/* Loading indicator */}
      {loading && (
        <div className="rounded-xl border border-blue-200 bg-blue-50 p-6">
          <div className="flex items-center gap-3">
            <Loader2 className="h-6 w-6 animate-spin text-[var(--c-comfort)]" />
            <div>
              <h3 className="text-lg font-semibold text-slate-800">Analyzing your configuration…</h3>
              <p className="text-sm text-slate-500">
                Running grid search and multi-objective optimization. This typically takes 2–10 seconds.
              </p>
            </div>
          </div>
          <div className="mt-4 space-y-2">
            {LOADING_STEPS.map((stepLabel, i) => (
              <div
                key={i}
                className={`flex items-center gap-2 text-sm transition-opacity ${
                  i <= loadingStep ? "opacity-100" : "opacity-30"
                }`}
              >
                {i < loadingStep ? (
                  <span className="flex h-5 w-5 items-center justify-center rounded-full bg-green-500 text-xs text-white">✓</span>
                ) : i === loadingStep ? (
                  <Loader2 className="h-5 w-5 animate-spin text-[var(--c-comfort)]" />
                ) : (
                  <span className="flex h-5 w-5 items-center justify-center rounded-full border border-slate-300 text-xs text-slate-400">{i + 1}</span>
                )}
                <span className={i <= loadingStep ? "text-slate-700" : "text-slate-400"}>{stepLabel}</span>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Error */}
      {error && (
        <div className="flex items-center gap-3 rounded-xl border border-red-200 bg-red-50 p-4 text-red-700">
          <AlertCircle className="h-5 w-5 shrink-0" />
          <span className="text-sm">{error}</span>
        </div>
      )}

      {/* Empty state */}
      {!result && !error && !loading && (
        <div className="flex flex-col items-center justify-center rounded-xl border-2 border-dashed border-slate-200 p-12 text-center">
          <Brain className="h-12 w-12 text-slate-300" />
          <p className="mt-4 text-slate-400">
            Configure the parameters above and click <strong>Generate Recommendations</strong> to see optimal HVAC setpoints.
          </p>
        </div>
      )}

      {/* Results */}
      {result && (
        <div className="space-y-6">
          {/* Key takeaways */}
          {lowestEnergy && highestComfort && (
            <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
              <h3 className="mb-3 text-lg font-semibold text-slate-700">Key takeaways</h3>
              <ul className="space-y-2 text-sm text-slate-600">
                <li>
                  <strong>{highestComfort.meta.label}</strong> gives the best comfort: <strong>{highestComfort.avgComfort.toFixed(3)}</strong> at <strong>{highestComfort.avgTr.toFixed(1)} °C</strong> and <strong>{highestComfort.avgRh.toFixed(0)}%</strong> humidity.
                </li>
                <li>
                  <strong>{lowestEnergy.meta.label}</strong> gives the lowest 24h load: <strong>{lowestEnergy.totalEnergy.toFixed(1)} °C·h</strong>.
                </li>
                <li>
                  Balanced action: use <strong>{STRATEGY_META.S2.label}</strong> unless comfort or savings is the clear priority.
                </li>
              </ul>
            </div>
          )}

          {/* Strategy cards */}
          <div className="grid gap-4 md:grid-cols-3">
            {strategySummaries.map(({ key: s, avgTr, avgRh, avgComfort, totalEnergy, meta }) => {
              const expanded = !!expandedStrategies[s];
              return (
                <div
                  key={s}
                  role="button"
                  tabIndex={0}
                  aria-expanded={expanded}
                  onClick={() => setExpandedStrategies((prev) => ({ ...prev, [s]: !prev[s] }))}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" || e.key === " ") {
                      e.preventDefault();
                      setExpandedStrategies((prev) => ({ ...prev, [s]: !prev[s] }));
                    }
                  }}
                  className="cursor-pointer rounded-xl border bg-white p-5 shadow-sm transition-shadow hover:shadow-md"
                  style={{ borderColor: meta.color + "60" }}
                >
                  <div className="mb-3 flex items-center justify-between gap-2">
                    <h3 className="text-lg font-bold" style={{ color: meta.color }}>
                      {meta.label}
                    </h3>
                    <span className="text-xs text-slate-400">{expanded ? "Less ▴" : "More ▾"}</span>
                  </div>

                  <div className="grid grid-cols-2 gap-3">
                    <div className="rounded-lg bg-slate-50 p-3 text-center">
                      <Thermometer className="mx-auto h-5 w-5 text-slate-400" />
                      <p className="mt-1 text-3xl font-bold text-slate-800">{avgTr.toFixed(1)}°</p>
                      <p className="text-xs text-slate-500">avg temperature</p>
                    </div>
                    <div className="rounded-lg bg-slate-50 p-3 text-center">
                      <Droplets className="mx-auto h-5 w-5 text-slate-400" />
                      <p className="mt-1 text-3xl font-bold text-slate-800">{avgRh.toFixed(0)}%</p>
                      <p className="text-xs text-slate-500">avg humidity</p>
                    </div>
                  </div>

                  {expanded && (
                    <div className="mt-4 space-y-2 border-t border-slate-100 pt-4 text-sm">
                      <div className="flex items-center gap-2 text-slate-600">
                        <Gauge className="h-4 w-4 text-slate-400" />
                        Comfort index: <span className="font-semibold text-slate-800">{avgComfort.toFixed(3)}</span>
                      </div>
                      <div className="flex items-center gap-2 text-slate-600">
                        <Sun className="h-4 w-4 text-slate-400" />
                        24h energy load: <span className="font-semibold text-slate-800">{totalEnergy.toFixed(1)} °C·h</span>
                      </div>
                    </div>
                  )}
                </div>
              );
            })}
          </div>

          {/* 4-block setpoint chart */}
          <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
            <h3 className="mb-4 text-lg font-semibold text-slate-700">
              4-Block Setpoints — {DAYS[dayOfWeek]}, {SEASONS[seasonCode]}
            </h3>
            <div className="grid gap-4 lg:grid-cols-2">
              {/* Temperature */}
              <div>
                <h4 className="mb-2 text-sm font-medium text-slate-500">Temperature (°C)</h4>
                <ResponsiveContainer width="100%" height={220}>
                  <LineChart data={blockChartData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis dataKey="period" stroke="#94a3b8" fontSize={11} />
                    <YAxis stroke="#94a3b8" fontSize={11} domain={[15, 32]} />
                    <Tooltip contentStyle={tooltipStyle} />
                    <Legend />
                    {(["S1", "S2", "S3"] as const).map((s) => (
                      <Line
                        key={s}
                        type="monotone"
                        dataKey={`${s}_t_r`}
                        name={STRATEGY_META[s].label}
                        stroke={STRATEGY_META[s].color}
                        strokeWidth={2}
                        dot={{ r: 5 }}
                      />
                    ))}
                    <Line
                      type="monotone"
                      dataKey="t_out"
                      name="Outdoor temp"
                      stroke="#78909c"
                      strokeWidth={2}
                      strokeDasharray="5 5"
                      dot={{ r: 4 }}
                    />
                  </LineChart>
                </ResponsiveContainer>
              </div>

              {/* Comfort index */}
              <div>
                <h4 className="mb-2 text-sm font-medium text-slate-500">Comfort Index (0–1)</h4>
                <ResponsiveContainer width="100%" height={220}>
                  <LineChart data={blockChartData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis dataKey="period" stroke="#94a3b8" fontSize={11} />
                    <YAxis stroke="#94a3b8" fontSize={11} domain={[0, 1]} />
                    <Tooltip contentStyle={tooltipStyle} />
                    <Legend />
                    {(["S1", "S2", "S3"] as const).map((s) => (
                      <Line
                        key={s}
                        type="monotone"
                        dataKey={`${s}_comfort`}
                        name={STRATEGY_META[s].label}
                        stroke={STRATEGY_META[s].color}
                        strokeWidth={2}
                        dot={{ r: 5 }}
                      />
                    ))}
                  </LineChart>
                </ResponsiveContainer>
              </div>

              {/* Humidity */}
              <div>
                <h4 className="mb-2 text-sm font-medium text-slate-500">Relative Humidity (%)</h4>
                <ResponsiveContainer width="100%" height={220}>
                  <LineChart data={blockChartData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis dataKey="period" stroke="#94a3b8" fontSize={11} />
                    <YAxis stroke="#94a3b8" fontSize={11} domain={[30, 80]} />
                    <Tooltip contentStyle={tooltipStyle} />
                    <Legend />
                    {(["S1", "S2", "S3"] as const).map((s) => (
                      <Line
                        key={s}
                        type="monotone"
                        dataKey={`${s}_rh`}
                        name={STRATEGY_META[s].label}
                        stroke={STRATEGY_META[s].color}
                        strokeWidth={2}
                        dot={{ r: 5 }}
                      />
                    ))}
                  </LineChart>
                </ResponsiveContainer>
              </div>

              {/* TSV */}
              <div>
                <h4 className="mb-2 text-sm font-medium text-slate-500">Predicted TSV (−3 to +3)</h4>
                <ResponsiveContainer width="100%" height={220}>
                  <LineChart data={blockChartData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis dataKey="period" stroke="#94a3b8" fontSize={11} />
                    <YAxis stroke="#94a3b8" fontSize={11} domain={[-3, 3]} />
                    <ReferenceLine y={0} stroke="#94a3b8" strokeDasharray="3 3" label={{ value: "Neutral", fill: "#94a3b8", fontSize: 10 }} />
                    <Tooltip contentStyle={tooltipStyle} />
                    <Legend />
                    {(["S1", "S2", "S3"] as const).map((s) => (
                      <Line
                        key={s}
                        type="monotone"
                        dataKey={`${s}_tsv`}
                        name={STRATEGY_META[s].label}
                        stroke={STRATEGY_META[s].color}
                        strokeWidth={2}
                        dot={{ r: 5 }}
                      />
                    ))}
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>

          {/* 24h energy chart */}
          <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
            <h3 className="mb-4 text-lg font-semibold text-slate-700">
              24-Hour Energy Load Profile (°C·h — proportional to HVAC load)
            </h3>
            <ResponsiveContainer width="100%" height={280}>
              <LineChart data={energyChartData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis
                  dataKey="hour"
                  stroke="#94a3b8"
                  fontSize={11}
                  tickFormatter={(h) => `${h}:00`}
                />
                <YAxis stroke="#94a3b8" fontSize={11} />
                <Tooltip
                  contentStyle={tooltipStyle}
                  labelFormatter={(h) => `Hour ${h}:00`}
                />
                <Legend />
                {(["S1", "S2", "S3"] as const).map((s) => (
                  <Line
                    key={s}
                    type="monotone"
                    dataKey={s}
                    name={STRATEGY_META[s].label}
                    stroke={STRATEGY_META[s].color}
                    strokeWidth={2}
                    dot={false}
                  />
                ))}
              </LineChart>
            </ResponsiveContainer>
          </div>

          {/* Detailed block table */}
          <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
            <h3 className="mb-4 text-lg font-semibold text-slate-700">Detailed Block Results</h3>
            <div className="overflow-x-auto">
              <table className="w-full text-sm">
                <thead>
                  <tr className="border-b border-slate-200 text-slate-500">
                    <th className="px-3 py-2 text-left">Strategy</th>
                    <th className="px-3 py-2 text-left">Block</th>
                    <th className="px-3 py-2 text-right">T_r (°C)</th>
                    <th className="px-3 py-2 text-right">RH (%)</th>
                    <th className="px-3 py-2 text-right">TSV</th>
                    <th className="px-3 py-2 text-right">Comfort</th>
                    <th className="px-3 py-2 text-right">Energy load</th>
                  </tr>
                </thead>
                <tbody>
                  {(["S1", "S2", "S3"] as const).map((s) =>
                    (result.blocks[s] || []).map((b, i) => (
                      <tr key={`${s}-${i}`} className="border-b border-slate-100">
                        <td className="px-3 py-2 font-medium" style={{ color: STRATEGY_META[s].color }}>
                          {STRATEGY_META[s].label}
                        </td>
                        <td className="px-3 py-2 text-slate-600">{b.period}</td>
                        <td className="px-3 py-2 text-right text-slate-800">{b.t_r.toFixed(1)}</td>
                        <td className="px-3 py-2 text-right text-slate-800">{b.rh_r.toFixed(0)}</td>
                        <td className="px-3 py-2 text-right text-slate-800">{b.tsv.toFixed(1)}</td>
                        <td className="px-3 py-2 text-right text-slate-800">{b.comfort_index.toFixed(3)}</td>
                        <td className="px-3 py-2 text-right text-slate-800">{b.energy_estimate.toFixed(2)}</td>
                      </tr>
                    ))
                  )}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
