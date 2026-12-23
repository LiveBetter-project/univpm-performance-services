"use client";

import { useState } from "react";
import { Brain, Loader2, AlertCircle, Thermometer, Zap } from "lucide-react";
import { predictThermal, predictEnergy, type ThermalPrediction, type EnergyPrediction } from "@/lib/api";
import { VOTE_COLORS, VOTE_LABELS, SEASONS } from "@/lib/colors";
import { useStudyMe } from "@/lib/use-study";
import { Bc1ComingSoon } from "@/components/bc1-coming-soon";

const PRESETS = [
  { name: "Comfortable afternoon", indoor_temp: 22.5, indoor_rh: 45, outdoor_temp: 20, hour: 14, day_of_week: 2, season_code: 1 },
  { name: "Hot summer day", indoor_temp: 28, indoor_rh: 55, outdoor_temp: 35, hour: 15, day_of_week: 1, season_code: 2 },
  { name: "Cold winter morning", indoor_temp: 16, indoor_rh: 30, outdoor_temp: 2, hour: 7, day_of_week: 3, season_code: 0 },
  { name: "Humid evening", indoor_temp: 24, indoor_rh: 70, outdoor_temp: 18, hour: 20, day_of_week: 5, season_code: 1 },
];

const DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"];
const FIXED_VOTES = [-2, -1, 0, 1, 2, 3];

function normalizeVoteLabel(label: string) {
  return label.toLowerCase().replace(/[_-]/g, " ");
}

function probabilityForLabel(probabilities: Record<string, number>, label: string) {
  const match = Object.entries(probabilities).find(
    ([key]) => normalizeVoteLabel(key) === normalizeVoteLabel(label)
  );
  return match?.[1] ?? 0;
}

export default function PredictionsPage() {
  const [indoorTemp, setIndoorTemp] = useState(22.5);
  const [indoorRh, setIndoorRh] = useState(45);
  const [outdoorTemp, setOutdoorTemp] = useState(20);
  const [hour, setHour] = useState(14);
  const [dayOfWeek, setDayOfWeek] = useState(2);
  const [seasonCode, setSeasonCode] = useState(1);

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<ThermalPrediction | null>(null);

  // Energy fields
  const [energyLag1h, setEnergyLag1h] = useState(350);
  const [energyLag24h, setEnergyLag24h] = useState(280);
  const [energyRolling, setEnergyRolling] = useState(310);
  const [tariffCode, setTariffCode] = useState(1);
  const [month, setMonth] = useState(5);
  const [energyResult, setEnergyResult] = useState<EnergyPrediction | null>(null);
  const { me } = useStudyMe();
  const bc1Scoped = !!me && me.bc === "BC1" && !me.roles.includes("admin");
  const probabilityRows = result
    ? FIXED_VOTES.map((vote) => ({
        vote,
        label: VOTE_LABELS[vote],
        probability: probabilityForLabel(result.probabilities, VOTE_LABELS[vote]),
      }))
    : [];
  const probabilityRanks = new Map(
    [...probabilityRows]
      .sort((a, b) => b.probability - a.probability)
      .map((row, index) => [row.label, index + 1])
  );

  async function handlePredict() {
    setLoading(true);
    setError(null);
    setResult(null);
    setEnergyResult(null);
    try {
      const res = await predictThermal({
        indoor_temp: indoorTemp,
        indoor_rh: indoorRh,
        outdoor_temp: outdoorTemp,
        hour,
        day_of_week: dayOfWeek,
        season_code: seasonCode,
      });
      setResult(res);

      const eRes = await predictEnergy({
        hour,
        day_of_week: dayOfWeek,
        month,
        season_code: seasonCode,
        tariff_code: tariffCode,
        outdoor_temp: outdoorTemp,
        energy_lag_1h: energyLag1h,
        energy_lag_24h: energyLag24h,
        energy_rolling_24h_mean: energyRolling,
      });
      setEnergyResult(eRes);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Prediction failed. Is the API running on port 8000?");
    } finally {
      setLoading(false);
    }
  }

  function applyPreset(preset: typeof PRESETS[0]) {
    setIndoorTemp(preset.indoor_temp);
    setIndoorRh(preset.indoor_rh);
    setOutdoorTemp(preset.outdoor_temp);
    setHour(preset.hour);
    setDayOfWeek(preset.day_of_week);
    setSeasonCode(preset.season_code);
  }

  if (bc1Scoped) return <Bc1ComingSoon feature="What-If Engine" />;

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-slate-800">What-If Engine</h1>
        <p className="mt-1 text-slate-500">
          Explore how indoor and outdoor conditions affect thermal comfort and energy consumption.
        </p>
      </div>

      {/* Presets */}
      <div className="flex flex-wrap gap-2">
        {PRESETS.map((p) => (
          <button
            key={p.name}
            onClick={() => applyPreset(p)}
            className="rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-sm text-slate-600 transition-colors hover:border-[var(--c-comfort)] hover:text-[var(--c-comfort)]"
          >
            {p.name}
          </button>
        ))}
      </div>

      <div className="grid gap-6 lg:grid-cols-2">
        {/* Input form */}
        <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
          <h3 className="mb-4 flex items-center gap-2 text-slate-700">
            <Thermometer className="h-5 w-5 text-[var(--c-comfort)]" />
            Sensor Input
          </h3>

          <div className="space-y-5">
            <div>
              <label className="mb-1 flex justify-between text-sm font-medium text-slate-600">
                Indoor Temperature <span className="text-[var(--c-comfort)]">{indoorTemp.toFixed(1)} °C</span>
              </label>
              <input
                type="range" min={10} max={40} step={0.5}
                value={indoorTemp}
                onChange={(e) => setIndoorTemp(parseFloat(e.target.value))}
                className="w-full accent-[var(--c-comfort)]"
              />
            </div>

            <div>
              <label className="mb-1 flex justify-between text-sm font-medium text-slate-600">
                Indoor Humidity <span className="text-[var(--c-comfort)]">{indoorRh.toFixed(0)}%</span>
              </label>
              <input
                type="range" min={0} max={100} step={1}
                value={indoorRh}
                onChange={(e) => setIndoorRh(parseFloat(e.target.value))}
                className="w-full accent-[var(--c-comfort)]"
              />
            </div>

            <div>
              <label className="mb-1 flex justify-between text-sm font-medium text-slate-600">
                Outdoor Temperature <span className="text-[var(--c-comfort)]">{outdoorTemp.toFixed(1)} °C</span>
              </label>
              <input
                type="range" min={-10} max={45} step={0.5}
                value={outdoorTemp}
                onChange={(e) => setOutdoorTemp(parseFloat(e.target.value))}
                className="w-full accent-[var(--c-comfort)]"
              />
            </div>

            <div>
              <label className="mb-1 flex justify-between text-sm font-medium text-slate-600">
                Hour <span className="text-[var(--c-comfort)]">{hour}:00</span>
              </label>
              <input
                type="range" min={0} max={23} step={1}
                value={hour}
                onChange={(e) => setHour(parseInt(e.target.value))}
                className="w-full accent-[var(--c-comfort)]"
              />
            </div>

            <div className="grid grid-cols-2 gap-4">
              <div>
                <label className="mb-1 block text-sm font-medium text-slate-600">Day of Week</label>
                <select
                  value={dayOfWeek}
                  onChange={(e) => setDayOfWeek(parseInt(e.target.value))}
                  className="w-full rounded-lg border border-slate-200 px-3 py-2 text-sm focus:border-[var(--c-comfort)] focus:outline-none"
                >
                  {DAYS.map((d, i) => <option key={i} value={i}>{d}</option>)}
                </select>
              </div>
              <div>
                <label className="mb-1 block text-sm font-medium text-slate-600">Season</label>
                <select
                  value={seasonCode}
                  onChange={(e) => setSeasonCode(parseInt(e.target.value))}
                  className="w-full rounded-lg border border-slate-200 px-3 py-2 text-sm focus:border-[var(--c-comfort)] focus:outline-none"
                >
                  {SEASONS.map((s, i) => <option key={i} value={i}>{s}</option>)}
                </select>
              </div>
            </div>

            {/* Energy inputs */}
            <div className="space-y-4 rounded-lg bg-slate-50 p-4">
              <div className="grid grid-cols-2 gap-4">
                <div>
                  <label className="mb-1 block text-sm text-slate-600">Month</label>
                  <input
                    type="number" min={1} max={12}
                    value={month}
                    onChange={(e) => setMonth(parseInt(e.target.value))}
                    className="w-full rounded-lg border border-slate-200 px-3 py-2 text-sm"
                  />
                </div>
                <div>
                  <label className="mb-1 block text-sm text-slate-600">Tariff</label>
                  <select
                    value={tariffCode}
                    onChange={(e) => setTariffCode(parseInt(e.target.value))}
                    className="w-full rounded-lg border border-slate-200 px-3 py-2 text-sm"
                  >
                    <option value={0}>Off-peak</option>
                    <option value={1}>Standard</option>
                    <option value={2}>Peak</option>
                  </select>
                </div>
              </div>
              <div>
                <label className="mb-1 flex justify-between text-sm text-slate-600">
                  Energy 1h ago (Wh) <span>{energyLag1h}</span>
                </label>
                <input type="range" min={0} max={2000} step={10} value={energyLag1h}
                  onChange={(e) => setEnergyLag1h(parseFloat(e.target.value))}
                  className="w-full accent-[var(--c-savings)]" />
              </div>
              <div>
                <label className="mb-1 flex justify-between text-sm text-slate-600">
                  Energy 24h ago (Wh) <span>{energyLag24h}</span>
                </label>
                <input type="range" min={0} max={2000} step={10} value={energyLag24h}
                  onChange={(e) => setEnergyLag24h(parseFloat(e.target.value))}
                  className="w-full accent-[var(--c-savings)]" />
              </div>
              <div>
                <label className="mb-1 flex justify-between text-sm text-slate-600">
                  Rolling 24h mean (Wh) <span>{energyRolling}</span>
                </label>
                <input type="range" min={0} max={2000} step={10} value={energyRolling}
                  onChange={(e) => setEnergyRolling(parseFloat(e.target.value))}
                  className="w-full accent-[var(--c-savings)]" />
              </div>
            </div>

            <button
              onClick={handlePredict}
              disabled={loading}
              className="btn flex w-full items-center justify-center gap-2 rounded-lg bg-[var(--c-comfort)] px-6 py-3 font-medium text-white transition-colors hover:bg-blue-600 disabled:opacity-50"
            >
              {loading ? (
                <><Loader2 className="h-5 w-5 animate-spin" /> Predicting...</>
              ) : (
                <><Brain className="h-5 w-5" /> Predict comfort + energy</>
              )}
            </button>
          </div>
        </div>

        {/* Results panel */}
        <div className="space-y-4">
          {error && (
            <div className="flex items-center gap-3 rounded-xl border border-red-200 bg-red-50 p-4 text-red-700">
              <AlertCircle className="h-5 w-5 shrink-0" />
              <span className="text-sm">{error}</span>
            </div>
          )}

          {result && (
            <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
              <h3 className="mb-4 flex items-center gap-2 text-slate-700">
                <Thermometer className="h-5 w-5 text-[var(--c-comfort)]" />
                Thermal Comfort Prediction
              </h3>

              <div className="mb-6 flex items-center gap-4">
                <div
                  className="flex h-20 w-20 items-center justify-center rounded-2xl text-white"
                  style={{ background: VOTE_COLORS[result.predicted_vote] || "#9E9E9E" }}
                >
                  <div className="text-center">
                    <p className="text-3xl font-bold">{result.predicted_vote}</p>
                  </div>
                </div>
                <div>
                  <p className="text-2xl font-bold text-slate-800">{result.vote_label}</p>
                  <p className="text-sm text-slate-500">Predicted thermal vote</p>
                  <p className="mt-1 text-xs text-slate-400">Model: {result.model}</p>
                </div>
              </div>

              <h4 className="mb-3 text-sm font-medium text-slate-600">Class Probabilities</h4>
              <div className="space-y-2">
                {probabilityRows.map(({ vote, label, probability }) => {
                  const rank = probabilityRanks.get(label) ?? 0;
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
                          className="h-6 rounded-full transition-all"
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

          {energyResult && (
            <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
              <h3 className="mb-4 flex items-center gap-2 text-slate-700">
                <Zap className="h-5 w-5 text-[var(--c-savings)]" />
                Energy Consumption Prediction
              </h3>
              <div className="grid grid-cols-2 gap-4">
                <div className="rounded-lg bg-orange-50 p-4">
                  <p className="text-sm text-slate-500">Predicted (Wh)</p>
                  <p className="metric-value text-[var(--c-savings)]">{energyResult.predicted_wh}</p>
                </div>
                <div className="rounded-lg bg-orange-50 p-4">
                  <p className="text-sm text-slate-500">Predicted (kWh)</p>
                  <p className="metric-value text-[var(--c-savings)]">{energyResult.predicted_kwh}</p>
                </div>
              </div>
              <p className="mt-3 text-xs text-slate-400">Model: {energyResult.model}</p>
            </div>
          )}

          {!result && !error && !loading && (
            <div className="flex flex-col items-center justify-center rounded-xl border-2 border-dashed border-slate-200 p-12 text-center">
              <Brain className="h-12 w-12 text-slate-300" />
              <p className="mt-4 text-slate-400">Adjust the inputs and click Predict to see comfort and energy results.</p>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
