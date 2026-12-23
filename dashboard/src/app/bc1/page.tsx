"use client";

import { useState, useMemo, useEffect } from "react";
import {
  AreaChart, Area, LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip,
  ResponsiveContainer, Brush,
} from "recharts";
import { Zap, Thermometer, Building2, Activity } from "lucide-react";
import { loadCsv, formatNumber } from "@/lib/data";
import { COLORS, BC1_ZONES } from "@/lib/colors";
import { BCTabs } from "@/components/bc-tabs";
import { useStudyMe } from "@/lib/use-study";

interface ElectricityRow {
  date: string;
  zone: string;
  consumption_kwh: number;
}

interface TempRow {
  date: string;
  temp_c: number;
}

interface MeterRow {
  energy_type: string;
  board_type: string;
  zone: string;
  meter_id: string;
  circuit_name: string;
  unit: string;
  n_rows: number;
}

function BC1Dashboard() {
  const [elecData, setElecData] = useState<ElectricityRow[]>([]);
  const [tempData, setTempData] = useState<TempRow[]>([]);
  const [meters, setMeters] = useState<MeterRow[]>([]);
  const [loading, setLoading] = useState(true);
  const [zone, setZone] = useState<string>("all");

  useEffect(() => {
    Promise.all([
      loadCsv<ElectricityRow>("/api/bc1-data?file=electricity_daily.csv"),
      loadCsv<TempRow>("/api/bc1-data?file=temperature_daily.csv"),
      loadCsv<MeterRow>("/api/bc1-data?file=meter_metadata.csv"),
    ]).then(([e, t, m]) => {
      setElecData(e);
      setTempData(t);
      setMeters(m);
      setLoading(false);
    });
  }, []);

  const filteredElec = useMemo(() => {
    let data = elecData.filter((r) => {
      const date = new Date(r.date);
      return !(date.getMonth() === 7 && date.getDate() === 1);
    });
    if (zone !== "all") data = data.filter((r) => r.zone === zone);
    const byDate: Record<string, number> = {};
    data.forEach((r) => {
      byDate[r.date] = (byDate[r.date] || 0) + (r.consumption_kwh || 0);
    });
    return Object.entries(byDate)
      .map(([date, kwh]) => ({
        time: new Date(date).toLocaleDateString("en-US", { month: "short", day: "numeric" }),
        sortKey: new Date(date).getTime(),
        kwh: Math.round(kwh * 100) / 100,
      }))
      .sort((a, b) => a.sortKey - b.sortKey);
  }, [elecData, zone]);

  const tempChart = useMemo(() => {
    return tempData
      .filter((r) => r.temp_c !== null && r.temp_c !== undefined)
      .map((r) => ({
        time: new Date(r.date).toLocaleDateString("en-US", { month: "short", day: "numeric" }),
        sortKey: new Date(r.date).getTime(),
        temp: r.temp_c,
      }))
      .sort((a, b) => a.sortKey - b.sortKey);
  }, [tempData]);

  const kpis = useMemo(() => {
    const totalKwh = filteredElec.reduce((a, b) => a + b.kwh, 0);
    const peakHour = filteredElec.reduce((max, r) => (r.kwh > max.kwh ? r : max), filteredElec[0] || { kwh: 0, time: "—" });
    const avgDaily = filteredElec.length > 0 ? totalKwh / filteredElec.length : 0;
    return { totalKwh, peakHour, avgDaily };
  }, [filteredElec]);

  const meterCount = useMemo(
    () => meters.filter((m) => m.energy_type === "electricity").length,
    [meters]
  );

  if (loading) {
    return (
      <div className="flex items-center justify-center py-20">
        <div className="h-8 w-8 animate-spin rounded-full border-4 border-slate-200 border-t-[var(--c-savings)]" />
      </div>
    );
  }

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-slate-800">BC1 Energy Dashboard</h1>
          <p className="mt-1 text-slate-500">HelloParks PT3 building — Hungary</p>
        </div>
        <select
          value={zone}
          onChange={(e) => setZone(e.target.value)}
          className="rounded-lg border border-slate-200 px-4 py-2 text-sm focus:border-[var(--c-savings)] focus:outline-none"
        >
          <option value="all">All Zones</option>
          {BC1_ZONES.map((z) => <option key={z} value={z}>Zone {z}</option>)}
        </select>
      </div>

      {/* KPI cards */}
      <div className="grid gap-4 sm:grid-cols-3">
        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
          <div className="flex items-center gap-2 text-slate-500">
            <Zap className="h-5 w-5 text-[var(--c-savings)]" />
            <span className="text-sm">Total Electricity</span>
          </div>
          <p className="metric-value mt-2 text-slate-800">{formatNumber(kpis.totalKwh, 0)}</p>
          <p className="text-xs text-slate-400">kWh</p>
        </div>
        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
          <div className="flex items-center gap-2 text-slate-500">
            <Building2 className="h-5 w-5 text-[var(--c-balanced)]" />
            <span className="text-sm">Avg Daily</span>
          </div>
          <p className="metric-value mt-2 text-slate-800">{formatNumber(kpis.avgDaily, 0)}</p>
          <p className="text-xs text-slate-400">kWh/day</p>
        </div>
        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
          <div className="flex items-center gap-2 text-slate-500">
            <Zap className="h-5 w-5 text-[var(--c-alert)]" />
            <span className="text-sm">Peak Hour</span>
          </div>
          <p className="metric-value mt-2 text-slate-800">{formatNumber(kpis.peakHour.kwh, 0)}</p>
          <p className="text-xs text-slate-400">kWh — {kpis.peakHour.time}</p>
        </div>
      </div>

      {/* Electricity chart */}
      <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
        <h3 className="mb-4 flex items-center gap-2 text-slate-700">
          <Zap className="h-5 w-5 text-[var(--c-savings)]" />
          Electricity Consumption (Daily)
        </h3>
        <ResponsiveContainer width="100%" height={300}>
          <AreaChart data={filteredElec}>
            <defs>
              <linearGradient id="elecGrad" x1="0" y1="0" x2="0" y2="1">
                <stop offset="5%" stopColor={COLORS.savings} stopOpacity={0.3} />
                <stop offset="95%" stopColor={COLORS.savings} stopOpacity={0} />
              </linearGradient>
            </defs>
            <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
            <XAxis dataKey="time" tick={{ fontSize: 12 }} interval="preserveStartEnd" />
            <YAxis tick={{ fontSize: 12 }} />
            <Tooltip contentStyle={{ borderRadius: 8, border: "1px solid #e2e8f0", fontSize: 13 }} />
            <Area
              type="monotone"
              dataKey="kwh"
              stroke={COLORS.savings}
              strokeWidth={2}
              fill="url(#elecGrad)"
              name="Electricity (kWh)"
              isAnimationActive={false}
            />
            <Brush dataKey="time" height={25} stroke={COLORS.savings} fill="#f8fafc" travellerWidth={8} />
          </AreaChart>
        </ResponsiveContainer>
      </div>

      {/* Meter summary */}
      <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
        <h3 className="mb-4 flex items-center gap-2 text-slate-700">
          <Thermometer className="h-5 w-5 text-[var(--c-outdoor)]" />
          Outdoor Temperature
        </h3>
        <ResponsiveContainer width="100%" height={250}>
          <LineChart data={tempChart}>
            <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
            <XAxis dataKey="time" tick={{ fontSize: 12 }} interval="preserveStartEnd" />
            <YAxis tick={{ fontSize: 12 }} />
            <Tooltip contentStyle={{ borderRadius: 8, border: "1px solid #e2e8f0", fontSize: 13 }} />
            <Line
              type="monotone"
              dataKey="temp"
              stroke={COLORS.outdoor}
              strokeWidth={2}
              dot={false}
              name="Outdoor Temperature (°C)"
            />
          </LineChart>
        </ResponsiveContainer>
      </div>

      <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
        <h3 className="mb-4 text-slate-700">Meter Inventory</h3>
        <div className="flex items-center gap-3 rounded-lg bg-orange-50 p-4">
          <Zap className="h-8 w-8 text-[var(--c-savings)]" />
          <div>
            <p className="metric-value text-slate-800">{meterCount}</p>
            <p className="text-sm text-slate-500">Electricity meters</p>
          </div>
        </div>
      </div>
    </div>
  );
}

export default function EnergyDashboard() {
  const [tab, setTab] = useState<"bc1" | "bc4">("bc1");
  const { me, checked } = useStudyMe();
  // Building-level energy data: BC1 facility staff + admins only.
  const allowed = !!me && (me.roles.includes("admin") ||
    (me.roles.includes("facility_manager") && me.bc === "BC1"));
  if (!checked) {
    return <div className="p-8 text-slate-500">Loading…</div>;
  }
  if (!allowed) {
    return (
      <div className="mx-auto max-w-md rounded-2xl border border-slate-200 bg-white p-8 text-center shadow-sm">
        <h1 className="text-xl font-bold text-slate-800">Access restricted</h1>
        <p className="mt-2 text-sm text-slate-500">
          The energy dashboard is available to BC1 facility staff and administrators only.
        </p>
      </div>
    );
  }
  return (
    <div className="space-y-6">
      <BCTabs value={tab} onChange={setTab} />
      {tab === "bc1" ? (
        <BC1Dashboard />
      ) : (
        <div className="flex flex-col items-center justify-center rounded-xl border-2 border-dashed border-slate-200 p-16 text-center">
          <Activity className="h-16 w-16 text-slate-300" />
          <h3 className="mt-4 text-slate-500">BC4 energy data coming soon</h3>
          <p className="mt-2 max-w-md text-sm text-slate-400">
            Metered energy data for the Valencia apartments has not been
            onboarded yet. Once available, BC4 consumption will appear here
            with the same layout as BC1.
          </p>
        </div>
      )}
    </div>
  );
}
