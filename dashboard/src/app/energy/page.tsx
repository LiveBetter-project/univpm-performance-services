"use client";

import { useCallback, useEffect, useState } from "react";
import Link from "next/link";
import { LogIn, Zap } from "lucide-react";
import { useStudyMe } from "@/lib/use-study";

interface Reading {
  id: number;
  bc: string;
  month: string;
  site_label: string;
  kwh: string;
  source: string;
  uploaded_by: string;
  updated_at: string;
}

const inputCls =
  "rounded-lg border border-slate-200 px-3 py-2 text-sm focus:border-[var(--c-comfort)] focus:outline-none";

export default function EnergyPage() {
  const { me, checked } = useStudyMe();
  const [readings, setReadings] = useState<Reading[]>([]);
  const [loading, setLoading] = useState(false);
  const [msg, setMsg] = useState("");

  const [fMonth, setFMonth] = useState("");
  const [fBc, setFBc] = useState("");
  const [form, setForm] = useState({ bc: "", month: "", site_label: "", kwh: "" });

  const isAdmin = !!me?.roles.includes("admin");
  const canUpload = !!me && (isAdmin || me.roles.includes("facility_manager"));

  const load = useCallback(async () => {
    if (!me) return;
    setLoading(true);
    const qs = new URLSearchParams();
    if (isAdmin && fBc) qs.set("bc", fBc);
    if (fMonth) qs.set("month", fMonth);
    const res = await fetch(`/api/energy?${qs}`, { cache: "no-store" });
    if (res.ok) {
      const d = await res.json();
      setReadings(d.readings || []);
    }
    setLoading(false);
  }, [me, isAdmin, fBc, fMonth]);

  useEffect(() => { if (checked) load(); }, [checked, load]);

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    setMsg("");
    const res = await fetch("/api/energy", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        bc: isAdmin ? form.bc : undefined,
        month: form.month,
        site_label: form.site_label,
        kwh: Number(form.kwh),
      }),
    });
    const d = await res.json().catch(() => ({}));
    if (res.ok) {
      setMsg("Saved.");
      setForm({ bc: "", month: "", site_label: "", kwh: "" });
      load();
    } else {
      setMsg(d.error || "Upload failed.");
    }
  }

  if (!checked) return null;

  if (!me) {
    return (
      <div className="mx-auto max-w-2xl py-16 text-center">
        <Zap className="mx-auto h-10 w-10 text-slate-300" />
        <h1 className="mt-4 text-xl font-semibold text-slate-700">Energy data</h1>
        <p className="mt-2 text-sm text-slate-500">
          Monthly energy readings are available to facility managers and admins.
        </p>
        <Link href="/" className="mt-6 inline-flex items-center gap-2 rounded-lg bg-[var(--c-comfort)] px-4 py-2 text-sm font-semibold text-white">
          <LogIn className="h-4 w-4" /> Sign in
        </Link>
      </div>
    );
  }

  if (!canUpload) {
    return (
      <div className="mx-auto max-w-2xl py-16 text-center">
        <Zap className="mx-auto h-10 w-10 text-slate-300" />
        <h1 className="mt-4 text-xl font-semibold text-slate-700">Energy data</h1>
        <p className="mt-2 text-sm text-slate-500">
          Restricted to facility managers and admins.
        </p>
      </div>
    );
  }

  return (
    <div className="mx-auto max-w-6xl">
      <div className="mb-6">
        <h1 className="flex items-center gap-2 text-2xl font-bold text-slate-800">
          <Zap className="h-6 w-6 text-[var(--c-comfort)]" />
          Energy data
        </h1>
        <p className="mt-1 text-sm text-slate-500">
          Monthly meter readings per business case — feeds energy consumption forecasting.
          {isAdmin ? " Admin view: all business cases." : ` ${me.bc} only.`}
        </p>
      </div>

      <form onSubmit={submit}
        className="mb-6 flex flex-wrap items-end gap-3 rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
        {isAdmin && (
          <div>
            <label className="mb-1 block text-xs font-medium text-slate-600">Business case</label>
            <select value={form.bc} onChange={e => setForm({ ...form, bc: e.target.value })}
              className={inputCls} required>
              <option value="">Select…</option>
              <option value="BC1">BC1</option>
              <option value="BC4">BC4</option>
            </select>
          </div>
        )}
        <div>
          <label className="mb-1 block text-xs font-medium text-slate-600">Month</label>
          <input type="month" value={form.month} required
            onChange={e => setForm({ ...form, month: e.target.value })} className={inputCls} />
        </div>
        <div>
          <label className="mb-1 block text-xs font-medium text-slate-600">Meter / site label</label>
          <input type="text" value={form.site_label} required maxLength={128}
            placeholder="e.g. Building A main meter"
            onChange={e => setForm({ ...form, site_label: e.target.value })}
            className={inputCls} />
        </div>
        <div>
          <label className="mb-1 block text-xs font-medium text-slate-600">Consumption (kWh)</label>
          <input type="number" step="0.001" min="0" value={form.kwh} required
            onChange={e => setForm({ ...form, kwh: e.target.value })} className={inputCls} />
        </div>
        <button type="submit"
          className="rounded-lg bg-[var(--c-comfort)] px-4 py-2 text-sm font-semibold text-white hover:opacity-90">
          Save reading
        </button>
        {msg && <span className="text-sm text-slate-600">{msg}</span>}
      </form>

      <div className="mb-4 flex flex-wrap items-end gap-3">
        <div>
          <label className="mb-1 block text-xs font-medium text-slate-600">Filter month</label>
          <input type="month" value={fMonth}
            onChange={e => setFMonth(e.target.value)} className={inputCls} />
        </div>
        {isAdmin && (
          <div>
            <label className="mb-1 block text-xs font-medium text-slate-600">Business case</label>
            <select value={fBc} onChange={e => setFBc(e.target.value)} className={inputCls}>
              <option value="">All</option>
              <option value="BC1">BC1</option>
              <option value="BC4">BC4</option>
            </select>
          </div>
        )}
        <button onClick={load}
          className="rounded-lg border border-slate-200 bg-white px-4 py-2 text-sm font-medium text-slate-700 hover:bg-slate-50">
          Refresh
        </button>
      </div>

      <div className="overflow-hidden rounded-xl border border-slate-200 bg-white shadow-sm">
        <table className="w-full text-sm">
          <thead className="bg-slate-50 text-left text-xs font-semibold uppercase tracking-wide text-slate-500">
            <tr>
              <th className="px-4 py-3">Month</th>
              {isAdmin && <th className="px-4 py-3">BC</th>}
              <th className="px-4 py-3">Meter / site</th>
              <th className="px-4 py-3 text-right">kWh</th>
              <th className="px-4 py-3">Uploaded by</th>
              <th className="px-4 py-3">Updated</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100">
            {loading && (
              <tr><td colSpan={6} className="px-4 py-8 text-center text-slate-400">Loading…</td></tr>
            )}
            {!loading && readings.length === 0 && (
              <tr><td colSpan={6} className="px-4 py-8 text-center text-slate-400">
                No readings yet — upload the first monthly value above.
              </td></tr>
            )}
            {!loading && readings.map(r => (
              <tr key={r.id} className="hover:bg-slate-50">
                <td className="px-4 py-2.5 font-medium text-slate-800">{r.month}</td>
                {isAdmin && <td className="px-4 py-2.5 text-slate-600">{r.bc}</td>}
                <td className="px-4 py-2.5 text-slate-700">{r.site_label}</td>
                <td className="px-4 py-2.5 text-right font-semibold text-slate-800">
                  {Number(r.kwh).toLocaleString(undefined, { maximumFractionDigits: 1 })}
                </td>
                <td className="px-4 py-2.5 text-slate-500">{r.uploaded_by}</td>
                <td className="px-4 py-2.5 text-slate-500">
                  {new Date(r.updated_at).toLocaleDateString()}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
