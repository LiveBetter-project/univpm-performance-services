"use client";

import { useEffect, useState, useCallback } from "react";
import Link from "next/link";
import { FileText, LogIn, Printer } from "lucide-react";
import {
  LineChart, Line, BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip,
  ResponsiveContainer,
} from "recharts";
import { useStudyMe } from "@/lib/use-study";
import { REPORT_I18N, leaningLabel, type ReportLang } from "@/lib/report-i18n";

interface StatResult {
  avg: number;
  min: number;
  max: number;
  n: number;
}

interface ReportData {
  bc: string;
  from: string;
  to: string;
  generatedAt: string;
  votes: {
    count: number;
    domains: Record<string, { avg: number | null; n: number }>;
    distribution: Record<string, number>;
  };
  sensors: {
    rows: number;
    temp: StatResult | null;
    rh: StatResult | null;
    co2: StatResult | null;
    timeline: { day: string; temp: number }[];
  } | null;
  sensorNote: string | null;
}

function isoDay(d: Date): string {
  return d.toISOString().slice(0, 10);
}

export default function ReportsPage() {
  const { me, checked } = useStudyMe();
  const [lang, setLang] = useState<ReportLang>("en");
  const [period, setPeriod] = useState<"week" | "month" | "custom">("week");
  const [customFrom, setCustomFrom] = useState("");
  const [customTo, setCustomTo] = useState("");
  const [bcSel, setBcsSel] = useState("");
  const [data, setData] = useState<ReportData | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const isAdmin = !!me && me.roles.includes("admin");
  const staff = !!me && (isAdmin || me.roles.includes("facility_manager"));
  const t = REPORT_I18N[lang];

  const generate = useCallback(async () => {
    if (!me) return;
    const now = new Date();
    let from: string, to: string;
    if (period === "week") {
      to = isoDay(now);
      from = isoDay(new Date(now.getTime() - 6 * 86400000));
    } else if (period === "month") {
      to = isoDay(now);
      from = isoDay(new Date(now.getTime() - 29 * 86400000));
    } else {
      if (!customFrom || !customTo) return;
      from = customFrom;
      to = customTo;
    }
    setLoading(true);
    setError("");
    try {
      const bc = isAdmin && bcSel ? bcSel : me.bc;
      const res = await fetch(`/api/reports/data?bc=${bc}&from=${from}&to=${to}`, { cache: "no-store" });
      if (!res.ok) throw new Error(String(res.status));
      setData(await res.json());
    } catch {
      setError("err");
      setData(null);
    } finally {
      setLoading(false);
    }
  }, [me, period, customFrom, customTo, bcSel, isAdmin]);

  // Auto-generate the default (last week) report once the session resolves.
  useEffect(() => {
    if (staff && !data && !loading) generate();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [staff, checked]);

  if (!checked) {
    return <div className="p-8 text-slate-500">{t.loading}</div>;
  }

  if (!me) {
    return (
      <div className="mx-auto max-w-md rounded-2xl border border-slate-200 bg-white p-8 text-center shadow-sm">
        <LogIn className="mx-auto h-8 w-8 text-[var(--c-comfort)]" />
        <h1 className="mt-3 text-xl font-bold text-slate-800">{t.signInRequired}</h1>
        <Link href="/" className="mt-4 inline-block rounded-lg bg-[var(--c-comfort)] px-4 py-2 text-sm font-semibold text-white hover:opacity-90">
          Go to sign in
        </Link>
      </div>
    );
  }

  if (!staff) {
    return (
      <div className="mx-auto max-w-md rounded-2xl border border-slate-200 bg-white p-8 text-center shadow-sm">
        <FileText className="mx-auto h-8 w-8 text-slate-400" />
        <h1 className="mt-3 text-xl font-bold text-slate-800">{t.title}</h1>
        <p className="mt-2 text-sm text-slate-500">{t.staffOnly}</p>
      </div>
    );
  }

  const fmtDate = (iso: string) =>
    new Date(iso.length === 10 ? `${iso}T00:00:00` : iso).toLocaleDateString(
      lang === "hu" ? "hu-HU" : lang === "it" ? "it-IT" : lang === "es" ? "es-ES" : "en-GB",
      { year: "numeric", month: "long", day: "numeric" }
    );

  const distData = data
    ? Object.entries(data.votes.distribution).map(([v, n]) => ({ value: Number(v), votes: n }))
    : [];

  const domainKeys = ["thermal", "visual", "acoustic", "air_quality", "general"] as const;

  return (
    <div className="space-y-4">
      {/* Controls — never printed */}
      <div className="no-print flex flex-wrap items-end gap-3 rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
        <div>
          <label className="block text-xs font-medium text-slate-500">{t.period}</label>
          <select
            value={period}
            onChange={e => setPeriod(e.target.value as typeof period)}
            className="mt-1 rounded-lg border border-slate-200 bg-slate-50 px-3 py-1.5 text-sm text-slate-800"
          >
            <option value="week">{t.lastWeek}</option>
            <option value="month">{t.lastMonth}</option>
            <option value="custom">{t.customRange}</option>
          </select>
        </div>
        {period === "custom" && (
          <>
            <div>
              <label className="block text-xs font-medium text-slate-500">{t.from}</label>
              <input
                type="date"
                value={customFrom}
                onChange={e => setCustomFrom(e.target.value)}
                className="mt-1 rounded-lg border border-slate-200 bg-slate-50 px-3 py-1.5 text-sm text-slate-800"
              />
            </div>
            <div>
              <label className="block text-xs font-medium text-slate-500">{t.to}</label>
              <input
                type="date"
                value={customTo}
                onChange={e => setCustomTo(e.target.value)}
                className="mt-1 rounded-lg border border-slate-200 bg-slate-50 px-3 py-1.5 text-sm text-slate-800"
              />
            </div>
          </>
        )}
        {isAdmin && (
          <div>
            <label className="block text-xs font-medium text-slate-500">{t.businessCase}</label>
            <select
              value={bcSel || me.bc}
              onChange={e => setBcsSel(e.target.value)}
              className="mt-1 rounded-lg border border-slate-200 bg-slate-50 px-3 py-1.5 text-sm text-slate-800"
            >
              <option value="BC1">BC1</option>
              <option value="BC4">BC4</option>
            </select>
          </div>
        )}
        <div>
          <label className="block text-xs font-medium text-slate-500">{t.language}</label>
          <select
            value={lang}
            onChange={e => setLang(e.target.value as ReportLang)}
            className="mt-1 rounded-lg border border-slate-200 bg-slate-50 px-3 py-1.5 text-sm text-slate-800"
          >
            <option value="en">English</option>
            <option value="it">Italiano</option>
            <option value="es">Español</option>
            <option value="hu">Magyar</option>
          </select>
        </div>
        <button
          onClick={generate}
          disabled={loading}
          className="btn rounded-lg bg-[var(--c-comfort)] px-4 py-1.5 text-sm font-semibold text-white hover:opacity-90 disabled:opacity-50"
        >
          {t.generate}
        </button>
        {data && (
          <button
            onClick={() => window.print()}
            className="btn inline-flex items-center gap-2 rounded-lg border border-slate-300 px-4 py-1.5 text-sm font-semibold text-slate-700 hover:border-[var(--c-comfort)] hover:text-[var(--c-comfort)]"
          >
            <Printer className="h-4 w-4" /> {t.print}
          </button>
        )}
      </div>

      {loading && <div className="no-print p-4 text-slate-500">{t.loading}</div>}
      {error && !loading && <div className="no-print p-4 text-red-500">{t.noData}</div>}

      {/* Report sheet */}
      {data && !loading && (
        <div className="report-sheet mx-auto max-w-[210mm] rounded-2xl border border-slate-200 bg-white p-8 shadow-sm print:rounded-none print:border-0 print:p-0 print:shadow-none">
          {/* Header */}
          <header className="flex items-start justify-between border-b-2 border-slate-800 pb-4">
            <div>
              <p className="text-2xl font-bold tracking-tight text-slate-900">
                Live<span className="text-[var(--c-comfort)]">Better</span>
              </p>
              <h1 className="mt-1 text-xl font-semibold text-slate-800 print:text-lg">{t.title}</h1>
              <p className="text-sm italic text-slate-500 print:text-xs">{t.subtitle}</p>
            </div>
            <div className="text-right text-sm text-slate-600 print:text-xs">
              <p><span className="font-medium">{t.businessCase}:</span> {data.bc}</p>
              <p><span className="font-medium">{t.period}:</span> {fmtDate(data.from)} — {fmtDate(data.to)}</p>
              <p><span className="font-medium">{t.generatedAt}:</span> {fmtDate(data.generatedAt.slice(0, 10))}</p>
            </div>
          </header>
          <p className="mt-2 text-xs italic text-slate-400 print:text-[10px]">{t.autoGenerated}</p>

          {/* Key metrics */}
          <section className="mt-4">
            <h2 className="text-sm font-semibold uppercase tracking-wide text-slate-500 print:text-xs">
              {t.keyMetrics}
            </h2>
            <div className="mt-2 grid grid-cols-4 gap-3">
              <Metric
                label={t.temperature}
                stat={data.sensors?.temp ?? null}
                unit="°C"
                labels={t}
              />
              <Metric
                label={t.humidity}
                stat={data.sensors?.rh ?? null}
                unit="%"
                labels={t}
              />
              <Metric
                label={t.co2}
                stat={data.sensors?.co2 ?? null}
                unit=" ppm"
                labels={t}
              />
              <div className="rounded-lg border border-slate-200 p-3 print:rounded-none print:p-2">
                <p className="text-xs font-medium text-slate-500 print:text-[10px]">{t.votesCast}</p>
                <p className="mt-1 text-xl font-bold text-slate-800 print:text-base">{data.votes.count}</p>
              </div>
            </div>
            {data.sensorNote === "bc1_live_only" && (
              <p className="mt-2 text-xs text-slate-500 print:text-[10px]">{t.bc1SensorNote}</p>
            )}
          </section>

          {/* Charts */}
          {data.sensors && data.sensors.timeline.length > 1 && (
            <section className="mt-4 grid grid-cols-2 gap-4 print:gap-2">
              <div>
                <h3 className="text-xs font-semibold text-slate-600 print:text-[10px]">{t.chartTempTitle}</h3>
                <ResponsiveContainer width="100%" height={140}>
                  <LineChart data={data.sensors.timeline} margin={{ top: 6, right: 4, bottom: 0, left: -22 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis dataKey="day" tick={{ fontSize: 9 }} tickFormatter={d => d.slice(5)} />
                    <YAxis tick={{ fontSize: 9 }} domain={["auto", "auto"]} />
                    <Tooltip />
                    <Line type="monotone" dataKey="temp" stroke="#2196f3" strokeWidth={1.5} dot={false} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
              <div>
                <h3 className="text-xs font-semibold text-slate-600 print:text-[10px]">{t.chartVotesTitle}</h3>
                <ResponsiveContainer width="100%" height={140}>
                  <BarChart data={distData} margin={{ top: 6, right: 4, bottom: 0, left: -28 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis dataKey="value" tick={{ fontSize: 9 }} />
                    <YAxis tick={{ fontSize: 9 }} allowDecimals={false} />
                    <Tooltip />
                    <Bar dataKey="votes" fill="#4caf50" />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </section>
          )}
          {(!data.sensors || data.sensors.timeline.length <= 1) && data.votes.count > 0 && (
            <section className="mt-4">
              <h3 className="text-xs font-semibold text-slate-600 print:text-[10px]">{t.chartVotesTitle}</h3>
              <ResponsiveContainer width="100%" height={130}>
                <BarChart data={distData} margin={{ top: 6, right: 4, bottom: 0, left: -28 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis dataKey="value" tick={{ fontSize: 9 }} />
                  <YAxis tick={{ fontSize: 9 }} allowDecimals={false} />
                  <Tooltip />
                  <Bar dataKey="votes" fill="#4caf50" />
                </BarChart>
              </ResponsiveContainer>
            </section>
          )}

          {/* Comfort summary */}
          <section className="mt-4">
            <h2 className="text-sm font-semibold uppercase tracking-wide text-slate-500 print:text-xs">
              {t.comfortSummary}
            </h2>
            {data.votes.count === 0 ? (
              <p className="mt-2 text-sm text-slate-500 print:text-xs">{t.noVotes}</p>
            ) : (
              <>
                <table className="mt-2 w-full border-collapse text-sm print:text-xs">
                  <thead>
                    <tr className="border-b border-slate-300 text-left text-xs text-slate-500 print:text-[10px]">
                      <th className="py-1 pr-4 font-medium">{t.domain}</th>
                      <th className="py-1 pr-4 font-medium">{t.meanVote}</th>
                      <th className="py-1 font-medium">{t.leaning}</th>
                    </tr>
                  </thead>
                  <tbody>
                    {domainKeys.map(key => {
                      const d = data.votes.domains[key];
                      const labels = t.domains[key];
                      if (!d || d.avg === null) return null;
                      const leaning = leaningLabel(d.avg, labels, t.comfortable);
                      return (
                        <tr key={key} className="border-b border-slate-100">
                          <td className="py-1 pr-4 font-medium text-slate-700">{labels.name}</td>
                          <td className="py-1 pr-4 text-slate-800">
                            {d.avg > 0 ? `+${d.avg.toFixed(2)}` : d.avg.toFixed(2)}
                          </td>
                          <td className="py-1 text-slate-600">{leaning}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
                <p className="mt-2 text-xs italic text-slate-400 print:text-[10px]">{t.scaleLegend}</p>
              </>
            )}
          </section>

          {/* Footer */}
          <footer className="mt-6 border-t border-slate-200 pt-3 text-xs text-slate-400 print:text-[10px]">
            <p>{t.footerSource}</p>
            <p className="mt-1">{t.footerProject} · {t.generatedAt}: {new Date(data.generatedAt).toLocaleString()}</p>
          </footer>
        </div>
      )}
    </div>
  );
}

function Metric({
  label, stat, unit, labels,
}: {
  label: string;
  stat: StatResult | null;
  unit: string;
  labels: { avg: string; min: string; max: string };
}) {
  return (
    <div className="rounded-lg border border-slate-200 p-3 print:rounded-none print:p-2">
      <p className="text-xs font-medium text-slate-500 print:text-[10px]">{label}</p>
      {stat ? (
        <>
          <p className="mt-1 text-xl font-bold text-slate-800 print:text-base">
            {stat.avg.toFixed(1)}
            <span className="text-sm font-normal text-slate-500">{unit}</span>
          </p>
          <p className="text-[11px] text-slate-400 print:text-[9px]">
            {labels.min} {stat.min.toFixed(1)} · {labels.max} {stat.max.toFixed(1)}
          </p>
        </>
      ) : (
        <p className="mt-1 text-xl font-bold text-slate-300 print:text-base">—</p>
      )}
    </div>
  );
}
