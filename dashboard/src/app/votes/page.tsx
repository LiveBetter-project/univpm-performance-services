"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import { BarChart3, LogIn } from "lucide-react";
import { formatCET } from "@/lib/tz";

interface Me {
  bc: string;
  roles: string[];
  display_name: string;
}

interface VoteRow {
  id: number;
  business_case: string;
  apartment: string;
  room: string;
  voter: string | null;
  participant_no: number | null;
  thermal: number;
  visual: number;
  acoustic: number;
  air_quality: number;
  general: number;
  comment: string;
  legacy: number;
  created_at: string;
}

const SCALE_COLORS: Record<number, string> = {
  [-3]: "text-blue-600", [-2]: "text-blue-500", [-1]: "text-blue-400",
  0: "text-slate-500",
  1: "text-amber-500", 2: "text-orange-500", 3: "text-red-500",
};

function rating(v: number) {
  const cls = SCALE_COLORS[v] ?? "text-slate-600";
  return <span className={`font-semibold ${cls}`}>{v > 0 ? `+${v}` : v}</span>;
}

export default function VotesPage() {
  const [me, setMe] = useState<Me | null>(null);
  const [authChecked, setAuthChecked] = useState(false);
  const [votes, setVotes] = useState<VoteRow[]>([]);
  const [scope, setScope] = useState<string>("");
  const [loading, setLoading] = useState(false);
  const [fBc, setFBc] = useState("");
  const [fApt, setFApt] = useState("");
  const [fRoom, setFRoom] = useState("");
  const [fFrom, setFFrom] = useState("");
  const [fTo, setFTo] = useState("");

  useEffect(() => {
    fetch("/api/auth/me")
      .then(r => (r.ok ? r.json() : null))
      .then(async data => {
        setMe(data);
        if (!data) return;
        setLoading(true);
        const res = await fetch("/api/votes?limit=1000");
        if (res.ok) {
          const d = await res.json();
          setVotes(d.votes);
          setScope(d.scope);
        }
        setLoading(false);
      })
      .catch(() => setMe(null))
      .finally(() => setAuthChecked(true));
  }, []);

  if (!authChecked || loading) {
    return <div className="p-8 text-slate-500">Loading…</div>;
  }

  if (!me) {
    return (
      <div className="mx-auto max-w-md rounded-2xl border border-slate-200 bg-white p-8 text-center shadow-sm">
        <LogIn className="mx-auto h-8 w-8 text-[var(--c-comfort)]" />
        <h1 className="mt-3 text-xl font-bold text-slate-800">Sign in required</h1>
        <Link href="/" className="mt-4 inline-block rounded-lg bg-[var(--c-comfort)] px-4 py-2 text-sm font-semibold text-white hover:opacity-90">
          Go to sign in
        </Link>
      </div>
    );
  }

  const isAdmin = me.roles.includes("admin");
  const isFM = me.roles.includes("facility_manager") || isAdmin;

  const apartments = [...new Set(votes.map(v => v.apartment))].sort();
  const rooms = [...new Set(
    votes.filter(v => !fApt || v.apartment === fApt).map(v => v.room)
  )].sort();

  const filtered = votes.filter(v => {
    if (fBc && v.business_case !== fBc) return false;
    if (fApt && v.apartment !== fApt) return false;
    if (fRoom && v.room !== fRoom) return false;
    const t = new Date(v.created_at).getTime();
    if (fFrom && t < new Date(fFrom).getTime()) return false;
    if (fTo && t > new Date(fTo).getTime() + 86400000) return false;
    return true;
  });

  function downloadCsv() {
    const esc = (s: unknown) => `"${String(s ?? "").replace(/"/g, '""')}"`;
    const header = "time,bc,apartment,room,voter,participant_no,thermal,visual,acoustic,air_quality,general,comment";
    const rows = filtered.map(v => [
      v.created_at, v.business_case, v.apartment, v.room, v.voter ?? "",
      v.participant_no ?? "", v.thermal, v.visual, v.acoustic, v.air_quality,
      v.general, v.comment,
    ].map(esc).join(","));
    const blob = new Blob([[header, ...rows].join("\n")], { type: "text/csv" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `votes_${new Date().toISOString().slice(0, 10)}.csv`;
    a.click();
    URL.revokeObjectURL(a.href);
  }

  const hasFilters = !!(fBc || fApt || fRoom || fFrom || fTo);

  return (
    <div className="mx-auto max-w-6xl">
      <div className="mb-6 flex items-center justify-between">
        <div>
          <h1 className="flex items-center gap-2 text-2xl font-bold text-slate-800">
            <BarChart3 className="h-6 w-6 text-[var(--c-comfort)]" />
            Comfort votes
          </h1>
          <p className="mt-1 text-sm text-slate-500">
            {scope === "all"
              ? "All votes across both business cases (admin view)"
              : scope === "bc"
                ? `All ${me.bc} votes (facility manager view)`
                : `Your votes — ${me.display_name}`}
          </p>
        </div>
        {me.roles.includes("occupant") && (
          <Link
            href="/vote"
            className="rounded-lg bg-[var(--c-comfort)] px-4 py-2 text-sm font-semibold text-white hover:opacity-90"
          >
            New vote
          </Link>
        )}
      </div>

      {isFM && (
        <div className="mb-4 flex flex-wrap items-end gap-3 rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
          {isAdmin && (
          <div>
            <label className="mb-1 block text-xs font-medium text-slate-600">Business case</label>
            <select value={fBc} onChange={e => { setFBc(e.target.value); setFApt(""); setFRoom(""); }}
              className="rounded-lg border border-slate-200 px-3 py-2 text-sm focus:border-[var(--c-comfort)] focus:outline-none">
              <option value="">All</option>
              <option value="BC1">BC1</option>
              <option value="BC4">BC4</option>
            </select>
          </div>
          )}
          <div>
            <label className="mb-1 block text-xs font-medium text-slate-600">Apartment</label>
            <select value={fApt} onChange={e => { setFApt(e.target.value); setFRoom(""); }}
              className="rounded-lg border border-slate-200 px-3 py-2 text-sm focus:border-[var(--c-comfort)] focus:outline-none">
              <option value="">All</option>
              {apartments.map(a => <option key={a} value={a}>{a}</option>)}
            </select>
          </div>
          <div>
            <label className="mb-1 block text-xs font-medium text-slate-600">Room</label>
            <select value={fRoom} onChange={e => setFRoom(e.target.value)}
              className="rounded-lg border border-slate-200 px-3 py-2 text-sm focus:border-[var(--c-comfort)] focus:outline-none">
              <option value="">All</option>
              {rooms.map(r => <option key={r} value={r}>{r}</option>)}
            </select>
          </div>
          <div>
            <label className="mb-1 block text-xs font-medium text-slate-600">From</label>
            <input type="date" value={fFrom} onChange={e => setFFrom(e.target.value)}
              className="rounded-lg border border-slate-200 px-3 py-2 text-sm focus:border-[var(--c-comfort)] focus:outline-none" />
          </div>
          <div>
            <label className="mb-1 block text-xs font-medium text-slate-600">To</label>
            <input type="date" value={fTo} onChange={e => setFTo(e.target.value)}
              className="rounded-lg border border-slate-200 px-3 py-2 text-sm focus:border-[var(--c-comfort)] focus:outline-none" />
          </div>
          {hasFilters && (
            <button onClick={() => { setFBc(""); setFApt(""); setFRoom(""); setFFrom(""); setFTo(""); }}
              className="rounded-lg border border-slate-200 px-3 py-2 text-sm text-slate-600 hover:border-slate-300">
              Reset
            </button>
          )}
          <button onClick={downloadCsv} disabled={filtered.length === 0}
            className="ml-auto rounded-lg bg-[var(--c-comfort)] px-4 py-2 text-sm font-semibold text-white hover:opacity-90 disabled:opacity-50">
            Download CSV ({filtered.length})
          </button>
        </div>
      )}

      <div className="overflow-x-auto rounded-xl border border-slate-200 bg-white">
        <table className="w-full text-sm">
          <thead>
            <tr className="border-b border-slate-200 bg-slate-50 text-left text-xs uppercase tracking-wide text-slate-500">
              <th className="px-3 py-2">Time</th>
              {isFM && <th className="px-3 py-2">Voter</th>}
              <th className="px-3 py-2">BC</th>
              <th className="px-3 py-2">Apartment</th>
              <th className="px-3 py-2">Room</th>
              <th className="px-3 py-2 text-center">Thermal</th>
              <th className="px-3 py-2 text-center">Visual</th>
              <th className="px-3 py-2 text-center">Acoustic</th>
              <th className="px-3 py-2 text-center">Air</th>
              <th className="px-3 py-2 text-center">General</th>
              <th className="px-3 py-2">Comment</th>
            </tr>
          </thead>
          <tbody>
            {filtered.length === 0 && (
              <tr><td colSpan={isFM ? 11 : 10} className="px-3 py-8 text-center text-slate-400">
                No votes{hasFilters ? " match the current filters" : " yet"}.
              </td></tr>
            )}
            {filtered.map(v => (
              <tr key={v.id} className="border-b border-slate-100 last:border-0 hover:bg-slate-50">
                <td className="whitespace-nowrap px-3 py-2 text-xs text-slate-500">
                  {formatCET(new Date(v.created_at))}
                </td>
                {isFM && (
                  <td className="whitespace-nowrap px-3 py-2 text-xs">
                    {v.voter ?? <span className="text-slate-400">legacy</span>}
                    {v.participant_no ? ` · P${String(v.participant_no).padStart(2, "0")}` : ""}
                  </td>
                )}
                <td className="px-3 py-2">{v.business_case}</td>
                <td className="px-3 py-2">{v.apartment}</td>
                <td className="px-3 py-2 font-medium">{v.room}</td>
                <td className="px-3 py-2 text-center">{rating(v.thermal)}</td>
                <td className="px-3 py-2 text-center">{rating(v.visual)}</td>
                <td className="px-3 py-2 text-center">{rating(v.acoustic)}</td>
                <td className="px-3 py-2 text-center">{rating(v.air_quality)}</td>
                <td className="px-3 py-2 text-center font-semibold text-slate-700">{v.general}</td>
                <td className="max-w-xs px-3 py-2 text-xs text-slate-600">{v.comment || "—"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="mt-2 text-xs text-slate-400">
        Showing {filtered.length} of {votes.length} votes{votes.length >= 1000 ? " (limit reached)" : ""}.
      </p>
    </div>
  );
}
