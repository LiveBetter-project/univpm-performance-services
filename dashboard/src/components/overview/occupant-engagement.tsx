"use client";

import { useEffect, useState } from "react";
import { Thermometer, Droplets, Wind, BarChart3, TreePine } from "lucide-react";
import { formatNumber } from "@/lib/data";

interface SensorLatest {
  temperature_c: number | null;
  humidity_pct: number | null;
  co2_ppm: number | null;
  ts_utc: number;
}

interface VoteRow {
  id: number;
  created_at: string;
}

// Votes needed to grow one tree in the engagement visualisation.
const VOTES_PER_TREE = 5;

// Engagement strip for occupants: their room's latest live readings,
// their voting participation, and an illustrative feedback "forest".
export function OccupantEngagement() {
  const [latest, setLatest] = useState<SensorLatest | null>(null);
  const [sensorsChecked, setSensorsChecked] = useState(false);
  const [votes, setVotes] = useState<VoteRow[] | null>(null);

  useEffect(() => {
    fetch("/api/live-sensors", { cache: "no-store" })
      .then(r => (r.ok ? r.json() : null))
      .then(data => {
        if (!data) return;
        // Occupants are already scoped to their own room's devices —
        // pick the first site that has a live reading.
        for (const [key, val] of Object.entries(data)) {
          if (key === "exported_at" || key === "devices" || key === "error") continue;
          const site = val as { latest?: SensorLatest | null } | undefined;
          if (site && typeof site === "object" && site.latest) {
            setLatest(site.latest);
            break;
          }
        }
      })
      .catch(() => {})
      .finally(() => setSensorsChecked(true));

    fetch("/api/votes", { cache: "no-store" })
      .then(r => (r.ok ? r.json() : null))
      .then(data => { if (data?.votes) setVotes(data.votes); })
      .catch(() => {});
  }, []);

  const now = Date.now();
  const weekAgo = now - 7 * 24 * 60 * 60 * 1000;
  const totalVotes = votes?.length ?? 0;
  const weekVotes = votes
    ? votes.filter(v => new Date(v.created_at).getTime() >= weekAgo).length
    : 0;
  const trees = Math.floor(totalVotes / VOTES_PER_TREE);
  const progress = totalVotes % VOTES_PER_TREE;

  const lastSeen = latest?.ts_utc
    ? new Date(latest.ts_utc * 1000).toLocaleString("en-US", {
        month: "short", day: "numeric", hour: "2-digit", minute: "2-digit",
      })
    : null;

  return (
    <div className="space-y-4">
      <div>
        <h2 className="text-lg font-semibold text-slate-700">Your engagement</h2>
        <p className="mt-1 text-sm text-slate-500">Live conditions in your room and your feedback impact.</p>
      </div>

      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
        {/* Live room conditions */}
        <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
          <div className="flex items-center gap-2">
            <Thermometer className="h-5 w-5 text-[var(--c-comfort)]" />
            <h3 className="font-semibold text-slate-800">Your room right now</h3>
          </div>
          {latest ? (
            <>
              <div className="mt-3 grid grid-cols-3 gap-2 text-center">
                <div className="rounded-lg bg-slate-50 p-2">
                  <Thermometer className="mx-auto h-4 w-4 text-slate-400" />
                  <p className="metric-value mt-1 text-slate-800">
                    {latest.temperature_c !== null ? formatNumber(latest.temperature_c) : "—"}
                  </p>
                  <p className="text-xs text-slate-400">°C</p>
                </div>
                <div className="rounded-lg bg-slate-50 p-2">
                  <Droplets className="mx-auto h-4 w-4 text-slate-400" />
                  <p className="metric-value mt-1 text-slate-800">
                    {latest.humidity_pct !== null ? formatNumber(latest.humidity_pct) : "—"}
                  </p>
                  <p className="text-xs text-slate-400">% RH</p>
                </div>
                <div className="rounded-lg bg-slate-50 p-2">
                  <Wind className="mx-auto h-4 w-4 text-slate-400" />
                  <p className="metric-value mt-1 text-slate-800">
                    {latest.co2_ppm !== null ? formatNumber(latest.co2_ppm) : "—"}
                  </p>
                  <p className="text-xs text-slate-400">CO₂ ppm</p>
                </div>
              </div>
              {lastSeen && <p className="mt-2 text-xs text-slate-400">Last reading: {lastSeen}</p>}
            </>
          ) : (
            <p className="mt-3 text-sm text-slate-400">
              {sensorsChecked ? "No live readings available for your room yet." : "Loading…"}
            </p>
          )}
        </div>

        {/* Voting participation */}
        <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
          <div className="flex items-center gap-2">
            <BarChart3 className="h-5 w-5 text-[var(--c-comfort)]" />
            <h3 className="font-semibold text-slate-800">Your participation</h3>
          </div>
          <div className="mt-3 grid grid-cols-2 gap-2 text-center">
            <div className="rounded-lg bg-slate-50 p-2">
              <p className="metric-value mt-1 text-[var(--c-comfort)]">{votes ? weekVotes : "—"}</p>
              <p className="text-xs text-slate-500">votes this week</p>
            </div>
            <div className="rounded-lg bg-slate-50 p-2">
              <p className="metric-value mt-1 text-[var(--c-comfort)]">{votes ? totalVotes : "—"}</p>
              <p className="text-xs text-slate-500">votes total</p>
            </div>
          </div>
          <p className="mt-2 text-xs text-slate-400">
            Every vote helps the study understand real comfort in your building.
          </p>
        </div>

        {/* Feedback forest — illustrative gamification */}
        <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
          <div className="flex items-center gap-2">
            <TreePine className="h-5 w-5 text-emerald-600" />
            <h3 className="font-semibold text-slate-800">Your feedback forest</h3>
          </div>
          <div className="mt-3 flex items-center gap-3">
            <p className="text-3xl leading-none">
              {trees > 0 ? "🌳".repeat(Math.min(trees, 10)) : "🌱"}
            </p>
            <div>
              <p className="metric-value text-emerald-700">{trees}</p>
              <p className="text-xs text-slate-500">
                {trees === 1 ? "tree grown" : "trees grown"}
              </p>
            </div>
          </div>
          <div className="mt-3 h-2 overflow-hidden rounded-full bg-slate-100">
            <div
              className="h-full rounded-full bg-emerald-500 transition-all"
              style={{ width: `${(progress / VOTES_PER_TREE) * 100}%` }}
            />
          </div>
          <p className="mt-2 text-xs text-slate-400">
            {VOTES_PER_TREE - progress} more {VOTES_PER_TREE - progress === 1 ? "vote" : "votes"} to grow the next tree.
            Illustrative only — one tree per {VOTES_PER_TREE} votes, a playful way to
            visualise your engagement (a real tree absorbs ~21 kg of CO₂ per year).
          </p>
        </div>
      </div>
    </div>
  );
}
