"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import { ClipboardList, Send, LogIn, ShieldCheck, PauseCircle, Eye } from "lucide-react";

interface Me {
  id: number;
  username: string;
  display_name: string;
  bc: string;
  participant_no: number | null;
  roles: string[];
  rooms: { id: number; name: string; apartment: string; bc: string }[];
  voting_enabled?: boolean;
}

// Admin-only control to pause/resume voting study-wide.
function AdminVotingToggle() {
  const [enabled, setEnabled] = useState<boolean | null>(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    fetch("/api/admin/voting-enabled")
      .then(r => (r.ok ? r.json() : null))
      .then(d => { if (d) setEnabled(!!d.voting_enabled); })
      .catch(() => {});
  }, []);

  async function toggle() {
    if (enabled === null || busy) return;
    setBusy(true);
    try {
      const res = await fetch("/api/admin/voting-enabled", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ enabled: !enabled }),
      });
      const data = await res.json().catch(() => ({}));
      if (res.ok) setEnabled(!!data.voting_enabled);
    } catch {
      // ignore — the toggle simply stays unchanged
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="mb-6 rounded-xl border border-amber-200 bg-amber-50 p-4">
      <div className="flex flex-wrap items-center gap-3">
        <ShieldCheck className="h-5 w-5 text-amber-600" />
        <div className="flex-1">
          <p className="text-sm font-semibold text-amber-800">Admin — voting control</p>
          <p className="text-xs text-amber-700">
            {enabled === null
              ? "Loading current state…"
              : enabled
                ? "Voting is currently open for all participants."
                : "Voting is currently paused for all participants."}
          </p>
        </div>
        <button
          type="button"
          onClick={toggle}
          disabled={enabled === null || busy}
          className={`rounded-lg px-4 py-2 text-sm font-semibold text-white transition-opacity hover:opacity-90 disabled:opacity-50 ${
            enabled ? "bg-[var(--c-alert)]" : "bg-emerald-600"
          }`}
        >
          {busy ? "Saving…" : enabled ? "Pause voting" : "Resume voting"}
        </button>
      </div>
    </div>
  );
}

const DOMAINS = [
  {
    key: "thermal", label: "Thermal comfort", lo: "Too cold", hi: "Too hot", slider: "slider-thermal",
    steps: ["Much too cold", "Too cold", "Slightly too cold", "Comfortable", "Slightly too hot", "Too hot", "Much too hot"],
    negColor: "#2563eb", posColor: "#ef4444",
  },
  {
    key: "visual", label: "Visual comfort", lo: "Too dark", hi: "Too bright", slider: "slider-visual",
    steps: ["Much too dark", "Too dark", "Slightly too dark", "Comfortable", "Slightly too bright", "Too bright", "Much too bright"],
    negColor: "#334155", posColor: "#ca8a04",
  },
  {
    key: "acoustic", label: "Acoustic comfort", lo: "Quiet", hi: "Noisy", slider: "slider-acoustic",
    steps: ["Very quiet", "Quiet", "A bit quiet", "Neutral / Acceptable", "A bit noisy", "Noisy", "Very noisy"],
    negColor: "#059669", posColor: "#ef4444",
  },
  {
    key: "air_quality", label: "Air quality", lo: "Stale / poor", hi: "Fresh / excellent", slider: "slider-airq",
    steps: ["Very stale", "Stale", "A bit stale", "Neutral / Acceptable", "A bit fresh", "Fresh", "Very fresh"],
    negColor: "#ef4444", posColor: "#059669",
  },
] as const;

// Edge emojis (-3 / +3) for each domain scale.
const DOMAIN_EMOJIS: Record<(typeof DOMAINS)[number]["key"], { lo: string; hi: string }> = {
  thermal: { lo: "🥶", hi: "🔥" },
  visual: { lo: "🌚", hi: "🌞" },
  acoustic: { lo: "🤫", hi: "😫" },
  air_quality: { lo: "🤢", hi: "💨" },
};

type Ratings = Record<(typeof DOMAINS)[number]["key"], number | null> & {
  general: number | null;
};

const EMPTY: Ratings = { thermal: null, visual: null, acoustic: null, air_quality: null, general: null };

export default function VotePage() {
  const [me, setMe] = useState<Me | null>(null);
  const [authChecked, setAuthChecked] = useState(false);
  const [ratings, setRatings] = useState<Ratings>(EMPTY);
  const [roomId, setRoomId] = useState<number | "">("");
  const [comment, setComment] = useState("");
  const [status, setStatus] = useState<"idle" | "sending" | "done" | "error">("idle");
  const [error, setError] = useState("");

  useEffect(() => {
    fetch("/api/auth/me")
      .then(r => (r.ok ? r.json() : null))
      .then(data => {
        setMe(data);
        if (data?.rooms?.length === 1) setRoomId(data.rooms[0].id);
      })
      .catch(() => setMe(null))
      .finally(() => setAuthChecked(true));
  }, []);

  const canVote = me?.roles.includes("occupant");
  const isAdmin = me?.roles.includes("admin");
  // Admins without the occupant role see the form read-only, as occupants do.
  const preview = !!isAdmin && !canVote;
  const votingOpen = me?.voting_enabled !== false;
  const roomLocked = me && me.rooms.length === 1;

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    setError("");
    if (!me || !canVote) return;
    if (me.rooms.length > 1 && !roomId) {
      setError("Please select a room");
      return;
    }
    if (Object.values(ratings).some(v => v === null)) {
      setError("Please answer all questions");
      return;
    }
    if (!comment.trim()) {
      setError("Please describe your thermal comfort");
      return;
    }
    setStatus("sending");
    try {
      const res = await fetch("/api/vote", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          ...(me.rooms.length > 1 ? { room_id: Number(roomId) } : {}),
          thermal: ratings.thermal,
          visual: ratings.visual,
          acoustic: ratings.acoustic,
          air_quality: ratings.air_quality,
          general: ratings.general,
          comment: comment.trim(),
        }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        setError(data.error || `Error ${res.status}`);
        setStatus("error");
        return;
      }
      setStatus("done");
      setRatings(EMPTY);
      setComment("");
      if (me.rooms.length > 1) setRoomId("");
    } catch {
      setError("Network error — please try again");
      setStatus("error");
    }
  }

  if (!authChecked) {
    return <div className="p-8 text-slate-500">Loading…</div>;
  }

  if (!me) {
    return (
      <div className="mx-auto max-w-md rounded-2xl border border-slate-200 bg-white p-8 text-center shadow-sm">
        <LogIn className="mx-auto h-8 w-8 text-[var(--c-comfort)]" />
        <h1 className="mt-3 text-xl font-bold text-slate-800">Sign in required</h1>
        <p className="mt-2 text-sm text-slate-500">
          Enter your participant access code on the login page to submit comfort feedback.
        </p>
        <Link
          href="/"
          className="mt-4 inline-block rounded-lg bg-[var(--c-comfort)] px-4 py-2 text-sm font-semibold text-white hover:opacity-90"
        >
          Go to sign in
        </Link>
      </div>
    );
  }

  if (!canVote && !preview) {
    return (
      <div className="mx-auto max-w-md rounded-2xl border border-slate-200 bg-white p-8 text-center shadow-sm">
        <ClipboardList className="mx-auto h-8 w-8 text-slate-400" />
        <h1 className="mt-3 text-xl font-bold text-slate-800">Voting unavailable</h1>
        <p className="mt-2 text-sm text-slate-500">
          Your account ({me.display_name}) does not have the occupant role.
        </p>
      </div>
    );
  }

  if (canVote && !votingOpen) {
    return (
      <div className="mx-auto max-w-2xl">
        {isAdmin && <AdminVotingToggle />}
        <div className="rounded-2xl border border-slate-200 bg-white p-8 text-center shadow-sm">
          <PauseCircle className="mx-auto h-8 w-8 text-amber-500" />
          <h1 className="mt-3 text-xl font-bold text-slate-800">Voting is currently paused</h1>
          <p className="mt-2 text-sm text-slate-500">
            The study team has temporarily paused comfort feedback collection.
            Please check back later — thank you for your patience.
          </p>
        </div>
      </div>
    );
  }

  return (
    <div className="mx-auto max-w-2xl">
      {isAdmin && <AdminVotingToggle />}
      {preview && (
        <div className="mb-6 flex items-center gap-2 rounded-xl border border-slate-200 bg-slate-50 p-3 text-sm text-slate-500">
          <Eye className="h-4 w-4" />
          Admin preview — this is the form occupants see. Inputs are disabled.
        </div>
      )}
      <div className="mb-6">
        <h1 className="flex items-center gap-2 text-2xl font-bold text-slate-800">
          <ClipboardList className="h-6 w-6 text-[var(--c-comfort)]" />
          Comfort feedback
        </h1>
        <p className="mt-1 text-sm text-slate-500">
          {me.bc} · {me.display_name}
          {me.participant_no ? ` · Participant ${String(me.participant_no).padStart(2, "0")}` : ""}
        </p>
      </div>

      <form onSubmit={submit} className="space-y-5">
        <fieldset disabled={preview} className="space-y-5">
        {/* Location context — resolved from account, not selectable across scope */}
        <div className="rounded-xl border border-slate-200 bg-white p-4">
          <p className="text-xs font-semibold uppercase tracking-wide text-slate-400">Location</p>
          {roomLocked ? (
            <p className="mt-1 text-sm font-medium text-slate-700">
              {me.rooms[0].apartment} — {me.rooms[0].name}
            </p>
          ) : (
            <select
              value={roomId}
              onChange={e => setRoomId(Number(e.target.value))}
              className="mt-1 w-full rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-sm text-slate-800 focus:outline-none focus:ring-2 focus:ring-[var(--c-comfort)]"
            >
              <option value="">Select room…</option>
              {me.rooms.map(r => (
                <option key={r.id} value={r.id}>{r.apartment} — {r.name}</option>
              ))}
            </select>
          )}
        </div>

        {/* Domain ratings */}
        <div className="rounded-xl border border-slate-200 bg-white p-4">
          {DOMAINS.map(d => (
            <div key={d.key} className="mb-4 last:mb-0">
              <div className="flex items-baseline justify-between">
                <span className="text-sm font-medium text-slate-700">{d.label}</span>
                <span className="text-xs text-slate-400">
                  {ratings[d.key] !== null ? `${ratings[d.key]! > 0 ? "+" : ""}${ratings[d.key]}` : "—"}
                </span>
              </div>
              <p
                className="mt-0.5 text-center text-sm font-medium"
                style={{
                  color: ratings[d.key] === null
                    ? "#cbd5e1"
                    : ratings[d.key] === 0
                      ? "#059669"
                      : ratings[d.key]! < 0
                        ? d.negColor
                        : d.posColor,
                }}
              >
                {ratings[d.key] === null ? "Drag the slider to rate" : d.steps[ratings[d.key]! + 3]}
              </p>
              <div className="mt-1.5 flex items-center gap-2">
                <span className="w-16 text-right text-lg leading-none" title={d.lo}>
                  {DOMAIN_EMOJIS[d.key].lo}
                </span>
                <div className="flex-1">
                  <input
                    type="range"
                    min={-3}
                    max={3}
                    step={1}
                    value={ratings[d.key] ?? 0}
                    onChange={e => setRatings(r => ({ ...r, [d.key]: Number(e.target.value) }))}
                    className={d.slider}
                    aria-label={d.label}
                  />
                  <div className="relative mt-1 h-4 text-[10px] text-slate-400">
                    <span className="absolute left-0 -translate-x-1/2" style={{ left: "0%" }}>−3</span>
                    <span className="absolute -translate-x-1/2" style={{ left: "16.67%" }}>−2</span>
                    <span className="absolute -translate-x-1/2" style={{ left: "33.33%" }}>−1</span>
                    <span className="absolute -translate-x-1/2 font-bold text-emerald-600" style={{ left: "50%" }}>0</span>
                    <span className="absolute -translate-x-1/2" style={{ left: "66.67%" }}>+1</span>
                    <span className="absolute -translate-x-1/2" style={{ left: "83.33%" }}>+2</span>
                    <span className="absolute -translate-x-1/2" style={{ left: "100%" }}>+3</span>
                  </div>
                  <div className="flex justify-between text-[11px] text-slate-400">
                    <span>{d.lo}</span>
                    <span className="font-medium text-emerald-600">0 = comfortable</span>
                    <span>{d.hi}</span>
                  </div>
                </div>
                <span className="w-16 text-lg leading-none" title={d.hi}>
                  {DOMAIN_EMOJIS[d.key].hi}
                </span>
              </div>
            </div>
          ))}

          {/* General comfort 0–10 */}
          <div className="border-t border-slate-100 pt-4">
            <div className="flex items-baseline justify-between">
              <span className="text-sm font-medium text-slate-700">General comfort</span>
              <span className="text-xs text-slate-400">
                {ratings.general !== null ? ratings.general : "—"}
              </span>
            </div>
            <div className="mt-2 flex items-center gap-3">
              <span className="text-[11px] text-slate-400">😫 Very uncomfortable</span>
              <input
                type="range"
                min={0}
                max={10}
                value={ratings.general ?? 5}
                onChange={e => setRatings(r => ({ ...r, general: Number(e.target.value) }))}
                className="general-slider flex-1"
              />
              <span className="text-[11px] text-slate-400">Excellent 🤩</span>
            </div>
          </div>
        </div>

        {/* Mandatory free text — thermal-state summary */}
        <div className="rounded-xl border border-slate-200 bg-white p-4">
          <label className="text-sm font-medium text-slate-700">
            Describe your thermal comfort <span className="text-[var(--c-alert)]">*</span>
          </label>
          <p className="mt-0.5 text-xs text-slate-400">
            In a few words, summarize how the temperature feels in your room.
            For example: &quot;Too warm near the window in the afternoon&quot;,
            &quot;Cold drafts near the door in the morning&quot;,
            &quot;Comfortable most of the day, stuffy after lunch&quot;.
          </p>
          <textarea
            value={comment}
            onChange={e => setComment(e.target.value)}
            rows={3}
            maxLength={2000}
            required
            className="mt-2 w-full rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-sm text-slate-800 focus:outline-none focus:ring-2 focus:ring-[var(--c-comfort)]"
            placeholder="e.g. Too warm near the window in the afternoon, cold in the morning"
          />
        </div>

        {error && <p className="text-sm text-[var(--c-alert)]">{error}</p>}

        {!preview && (status === "done" ? (
          <div className="rounded-xl border border-emerald-200 bg-emerald-50 p-4 text-center">
            <p className="font-semibold text-emerald-700">Thank you — feedback submitted.</p>
            <button
              type="button"
              onClick={() => setStatus("idle")}
              className="mt-2 text-sm text-emerald-700 underline hover:no-underline"
            >
              Submit another
            </button>
          </div>
        ) : (
          <button
            type="submit"
            disabled={status === "sending"}
            className="flex w-full items-center justify-center gap-2 rounded-lg bg-[var(--c-comfort)] px-4 py-2.5 font-semibold text-white transition-opacity hover:opacity-90 disabled:opacity-50"
          >
            <Send className="h-4 w-4" />
            {status === "sending" ? "Submitting…" : "Submit feedback"}
          </button>
        ))}
        </fieldset>
      </form>
    </div>
  );
}
