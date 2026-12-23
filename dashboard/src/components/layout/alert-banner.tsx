"use client";

import { useCallback, useEffect, useState } from "react";
import Link from "next/link";
import { AlertTriangle, Check, X } from "lucide-react";
import { useStudyMe } from "@/lib/use-study";

interface StudyAlert {
  id: number;
  alert_type: string;
  severity: "info" | "warning" | "critical";
  site: string;
  message: string;
  status: "open" | "acknowledged" | "resolved";
  created_at: string;
}

// Dismissible strip at the top of every page showing open data alerts
// (e.g. stale sensors) visible to the signed-in study account. Polls
// /api/alerts once a minute; fails silently when the feature is unavailable.
export function AlertBanner() {
  const { me, checked } = useStudyMe();
  const [alerts, setAlerts] = useState<StudyAlert[]>([]);
  const [dismissed, setDismissed] = useState(false);

  const load = useCallback(async () => {
    try {
      const res = await fetch("/api/alerts", { cache: "no-store" });
      if (!res.ok) return;
      const json = await res.json();
      setAlerts(Array.isArray(json.alerts) ? json.alerts : []);
    } catch {
      // Alerts are best-effort — never break the shell.
    }
  }, []);

  useEffect(() => {
    if (!me) return;
    load();
    const id = setInterval(load, 60_000);
    return () => clearInterval(id);
  }, [me, load]);

  async function ack(alertId: number) {
    setAlerts(prev =>
      prev.map(a => a.id === alertId ? { ...a, status: "acknowledged" } : a));
    try {
      await fetch("/api/alerts/ack", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ id: alertId }),
      });
    } catch {
      // Optimistic update already applied.
    }
  }

  if (!checked || !me || dismissed) return null;
  const open = alerts.filter(a => a.status === "open");
  if (open.length === 0) return null;

  const critical = open.some(a => a.severity === "critical");
  const tone = critical
    ? "border-red-200 bg-red-50 text-red-800"
    : "border-amber-200 bg-amber-50 text-amber-800";

  return (
    <div className={`border-b px-6 py-2 text-sm ${tone}`}>
      <div className="flex items-start gap-3">
        <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
        <div className="flex-1 space-y-1">
          {open.slice(0, 3).map(a => (
            <div key={a.id} className="flex flex-wrap items-center gap-x-3 gap-y-1">
              <span className="font-medium">{a.message}</span>
              <Link href="/live-sensors" className="underline hover:opacity-80">
                View sensors
              </Link>
              <button
                onClick={() => ack(a.id)}
                className="flex items-center gap-1 rounded px-1.5 py-0.5 text-xs font-medium hover:bg-white/60"
                title="Acknowledge this alert"
              >
                <Check className="h-3 w-3" /> Acknowledge
              </button>
            </div>
          ))}
          {open.length > 3 && (
            <p className="text-xs opacity-80">
              +{open.length - 3} more — see{" "}
              <Link href="/live-sensors" className="underline">live sensors</Link>
            </p>
          )}
        </div>
        <button
          onClick={() => setDismissed(true)}
          className="shrink-0 rounded p-1 hover:bg-white/60"
          title="Dismiss for now"
        >
          <X className="h-4 w-4" />
        </button>
      </div>
    </div>
  );
}
