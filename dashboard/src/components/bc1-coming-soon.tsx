"use client";

import { Clock, Sparkles } from "lucide-react";

// Shown to BC1-scoped study accounts on pages whose ML models are currently
// trained on BC4 data only. Keeps the nav item visible while making clear the
// personalized BC1 version is on the way.
export function Bc1ComingSoon({ feature }: { feature: string }) {
  return (
    <div className="rounded-2xl border border-[var(--card-border)] bg-white p-12 text-center">
      <div className="mx-auto mb-4 flex h-14 w-14 items-center justify-center rounded-full bg-[var(--c-comfort)]/10">
        <Sparkles className="h-7 w-7 text-[var(--c-comfort)]" />
      </div>
      <h2 className="text-xl font-bold text-slate-800">{feature} — coming soon</h2>
      <p className="mx-auto mt-3 max-w-md text-sm leading-relaxed text-slate-500">
        Personalized {feature.toLowerCase()} for BC1 rooms is being trained on
        your comfort votes and live sensor data. It will be available here once
        enough feedback has been collected — every vote helps.
      </p>
      <div className="mt-5 inline-flex items-center gap-2 rounded-full bg-slate-100 px-4 py-1.5 text-xs font-medium text-slate-500">
        <Clock className="h-3.5 w-3.5" />
        In training — check back soon
      </div>
    </div>
  );
}
