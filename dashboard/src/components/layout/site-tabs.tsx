"use client";

import { Radio } from "lucide-react";

export type SiteKey = "bc1" | "bc4";

const SITES: { key: SiteKey; label: string }[] = [
  { key: "bc4", label: "BC4 · Residential" },
  { key: "bc1", label: "BC1 · Commercial" },
];

export function SiteTabs({ active, onChange }: { active: SiteKey; onChange: (s: SiteKey) => void }) {
  return (
    <div className="inline-flex rounded-lg border border-slate-200 bg-white p-1 shadow-sm">
      {SITES.map((s) => (
        <button
          key={s.key}
          onClick={() => onChange(s.key)}
          className={`rounded-md px-4 py-1.5 text-sm font-medium transition-colors ${
            active === s.key
              ? "bg-slate-900 text-white"
              : "text-slate-600 hover:bg-slate-100"
          }`}
        >
          {s.label}
        </button>
      ))}
    </div>
  );
}

export function SiteComingSoon({ title, message }: { title: string; message?: string }) {
  return (
    <div className="flex flex-col items-center justify-center rounded-xl border-2 border-dashed border-slate-200 p-16 text-center">
      <Radio className="h-16 w-16 text-slate-300" />
      <h3 className="mt-4 text-slate-500">{title}</h3>
      <p className="mt-2 max-w-md text-sm text-slate-400">
        {message ?? "Environmental sensors are being connected. Service will be available soon."}
      </p>
    </div>
  );
}
