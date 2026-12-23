"use client";

/**
 * Shared BC1/BC4 tab switcher — identical look across all dashboard views.
 * Active tab: colored bottom border; inactive: plain text.
 */
export function BCTabs({
  value,
  onChange,
}: {
  value: "bc1" | "bc4";
  onChange: (v: "bc1" | "bc4") => void;
}) {
  const tabs = [
    { key: "bc4" as const, label: "BC4 — Spain" },
    { key: "bc1" as const, label: "BC1 — Hungary" },
  ];
  return (
    <div className="flex gap-2 border-b border-slate-200">
      {tabs.map((t) => (
        <button
          key={t.key}
          onClick={() => onChange(t.key)}
          className={`-mb-px border-b-2 px-4 py-2.5 text-sm font-medium transition-colors ${
            value === t.key
              ? "border-[var(--c-comfort)] text-slate-800"
              : "border-transparent text-slate-500 hover:text-slate-700"
          }`}
        >
          {t.label}
        </button>
      ))}
    </div>
  );
}
