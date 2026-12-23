// Shared timezone helpers.
// Both pilot sites observe Central European Time: BC1 Budapest (Hungary)
// and BC4 Valencia (Spain) are both CET (UTC+1) in winter and CEST (UTC+2)
// during summer time. A single timezone therefore covers the whole study.

export const STUDY_TZ = "Europe/Budapest"; // same clock as Europe/Madrid

// Hour-of-day (0–23) in Central European Time for a unix timestamp (seconds).
export function cetHour(tsSec: number): number {
  const s = new Intl.DateTimeFormat("en-GB", {
    timeZone: STUDY_TZ,
    hour: "2-digit",
    hour12: false,
  }).format(new Date(tsSec * 1000));
  return parseInt(s, 10) % 24;
}

// Formats a unix timestamp (seconds) or Date as date+time with the correct
// CET/CEST label, e.g. "30/11/2026, 16:05 CET". Use wherever a timestamp is
// shown to users so the timezone is always explicit.
export function formatCET(
  ts: number | Date,
  opts: { dateOnly?: boolean; timeOnly?: boolean } = {}
): string {
  const d = typeof ts === "number" ? new Date(ts * 1000) : ts;
  const base: Intl.DateTimeFormatOptions = { timeZone: STUDY_TZ };
  if (opts.timeOnly) {
    return new Intl.DateTimeFormat("en-GB", {
      ...base, hour: "2-digit", minute: "2-digit", timeZoneName: "short",
    }).format(d);
  }
  if (opts.dateOnly) {
    return new Intl.DateTimeFormat("en-GB", {
      ...base, day: "2-digit", month: "2-digit", year: "numeric",
    }).format(d);
  }
  return new Intl.DateTimeFormat("en-GB", {
    ...base, day: "2-digit", month: "short", hour: "2-digit",
    minute: "2-digit", timeZoneName: "short",
  }).format(d);
}
