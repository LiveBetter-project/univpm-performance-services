"use client";

import { useEffect } from "react";
import { usePathname } from "next/navigation";

function postEvent(body: string, useBeacon: boolean) {
  if (useBeacon && typeof navigator !== "undefined" && navigator.sendBeacon) {
    navigator.sendBeacon("/api/events", new Blob([body], { type: "application/json" }));
    return;
  }
  fetch("/api/events", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body,
    keepalive: true,
  }).catch(() => {});
}

// Disclosed behaviour tracking (participant guide): one page_view event per
// visited page, with time-on-page in milliseconds, sent when leaving the
// page. Logged-out users are never recorded — the API rejects them.
export function PageTracker() {
  const pathname = usePathname();

  useEffect(() => {
    const page = pathname;
    const start = Date.now();
    let sent = false;

    const send = (useBeacon: boolean) => {
      if (sent) return;
      sent = true;
      postEvent(JSON.stringify({
        event_type: "page_view",
        page,
        duration_ms: Date.now() - start,
      }), useBeacon);
    };

    const onPageHide = () => send(true);
    window.addEventListener("pagehide", onPageHide);
    return () => {
      window.removeEventListener("pagehide", onPageHide);
      send(false);
    };
  }, [pathname]);

  return null;
}
