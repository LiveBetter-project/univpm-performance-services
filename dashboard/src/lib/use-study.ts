"use client";

import { useEffect, useState } from "react";
import { usePathname } from "next/navigation";

export interface StudyMe {
  id: number;
  username: string;
  display_name: string;
  bc: string;
  participant_no: number | null;
  roles: string[];
  rooms: { id: number; name: string; apartment: string; bc: string }[];
}

// Fetches /api/auth/me once per mount. `me` is null when there is no
// study session (or the request failed); `checked` flips after first fetch.
export function useStudyMe() {
  const [me, setMe] = useState<StudyMe | null>(null);
  const [checked, setChecked] = useState(false);
  const pathname = usePathname();

  useEffect(() => {
    let alive = true;
    fetch("/api/auth/me", { cache: "no-store" })
      .then(r => (r.ok ? r.json() : null))
      .then(d => { if (alive) setMe(d); })
      .catch(() => {})
      .finally(() => { if (alive) setChecked(true); });
    return () => { alive = false; };
  }, [pathname]);

  return { me, checked };
}

// True when the account may see content scoped to `bc` ("BC1"/"BC4").
// Admins see everything; no session → false (pages decide their own
// anonymous behaviour).
export function canSeeBc(me: StudyMe | null, bc: string): boolean {
  if (!me) return false;
  if (me.roles.includes("admin")) return true;
  return me.bc === bc;
}
