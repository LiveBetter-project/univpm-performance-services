import { NextResponse } from "next/server";
import { readFile } from "node:fs/promises";
import { getPool } from "@/lib/db";
import { requireAccount } from "@/lib/api-guard";
import { hasRole } from "@/lib/study-auth";
import { annotateSites } from "@/lib/stale-detection";

export const dynamic = "force-dynamic";
export const runtime = "nodejs";

const SNAPSHOT_PATH =
  process.env.SENSORS_SNAPSHOT ||
  "/root/demo_LiveBetter/collector/live_sensors.json";

// Site keys look like "bc1/<station>" or "bc4". Devices are mapped to rooms
// in the `devices` table; occupants only see devices in their own rooms
// (plus unmapped devices in their BC, e.g. the BC4 apartment Awair).
export async function GET() {
  const auth = await requireAccount();
  if (auth instanceof NextResponse) return auth;
  const acc = auth;

  try {
    const raw = await readFile(SNAPSHOT_PATH, "utf-8");
    const snapshot = JSON.parse(raw) as Record<string, unknown>;

    const pool = getPool();
    const [bcRows] = await pool.query<any[]>(
      "SELECT id FROM business_cases WHERE name = ?", [acc.bc]);
    const accBcId = bcRows[0]?.id as number | undefined;

    const [devRows] = await pool.query<any[]>(
      `SELECT d.site_key, d.bc_id, d.room_id, d.label,
              r.name AS room, ap.name AS apartment
       FROM devices d
       LEFT JOIN rooms r ON r.id = d.room_id
       LEFT JOIN apartments ap ON ap.id = r.apartment_id`);
    const devices = new Map<string, { bc_id: number; room_id: number | null }>(
      devRows.map(d => [d.site_key, { bc_id: d.bc_id, room_id: d.room_id }]));

    const isFm = hasRole(acc, "facility_manager");
    const roomIds = new Set(acc.rooms.map(r => r.id));
    const isAdmin = hasRole(acc, "admin");

    const allowed = (site: string): boolean => {
      if (isAdmin) return true;
      const dev = devices.get(site);
      if (dev) {
        if (accBcId === undefined || dev.bc_id !== accBcId) return false;
        if (isFm || dev.room_id === null) return true;
        return dev.room_id !== null && roomIds.has(dev.room_id);
      }
      // Unmapped site: fall back to BC prefix; occupants never see unmapped
      // devices (conservative default).
      const bc = site.includes("/") ? site.split("/", 1)[0] : site;
      if (bc !== acc.bc.toLowerCase()) return false;
      return isFm;
    };

    // Occupants assigned to each device's room (for the "which user" label).
    const metaRoomIds = [...new Set(
      devRows.filter(d => isAdmin || d.bc_id === accBcId)
        .map(d => d.room_id).filter((x): x is number => x !== null))];
    const occByRoom = new Map<number, any[]>();
    if (metaRoomIds.length) {
      const [occRows] = await pool.query<any[]>(
        `SELECT ar.room_id, a.username, a.display_name, a.participant_no
         FROM account_rooms ar JOIN accounts a ON a.id = ar.account_id
         WHERE ar.room_id IN (?)`, [metaRoomIds]);
      for (const o of occRows) {
        const list = occByRoom.get(o.room_id) ?? [];
        list.push(o);
        occByRoom.set(o.room_id, list);
      }
    }

    const deviceMeta: Record<string, unknown> = {};
    for (const d of devRows) {
      if (!allowed(d.site_key)) continue;
      deviceMeta[d.site_key] = {
        label: d.label,
        room: d.room,
        apartment: d.apartment,
        occupants: (occByRoom.get(d.room_id) ?? []).map(o => ({
          username: o.username,
          display_name: o.display_name,
          participant_no: o.participant_no,
        })),
      };
    }

    const out: Record<string, unknown> = {
      exported_at: snapshot.exported_at,
      devices: deviceMeta,
    };
    for (const [key, val] of Object.entries(snapshot)) {
      if (key !== "exported_at" && allowed(key)) out[key] = val;
    }
    // Flag stale sites and attach hour-of-day median estimates (kept
    // separate from the real readings, behind an `estimated` flag).
    annotateSites(out, Math.floor(Date.now() / 1000));
    return NextResponse.json(out);
  } catch (err) {
    return NextResponse.json(
      { error: `live-sensors snapshot unavailable: ${err}` },
      { status: 503 }
    );
  }
}
