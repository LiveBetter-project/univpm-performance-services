import { getPool } from "./db";
import { hasRole, type SessionAccount } from "./study-auth";

// Per-site visibility predicate — the same scoping rules used by the
// live-sensors route: admins see everything; facility managers see all
// devices in their own BC; occupants see devices in their own rooms plus
// same-BC devices not assigned to any room. Unmapped sites fall back to
// the BC prefix and are never visible to occupants.
// Server-side only — never import from client components.
export async function buildSiteAccess(
  acc: SessionAccount
): Promise<(site: string) => boolean> {
  const pool = getPool();
  const [bcRows] = await pool.query<any[]>(
    "SELECT id FROM business_cases WHERE name = ?", [acc.bc]);
  const accBcId = bcRows[0]?.id as number | undefined;

  const [devRows] = await pool.query<any[]>(
    "SELECT site_key, bc_id, room_id FROM devices");
  const devices = new Map<string, { bc_id: number; room_id: number | null }>(
    devRows.map(d => [d.site_key, { bc_id: d.bc_id, room_id: d.room_id }]));

  const isFm = hasRole(acc, "facility_manager");
  const isAdmin = hasRole(acc, "admin");
  const roomIds = new Set(acc.rooms.map(r => r.id));

  return (site: string): boolean => {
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
}

// mysql2 error code for a missing table — used to fail soft when a
// migration has not been applied yet.
export function isMissingTable(err: unknown): boolean {
  return (
    typeof err === "object" && err !== null &&
    ((err as { code?: string }).code === "ER_NO_SUCH_TABLE" ||
      (err as { errno?: number }).errno === 1146)
  );
}
