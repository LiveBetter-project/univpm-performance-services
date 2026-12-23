import { createHmac, timingSafeEqual } from "node:crypto";
import { cookies } from "next/headers";
import { getPool } from "./db";

// Stateless HMAC-signed session cookie for study accounts.
// Format: v1.<base64url(payload)>.<base64url(hmac)>
// Payload is re-validated against the DB on every request, so disabling an
// account or changing roles takes effect immediately.

export const SESSION_COOKIE = "lb_session";
const SESSION_TTL_MS = 7 * 24 * 60 * 60 * 1000; // 7 days

interface SessionPayload {
  aid: number; // account id
  exp: number; // epoch ms
}

function secret(): string {
  const s = process.env.SESSION_SECRET;
  if (!s) throw new Error("SESSION_SECRET is not set");
  return s;
}

function sign(data: string): string {
  return createHmac("sha256", secret()).update(data).digest("base64url");
}

export function createSessionToken(accountId: number): string {
  const payload: SessionPayload = { aid: accountId, exp: Date.now() + SESSION_TTL_MS };
  const body = Buffer.from(JSON.stringify(payload)).toString("base64url");
  return `v1.${body}.${sign(body)}`;
}

export function verifySessionToken(token: string | undefined): number | null {
  if (!token) return null;
  const parts = token.split(".");
  if (parts.length !== 3 || parts[0] !== "v1") return null;
  const expected = sign(parts[1]);
  const a = Buffer.from(parts[2]);
  const b = Buffer.from(expected);
  if (a.length !== b.length || !timingSafeEqual(a, b)) return null;
  try {
    const payload = JSON.parse(Buffer.from(parts[1], "base64url").toString()) as SessionPayload;
    if (typeof payload.aid !== "number" || payload.exp < Date.now()) return null;
    return payload.aid;
  } catch {
    return null;
  }
}

export interface SessionRoom {
  id: number;
  name: string;
  apartment: string;
  bc: string;
}

export interface SessionAccount {
  id: number;
  username: string;
  display_name: string;
  bc_id: number;
  bc: string;
  participant_no: number | null;
  roles: string[];
  rooms: SessionRoom[];
}

// Resolve the current session to a full account record (fresh from DB).
export async function getSessionAccount(): Promise<SessionAccount | null> {
  const store = await cookies();
  const aid = verifySessionToken(store.get(SESSION_COOKIE)?.value);
  if (!aid) return null;

  const pool = getPool();
  const [rows] = await pool.query<any[]>(
    `SELECT a.id, a.username, a.display_name, a.bc_id, a.participant_no,
            bc.name AS bc, a.active
     FROM accounts a JOIN business_cases bc ON bc.id = a.bc_id
     WHERE a.id = ?`,
    [aid]
  );
  const acc = rows[0];
  if (!acc || !acc.active) return null;

  const [roleRows] = await pool.query<any[]>(
    "SELECT role FROM account_roles WHERE account_id = ?", [aid]);
  const roles = roleRows.map(r => r.role as string);

  const [roomRows] = await pool.query<any[]>(
    `SELECT r.id, r.name AS room, ap.name AS apartment, bc.name AS bc
     FROM account_rooms ar
     JOIN rooms r ON r.id = ar.room_id
     JOIN apartments ap ON ap.id = r.apartment_id
     JOIN business_cases bc ON bc.id = ap.business_case_id
     WHERE ar.account_id = ?`,
    [aid]
  );

  return {
    id: acc.id,
    username: acc.username,
    display_name: acc.display_name,
    bc_id: acc.bc_id,
    bc: acc.bc,
    participant_no: acc.participant_no,
    roles,
    rooms: roomRows.map(r => ({
      id: r.id, name: r.room, apartment: r.apartment, bc: r.bc,
    })),
  };
}

export function hasRole(acc: SessionAccount, role: string): boolean {
  return acc.roles.includes(role);
}
