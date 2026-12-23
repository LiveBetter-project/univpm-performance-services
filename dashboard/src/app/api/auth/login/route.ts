import { NextRequest, NextResponse } from "next/server";
import { cookies } from "next/headers";
import { getPool } from "@/lib/db";
import { createSessionToken, SESSION_COOKIE } from "@/lib/study-auth";
import { verifyPassword } from "@/lib/passwords";
import { rateLimit } from "@/lib/ratelimit";

export const dynamic = "force-dynamic";
export const runtime = "nodejs";

const GENERIC_ERROR = { error: "Invalid username or password" };

export async function POST(req: NextRequest) {
  const ip = req.headers.get("x-forwarded-for")?.split(",")[0]?.trim() || "local";
  if (!rateLimit(`login:${ip}`, 10, 5 * 60 * 1000)) {
    return NextResponse.json({ error: "Too many attempts, try again later" }, { status: 429 });
  }

  let username: string;
  let password: string;
  try {
    const body = await req.json();
    username = String(body?.username ?? "").trim();
    password = String(body?.password ?? "");
  } catch {
    return NextResponse.json(GENERIC_ERROR, { status: 400 });
  }
  if (!username || username.length > 64 || !password || password.length > 128) {
    return NextResponse.json(GENERIC_ERROR, { status: 400 });
  }

  const pool = getPool();
  const [rows] = await pool.query<any[]>(
    "SELECT id, password_hash FROM accounts WHERE username = ? AND active = 1",
    [username]);
  const account = rows[0];
  // Verify even when the account is missing to keep timing uniform-ish.
  const ok = account ? verifyPassword(password, account.password_hash) : verifyPassword(password, null);
  if (!account || !ok) {
    // Same status/body whether the credentials exist or not — no enumeration oracle.
    return NextResponse.json(GENERIC_ERROR, { status: 401 });
  }

  // Disclosed behaviour tracking — best-effort, never blocks the login.
  pool.query(
    "INSERT INTO user_events (account_id, event_type, page) VALUES (?,?,?)",
    [account.id, "login", "/"])
    .catch(() => {});

  const token = createSessionToken(account.id);
  const store = await cookies();
  store.set(SESSION_COOKIE, token, {
    httpOnly: true,
    sameSite: "lax",
    secure: process.env.NODE_ENV === "production",
    path: "/",
    maxAge: 7 * 24 * 60 * 60,
  });
  return NextResponse.json({ ok: true });
}
