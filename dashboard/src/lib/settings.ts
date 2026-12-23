import { getPool } from "./db";

// Tiny key-value settings store backed by the `settings` table.
// Server-side only — never import from client components.

export async function getSetting(key: string): Promise<string | null> {
  const pool = getPool();
  const [rows] = await pool.query<any[]>(
    "SELECT `value` FROM settings WHERE `key` = ?", [key]);
  return rows[0]?.value ?? null;
}

export async function setSetting(key: string, value: string): Promise<void> {
  const pool = getPool();
  await pool.query(
    `INSERT INTO settings (\`key\`, \`value\`) VALUES (?, ?)
     ON DUPLICATE KEY UPDATE \`value\` = VALUES(\`value\`)`,
    [key, value]);
}

// Voting is open unless the row exists and is explicitly "0" — a missing
// table/row must never silently block the study, so errors fail open.
export async function isVotingEnabled(): Promise<boolean> {
  try {
    return (await getSetting("voting_enabled")) !== "0";
  } catch {
    return true;
  }
}
