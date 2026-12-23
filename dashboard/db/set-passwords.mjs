// Generate username+password credentials for every study account.
// Sets password_hash (scrypt) where missing; prints the credential list once
// to db/passwords.local.txt. Run from dashboard/:  node db/set-passwords.mjs
import mysql from "mysql2/promise";
import { scryptSync, randomBytes } from "node:crypto";
import { writeFileSync } from "node:fs";

const env = Object.fromEntries(
  (await import("node:fs")).readFileSync(".env.local", "utf8")
    .split("\n").filter(l => l && !l.startsWith("#") && l.includes("="))
    .map(l => { const i = l.indexOf("="); return [l.slice(0, i).trim(), l.slice(i + 1).trim()]; })
);

const pool = mysql.createPool({
  host: env.DB_HOST || "127.0.0.1",
  port: Number(env.DB_PORT || 3306),
  user: env.DB_USER || "root",
  password: env.DB_PASS || "",
  database: env.DB_NAME || "livebetter",
});

const ALPHABET = "ABCDEFGHJKMNPQRSTUVWXYZ23456789"; // no I,L,O,0,1
function genPassword() {
  const bytes = randomBytes(12);
  const chars = [...bytes].map(b => ALPHABET[b % ALPHABET.length]);
  return `${chars.slice(0, 4).join("")}-${chars.slice(4, 8).join("")}-${chars.slice(8, 12).join("")}`;
}
const hash = pw => {
  const salt = randomBytes(16).toString("hex");
  return `scrypt:${salt}:${scryptSync(pw, salt, 64).toString("hex")}`;
};

const [rows] = await pool.query(
  "SELECT id, username FROM accounts WHERE password_hash IS NULL ORDER BY username");
const out = [];
for (const r of rows) {
  const pw = genPassword();
  await pool.query("UPDATE accounts SET password_hash=? WHERE id=?", [hash(pw), r.id]);
  out.push(`${r.username.padEnd(16)} ${pw}`);
  console.log(`${r.username.padEnd(16)} ${pw}`);
}
writeFileSync("db/passwords.local.txt", out.join("\n") + "\n");
console.log(`\n${rows.length} passwords set → db/passwords.local.txt`);
await pool.end();
