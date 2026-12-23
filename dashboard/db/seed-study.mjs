// Seed the study dummy map: BC1 offices, BC4 apartments, accounts, roles,
// room assignments, devices. New accounts get a generated password
// (printed once to db/passwords.local.txt).
// Run from dashboard/:  node db/seed-study.mjs
import mysql from "mysql2/promise";
import { createHash, randomBytes, scryptSync } from "node:crypto";
import { appendFileSync } from "node:fs";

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

const sha256 = s => createHash("sha256").update(s).digest("hex");
const ALPHABET = "ABCDEFGHJKMNPQRSTUVWXYZ23456789";
function genPassword() {
  const chars = [...randomBytes(12)].map(b => ALPHABET[b % ALPHABET.length]);
  return `${chars.slice(0,4).join("")}-${chars.slice(4,8).join("")}-${chars.slice(8,12).join("")}`;
}
function hashPassword(pw) {
  const salt = randomBytes(16).toString("hex");
  return `scrypt:${salt}:${scryptSync(pw, salt, 64).toString("hex")}`;
}

const BC1 = 1, BC4 = 2;
const out = [];

async function ensureApartment(bcId, name) {
  const [r] = await pool.query(
    "SELECT id FROM apartments WHERE name=? AND business_case_id=?", [name, bcId]);
  if (r[0]) return r[0].id;
  const [ins] = await pool.query(
    "INSERT INTO apartments (name, business_case_id) VALUES (?,?)", [name, bcId]);
  return ins.insertId;
}
async function ensureRoom(apartmentId, name) {
  const [r] = await pool.query(
    "SELECT id FROM rooms WHERE name=? AND apartment_id=?", [name, apartmentId]);
  if (r[0]) return r[0].id;
  const [ins] = await pool.query(
    "INSERT INTO rooms (name, apartment_id) VALUES (?,?)", [name, apartmentId]);
  return ins.insertId;
}
async function ensureAccount({ username, display, bcId, pno, rooms }) {
  const [r] = await pool.query("SELECT id FROM accounts WHERE username=?", [username]);
  let id = r[0]?.id;
  if (!id) {
    const pw = genPassword();
    const [ins] = await pool.query(
      "INSERT INTO accounts (username, display_name, bc_id, participant_no, code_hash, password_hash) VALUES (?,?,?,?,?,?)",
      [username, display, bcId, pno, sha256(pw), hashPassword(pw)]);
    id = ins.insertId;
    out.push(`${username.padEnd(16)} ${pw}`);
  } else {
    // keep display/pno in sync on re-seed
    await pool.query(
      "UPDATE accounts SET display_name=?, participant_no=?, bc_id=? WHERE id=?",
      [display, pno, bcId, id]);
  }
  await pool.query("DELETE FROM account_rooms WHERE account_id=?", [id]);
  for (const rid of rooms) {
    await pool.query(
      "INSERT IGNORE INTO account_rooms (account_id, room_id) VALUES (?,?)", [id, rid]);
  }
  return id;
}
async function setRoles(id, roles) {
  await pool.query("DELETE FROM account_roles WHERE account_id=?", [id]);
  for (const role of roles)
    await pool.query("INSERT IGNORE INTO account_roles (account_id, role) VALUES (?,?)", [id, role]);
}
async function setDevice(siteKey, bcId, roomId, label) {
  await pool.query(
    "INSERT INTO devices (site_key, bc_id, room_id, label) VALUES (?,?,?,?) " +
    "ON DUPLICATE KEY UPDATE room_id=VALUES(room_id), label=VALUES(label), bc_id=VALUES(bc_id)",
    [siteKey, bcId, roomId, label]);
}

// ---- BC1: 8 offices on 4th floor ------------------------------------------
const bc1Apt = await ensureApartment(BC1, "Hadak u. 1. — 4th floor");
const officeNames = ["4.32.24","4.32.23","4.32.29","4.32.21","4.32.32","4.32.15","4.32.03","4.32.10"];
const roomId = {};
for (const n of officeNames) roomId[n] = await ensureRoom(bc1Apt, n);

// 15 occupant slots — REAL participant→room map (received 2026-11-20).
// bc1_p01 = person 1 = FanniVicaOffice, dual-role occupant+FM, room 4.32.23.
// bc1_pNN = person NN for persons 2–15.
const occupantSlots = [
  { user: "bc1_p01", pno: 1, room: "4.32.23", dual: true },
  { user: "bc1_p02", pno: 2, room: "4.32.23" },
  { user: "bc1_p03", pno: 3, room: "4.32.29" },
  { user: "bc1_p04", pno: 4, room: "4.32.29" },
  { user: "bc1_p05", pno: 5, room: "4.32.29" },
  { user: "bc1_p06", pno: 6, room: "4.32.21" },
  { user: "bc1_p07", pno: 7, room: "4.32.10" },
  { user: "bc1_p08", pno: 8, room: "4.32.03" },
  { user: "bc1_p09", pno: 9, room: "4.32.15" },
  { user: "bc1_p10", pno: 10, room: "4.32.15" },
  { user: "bc1_p11", pno: 11, room: "4.32.15" },
  { user: "bc1_p12", pno: 12, room: "4.32.32", dual: true },
  { user: "bc1_p13", pno: 13, room: "4.32.32" },
  { user: "bc1_p14", pno: 14, room: "4.32.24" },
  { user: "bc1_p15", pno: 15, room: "4.32.24" },
];
for (const s of occupantSlots) {
  const id = await ensureAccount({
    username: s.user,
    display: `Participant ${String(s.pno).padStart(2,"0")}`,
    bcId: BC1, pno: s.pno, rooms: [roomId[s.room]] });
  await setRoles(id, s.dual ? ["occupant", "facility_manager"] : ["occupant"]);
}
// FM-only account: no room, no device, cannot vote
const fm = await ensureAccount({ username: "bc1_fm", display: "BC1 Facility Manager", bcId: BC1, pno: null, rooms: [] });
await setRoles(fm, ["facility_manager"]);

// Devices → rooms — site_key = collector key "bc1/<room number>".
// Netatmo station names contain participant names; only the room number is
// stored so personal names never reach the database or UI. Room 4.32.21 has
// no device.
const devMap = [
  ["bc1/4.32.23", "4.32.23", "4.32.23"],
  ["bc1/4.32.29", "4.32.29", "4.32.29"],
  ["bc1/4.32.24", "4.32.24", "4.32.24"],
  ["bc1/4.32.03", "4.32.03", "4.32.03"],
  ["bc1/4.32.15", "4.32.15", "4.32.15"],
  ["bc1/4.32.32", "4.32.32", "4.32.32"],
  ["bc1/4.32.10", "4.32.10", "4.32.10"],
];
for (const [sk, room, label] of devMap) await setDevice(sk, BC1, roomId[room], label);

// ---- BC4: 4 accounts → apartments ------------------------------------------
const bc4Map = {
  bc4_v1B: { apt: "v1_B", roles: ["occupant", "facility_manager"] },
  bc4_v2E: { apt: "v2_E", roles: ["occupant"] },
  bc4_v3R: { apt: "v3_R", roles: ["occupant"] },
  bc4_v4A: { apt: "v4_A", roles: ["occupant"] },
};
for (const [user, { apt, roles }] of Object.entries(bc4Map)) {
  const [a] = await pool.query(
    "SELECT id FROM apartments WHERE name=? AND business_case_id=?", [apt, BC4]);
  const [rs] = await pool.query("SELECT id FROM rooms WHERE apartment_id=?", [a[0].id]);
  const id = await ensureAccount({
    username: user, display: `BC4 ${apt}`, bcId: BC4, pno: null,
    rooms: rs.map(r => r.id) });
  await setRoles(id, roles);
}

// The single Awair device is installed in apartment v4_A — map it to that
// apartment's Living Room so per-room RBAC applies (v4_A occupants + BC4 FM
// + admins only; other BC4 occupants must not see it).
const [v4a] = await pool.query(
  "SELECT id FROM apartments WHERE name='v4_A' AND business_case_id=?", [BC4]);
const [v4aLiving] = await pool.query(
  "SELECT id FROM rooms WHERE apartment_id=? AND name='Living Room'", [v4a[0].id]);
await setDevice("bc4", BC4, v4aLiving[0].id, "Awair (BC4 — v4_A)");

// ---- Admin accounts: service developers, all access, no rooms --------------
for (const n of [1, 2, 3]) {
  const id = await ensureAccount({
    username: `admin_dev${n}`,
    display: `Service Developer ${n}`,
    bcId: BC1, pno: null, rooms: [] });
  await setRoles(id, ["admin"]);
}

// ---- ESCO (energy service company): global read access via admin role -----
// bc_id is anchored to BC1 (schema requires one BC) but admin bypasses all
// business-case scoping, so these accounts see both BC1 and BC4.
for (const n of [1]) {
  const id = await ensureAccount({
    username: `esco_${n}`,
    display: `ESCO Energy Provider ${n}`,
    bcId: BC1, pno: null, rooms: [] });
  await setRoles(id, ["admin"]);
}

await pool.end();
if (out.length) {
  appendFileSync("db/passwords.local.txt",
    "# appended " + new Date().toISOString().slice(0, 10) + "\n" +
    out.join("\n") + "\n");
  console.log(out.join("\n"));
  console.log(`(${out.length} new passwords appended to db/passwords.local.txt)`);
} else {
  console.log("All accounts already exist — no new passwords generated.");
}
console.log("Seed complete.");
