import mysql from "mysql2/promise";

// Shared pool for the study DB (accounts, votes, rooms, devices).
// Server-side only — never import from client components.
const globalForDb = globalThis as unknown as { studyPool?: mysql.Pool };

export function getPool(): mysql.Pool {
  if (!globalForDb.studyPool) {
    globalForDb.studyPool = mysql.createPool({
      host: process.env.DB_HOST || "127.0.0.1",
      port: Number(process.env.DB_PORT || 3306),
      user: process.env.DB_USER || "root",
      password: process.env.DB_PASS || "",
      database: process.env.DB_NAME || "livebetter",
      waitForConnections: true,
      connectionLimit: 5,
      namedPlaceholders: false,
    });
  }
  return globalForDb.studyPool;
}
