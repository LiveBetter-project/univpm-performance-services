import { scryptSync, randomBytes, timingSafeEqual } from "node:crypto";

// scrypt password hashing: "scrypt:<salt_hex>:<hash_hex>"
export function hashPassword(password: string): string {
  const salt = randomBytes(16).toString("hex");
  const hash = scryptSync(password, salt, 64).toString("hex");
  return `scrypt:${salt}:${hash}`;
}

export function verifyPassword(password: string, stored: string | null | undefined): boolean {
  if (!stored) return false;
  const parts = stored.split(":");
  if (parts.length !== 3 || parts[0] !== "scrypt") return false;
  const test = scryptSync(password, parts[1], 64);
  const expected = Buffer.from(parts[2], "hex");
  return test.length === expected.length && timingSafeEqual(test, expected);
}
