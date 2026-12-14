import { createHmac, timingSafeEqual } from "node:crypto";

const COOKIE_NAME = "rag_session";
const SESSION_SECONDS = 8 * 60 * 60;

function secret(): string {
  const value = process.env.SESSION_SECRET;
  if (!value || value.length < 32) {
    throw new Error("SESSION_SECRET must contain at least 32 characters.");
  }
  return value;
}

function signature(expiresAt: string): string {
  return createHmac("sha256", secret()).update(`research-rag:${expiresAt}`).digest("hex");
}

export function createSessionValue(): string {
  const expiresAt = String(Math.floor(Date.now() / 1000) + SESSION_SECONDS);
  return `${expiresAt}.${signature(expiresAt)}`;
}

export function isValidSession(cookieValue?: string | null): boolean {
  if (!cookieValue) return false;
  const [expiresAt, suppliedSignature, extra] = cookieValue.split(".");
  if (!expiresAt || !suppliedSignature || extra !== undefined) return false;
  if (!/^\d+$/.test(expiresAt) || Number(expiresAt) <= Math.floor(Date.now() / 1000)) return false;
  try {
    const expected = Buffer.from(signature(expiresAt), "hex");
    const supplied = Buffer.from(suppliedSignature, "hex");
    return expected.length === supplied.length && timingSafeEqual(expected, supplied);
  } catch {
    return false;
  }
}

export function verifyPassword(candidate: string): boolean {
  const expectedValue = process.env.APP_PASSWORD;
  if (!expectedValue) return false;
  const a = Buffer.from(candidate);
  const b = Buffer.from(expectedValue);
  return a.length === b.length && timingSafeEqual(a, b);
}

export const sessionCookieName = COOKIE_NAME;
export const sessionMaxAge = SESSION_SECONDS;
