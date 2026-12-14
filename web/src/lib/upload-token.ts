import { createHmac } from "node:crypto";

const TOKEN_TTL_SECONDS = 120;

export function createUploadToken(): string {
  const secret = process.env.UPLOAD_TOKEN_SECRET;
  if (!secret || secret.length < 32) {
    throw new Error("UPLOAD_TOKEN_SECRET must contain at least 32 characters.");
  }
  const expiresAt = String(Math.floor(Date.now() / 1000) + TOKEN_TTL_SECONDS);
  const message = `research-rag-upload:POST:/documents/upload:${expiresAt}`;
  const signature = createHmac("sha256", secret).update(message).digest("hex");
  return `${expiresAt}.${signature}`;
}
