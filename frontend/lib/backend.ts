import { timingSafeEqual } from "node:crypto";

export function backendUrl(): string {
  return process.env.BACKEND_URL ?? "http://localhost:8000";
}

export function backendHeaders(extra: Record<string, string> = {}): Record<string, string> {
  const key = process.env.BACKEND_API_KEY;
  if (!key) throw new Error("BACKEND_API_KEY is not set");
  return { "x-api-key": key, ...extra };
}

export function safeEqual(a: string, b: string): boolean {
  const ab = Buffer.from(a);
  const bb = Buffer.from(b);
  return ab.length === bb.length && timingSafeEqual(ab, bb);
}
