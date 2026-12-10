import { NextRequest, NextResponse } from "next/server";
import { z } from "zod";
import { safeEqual } from "@/lib/backend";
import { SESSION_COOKIE, cookieOptions, createSession } from "@/lib/session";

const Body = z.object({ username: z.string().max(200), password: z.string().max(200) });

export async function POST(req: NextRequest) {
  const parsed = Body.safeParse(await req.json().catch(() => null));
  const user = process.env.APP_USERNAME ?? "";
  const pass = process.env.APP_PASSWORD ?? "";
  if (!parsed.success || !user || !pass) {
    return NextResponse.json({ error: "invalid credentials" }, { status: 401 });
  }
  const ok =
    safeEqual(parsed.data.username, user) && safeEqual(parsed.data.password, pass);
  if (!ok) return NextResponse.json({ error: "invalid credentials" }, { status: 401 });

  const res = NextResponse.json({ ok: true });
  res.cookies.set(SESSION_COOKIE, await createSession(user), cookieOptions);
  return res;
}

export async function DELETE() {
  const res = NextResponse.json({ ok: true });
  res.cookies.set(SESSION_COOKIE, "", { ...cookieOptions, maxAge: 0 });
  return res;
}
