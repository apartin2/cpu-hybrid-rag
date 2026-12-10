import { NextRequest, NextResponse } from "next/server";
import { QueryRequest, QueryResponse } from "@/lib/contracts";
import { backendHeaders, backendUrl } from "@/lib/backend";

export const runtime = "nodejs";

export async function POST(req: NextRequest) {
  const body = QueryRequest.safeParse(await req.json().catch(() => null));
  if (!body.success) {
    return NextResponse.json({ error: "invalid request", issues: body.error.issues }, { status: 400 });
  }
  const upstream = await fetch(`${backendUrl()}/query`, {
    method: "POST",
    headers: backendHeaders({ "content-type": "application/json" }),
    body: JSON.stringify(body.data),
  });
  const payload = await upstream.json().catch(() => ({}));
  if (!upstream.ok) {
    return NextResponse.json({ error: payload?.detail ?? "query failed" }, { status: upstream.status });
  }
  const parsed = QueryResponse.safeParse(payload);
  if (!parsed.success) {
    return NextResponse.json({ error: "backend contract mismatch" }, { status: 502 });
  }
  return NextResponse.json(parsed.data);
}
