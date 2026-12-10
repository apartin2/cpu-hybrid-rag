import { NextRequest, NextResponse } from "next/server";
import { IngestResponse, MAX_UPLOAD_BYTES } from "@/lib/contracts";
import { backendHeaders, backendUrl } from "@/lib/backend";

export const runtime = "nodejs";

// Streams the multipart body straight to FastAPI (no buffering). The 50 MB limit is checked
// here from Content-Length and enforced again by the backend while streaming.
export async function POST(req: NextRequest) {
  const type = req.headers.get("content-type") ?? "";
  if (!type.startsWith("multipart/form-data")) {
    return NextResponse.json({ error: "expected multipart/form-data" }, { status: 415 });
  }
  const len = Number(req.headers.get("content-length") ?? "0");
  if (len > MAX_UPLOAD_BYTES + 64 * 1024) {
    return NextResponse.json({ error: "file exceeds 50 MB limit" }, { status: 413 });
  }

  const upstream = await fetch(`${backendUrl()}/ingest`, {
    method: "POST",
    headers: backendHeaders({ "content-type": type }),
    body: req.body,
    // @ts-expect-error: required by Node's fetch for streaming request bodies
    duplex: "half",
  });

  const payload = await upstream.json().catch(() => ({}));
  if (!upstream.ok) {
    return NextResponse.json(
      { error: payload?.detail ?? "ingest failed" },
      { status: upstream.status },
    );
  }
  const parsed = IngestResponse.safeParse(payload);
  if (!parsed.success) {
    return NextResponse.json({ error: "backend contract mismatch" }, { status: 502 });
  }
  return NextResponse.json(parsed.data);
}
