"use client";

import { FormEvent, useState } from "react";
import { Hit, IngestResponse, MAX_UPLOAD_BYTES, QueryResponse } from "@/lib/contracts";

export default function Home() {
  const [status, setStatus] = useState("");
  const [result, setResult] = useState<QueryResponse | null>(null);
  const [busy, setBusy] = useState(false);

  async function upload(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    const file = new FormData(e.currentTarget).get("file");
    if (!(file instanceof File) || !file.size) return;
    if (file.size > MAX_UPLOAD_BYTES) return setStatus("File exceeds the 50 MB limit.");
    setBusy(true);
    setStatus("Ingesting…");
    const body = new FormData();
    body.append("file", file);
    const res = await fetch("/api/ingest", { method: "POST", body });
    const json = await res.json();
    setBusy(false);
    if (!res.ok) return setStatus(`Error: ${json.error}`);
    const r = IngestResponse.parse(json);
    setStatus(
      `${r.filename}: ${r.chunks} chunks (${r.ocr_images} images OCR'd, ${r.llm_fallback_images} via LLM fallback)`,
    );
  }

  async function search(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    const f = new FormData(e.currentTarget);
    setBusy(true);
    const res = await fetch("/api/query", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ query: f.get("q"), top_k: 5, answer: f.get("answer") === "on" }),
    });
    const json = await res.json();
    setBusy(false);
    if (!res.ok) return setStatus(`Error: ${json.error}`);
    setResult(QueryResponse.parse(json));
  }

  return (
    <main>
      <h1>cpu-hybrid-rag</h1>
      <form onSubmit={upload} style={{ display: "flex", gap: 8, marginBottom: 16 }}>
        <input type="file" name="file" accept=".pdf,.docx,.html,.htm,.png,.jpg,.jpeg,.tif,.tiff,.webp" />
        <button disabled={busy}>Upload</button>
      </form>
      <form onSubmit={search} style={{ display: "flex", gap: 8, marginBottom: 16 }}>
        <input name="q" placeholder="Ask about your documents" style={{ flex: 1 }} required />
        <label><input type="checkbox" name="answer" /> LLM answer</label>
        <button disabled={busy}>Search</button>
      </form>
      {status && <p>{status}</p>}
      {result && (
        <section>
          <p style={{ color: "#666" }}>
            {Object.entries(result.latency_ms).map(([k, v]) => `${k} ${v}ms`).join(" · ")}
          </p>
          {result.answer && <blockquote>{result.answer}</blockquote>}
          {result.hits.map((h: Hit) => (
            <article key={h.chunk_id} style={{ borderTop: "1px solid #ddd", padding: "8px 0" }}>
              <strong>{h.filename}</strong>
              {h.page ? ` p.${h.page}` : ""} · {h.source} · {h.sources_matched.join("+")}
              <p style={{ whiteSpace: "pre-wrap" }}>{h.text.slice(0, 500)}</p>
            </article>
          ))}
        </section>
      )}
    </main>
  );
}
