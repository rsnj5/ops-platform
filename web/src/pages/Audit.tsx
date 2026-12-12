import { useEffect, useState } from "react";
import type { Api, AuditEntry } from "../api";

const EVENTS = ["", "assistant_turn", "assistant_tool_call", "rag_query", "request_submitted", "analysis_completed",
  "request_approved", "request_rejected", "execution_succeeded", "execution_failed", "document_ingested", "document_deleted"];

export default function AuditPage({ api }: { api: Api }) {
  const [rows, setRows] = useState<AuditEntry[]>([]);
  const [event, setEvent] = useState("");
  const [verify, setVerify] = useState<{ valid: boolean; broken_at: number | null; checked: number } | null>(null);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => { api.audit(event || undefined).then(setRows).catch((e) => setErr(e.message)); }, [api, event]);

  return (
    <section className="panel">
      <div className="panel-head">
        <h2>Audit log</h2>
        <div className="row">
          <select value={event} onChange={(e) => setEvent(e.target.value)} aria-label="Filter by event">
            {EVENTS.map((e) => <option key={e} value={e}>{e || "All events"}</option>)}
          </select>
          <button onClick={() => api.verifyAudit().then(setVerify)}>Verify hash chain</button>
        </div>
      </div>
      {verify && (
        <div className={verify.valid ? "ok" : "error"}>
          {verify.valid ? `Chain intact: ${verify.checked} entries verified.` : `Tampering detected at entry #${verify.broken_at}.`}
        </div>
      )}
      {err && <div className="error">{err}</div>}
      <table>
        <thead><tr><th>#</th><th>Time</th><th>Actor</th><th>Event</th><th>Req</th><th>Details</th><th>Hash</th></tr></thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.id}>
              <td>{r.id}</td>
              <td className="nowrap">{new Date(r.ts + "Z").toLocaleString()}</td>
              <td>{r.actor}</td>
              <td><code>{r.event}</code></td>
              <td>{r.request_id ?? ""}</td>
              <td className="details"><code>{JSON.stringify(r.details)}</code></td>
              <td><code className="muted">{r.hash.slice(0, 10)}</code></td>
            </tr>
          ))}
        </tbody>
      </table>
    </section>
  );
}
