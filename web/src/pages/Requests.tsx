import { useEffect, useState } from "react";
import type { Api, Me, ServiceRequest } from "../api";

export function StatusBadge({ status }: { status: string }) {
  return <span className={`badge s-${status.toLowerCase()}`}>{status.replace("_", " ")}</span>;
}

export default function RequestsPage({ api, me }: { api: Api; me: Me }) {
  const [rows, setRows] = useState<ServiceRequest[]>([]);
  const [filter, setFilter] = useState("");
  const [sel, setSel] = useState<ServiceRequest | null>(null);
  const [comment, setComment] = useState("");
  const [err, setErr] = useState<string | null>(null);
  const canDecide = me.permissions.includes("requests:decide");

  const load = () => api.requests().then(setRows).catch((e) => setErr(e.message));
  useEffect(() => { load(); }, [api]); // eslint-disable-line react-hooks/exhaustive-deps

  const open = async (id: number) => { setErr(null); setComment(""); setSel(await api.request(id)); };
  const act = async (fn: () => Promise<ServiceRequest>) => {
    setErr(null);
    try { const r = await fn(); await load(); await open(r.id); } catch (e) { setErr((e as Error).message); }
  };

  const shown = filter ? rows.filter((r) => r.status === filter) : rows;
  return (
    <div className="split">
      <section className="panel">
        <div className="panel-head">
          <h2>{canDecide ? "All requests" : "My requests"}</h2>
          <select value={filter} onChange={(e) => setFilter(e.target.value)} aria-label="Filter by status">
            <option value="">All statuses</option>
            {["ANALYZED", "EXECUTED", "REJECTED", "ANALYSIS_FAILED", "EXECUTION_FAILED"].map((s) => <option key={s}>{s}</option>)}
          </select>
        </div>
        {canDecide && <p className="muted small">{rows.filter((r) => r.status === "ANALYZED").length} awaiting approval</p>}
        <table>
          <thead><tr><th>#</th><th>Title</th><th>Requester</th><th>Status</th></tr></thead>
          <tbody>
            {shown.map((r) => (
              <tr key={r.id} className={sel?.id === r.id ? "selected" : ""} onClick={() => open(r.id)}>
                <td>{r.id}</td><td>{r.title}</td><td>{r.requester}</td><td><StatusBadge status={r.status} /></td>
              </tr>
            ))}
            {!shown.length && <tr><td colSpan={4} className="muted">No requests.</td></tr>}
          </tbody>
        </table>
      </section>
      <section className="panel detail">
        {!sel ? <p className="muted">Select a request to see its AI recommendation and audit trail.</p> : (
          <>
            <div className="panel-head"><h2>#{sel.id} {sel.title}</h2><StatusBadge status={sel.status} /></div>
            <p className="muted small">by {sel.requester} · {new Date(sel.created_at + "Z").toLocaleString()}</p>
            <p>{sel.description}</p>
            {sel.recommendation && (
              <div className="card">
                <h3>AI recommendation <span className={`risk r-${sel.recommendation.risk}`}>{sel.recommendation.risk} risk</span></h3>
                <code>{sel.recommendation.action}({JSON.stringify(sel.recommendation.params)})</code>
                <p>{sel.recommendation.rationale}</p>
                <p className="muted small">model: {sel.recommendation.model}</p>
              </div>
            )}
            {canDecide && sel.status === "ANALYZED" && (
              <div className="card decide">
                <h3>Human approval</h3>
                {sel.requester === me.name
                  ? <p className="muted">Separation of duties: you can't approve your own request.</p>
                  : (<>
                    <textarea placeholder="Comment (optional)" value={comment} onChange={(e) => setComment(e.target.value)} />
                    <div className="row">
                      <button className="primary" onClick={() => act(() => api.decide(sel.id, true, comment))}>Approve &amp; execute</button>
                      <button className="danger" onClick={() => act(() => api.decide(sel.id, false, comment))}>Reject</button>
                    </div>
                  </>)}
              </div>
            )}
            {canDecide && sel.status === "EXECUTION_FAILED" && (
              <button onClick={() => act(() => api.retryExecution(sel.id))}>Retry execution</button>
            )}
            {err && <div className="error">{err}</div>}
            {sel.executions.length > 0 && (
              <><h3>Executions</h3>
                {sel.executions.map((x) => (
                  <div key={x.id} className="card small">
                    <StatusBadge status={x.status} /> {x.operation}{" "}
                    <code>{x.error ?? JSON.stringify(x.result)}</code>
                  </div>
                ))}</>
            )}
            <h3>Audit trail</h3>
            <ol className="timeline">
              {sel.audit?.map((a) => (
                <li key={a.id}><strong>{a.event}</strong> by {a.actor}
                  <span className="muted small"> · {new Date(a.ts + "Z").toLocaleTimeString()}</span></li>
              ))}
            </ol>
          </>
        )}
      </section>
    </div>
  );
}
