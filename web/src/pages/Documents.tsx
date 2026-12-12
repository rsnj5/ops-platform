import { useEffect, useRef, useState } from "react";
import type { Api, DocumentInfo, Me } from "../api";

export default function DocumentsPage({ api, me }: { api: Api; me: Me }) {
  const [docs, setDocs] = useState<DocumentInfo[]>([]);
  const [sel, setSel] = useState<DocumentInfo | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const form = useRef<HTMLFormElement>(null);
  const canWrite = me.permissions.includes("docs:write");

  const load = () => api.documents().then(setDocs).catch((e) => setErr(e.message));
  useEffect(() => { load(); }, [api]); // eslint-disable-line react-hooks/exhaustive-deps

  const upload = async (e: React.FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    setErr(null);
    setBusy(true);
    try {
      await api.upload(new FormData(e.currentTarget));
      form.current?.reset();
      await load();
    } catch (x) { setErr((x as Error).message); } finally { setBusy(false); }
  };

  const remove = async (d: DocumentInfo) => {
    if (!confirm(`Delete "${d.title}" and its ${d.chunk_count} chunks from the index?`)) return;
    try { await api.deleteDocument(d.id); setSel(null); await load(); } catch (x) { setErr((x as Error).message); }
  };

  return (
    <div className="split">
      <section className="panel">
        <div className="panel-head"><h2>Knowledge base</h2><span className="muted small">{docs.length} documents</span></div>
        {canWrite && (
          <form ref={form} className="upload" onSubmit={upload}>
            <input type="file" name="file" accept=".md,.txt,.pdf,.markdown,.csv,.json,.yaml,.yml" required />
            <input name="title" placeholder="Title (optional)" />
            <select name="access_level" defaultValue="employee" aria-label="Who can retrieve it">
              <option value="employee">Visible to everyone</option>
              <option value="approver">Approvers and admins</option>
              <option value="admin">Admins only</option>
            </select>
            <button className="primary" disabled={busy}>{busy ? "Indexing…" : "Upload & index"}</button>
          </form>
        )}
        {err && <div className="error">{err}</div>}
        <table>
          <thead><tr><th>Title</th><th>Chunks</th><th>Access</th><th>Uploaded by</th></tr></thead>
          <tbody>
            {docs.map((d) => (
              <tr key={d.id} className={sel?.id === d.id ? "selected" : ""} onClick={() => api.document(d.id).then(setSel)}>
                <td>{d.title}<div className="muted small">{d.filename}</div></td>
                <td>{d.chunk_count}</td><td>{d.access_level}</td><td>{d.uploaded_by}</td>
              </tr>
            ))}
            {!docs.length && <tr><td colSpan={4} className="muted">No documents indexed yet.</td></tr>}
          </tbody>
        </table>
      </section>
      <section className="panel detail">
        {!sel ? <p className="muted">Select a document to inspect how it was chunked.</p> : (
          <>
            <div className="panel-head">
              <h2>{sel.title}</h2>
              {me.permissions.includes("docs:delete") && <button className="danger" onClick={() => remove(sel)}>Delete</button>}
            </div>
            <p className="muted small">{sel.chunks?.length} chunks · embeddings: {sel.embedding_model}</p>
            {sel.chunks?.map((c) => (
              <div key={c.id} className="card chunk">
                <div className="muted small">#{c.ordinal}{c.section ? ` · ${c.section}` : ""}{c.page ? ` · p.${c.page}` : ""}</div>
                <p>{c.text}</p>
              </div>
            ))}
          </>
        )}
      </section>
    </div>
  );
}
