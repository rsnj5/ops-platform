import { useEffect, useMemo, useState } from "react";
import { api, loadIdentity, saveIdentity, type Identity, type Me, type Role } from "./api";
import AssistantPage from "./pages/Assistant";
import RequestsPage from "./pages/Requests";
import DocumentsPage from "./pages/Documents";
import AuditPage from "./pages/Audit";

type Page = "assistant" | "requests" | "documents" | "audit";
const PAGES: { id: Page; label: string; perm: string }[] = [
  { id: "assistant", label: "Assistant", perm: "chat" },
  { id: "requests", label: "Requests", perm: "requests:read_own" },
  { id: "documents", label: "Knowledge base", perm: "docs:read" },
  { id: "audit", label: "Audit log", perm: "audit:read" },
];

export default function App() {
  const [identity, setIdentity] = useState<Identity>(loadIdentity);
  const [draft, setDraft] = useState(identity);
  const [me, setMe] = useState<Me | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [page, setPage] = useState<Page>("assistant");
  const client = useMemo(() => api(identity), [identity]);

  useEffect(() => {
    saveIdentity(identity);
    setMe(null);
    client.me().then(setMe, (e) => setError(String(e.message)));
  }, [client, identity]);

  const visible = PAGES.filter((p) => me?.permissions.includes(p.perm));
  useEffect(() => {
    if (me && !visible.some((p) => p.id === page)) setPage("assistant");
  }, [me, page, visible]);

  return (
    <div className="shell">
      <aside className="sidebar">
        <div className="brand">Operations Assistant</div>
        <nav>
          {visible.map((p) => (
            <button key={p.id} className={page === p.id ? "nav active" : "nav"} onClick={() => setPage(p.id)}>
              {p.label}
            </button>
          ))}
        </nav>
        <form className="identity" onSubmit={(e) => { e.preventDefault(); if (draft.user.trim()) setIdentity({ ...draft, user: draft.user.trim() }); }}>
          <label>Signed in as (demo)</label>
          <input value={draft.user} onChange={(e) => setDraft({ ...draft, user: e.target.value })} aria-label="User name" />
          <select value={draft.role} onChange={(e) => setDraft({ ...draft, role: e.target.value as Role })} aria-label="Role">
            <option value="employee">employee</option>
            <option value="approver">approver</option>
            <option value="admin">admin</option>
          </select>
          <button type="submit" disabled={draft.user === identity.user && draft.role === identity.role}>Switch</button>
          <p className="hint">Demo auth sends X-User / X-Role headers. Use SSO in production.</p>
        </form>
      </aside>
      <main className="content">
        {error && <div className="error" onClick={() => setError(null)}>{error}</div>}
        {!me ? <p className="muted">Loading…</p> : (
          <>
            {page === "assistant" && <AssistantPage key={identity.user} api={client} />}
            {page === "requests" && <RequestsPage api={client} me={me} />}
            {page === "documents" && <DocumentsPage api={client} me={me} />}
            {page === "audit" && <AuditPage api={client} />}
          </>
        )}
      </main>
    </div>
  );
}
