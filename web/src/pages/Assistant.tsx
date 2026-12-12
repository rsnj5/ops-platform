import { Fragment, useEffect, useRef, useState } from "react";
import type { Api, Citation, ConversationSummary, ToolAction, TranscriptEntry } from "../api";

const SUGGESTIONS = [
  "How long can I keep production server access?",
  "Please reset my password, user: alice. I'm locked out.",
  "List my requests",
  "What happens after a SEV1 incident?",
];

const TOOL_LABEL: Record<string, string> = {
  search_policies: "Searched documents",
  create_service_request: "Filed service request",
  get_request_status: "Checked request status",
  list_my_requests: "Listed requests",
};

function WithCitations({ text, sources, onCite }: { text: string; sources: Citation[]; onCite: (n: number) => void }) {
  const parts = text.split(/(\[\d+\])/g);
  return (
    <div className="reply">
      {parts.map((p, i) => {
        const m = p.match(/^\[(\d+)\]$/);
        if (m && sources.some((s) => s.n === Number(m[1])))
          return <button key={i} className="cite" onClick={() => onCite(Number(m[1]))}>{m[1]}</button>;
        return <Fragment key={i}>{p}</Fragment>;
      })}
    </div>
  );
}

function Actions({ actions }: { actions: ToolAction[] }) {
  if (!actions.length) return null;
  return (
    <div className="actions">
      {actions.map((a, i) => (
        <span key={i} className={a.ok ? "pill" : "pill bad"} title={JSON.stringify(a.input)}>
          {TOOL_LABEL[a.tool] ?? a.tool}
          {a.request_id ? ` #${a.request_id}` : ""}
          {!a.ok && a.error ? `: ${a.error}` : ""}
        </span>
      ))}
    </div>
  );
}

function Sources({ sources, focus }: { sources: Citation[]; focus: number | null }) {
  const cited = sources.filter((s) => s.cited);
  if (!cited.length) return null;
  return (
    <details className="sources" open={focus !== null}>
      <summary>{cited.length} source{cited.length > 1 ? "s" : ""}</summary>
      {cited.map((s) => (
        <div key={s.n} className={focus === s.n ? "source focus" : "source"}>
          <div className="source-head">
            <span className="cite static">{s.n}</span>
            <strong>{s.title}</strong>
            {s.section && <span className="muted"> · {s.section}</span>}
            {s.page && <span className="muted"> · p.{s.page}</span>}
            <span className="muted right">score {s.score.toFixed(2)}</span>
          </div>
          <p>{s.snippet}</p>
        </div>
      ))}
    </details>
  );
}

function Message({ entry }: { entry: TranscriptEntry }) {
  const [focus, setFocus] = useState<number | null>(null);
  if (entry.role === "user") return <div className="msg user"><div className="bubble">{entry.text}</div></div>;
  const sources = entry.sources ?? [];
  return (
    <div className="msg assistant">
      <div className="bubble">
        <Actions actions={entry.actions ?? []} />
        <WithCitations text={entry.text} sources={sources} onCite={setFocus} />
        <Sources sources={sources} focus={focus} />
      </div>
    </div>
  );
}

export default function AssistantPage({ api }: { api: Api }) {
  const [convs, setConvs] = useState<ConversationSummary[]>([]);
  const [cid, setCid] = useState<number | undefined>();
  const [transcript, setTranscript] = useState<TranscriptEntry[]>([]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const end = useRef<HTMLDivElement>(null);

  const refresh = () => api.conversations().then(setConvs).catch(() => {});
  useEffect(() => { refresh(); }, [api]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => { end.current?.scrollIntoView({ behavior: "smooth" }); }, [transcript, busy]);

  const open = async (id: number) => {
    setErr(null);
    const c = await api.conversation(id);
    setCid(id);
    setTranscript(c.transcript);
  };

  const send = async (text: string) => {
    if (!text.trim() || busy) return;
    setErr(null);
    setBusy(true);
    setInput("");
    setTranscript((t) => [...t, { role: "user", text }]);
    try {
      const r = await api.chat(text, cid);
      setCid(r.conversation_id);
      setTranscript((t) => [...t, { role: "assistant", text: r.reply, sources: r.sources, actions: r.actions }]);
      refresh();
    } catch (e) {
      setErr((e as Error).message);
      setTranscript((t) => t.slice(0, -1));
      setInput(text);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="assistant">
      <div className="conv-list">
        <button className="primary block" onClick={() => { setCid(undefined); setTranscript([]); }}>New conversation</button>
        {convs.map((c) => (
          <button key={c.id} className={c.id === cid ? "conv active" : "conv"} onClick={() => open(c.id)}>{c.title}</button>
        ))}
      </div>
      <div className="chat">
        <div className="messages">
          {transcript.length === 0 && (
            <div className="empty">
              <h2>Ask about policies, or ask me to file a request</h2>
              <p className="muted">Answers come from indexed internal documents, with citations. Anything I file waits for a human approver.</p>
              <div className="suggestions">
                {SUGGESTIONS.map((s) => <button key={s} onClick={() => send(s)}>{s}</button>)}
              </div>
            </div>
          )}
          {transcript.map((e, i) => <Message key={i} entry={e} />)}
          {busy && <div className="msg assistant"><div className="bubble muted">Thinking…</div></div>}
          <div ref={end} />
        </div>
        {err && <div className="error">{err}</div>}
        <form className="composer" onSubmit={(e) => { e.preventDefault(); send(input); }}>
          <textarea value={input} rows={2} placeholder="Message the assistant…" onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(input); } }} />
          <button className="primary" disabled={busy || !input.trim()}>Send</button>
        </form>
      </div>
    </div>
  );
}
