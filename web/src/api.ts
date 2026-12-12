export type Role = "employee" | "approver" | "admin";
export interface Identity { user: string; role: Role }

export interface Citation {
  n: number; document_id: number; chunk_id: number; title: string;
  section: string | null; page: number | null; snippet: string; score: number; cited: boolean;
}
export interface ToolAction { tool: string; input: Record<string, unknown>; ok: boolean; request_id?: number | null; error?: string | null }
export interface ChatOut { conversation_id: number; reply: string; sources: Citation[]; actions: ToolAction[] }
export interface TranscriptEntry { role: "user" | "assistant"; text: string; sources?: Citation[]; actions?: ToolAction[] }
export interface ConversationSummary { id: number; title: string; created_at: string; updated_at: string }
export interface Conversation extends ConversationSummary { transcript: TranscriptEntry[] }
export interface Me { name: string; role: Role; permissions: string[] }

export interface Recommendation { action: string; params: Record<string, unknown>; rationale: string; risk: string; model: string }
export interface Execution { id: number; operation: string; status: string; result: unknown; error: string | null; started_at: string; finished_at: string | null }
export interface AuditEntry { id: number; ts: string; actor: string; event: string; request_id: number | null; details: Record<string, unknown>; hash: string }
export interface ServiceRequest {
  id: number; requester: string; title: string; description: string; status: string; created_at: string;
  recommendation: Recommendation | null; executions: Execution[]; audit?: AuditEntry[];
}
export interface DocumentInfo {
  id: number; title: string; filename: string; access_level: Role; embedding_model: string;
  uploaded_by: string; created_at: string; chunk_count: number;
  chunks?: { id: number; ordinal: number; section: string | null; page: number | null; text: string }[];
}

const KEY = "ops.identity";
export function loadIdentity(): Identity {
  try { return JSON.parse(localStorage.getItem(KEY) ?? "") as Identity; } catch { return { user: "alice", role: "employee" }; }
}
export function saveIdentity(id: Identity) { localStorage.setItem(KEY, JSON.stringify(id)); }

export class ApiError extends Error { constructor(public status: number, message: string) { super(message); } }

async function call<T>(id: Identity, path: string, init: RequestInit = {}): Promise<T> {
  const headers = new Headers(init.headers);
  headers.set("X-User", id.user);
  headers.set("X-Role", id.role);
  if (init.body && !(init.body instanceof FormData)) headers.set("Content-Type", "application/json");
  const res = await fetch(path, { ...init, headers });
  if (!res.ok) {
    let msg = res.statusText;
    try {
      const body = await res.json();
      msg = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
    } catch { /* not JSON */ }
    throw new ApiError(res.status, msg);
  }
  return res.status === 204 ? (undefined as T) : res.json();
}

export const api = (id: Identity) => ({
  me: () => call<Me>(id, "/api/me"),
  chat: (message: string, conversation_id?: number) =>
    call<ChatOut>(id, "/api/chat", { method: "POST", body: JSON.stringify({ message, conversation_id }) }),
  conversations: () => call<ConversationSummary[]>(id, "/api/conversations"),
  conversation: (cid: number) => call<Conversation>(id, `/api/conversations/${cid}`),
  requests: () => call<ServiceRequest[]>(id, "/api/requests"),
  request: (rid: number) => call<ServiceRequest>(id, `/api/requests/${rid}`),
  decide: (rid: number, approve: boolean, comment: string) =>
    call<ServiceRequest>(id, `/api/requests/${rid}/decision`, { method: "POST", body: JSON.stringify({ approve, comment }) }),
  retryExecution: (rid: number) => call<ServiceRequest>(id, `/api/requests/${rid}/retry-execution`, { method: "POST" }),
  documents: () => call<DocumentInfo[]>(id, "/api/documents"),
  document: (did: number) => call<DocumentInfo>(id, `/api/documents/${did}`),
  upload: (form: FormData) => call<DocumentInfo>(id, "/api/documents", { method: "POST", body: form }),
  deleteDocument: (did: number) => call<void>(id, `/api/documents/${did}`, { method: "DELETE" }),
  audit: (event?: string) => call<AuditEntry[]>(id, `/api/audit${event ? `?event=${encodeURIComponent(event)}` : ""}`),
  verifyAudit: () => call<{ valid: boolean; broken_at: number | null; checked: number }>(id, "/api/audit/verify"),
});
export type Api = ReturnType<typeof api>;
