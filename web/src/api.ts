import type { Lang } from "./i18n";
import type { GraphSpec, LiveEvent, SessionInfo, Snapshot } from "./model";

export interface Localized {
  en: string;
  zh: string;
}

export interface Scenario {
  id: string;
  kind: string;
  title: Localized;
  persona?: { name: string; zip: string; email: string } | null;
  focus: string;
  messages: string[];
  messages_zh: string[];
  /** 前端演示脚本的展示信息；旧后端没有这些字段时也能正常降级。 */
  capabilities?: { en: string[]; zh: string[] };
  steps?: { en: string[]; zh: string[] };
}

export interface ReplayItem {
  title?: Localized;
  source: "builtin" | "recorded";
  name: string;
  turns: number;
  modified: number;
}

async function json<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let detail = res.statusText;
    try {
      detail = (await res.json()).detail || detail;
    } catch {
      /* 保留状态文本 */
    }
    throw new Error(`${res.status} ${detail}`);
  }
  return res.json() as Promise<T>;
}

export const api = {
  scenarios: () => fetch("/api/web/scenarios").then((r) => json<{ greetings: Record<Lang, string>; items: Scenario[] }>(r)),
  graph: (mode: string) => fetch(`/api/web/graph?mode=${mode}`).then((r) => json<GraphSpec>(r)),
  replays: () => fetch("/api/web/replays").then((r) => json<{ items: ReplayItem[] }>(r)),
  async replay(source: string, name: string): Promise<LiveEvent[]> {
    const res = await fetch(`/api/web/replays/${source}/${encodeURIComponent(name)}`);
    if (!res.ok) throw new Error(`${res.status} replay not found`);
    const text = await res.text();
    return text.split("\n").filter(Boolean).map((line) => JSON.parse(line));
  },
  createSession: (mode: string, language: string) =>
    fetch("/api/web/sessions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ mode, language }),
    }).then((r) => json<SessionInfo & { snapshot: Snapshot }>(r)),
  closeSession: (id: string) => fetch(`/api/web/sessions/${id}`, { method: "DELETE" }),
  search: (id: string, q: string) =>
    fetch(`/api/web/sessions/${id}/db?q=${encodeURIComponent(q)}`).then((r) => json<any>(r)),

  /** POST 后读取 SSE 流，逐条回调事件。 */
  async streamTurn(id: string, input: { message: string } | { op_id: string }, onEvent: (event: LiveEvent) => void): Promise<void> {
    const route = "op_id" in input ? "confirmations" : "turns";
    const client_request_id = Array.from(crypto.getRandomValues(new Uint8Array(16)), (n) =>
      n.toString(16).padStart(2, "0"),
    ).join("");
    let lastSequence = 0;
    for (let attempt = 0; attempt < 2; attempt++) {
      let res: Response;
      try {
        res = await fetch(`/api/web/sessions/${id}/${route}`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ ...input, client_request_id }),
        });
      } catch (error) {
        if (attempt === 0) continue;
        throw error;
      }
      if (!res.ok) await json(res);
      if (!res.body) continue;
      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      try {
        for (;;) {
          const next = await reader.read().catch(() => null);
          if (next === null || next.done) break;
          buffer += decoder.decode(next.value, { stream: true });
          let cut: number;
          while ((cut = buffer.indexOf("\n\n")) >= 0) {
            const chunk = buffer.slice(0, cut);
            buffer = buffer.slice(cut + 2);
            const line = chunk.split("\n").find((l) => l.startsWith("data: "));
            if (!line) continue;
            const event: LiveEvent = JSON.parse(line.slice(6));
            if (event.seq !== undefined) {
              if (event.seq <= lastSequence) continue;
              lastSequence = event.seq;
            }
            onEvent(event);
            if (event.type === "turn_end" || event.type === "turn_error") return;
          }
        }
      } finally {
        await reader.cancel().catch(() => undefined);
        reader.releaseLock();
      }
    }
    throw new Error("Connection lost before the conversation turn finished.");
  },
};
