import { useCallback, useEffect, useMemo, useReducer, useRef, useState } from "react";
import { api, type ReplayItem, type Scenario } from "./api";
import { LangContext, turnLabel, type Lang, useT } from "./i18n";
import { countKinds, emptyState, pendingActions, reducer, type GraphSpec, type LiveEvent } from "./model";
import { ChatPanel } from "./components/ChatPanel";
import { DbPanel } from "./components/DbPanel";
import { GraphView } from "./components/GraphView";
import { TraceTree } from "./components/TraceTree";

const demo = import.meta.env.MODE === "pages";

type Source = "live" | "replay";

function readPref<T extends string>(key: string, fallback: T): T {
  try { return (localStorage.getItem(key) as T) || fallback; } catch { return fallback; }
}
function writePref(key: string, value: string) {
  try { localStorage.setItem(key, value); } catch { /* 隐私模式下忽略 */ }
}

/** 回放：按录制时间间隔重放事件，间隔压缩到可观看的范围。 */
function useReplay(dispatch: (e: LiveEvent) => void, reset: () => void) {
  const [events, setEvents] = useState<LiveEvent[]>([]);
  const [index, setIndex] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(1);
  useEffect(() => {
    if (!playing || index >= events.length) { if (index >= events.length) setPlaying(false); return; }
    const ev = events[index];
    const prev = events[index - 1];
    let delay = prev?.ts && ev.ts ? Math.min(1400, Math.max(40, (ev.ts - prev.ts) * 1000)) : 0;
    if (ev.type === "turn_start") delay = Math.max(delay, 1100);
    if (prev?.type === "turn_end") delay = Math.max(delay, 1600);
    const timer = setTimeout(() => { dispatch(ev); setIndex((i) => i + 1); }, delay / speed);
    return () => clearTimeout(timer);
  }, [playing, index, events, speed, dispatch]);
  const load = useCallback((list: LiveEvent[]) => {
    reset();
    setEvents(list);
    setIndex(0);
    setPlaying(true);
  }, [reset]);
  const restart = () => { reset(); setIndex(0); setPlaying(true); };
  return { events, index, playing, setPlaying, speed, setSpeed, load, restart };
}

export default function App() {
  const [lang, setLang] = useState<Lang>(() => readPref("ow.lang", "zh"));
  useEffect(() => {
    document.documentElement.lang = lang === "zh" ? "zh-CN" : "en";
  }, [lang]);
  return (
    <LangContext.Provider value={lang}>
      <Console lang={lang} setLang={(l) => { setLang(l); writePref("ow.lang", l); }} />
    </LangContext.Provider>
  );
}

function Console({ lang, setLang }: { lang: Lang; setLang: (l: Lang) => void }) {
  const t = useT();
  const [state, rawDispatch] = useReducer(reducer, emptyState);
  const dispatch = useCallback((event: LiveEvent) => rawDispatch({ type: "event", event }), []);
  const reset = useCallback(() => rawDispatch({ type: "reset" }), []);
  // 用户端页面默认展示实时会话；回放仍保留在演示控制中。
  const [source, setSource] = useState<Source>(() => demo ? "replay" : readPref("ow.source.v2", "live"));
  const [agentMode, setAgentMode] = useState<string>(() => readPref<string>("ow.mode", "multi"));
  const [scenarios, setScenarios] = useState<Scenario[]>([]);
  const [greetings, setGreetings] = useState<Record<Lang, string>>({ en: "Hi! How can I help you today?", zh: "你好！有什么可以帮你？" });
  const [scenario, setScenario] = useState<Scenario | null>(null);
  const [replays, setReplays] = useState<ReplayItem[]>([]);
  const [replayKey, setReplayKey] = useState("");
  const [busy, setBusy] = useState(false);
  const [starting, setStarting] = useState(false);
  const [toast, setToast] = useState("");
  const [pinnedTurn, setPinnedTurn] = useState<number | null>(null);
  const [pinnedSnap, setPinnedSnap] = useState<number | null>(null);
  const [flashSeq, setFlashSeq] = useState(0);
  const [pendingMessage, setPendingMessage] = useState("");
  const [idleGraph, setIdleGraph] = useState<GraphSpec | null>(null);
  const [showDemo, setShowDemo] = useState(() => demo || readPref<string>("ow.demo", "1") !== "0");
  const sessionRef = useRef<string | null>(null);
  const replay = useReplay(dispatch, reset);

  useEffect(() => {
    if (demo) {
      import("./recordings").then(({ recordings }) => setReplays(recordings))
        .catch((e) => setToast(String(e)));
      return;
    }
    api.scenarios().then((r) => { setScenarios(r.items); setGreetings(r.greetings); }).catch((e) => setToast(String(e)));
    api.replays().then((r) => setReplays(r.items)).catch(() => undefined);
  }, []);

  useEffect(() => { setFlashSeq((n) => n + 1); }, [state.snapshot]);
  // 会话创建前也显示所选模式的骨架图。
  useEffect(() => { if (!demo) api.graph(agentMode).then(setIdleGraph).catch(() => undefined); }, [agentMode]);
  useEffect(() => { if (toast) { const id = setTimeout(() => setToast(""), 6000); return () => clearTimeout(id); } }, [toast]);

  // 切到回放时自动载入第一份录制。
  useEffect(() => {
    if (source !== "replay" || !replays.length || replayKey) return;
    const first = replays[0];
    setReplayKey(`${first.source}/${first.name}`);
  }, [source, replays, replayKey]);
  useEffect(() => {
    if (source !== "replay" || !replayKey) return;
    const [src, name] = replayKey.split("/");
    let active = true;
    replay.setPlaying(false);
    setPinnedTurn(null);
    setPinnedSnap(null);
    const events = demo
      ? import("./recordings").then(({ loadRecording }) => loadRecording(name))
      : api.replay(src, name);
    events.then((list) => { if (active) replay.load(list); })
      .catch((e) => { if (active) setToast(String(e)); });
    return () => { active = false; };
  }, [source, replayKey]); // eslint-disable-line

  async function closeLive() {
    const id = sessionRef.current;
    sessionRef.current = null;
    if (id) api.closeSession(id).catch(() => undefined);
  }

  async function ensureSession(): Promise<string> {
    if (sessionRef.current) return sessionRef.current;
    setStarting(true);
    try {
      const s = await api.createSession(agentMode, lang);
      sessionRef.current = s.id;
      rawDispatch({ type: "session", session: s, snapshot: s.snapshot });
      return s.id;
    } finally {
      setStarting(false);
    }
  }

  async function send(input: { message: string } | { op_id: string }) {
    setBusy(true);
    setPinnedTurn(null); setPinnedSnap(null);
    // 会话启动需要几秒，先把用户消息显示出来。
    setPendingMessage("message" in input ? input.message : t("confirmAction"));
    try {
      const id = await ensureSession();
      await api.streamTurn(id, input, (event) => {
        if (event.type === "turn_start") setPendingMessage("");
        dispatch(event);
      });
    } catch (e) {
      setToast(String(e));
    } finally {
      setPendingMessage("");
      setBusy(false);
    }
  }

  function switchSource(next: Source) {
    if (next === source) return;
    replay.setPlaying(false);
    reset(); setScenario(null); setPinnedTurn(null); setPinnedSnap(null);
    if (next === "replay") { closeLive(); setReplayKey(""); api.replays().then((r) => setReplays(r.items)).catch(() => undefined); }
    setSource(next); writePref("ow.source.v2", next);
  }

  function newSession(mode: string = agentMode) {
    closeLive(); reset(); setScenario(null); setPinnedTurn(null); setPinnedSnap(null);
    setAgentMode(mode); writePref("ow.mode", mode);
  }

  /** 切换演示场景：已有会话时自动开启一份干净会话，避免上一场景的上下文干扰。 */
  function chooseScenario(next: Scenario) {
    if (busy || running) return;
    if (state.session || state.turns.length) {
      closeLive();
      reset();
      setPinnedTurn(null);
      setPinnedSnap(null);
    }
    setScenario(next);
  }

  function toggleDemo() {
    const next = !showDemo;
    setShowDemo(next);
    writePref("ow.demo", next ? "1" : "0");
  }

  const turns = state.turns;
  const last = turns[turns.length - 1];
  const traceTurn = turns.find((x) => x.n === pinnedTurn) || last;
  const liveTurn = last?.n ?? 0;
  const snapTurns = [0, ...turns.filter((x) => !x.running || state.snapshots[x.n]).map((x) => x.n)];
  const viewSnap = pinnedSnap ?? liveTurn;
  const viewSnapshot = viewSnap === liveTurn ? state.snapshot : state.snapshots[viewSnap] || state.snapshot;
  const viewChanges = turns.find((x) => x.n === viewSnap)?.changes || [];
  const modelCalls = useMemo(() => turns.reduce((s, x) => s + (countKinds(x).model || 0), 0), [turns]);
  const graph = state.session?.graph || idleGraph || { mode: agentMode, nodes: [], edges: [] };
  const running = !!last?.running;
  const mode = state.session?.mode || agentMode;
  const boundId = state.snapshot?.bound_user;
  const boundUser = boundId ? state.snapshot?.business?.users?.[boundId] : undefined;
  const boundName = boundUser
    ? `${boundUser.name?.first_name ?? ""} ${boundUser.name?.last_name ?? ""}`.trim() || boundUser.user_id
    : "";
  const boundInitials = boundName
    ? boundName.split(/\s+/).map((w: string) => w[0]).join("").slice(0, 2).toUpperCase()
    : "OW";

  const replayBar = (
    <div className="replay-bar">
      <button className="btn" onClick={() => replay.index === replay.events.length ? replay.restart() : replay.setPlaying(!replay.playing)}>{replay.playing ? `❚❚ ${t("pause")}` : `▶ ${t("play")}`}</button>
      <button className="btn" onClick={replay.restart}>↺</button>
      <div className="progress"><i style={{ width: `${replay.events.length ? (replay.index / replay.events.length) * 100 : 0}%` }} /></div>
      <div className="seg">
        {[1, 2, 4].map((s) => <button key={s} className={replay.speed === s ? "on" : ""} onClick={() => replay.setSpeed(s)}>{s}×</button>)}
      </div>
    </div>
  );

  return (
    <div className={demo ? "app pages" : "app"}>
      <header className="topbar">
        <div className="brand">
          <img src={import.meta.env.BASE_URL + "logo.svg"} alt="" />
          <div className="brand-copy"><b>OrderWeave</b><span>{t("portal")}</span></div>
        </div>
        <span className="portal-tagline">{t("portalTagline")}</span>
        <div className="spacer" />
        <div className={"user-chip" + (boundUser ? "" : " guest")}>
          <span className="user-avatar">{boundInitials}</span>
          <div className="user-copy">
            <b>{boundName || t("guest")}</b>
            <small>{boundUser?.email || t("privateToYou")}</small>
          </div>
          {boundUser && <span className="verify-pill">{t("verified")}</span>}
        </div>
        <div className="status-dot"><i />{demo ? (lang === "zh" ? "录制回放" : "Recorded demo") : t("serviceOnline")}</div>
        <div className="seg lang-seg">
          <button className={lang === "en" ? "on" : ""} onClick={() => setLang("en")}>EN</button>
          <button className={lang === "zh" ? "on" : ""} onClick={() => setLang("zh")}>中</button>
        </div>
        {!demo && <button className={"btn demo-toggle" + (showDemo ? " open" : "")} onClick={toggleDemo}>
          <span>{showDemo ? "▴" : "▾"}</span>{t("demoControls")}
        </button>}
      </header>

      {showDemo && (
        <div className="demo-bar">
          <div className="demo-label"><span />{t("demoControls")}</div>
          {demo ? <span className="demo-label">{lang === "zh" ? "选择场景" : "Scenario"}</span> : <div className="seg">
            <button className={source === "live" ? "on" : ""} onClick={() => switchSource("live")}>{t("live")}</button>
            <button className={source === "replay" ? "on" : ""} onClick={() => switchSource("replay")}>{t("replay")}</button>
          </div>}
          {source === "live" ? (
            <div className="seg">
              <button className={mode === "single" ? "on" : ""} disabled={busy} onClick={() => newSession("single")}>{t("single")}</button>
              <button className={mode === "multi" ? "on" : ""} disabled={busy} onClick={() => newSession("multi")}>{t("multi")}</button>
            </div>
          ) : (
            <select className="select" value={replayKey} onChange={(e) => setReplayKey(e.target.value)} title={t("replayHint")}>
              {!replays.length && <option value="">{t("replayPick")}</option>}
              {replays.map((r) => (
                <option key={`${r.source}/${r.name}`} value={`${r.source}/${r.name}`}>
                  {r.title?.[lang] ?? r.name} · {r.turns}{lang === "zh" ? " 轮" : "T"}
                </option>
              ))}
            </select>
          )}
          <div className="spacer" />
          <div className={"status-dot" + (running ? "" : " idle")}>
            <i />{running
              ? `${turnLabel(lang, last.n)} · ${t("running")}`
              : mode === "single" ? t("single") : t("multi")}
          </div>
          <div className="meter">
            <span>{t("turns")} <b>{turns.length}</b></span>
            <span>{t("modelCalls")} <b>{modelCalls}</b></span>
            <span>{t("cost")} <b className="mono">¥{state.cost.toFixed(3)}</b></span>
          </div>
          {source === "live" && <button className="btn primary" disabled={busy} onClick={() => newSession()}>↺ {t("newSession")}</button>}
        </div>
      )}

      <main className="columns">
        <ChatPanel greeting={state.session?.greeting || greetings[lang]} sessionLanguage={state.session?.language || lang} turns={turns} live={source === "live"} busy={busy || running}
          starting={starting} scenarios={scenarios} scenario={scenario} onScenario={chooseScenario}
          onSend={(message) => send({ message })} onConfirm={(op_id) => send({ op_id })}
          selected={traceTurn?.n ?? 0} onSelect={(n) => { setPinnedTurn(n); setPinnedSnap(n); }}
          pending={pendingActions(state.snapshot)} replayBar={replayBar} pendingMessage={pendingMessage} />

        <DbPanel snapshot={viewSnapshot} changes={viewChanges} turns={snapTurns} viewTurn={viewSnap}
          onViewTurn={(n) => setPinnedSnap(n === liveTurn ? null : n)} liveTurn={liveTurn}
          sessionId={source === "live" ? state.session?.id : undefined} flashSeq={flashSeq}
          liveData={source === "live"} />

        <section className="col trace-col">
          <div className="col-h">
            <h2>{t("trace")}</h2>
            <small>LangGraph · {mode === "single" ? t("single") : t("multi")}</small>
          </div>
          <GraphView graph={graph} turn={traceTurn} />
          {turns.length > 0 && (
            <div className="turn-tabs">
              {turns.map((x) => (
                <button key={x.n} className={x.n === traceTurn?.n ? "on" : ""} onClick={() => setPinnedTurn(x.n === liveTurn ? null : x.n)}>
                  {x.running && <span className="spin" />}{turnLabel(lang, x.n)}
                </button>
              ))}
            </div>
          )}
          <div className="col-b">
            {traceTurn ? <TraceTree key={traceTurn.n} turn={traceTurn} onJump={() => setPinnedSnap(traceTurn.n === liveTurn ? null : traceTurn.n)} />
              : <div className="empty">{t("noTurn")}</div>}
          </div>
        </section>
      </main>
      {toast && <div className="toast">{toast}</div>}
    </div>
  );
}
