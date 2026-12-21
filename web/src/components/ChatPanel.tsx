import { useContext, useEffect, useRef, useState, type ReactNode } from "react";
import type { Scenario } from "../api";
import { LangContext, turnLabel, useT, type Lang } from "../i18n";
import type { Turn } from "../model";
import { countKinds } from "../model";

/** 轻量 Markdown：列表、粗体、行内代码与手册引用转成可读的行内内容。 */
function rich(text: string): ReactNode[] {
  const clean = text.replace(/^(\s*)[-*]\s+/gm, "$1• ");
  const token = /(\*\*[^*\n]+\*\*|`[^`\n]+`|\[([^\]\n]+?\.pdf) PDF p\. ([\d, ]+)\])/g;
  const out: ReactNode[] = [];
  let last = 0;
  let match: RegExpExecArray | null;
  while ((match = token.exec(clean))) {
    if (match.index > last) out.push(clean.slice(last, match.index));
    if (match[1].startsWith("**")) {
      out.push(<strong key={`b${match.index}`}>{match[1].slice(2, -2)}</strong>);
    } else if (match[1].startsWith("`")) {
      out.push(<code key={`c${match.index}`}>{match[1].slice(1, -1)}</code>);
    } else {
      out.push(
        <span key={`r${match.index}`} className="cite-pill" title={match[2]}>
          PDF p. {match[3]}
        </span>,
      );
    }
    last = token.lastIndex;
  }
  if (last < clean.length) out.push(clean.slice(last));
  return out;
}

/** 打字机效果：新到达的回复逐字显示；回放或历史消息直接完整显示。 */
function Reveal({ text, animate }: { text: string; animate: boolean }) {
  const [shown, setShown] = useState(animate ? 0 : text.length);
  useEffect(() => {
    if (!animate) { setShown(text.length); return; }
    setShown(0);
    const step = Math.max(2, Math.round(text.length / 120));
    const timer = setInterval(() => setShown((n) => {
      if (n + step >= text.length) { clearInterval(timer); return text.length; }
      return n + step;
    }), 16);
    return () => clearInterval(timer);
  }, [text, animate]);
  return <span className={shown < text.length ? "caret-blink" : ""}>{rich(text.slice(0, shown))}</span>;
}

function scenarioMessages(scenario: Scenario, language: string): string[] {
  return (language === "zh" ? scenario.messages_zh : scenario.messages) || [];
}

function scenarioCapabilities(scenario: Scenario, language: Lang): string[] {
  return scenario.capabilities?.[language] || [];
}

function scenarioSteps(scenario: Scenario, language: Lang): string[] {
  return scenario.steps?.[language] || [];
}

/**
 * 预输入演示脚本：点击场景或“下一步话术”只会填入输入框，不会自动发送。
 * 用户可以先向面试官讲解，再自行编辑并回车发送。
 */
function PrefillDock(props: {
  scenarios: Scenario[];
  scenario: Scenario | null;
  language: string;
  busy: boolean;
  turns: Turn[];
  choosing: boolean;
  onChoose: (scenario: Scenario) => void;
  onSwitch: () => void;
  onFill: (text: string) => void;
}) {
  const t = useT();
  const lang = useContext(LangContext);
  const scenario = props.scenario;
  const messages = scenario ? scenarioMessages(scenario, props.language) : [];
  const sent = new Set(props.turns.map((turn) => turn.message));
  const foundIndex = messages.findIndex((message) => !sent.has(message));
  // 官方“确认此操作”按钮也会完成最后的确认步骤。
  const confirmedByButton = props.turns.some((turn) => /^(?:Confirmed action |已点击确认操作 )/.test(turn.message));
  const nextIndex = confirmedByButton && foundIndex >= 0 ? messages.length : foundIndex;
  const complete = !!scenario && (nextIndex < 0 || nextIndex >= messages.length);
  const labels = scenario ? scenarioSteps(scenario, lang) : [];
  const done = complete ? messages.length : Math.max(0, nextIndex);
  const progress = messages.length ? Math.round((done / messages.length) * 100) : 0;

  if (props.choosing || !scenario) {
    return (
      <div className="prefill">
        <div className="prefill-h">
          <span className="prefill-icon">↳</span>
          <b>{t("prefill")}</b>
          <span className="prefill-hint">{t("prefillHint")}</span>
        </div>
        <div className="preset-grid">
          {props.scenarios.map((item, index) => {
            const active = item.id === scenario?.id;
            const caps = scenarioCapabilities(item, lang);
            return (
              <button key={item.id} type="button"
                className={"preset-card" + (active ? " active" : "")}
                disabled={props.busy}
                onClick={() => active ? props.onSwitch() : props.onChoose(item)}>
                <span className="preset-num">{String(index + 1).padStart(2, "0")}</span>
                <span className="preset-body">
                  <b>{item.title[lang]}</b>
                  <small>{caps.slice(0, 2).join(" · ") || item.focus}</small>
                </span>
                <span className="preset-go">{active ? "↵" : "→"}</span>
              </button>
            );
          })}
        </div>
      </div>
    );
  }

  const caps = scenarioCapabilities(scenario, lang);
  const stepLabel = labels[nextIndex] || (lang === "zh" ? `第 ${nextIndex + 1} 步` : `Step ${nextIndex + 1}`);
  return (
    <div className="prefill">
      <div className="prefill-h">
        <span className="prefill-icon">↳</span>
        <b>{t("prefill")}</b>
        <span className="prefill-hint">{t("prefillHint")}</span>
        <button type="button" className="prefill-switch" onClick={props.onSwitch}>{t("switchScenario")}</button>
      </div>
      <div className="prefill-active">
        <div className="prefill-current">
          <div>
            <span className="prefill-kicker">{t("demoScenario")}</span>
            <b>{scenario.title[lang]}</b>
          </div>
          <span className="prefill-focus">{scenario.focus}</span>
        </div>
        <div className="prefill-caps">
          {caps.map((cap) => <span className="cap-chip" key={cap}>{cap}</span>)}
        </div>
        <div className="prefill-progress" aria-hidden="true">
          <i style={{ width: `${progress}%` }} />
        </div>
        {complete ? (
          <div className="prefill-complete">✓ {t("scriptComplete")}</div>
        ) : (
          <button type="button" className="prefill-next" disabled={props.busy}
            onClick={() => props.onFill(messages[nextIndex])}>
            <span className="prefill-next-head">
              <span>{t("nextPrompt")} · {nextIndex + 1}/{messages.length}</span>
              <span>{t("fillInput")} →</span>
            </span>
            <b>{stepLabel}</b>
            <p>{messages[nextIndex]}</p>
          </button>
        )}
      </div>
    </div>
  );
}

export function ChatPanel(props: {
  greeting: string; sessionLanguage: string; turns: Turn[]; live: boolean; busy: boolean; starting: boolean;
  scenarios: Scenario[]; scenario: Scenario | null; onScenario: (s: Scenario) => void;
  onSend: (text: string) => void; onConfirm: (opId: string) => void;
  selected: number; onSelect: (n: number) => void;
  pending: any[]; replayBar?: React.ReactNode; pendingMessage?: string;
}) {
  const t = useT();
  const lang = useContext(LangContext);
  const [draft, setDraft] = useState("");
  const [filled, setFilled] = useState(false);
  const [choosing, setChoosing] = useState(!props.scenario);
  const body = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLTextAreaElement>(null);
  const lastTurn = props.turns[props.turns.length - 1];
  const [animated, setAnimated] = useState<Set<number>>(new Set());
  const persona = props.scenario?.persona;

  useEffect(() => {
    body.current?.scrollTo({ top: body.current.scrollHeight, behavior: "smooth" });
  }, [props.turns.length, lastTurn?.response, lastTurn?.running]);

  // 切换场景（包括新建会话）后回到场景选择，避免选中态与真实场景不一致。
  useEffect(() => { setChoosing(!props.scenario); }, [props.scenario?.id]);

  // 预输入的话术通常较长，让输入框随内容增高，演示时能看到完整内容。
  useEffect(() => {
    const el = inputRef.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(132, Math.max(44, el.scrollHeight))}px`;
  }, [draft]);

  // 只对刚完成的那一轮做打字效果。
  useEffect(() => {
    if (lastTurn && !lastTurn.running && lastTurn.response && !animated.has(lastTurn.n)) {
      setAnimated((s) => new Set(s).add(lastTurn.n));
    }
  }, [lastTurn?.running]); // eslint-disable-line

  const canInteract = !props.busy && !props.starting;
  const displayMessage = (message: string) => (
    /^(?:Confirmed action |已点击确认操作 )/.test(message) ? t("confirmReply") : message
  );
  const send = (text: string) => {
    if (!text.trim() || !canInteract) return;
    props.onSend(text.trim());
    setDraft("");
    setFilled(false);
  };

  const fill = (text: string) => {
    if (!text || !canInteract) return;
    setDraft(text);
    setFilled(true);
    requestAnimationFrame(() => {
      const el = inputRef.current;
      el?.focus();
      el?.setSelectionRange(text.length, text.length);
    });
  };

  const choose = (scenario: Scenario) => {
    if (!canInteract) return;
    setChoosing(false);
    props.onScenario(scenario);
    // 切换场景会开启一份新会话，新会话使用当前界面语言。
    fill(scenarioMessages(scenario, lang)[0] || "");
  };

  return (
    <section className="col chat-col">
      <div className="col-h">
        <h2>{t("assistant")}</h2>
        <span className="online-pill"><i />{props.live ? t("serviceOnline") : t("replay")}</span>
        {props.scenario && <small>{props.scenario.title[lang]}</small>}
      </div>
      <div className="col-b" ref={body}>
        {persona && (
          <div className="persona">
            <div className="avatar">{persona.name.split(" ").map((w) => w[0]).join("")}</div>
            <div className="persona-body">
              <b>{persona.name}</b>
              <p>{lang === "zh" ? "邮编" : "zip"} {persona.zip} · {persona.email}</p>
            </div>
            <span className="scenario-tag">{t("demoScenario")}</span>
          </div>
        )}
        {props.scenario && !persona && (
          <div className="persona knowledge-persona">
            <div className="avatar">KB</div>
            <div className="persona-body">
              <b>{props.scenario.title[lang]}</b>
              <p>{props.scenario.focus}</p>
            </div>
            <span className="scenario-tag">{t("demoScenario")}</span>
          </div>
        )}
        {!props.turns.length && !props.pendingMessage && (
          <div className="chat-intro">
            <span className="intro-kicker">ORDERWEAVE · AI SUPPORT</span>
            <h3>{props.greeting}</h3>
            <p>{t("introBody")}</p>
            <div className="trust-row">
              <span><i>✓</i>{t("trustPrivate")}</span>
              <span><i>✓</i>{t("trustConfirm")}</span>
              <span><i>✓</i>{t("trustTrace")}</span>
            </div>
          </div>
        )}
        {props.turns.map((turn) => {
          const kinds = countKinds(turn);
          const isLast = turn.n === lastTurn?.n;
          const waiting = isLast && props.pending.length > 0 && !turn.running;
          return (
            <div key={turn.n}>
              <div className="msg user">{displayMessage(turn.message)}</div>
              {turn.running ? (
                <div className="msg bot typing"><i /><i /><i /></div>
              ) : (
                <div className={"msg bot" + (turn.error ? " error" : "") + (props.selected === turn.n ? " selected" : "")}
                  onClick={() => props.onSelect(turn.n)} style={{ cursor: "pointer" }}>
                  {turn.error ? `${t("error")}: ${turn.error}` : <Reveal text={turn.response || ""} animate={isLast && animated.has(turn.n) && props.live} />}
                  {waiting && (
                    <div className="confirm-card">
                      <b>{t("awaiting")}</b>
                      {props.pending.map((p) => (
                        <div key={p.op_id} className="confirm-action">
                          <div>{p.display_text || [p.kind, p.order_id || p.target_key, p.op_id].join(" · ")}</div>
                          {props.live && (
                            <button type="button" className="btn" disabled={!canInteract}
                              onClick={(event) => { event.stopPropagation(); props.onConfirm(p.op_id); }}>
                              {t("confirmAction")}
                            </button>
                          )}
                        </div>
                      ))}
                    </div>
                  )}
                  <div className="meta">
                    <span className="chip plain">{turnLabel(lang, turn.n)}</span>
                    {kinds.model ? <span className="chip model">{kinds.model} {t("modelCallsShort")}</span> : null}
                    {kinds.tool ? <span className="chip tool">{kinds.tool} {t("toolCallsShort")}</span> : null}
                    {turn.changes.some((c) => c.group === "business") && <span className="chip write">{t("dataWrite")}</span>}
                    {waiting && <span className="chip wait">{t("awaiting")}</span>}
                    {turn.cost != null && <span className="chip plain mono">¥{turn.cost.toFixed(4)}</span>}
                  </div>
                </div>
              )}
            </div>
          );
        })}
        {props.pendingMessage && (
          <>
            <div className="msg user">{props.pendingMessage}</div>
            <div className="msg bot typing"><i /><i /><i /></div>
          </>
        )}
        {props.starting && <div className="empty">{t("starting")}</div>}
      </div>
      {props.live ? (
        <>
          <PrefillDock scenarios={props.scenarios} scenario={props.scenario}
            language={props.sessionLanguage} busy={!canInteract} turns={props.turns} choosing={choosing}
            onChoose={choose} onSwitch={() => setChoosing(true)} onFill={fill} />
          {filled && <div className="filled-note">✓ {t("filledNote")}</div>}
          <div className="composer">
            <textarea ref={inputRef} rows={1} placeholder={t("placeholder")} value={draft}
              onChange={(e) => { setDraft(e.target.value); if (!e.target.value) setFilled(false); }}
              onKeyDown={(e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(draft); } }} />
            <button className="send" disabled={!draft.trim() || !canInteract} onClick={() => send(draft)}
              title={t("sendHint")}>↑</button>
          </div>
          <div className="composer-hint">{t("sendHint")}</div>
        </>
      ) : props.replayBar}
    </section>
  );
}
