import { useId } from "react";
import type { GraphSpec, Turn } from "../model";
import { nodeStatus, walkedEdges } from "../model";
import { useT } from "../i18n";

type Box = { x: number; y: number; w: number; label?: string; round?: boolean };

const H = 24;
// Recorded graphs from before role selection moved into route_agent.
const REPLAY_MULTI: Record<string, Box> = {
  __start__: { x: 14, y: 30, w: 50, label: "input", round: true },
  prepare_state: { x: 84, y: 30, w: 100 },
  route_agent: { x: 204, y: 30, w: 92 },
  select_role: { x: 316, y: 30, w: 90 },
  cancel_return: { x: 428, y: 30, w: 100 },
  leave_return: { x: 548, y: 30, w: 96 },
  general: { x: 116, y: 96, w: 80, round: true },
  technical: { x: 210, y: 96, w: 86, round: true },
  billing: { x: 310, y: 96, w: 74, round: true },
  escalation: { x: 398, y: 96, w: 92, round: true },
  handoff_role: { x: 510, y: 96, w: 96 },
  run_agent: { x: 624, y: 96, w: 82 },
  recover_result: { x: 14, y: 162, w: 104 },
  resume_input: { x: 138, y: 162, w: 96 },
  wait_user: { x: 254, y: 162, w: 82 },
  compose_roles: { x: 356, y: 162, w: 108 },
  update_result: { x: 484, y: 162, w: 104 },
  __end__: { x: 608, y: 162, w: 50, label: "reply", round: true },
};
const REPLAY_SINGLE: Record<string, Box> = { ...REPLAY_MULTI, run_agent: { x: 300, y: 96, w: 92 } };

const SINGLE: Record<string, Box> = {
  __start__: { x: 12, y: 86, w: 50, label: "input", round: true },
  prepare_state: { x: 80, y: 86, w: 100 },
  route_agent: { x: 199, y: 86, w: 88 },
  confirm_action: { x: 341, y: 50, w: 104 },
  cancel_return: { x: 341, y: 86, w: 104 },
  run_agent: { x: 341, y: 122, w: 104 },
  update_result: { x: 580, y: 86, w: 104 },
  __end__: { x: 701, y: 86, w: 50, label: "reply", round: true },
  recover_result: { x: 80, y: 4, w: 100 },
  wait_user: { x: 580, y: 169, w: 104 },
  resume_input: { x: 80, y: 169, w: 100 },
};

const MULTI: Record<string, Box> = {
  ...SINGLE,
  __start__: { ...SINGLE.__start__, y: 122 },
  prepare_state: { ...SINGLE.prepare_state, y: 122 },
  route_agent: { ...SINGLE.route_agent, y: 122 },
  general: { x: 341, y: 160, w: 104, round: true },
  technical: { x: 341, y: 196, w: 104, round: true },
  billing: { x: 341, y: 232, w: 104, round: true },
  escalation: { x: 341, y: 268, w: 104, round: true },
  handoff_role: { x: 477, y: 214, w: 96 },
  compose_roles: { x: 471, y: 140, w: 108 },
  wait_user: { ...SINGLE.wait_user, y: 301 },
  resume_input: { ...SINGLE.resume_input, y: 301 },
};

function anchor(a: Box, b: Box) {
  const ac = { x: a.x + a.w / 2, y: a.y + H / 2 };
  const bc = { x: b.x + b.w / 2, y: b.y + H / 2 };
  if (a.y === b.y) {
    // 同行：左右相连
    if (bc.x > ac.x) return `M${a.x + a.w} ${ac.y}H${b.x - 3}`;
    return `M${a.x} ${ac.y}H${b.x + b.w + 3}`;
  }
  const down = b.y > a.y;
  const sy = down ? a.y + H : a.y;
  const ey = down ? b.y - 3 : b.y + H + 3;
  const mid = (sy + ey) / 2;
  return `M${ac.x} ${sy}C${ac.x} ${mid} ${bc.x} ${mid} ${bc.x} ${ey}`;
}

const centerY = (box: Box) => box.y + H / 2;

function workflowEdge(layout: Record<string, Box>, source: string, target: string) {
  const a = layout[source];
  const b = layout[target];
  const fromY = centerY(a);
  const toY = centerY(b);
  // Give the recovery and waiting loops their own space around the main path.
  switch (`${source}>${target}`) {
    case "__start__>recover_result":
      return `M37 ${a.y}V${toY}H${b.x - 3}`;
    case "recover_result>__end__":
      return `M${a.x + a.w} ${fromY}H726V${b.y - 3}`;
    case "route_agent>update_result":
      return `M243 ${a.y}V38H632V${b.y - 3}`;
    case "update_result>wait_user":
      return `M652 ${a.y + H}V${b.y - 3}`;
    case "wait_user>resume_input":
      return `M${a.x} ${fromY}H${b.x + b.w + 3}`;
    case "resume_input>prepare_state":
      return `M130 ${a.y}V${b.y + H + 3}`;
    case "handoff_role>compose_roles":
      return `M525 ${a.y}V${b.y + H + 3}`;
    case "compose_roles>update_result":
      return `M${a.x + a.w} ${fromY}H596V${b.y + H + 3}`;
    case "handoff_role>update_result":
      return `M${a.x + a.w} ${fromY}H617V${b.y + H + 3}`;
  }
  if (source === "handoff_role") {
    return `M${a.x} ${fromY + 6}C458 ${fromY + 6} 462 ${toY + 6} ${b.x + b.w + 3} ${toY + 6}`;
  }
  const start = a.x + a.w;
  const end = b.x - 3;
  const mid = (start + end) / 2;
  const endY = target === "update_result" ? toY + Math.sign(fromY - toY) * 7 : toY;
  return `M${start} ${fromY}C${mid} ${fromY} ${mid} ${endY} ${end} ${endY}`;
}

export function GraphView({ graph, turn }: { graph: GraphSpec; turn?: Turn }) {
  const t = useT();
  const arrowId = useId();
  const single = graph.mode === "single";
  const recordedLayout = graph.nodes.includes("select_role") || graph.nodes.includes("leave_return");
  const layout = recordedLayout ? (single ? REPLAY_SINGLE : REPLAY_MULTI) : (single ? SINGLE : MULTI);
  const status = nodeStatus(turn);
  const walked = walkedEdges(turn);
  const running = turn?.running ? turn.path[turn.path.length - 1] : undefined;
  const nodes = [...graph.nodes, "__start__", "__end__"].filter((n, i, all) => layout[n] && all.indexOf(n) === i);
  const edges = graph.edges.filter(({ source, target }) => {
    if (!layout[source] || !layout[target]) return false;
    // A role handoff may run the same connection in reverse. Show it when that route runs.
    return source !== "handoff_role" || !layout[target].round ||
      (!recordedLayout && walked.has(`${source}>${target}`));
  });
  edges.sort((a, b) => Number(walked.has(`${a.source}>${a.target}`)) - Number(walked.has(`${b.source}>${b.target}`)));
  return (
    <div className="graph">
      <div className="legend">
        <span><i style={{ background: "var(--ink)" }} />{t("legendNode")}</span>
        <span><i style={{ background: "var(--model)" }} />{t("legendModel")}</span>
        <span><i style={{ background: "var(--tool)" }} />{t("legendTool")}</span>
        <span><i style={{ background: "var(--guard)" }} />{t("legendGuard")}</span>
        <span><i style={{ background: "var(--wait)" }} />{t("legendConfirm")}</span>
      </div>
      <svg viewBox={recordedLayout ? "0 0 720 200" : `0 0 760 ${single ? 212 : 344}`}>
        <defs>
          <marker id={`${arrowId}-idle`} viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" markerUnits="userSpaceOnUse" orient="auto">
            <path d="M0 0L8 4L0 8z" fill="var(--graph-edge)" />
          </marker>
          <marker id={`${arrowId}-active`} viewBox="0 0 8 8" refX="7" refY="4" markerWidth="8" markerHeight="8" markerUnits="userSpaceOnUse" orient="auto">
            <path d="M0 0L8 4L0 8z" fill="var(--brand)" />
          </marker>
        </defs>
        {recordedLayout && !single && <text className="lane" x="14" y="112">ROLES</text>}
        {edges.map((e) => {
          const key = `${e.source}>${e.target}`;
          const isWalked = walked.has(key);
          const hot = isWalked && running === e.target;
          return (
            <path key={key} data-source={e.source} data-target={e.target}
              className={"ge" + (hot ? " hot" : isWalked ? " walked" : "")}
              d={recordedLayout ? anchor(layout[e.source], layout[e.target]) : workflowEdge(layout, e.source, e.target)}
              markerEnd={`url(#${arrowId}-${isWalked ? "active" : "idle"})`} />
          );
        })}
        {nodes.map((name) => {
          const box = layout[name];
          const st = status[name];
          const cls = "gn " + (st || "ghost") + (name.startsWith("__") ? " terminal" : "");
          return (
            <g key={name} className={cls}>
              {st === "running" && <rect className="halo" x={box.x} y={box.y} width={box.w} height={H} rx={box.round ? 12 : 8} />}
              <rect x={box.x} y={box.y} width={box.w} height={H} rx={box.round ? 12 : 8} />
              <text x={box.x + box.w / 2} y={box.y + 16} textAnchor="middle">{box.label || name}</text>
            </g>
          );
        })}
        {status["wait_user"] === "waiting" && (
          <text className="glabel" x={layout.wait_user.x + layout.wait_user.w / 2} y={layout.wait_user.y + H + 13} textAnchor="middle"
            style={{ fill: "var(--wait)" }}>{t("waiting")}</text>
        )}
      </svg>
    </div>
  );
}
