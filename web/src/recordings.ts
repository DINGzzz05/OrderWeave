import type { ReplayItem } from "./api";
import type { LiveEvent } from "./model";

// Only include reviewed, built-in sandbox recordings in the public build.
export const recordings: (ReplayItem & { read: () => Promise<string> })[] = [
  {
    source: "builtin", name: "01-cancel-order", turns: 2, modified: 0,
    title: { zh: "取消订单 · 多 Agent", en: "Cancel order · Multi-agent" },
    read: () => import("../replays/01-cancel-order.jsonl?raw").then((m) => m.default),
  },
  {
    source: "builtin", name: "02-return-item", turns: 3, modified: 0,
    title: { zh: "申请退货", en: "Return an item" },
    read: () => import("../replays/02-return-item.jsonl?raw").then((m) => m.default),
  },
  {
    source: "builtin", name: "03-exchange-item", turns: 3, modified: 0,
    title: { zh: "商品换货", en: "Exchange an item" },
    read: () => import("../replays/03-exchange-item.jsonl?raw").then((m) => m.default),
  },
  {
    source: "builtin", name: "04-update-address", turns: 2, modified: 0,
    title: { zh: "修改收货地址", en: "Update address" },
    read: () => import("../replays/04-update-address.jsonl?raw").then((m) => m.default),
  },
  {
    source: "builtin", name: "05-cancel-order-single-agent", turns: 2, modified: 0,
    title: { zh: "取消订单 · 单 Agent", en: "Cancel order · Single agent" },
    read: () => import("../replays/05-cancel-order-single-agent.jsonl?raw").then((m) => m.default),
  },
  {
    source: "builtin", name: "06-dji-mavic-pro-rag", turns: 1, modified: 0,
    title: { zh: "大疆 Mavic Pro · 手册检索", en: "DJI Mavic Pro · Manual search" },
    read: () => import("../replays/06-dji-mavic-pro-rag.jsonl?raw").then((m) => m.default),
  },
];

export async function loadRecording(name: string): Promise<LiveEvent[]> {
  const item = recordings.find((r) => r.name === name);
  if (!item) throw new Error("Unknown recording");
  const text = await item.read();
  return text.trim().split("\n").map((line) => JSON.parse(line));
}
