import { createContext, useContext } from "react";

export type Lang = "en" | "zh";

const dict = {
  en: {
    console: "Console", live: "Live", replay: "Replay", single: "Single agent", multi: "Multi-agent",
    newSession: "New session", turns: "Turns", modelCalls: "Model calls", cost: "Cost",
    conversation: "Conversation", database: "Database", trace: "Trace",
    business: "Profile & orders", sessionState: "Session state", snapshot: "Snapshot", liveTag: "live",
    dataVersion: "Data point",
    searchAll: "Search all data…", changesThisTurn: "Changes in this turn", noChanges: "No data changed in this turn.",
    noEntities: "Nothing bound yet. Once the agent authenticates a customer, their profile and orders appear here.",
    placeholder: "Message the agent…", startHint: "Pick a scenario to start, or type your own message.",
    awaiting: "Awaiting your confirmation", confirmAction: "Confirm action", confirmReply: "I confirm this action.", running: "running", thinking: "Agent is working…",
    turn: "Turn", waiting: "waiting for user", expand: "expand", collapse: "collapse",
    systemPrompt: "System prompt", recentMessages: "Recent messages", output: "Output", input: "Input", result: "Result",
    usage: "Usage", dbChanges: "DB changes", graph: "Workflow", legendNode: "node", legendModel: "model",
    legendTool: "tool", legendGuard: "guard", legendConfirm: "confirm", replayPick: "Choose a recording",
    play: "Play", pause: "Pause", restart: "Restart", speed: "Speed", noTurn: "Send a message to see the agent's path.",
    starting: "Starting a sandbox session…", error: "Error", cacheHit: "cache hit", out: "out", in: "in",
    users: "Users", orders: "Orders", products: "Products",
    user: "User", order: "Order", orderStatus: "status", address: "address", email: "email",
    paymentHistory: "payment_history", paymentMethods: "payment_methods", fulfillments: "fulfillments", raw: "Raw JSON", entered: "in view",
    bound: "bound this session", results: "Search results", clear: "Clear", draft: "Draft", final: "Published",
    findings: "Findings", accepted: "Accepted", rejected: "Rejected", decisions: "Decisions", ops: "Proposed ops",
    tools: "Tools", children: "steps", greeting: "Greeting", replayHint: "Recorded sessions replay the exact event stream — no model calls.",

    // User-facing shell
    portal: "Customer service desk",
    portalTagline: "Your orders · Your data · Explainable AI support",
    demoControls: "Demo controls", serviceOnline: "Service online", verified: "Verified", guest: "Guest",
    privateToYou: "Private to you", myData: "My data", liveDatabase: "Live business database",
    currentAccount: "Current account", replayData: "Replay data",
    myProfile: "My profile", myOrders: "My orders", relatedProducts: "Related products",
    searchMyData: "Search my data…", technicalDetails: "Technical details", product: "Product",

    // Prefill demo scripts
    assistant: "AI support",
    prefill: "Prefill", prefillHint: "Click to fill the input. It never sends automatically.",
    sendHint: "Enter to send · Shift+Enter for a new line",
    demoScenario: "Demo scenario", switchScenario: "Switch scenario", fillInput: "Fill input",
    nextPrompt: "Next prompt", scriptComplete: "Demo script complete. Switch to another scenario to keep showcasing.",
    filledNote: "Filled into the input. Edit if needed, then press Enter.",
    introTitle: "Hi, I'm your OrderWeave assistant",
    introBody: "I can help you check orders, update addresses, cancel, return or exchange items. Before any change is written, I'll show you exactly what will happen and wait for your confirmation.",
    trustPrivate: "Only your data", trustConfirm: "Confirm before writes", trustTrace: "Traceable end to end",
    modelCallsShort: "model calls", toolCallsShort: "tool calls", dataWrite: "Data written",
  },
  zh: {
    console: "控制台", live: "实时", replay: "回放", single: "单智能体", multi: "多智能体",
    newSession: "新建会话", turns: "轮次", modelCalls: "模型调用", cost: "费用",
    conversation: "对话", database: "数据库", trace: "执行链路",
    business: "资料与订单", sessionState: "会话状态", snapshot: "快照", liveTag: "实时",
    dataVersion: "数据时点",
    searchAll: "搜索全库…", changesThisTurn: "本轮变更", noChanges: "本轮没有数据变化。",
    noEntities: "完成身份核验后，这里只展示属于你的资料与订单。",
    placeholder: "给客服 Agent 发消息…", startHint: "选择一个场景开始，或直接输入。",
    awaiting: "等待你的确认", confirmAction: "确认此操作", confirmReply: "我确认执行此操作。", running: "进行中", thinking: "Agent 处理中…",
    turn: "第", waiting: "等待用户", expand: "展开", collapse: "收起",
    systemPrompt: "系统提示", recentMessages: "最近消息", output: "输出", input: "输入", result: "结果",
    usage: "用量", dbChanges: "处数据变更", graph: "工作图", legendNode: "节点", legendModel: "模型",
    legendTool: "工具", legendGuard: "守卫", legendConfirm: "确认", replayPick: "选择录制",
    play: "播放", pause: "暂停", restart: "重播", speed: "速度", noTurn: "发送消息后，这里会展示 Agent 的执行路径。",
    starting: "正在启动沙箱会话…", error: "错误", cacheHit: "缓存命中", out: "输出", in: "输入",
    users: "用户", orders: "订单", products: "商品",
    user: "用户", order: "订单", orderStatus: "订单状态", address: "地址", email: "邮箱",
    paymentHistory: "支付记录", paymentMethods: "支付方式", fulfillments: "物流记录", raw: "原始 JSON", entered: "进入视图",
    bound: "本会话已绑定", results: "搜索结果", clear: "清除", draft: "草稿", final: "发布",
    findings: "发现", accepted: "接受", rejected: "拒绝", decisions: "判定", ops: "提议操作",
    tools: "工具", children: "步", greeting: "问候", replayHint: "回放会原样重放录制的事件流，不调用模型。",

    // 用户端外壳
    portal: "用户服务台",
    portalTagline: "我的订单 · 我的数据 · 可解释的智能售后",
    demoControls: "演示控制", serviceOnline: "服务在线", verified: "已认证", guest: "访客",
    privateToYou: "仅本人可见", myData: "我的数据", liveDatabase: "实时业务库",
    currentAccount: "当前账户", replayData: "回放数据",
    myProfile: "我的资料", myOrders: "我的订单", relatedProducts: "相关商品",
    searchMyData: "搜索我的数据…", technicalDetails: "技术详情", product: "商品",

    // 预输入演示脚本
    assistant: "智能客服",
    prefill: "预输入", prefillHint: "点击填入输入框，不会自动发送。",
    sendHint: "Enter 发送 · Shift+Enter 换行",
    demoScenario: "演示场景", switchScenario: "换场景", fillInput: "填入输入框",
    nextPrompt: "下一步话术", scriptComplete: "本场景已演示完，换个场景继续展示。",
    filledNote: "已填入输入框，可修改后按 Enter 发送。",
    introTitle: "你好，我是 OrderWeave 智能客服",
    introBody: "我可以帮你查订单、改地址、取消、退货或换货。涉及数据修改时，我会先展示完整明细，等你明确确认后再写入。",
    trustPrivate: "只展示你的数据", trustConfirm: "写入前二次确认", trustTrace: "过程全程可追溯",
    modelCallsShort: "次模型调用", toolCallsShort: "次工具调用", dataWrite: "数据写入",
  },
};

export type Key = keyof typeof dict.en;
export const LangContext = createContext<Lang>("zh");

export function useT() {
  const lang = useContext(LangContext);
  return (key: Key) => dict[lang][key] || dict.en[key];
}

export function turnLabel(lang: Lang, n: number) {
  return lang === "zh" ? `第 ${n} 轮` : `Turn ${n}`;
}
