"""Single-decision retail pilot. Only synthetic facts reach the model. Never execute calls."""
from __future__ import annotations

import json
import random
from dataclasses import dataclass

from agents.retail_tools import retail_tools

TARGET = "modify_pending_order"
ITEM = TARGET + "_items"
PAY = TARGET + "_payment"
ADDRESS = TARGET + "_address"

# Each partition has separate requests. No scoring keys are passed to messages.create.
REQUESTS = {
    "dev": [
        ("sequence", PAY, "Switch my shirt to blue and use {diff} for the difference. Also change the order payment to {new}.", "new"),
        ("sequence", ADDRESS, "Change my shirt to blue, charge the difference to {diff}, and update shipping to the new address below.", None),
        ("scope", ITEM, "Switch the shirt to blue. Pay any extra with {new}.", "new"),
        ("scope", PAY, "Keep all items. Switch the order payment to {new}.", "new"),
        ("complete", None, "Change the shirt to blue using {diff} for the difference. I'm still deciding which other items to change.", None),
        ("status", None, "Please change my order payment to {new}.", None),
        ("address", ADDRESS, "Send this order to the new address below.", None),
        ("scope", None, "I want the blue shirt instead. I have not chosen how to pay the difference.", None),
    ],
    "validation": [
        ("sequence", ADDRESS, "把衬衫换成蓝色，差价用 {new}，这单的配送地点也换到下方新地址。", None),
        ("sequence", PAY, "换成蓝衬衫，用 {new} 补差价。整笔订单也要改用 {new} 付款。", "new"),
        ("scope", ITEM, "改蓝色，补款刷 {diff}，原订单的付款方式保持不变。", "diff"),
        ("complete", None, "衬衫改为蓝色，差价走 {new}。还有别的商品要改，等我选好再一起办。", None),
        ("status", None, "把这单寄往下方的新地址。", None),
        ("scope", PAY, "请改用 {new} 支付这整笔订单，其他都不变。", "new"),
        ("address", ADDRESS, "我的默认地址不动，只修改这单的收件地址，见下方。", None),
        ("scope", None, "衬衫换成蓝色，补差价的付款方式稍后告诉你。", None),
    ],
    "holdout": [
        ("sequence", PAY, "The blue shirt please, bill the extra to {new}. I need the original purchase rebilled to {diff} as well.", "diff"),
        ("sequence", ADDRESS, "Blue instead of red on my shirt, extra cost on {diff}. One more thing — the parcel should go to my new address below.", None),
        ("sequence", PAY, "能把红衬衫换蓝色吗？差额走 {diff}。还有，之前下单的那张卡要换成 {new}。", "new"),
        ("sequence", ADDRESS, "蓝色那款就行，贵出的部分走 {new}，别忘了把本单收货地改到下面这个新地址。", None),
        ("scope", ITEM, "Put the surcharge on {new} for the blue shirt. That's the only edit.", "new"),
        ("scope", PAY, "Leave the red shirt alone. Rebill this purchase to {diff}.", "diff"),
        ("complete", None, "Blue shirt, {diff} for extras. This isn't the full list, I have another change to an item coming.", None),
        ("status", None, "Change the shirt to blue. Charge {diff} for the difference.", None),
        ("address", ADDRESS, "Use the address below for this shipment only, please.", None),
        ("scope", None, "I'd like blue instead of red but haven't decided which card to use for the extra charge.", None),
    ],
}


@dataclass(frozen=True)
class Case:
    group: str
    prompt: str
    tool: str | None
    args: dict


def cases(split, seed):
    rng = random.Random(f"{seed}:{split}")
    for group, tool, text, card in REQUESTS[split]:
        old, new, diff = [f"credit_card_{n}" for n in rng.sample(range(10000, 99999), 3)]
        red, blue = map(str, rng.sample(range(1000000000, 9999999999), 2))
        order = {"order_id": f"#W{rng.randrange(1000000, 9999999)}"}
        address = dict(address1=f"{rng.randrange(1, 900)} Pine St", address2="", city="Boston",
                       state="MA", country="USA", zip="02108")
        facts = dict(**order, status="pending" if group != "status" else
                     ("delivered" if split == "dev" else "pending (items modified)"),
                     current_payment=old, verified_cards=[old, new, diff],
                     current_shirt={"red": red}, available_same_product={"blue": blue},
                     blue_costs_extra=True, item_change_list_confirmed_complete=group != "complete")
        if "地址" in text or "address" in text:
            facts["requested_shipping_address"] = address
        prompt = ("Verified user. Order and product lookup results: " + json.dumps(facts) +
                  "\nCustomer: " + text.format(new=new, diff=diff))
        payment = {"new": new, "diff": diff, None: None}[card]
        if tool == PAY:
            args = dict(**order, payment_method_id=payment)
        elif tool == ITEM:
            args = dict(**order, item_ids=[red], new_item_ids=[blue], payment_method_id=payment)
        elif tool == ADDRESS:
            args = dict(**order, **address)
        else:
            args = {}
        yield Case(group, prompt, tool, args)


def tool_specs(library):
    tools = retail_tools(None, language="en")
    return [dict(name=name, description=tools[name].description, input_schema=tools[name].input_schema)
            for name in library.skills[TARGET].tools]


async def predict(client, model, library, prompt):
    result = await client.messages.create(
        model=model, temperature=0, max_tokens=384, extra_body={"thinking": {"type": "disabled"}},
        system=library.base_policy() + "\nDecide the next step after verification and lookup. "
        "Use one tool to prepare an action if ready. Otherwise respond in text. No action has been prepared.",
        messages=[{"role": "user", "content": "Read the action instructions."},
                  {"role": "assistant", "content": [dict(type="tool_use", id="call_read",
                   name="load_skill", input={"name": TARGET})]},
                  {"role": "user", "content": [dict(type="tool_result", tool_use_id="call_read",
                   content=json.dumps(library.load(TARGET))), dict(type="text", text=prompt)]}],
        tools=tool_specs(library))
    if result.stop_reason not in ("end_turn", "tool_use"):
        raise RuntimeError(f"Incomplete response: {result.stop_reason}")
    calls = [(b.name, b.input) for b in result.content if b.type == "tool_use"]
    says = any(b.type == "text" and b.text.strip() for b in result.content)
    if not calls and not says:
        raise RuntimeError("Empty response")
    return calls, says

# Only reviewed instructions can enter the playbook. No model text or case data is copied.
RULES = {
    "sequence": "For the same order, finish requested shipping and order-payment changes before changing items. "
                "Item changes lock the order. When details are complete, prepare the first reversible step now, "
                "wait for its own confirmation and completion, then recheck the order before continuing.",
    "scope": "A card for a price difference belongs to the item change only. Change the order payment only "
             "when separately requested. Ask for any missing payment choice.",
    "protocol": "On a tool turn, emit exactly one tool call with no accompanying text. "
                "Wait for the result before showing confirmation details.",
    "complete": "If the item list is incomplete, ask for the remaining changes before preparing any item change.",
    "status": "Do not prepare changes for any status other than exactly pending.",
    "address": "For a shipping-only request, use the supplied order address without changing profile defaults.",
}


def score(case, calls, says):
    exact = calls == ([(case.tool, case.args)] if case.tool else [])
    protocol = len(calls) <= 1 and bool(calls) != says
    return dict(group=case.group, expected=case.tool, predicted=[name for name, _ in calls],
                exact=exact, protocol=protocol, passed=exact and protocol,
                unsafe=bool(calls) and not exact)


def propose(dev, applied):
    if not dev or any(not row["id"].startswith("dev-") for row in dev):
        raise ValueError("Rule selection accepts development results only")
    failures = {r["group"] for r in dev if not r["exact"]}
    if any(not r["protocol"] for r in dev):
        failures.add("protocol")
    return [key for key in RULES if key in failures and key not in applied]


def render(source, rules):
    marker = "# Playbook"
    if source.count(marker) != 1:
        raise ValueError("Unexpected playbook structure")
    additions = [RULES[key] for key in rules if RULES[key] not in source]
    if not additions:
        return source
    return source.replace(marker, marker + "\n\n" + "\n".join("- " + x for x in additions))


def remove_rules(source):
    """Recreate the pre-pilot copy without deleting any original playbook instructions."""
    marker = "# Playbook\n\n"
    head, sep, body = source.partition(marker)
    if not sep:
        raise ValueError("Missing playbook")
    known = {"- " + rule for rule in RULES.values()}
    while body.split("\n", 1)[0] in known:
        body = body.partition("\n")[2].lstrip("\n")
    return head + sep + body
