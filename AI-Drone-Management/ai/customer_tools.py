"""Tools the CUSTOMER agent may use (bound to one customer; no fleet-admin access)."""
import time

from ai import slots
from ai.places import resolve_place
from database.db import PLACES
from modules import orders, payments

_o = lambda props, req=(): {"type": "object", "properties": props, "required": list(req)}
_s, _n, _i = {"type": "string"}, {"type": "number"}, {"type": "integer"}
QUOTE_TTL = 600
PRIO = {"type": "string", "enum": ["Normal", "High"], "description": "High = express (1.5x price)"}


def build(cid, ctx=None):
    ctx = ctx if ctx is not None else {}
    def _pl(a, b):
        p, d = resolve_place(a), resolve_place(b)
        if not p or not d:
            return None, None, {"error": f"Unknown place. Known places: {', '.join(PLACES)}"}
        if p == d:
            return None, None, {"error": "Pickup and destination are the same"}
        return p, d, None

    def _key(p, d, kg, priority):
        return (p, d, round(float(kg), 3), priority or "Normal")

    def quote_delivery(pickup, destination, weight_kg, priority="Normal"):
        p, d, e = _pl(pickup, destination)
        if e:
            return e
        q = orders.quote(p, d, float(weight_kg), priority)
        if q.get("ok"):
            ctx.setdefault("quoted", {})[_key(p, d, weight_kg, priority)] = time.time()
        return q

    def place_order(item, pickup, destination, weight_kg, priority="Normal"):
        """Guard: an order is only created for a request that was quoted in this chat (recently) and when the
        customer's latest message is not a refusal or a hesitation. No quote / no clear yes -> no order."""
        p, d, e = _pl(pickup, destination)
        if e:
            return e
        t0 = ctx.get("quoted", {}).get(_key(p, d, weight_kg, priority))
        if t0 is None or time.time() - t0 > QUOTE_TTL:
            return {"error": "not_quoted", "reason": "Quote this exact delivery first (call quote_delivery) and show it to the customer. "
                                                     "If the quote is older than 10 minutes, quote again."}
        if slots.affirmation(ctx.get("last_user", "")) in ("no", "hedge"):
            return {"error": "not_confirmed", "reason": "The customer has not clearly confirmed. Ask: shall I place the order, yes or no?"}
        r = orders.create_order(cid, item, p, d, float(weight_kg), priority)
        if "order_id" in r:
            ctx["pay_order"] = ctx["last_order"] = ctx["placed"] = r["order_id"]
            ctx.get("quoted", {}).pop(_key(p, d, weight_kg, priority), None)
        return r

    def start_payment(order_id, method):
        """method: telebirr | cbebirr. Shows the QR code to the customer in the app."""
        if method not in ("telebirr", "cbebirr"):
            return {"error": "method must be telebirr or cbebirr"}
        info = orders.order_info(order_id, cid)
        if "error" in info or info["stage"] != "awaiting_payment":
            return {"error": "order is not awaiting payment"}
        payments.start(order_id, method)
        ctx["pay_order"] = int(order_id)
        return {"qr_shown_to_customer": True, "method": method, "amount": info["price"]}

    def pay_cash_on_delivery(order_id):
        info = orders.order_info(order_id, cid)
        if "error" in info or info["stage"] != "awaiting_payment":
            return {"error": "order is not awaiting payment"}
        payments.choose_cod(order_id)
        ctx["placed"] = int(order_id)
        ctx.pop("pay_order", None)
        return orders.order_info(order_id, cid)

    def payment_status(order_id):
        info = orders.order_info(order_id, cid)
        return info if "error" in info else {"order_id": order_id, "pay_status": info["pay_status"], "method": info["pay_method"], "stage": info["stage"]}

    def track_order(order_id=None):
        if order_id is None:
            o = orders.active_order(cid) or (orders.customer_orders(cid) or [None])[0]
            return o or {"error": "No orders yet"}
        return orders.order_info(order_id, cid)

    def my_orders():
        return orders.customer_orders(cid)

    def cancel_order(order_id):
        """Guard: cancelling needs the customer's clear yes to 'cancel order #N?' in the latest message."""
        if slots.affirmation(ctx.get("last_user", "")) != "yes" or ctx.get("cancel_asked") != int(order_id):
            ctx["cancel_asked"] = int(order_id)
            return {"error": "not_confirmed", "reason": f"Ask the customer to confirm cancelling order #{order_id} (yes/no) first."}
        ctx.pop("cancel_asked", None)
        return orders.cancel_order(cid, order_id)

    tools = {"quote_delivery": quote_delivery, "place_order": place_order, "track_order": track_order,
             "my_orders": my_orders, "cancel_order": cancel_order,
             "start_payment": start_payment, "pay_cash_on_delivery": pay_cash_on_delivery, "payment_status": payment_status}
    schemas = [
        {"name": "quote_delivery", "description": "Price, distance, ETA and feasibility for a delivery. Always call before place_order.",
         "input_schema": _o({"pickup": _s, "destination": _s, "weight_kg": _n, "priority": PRIO}, ["pickup", "destination", "weight_kg"])},
        {"name": "place_order", "description": "Create the order (awaiting payment). ONLY after quote_delivery for the same details AND a clear yes from the customer. Refused otherwise. The drone is dispatched after payment.",
         "input_schema": _o({"item": _s, "pickup": _s, "destination": _s, "weight_kg": _n, "priority": PRIO},
                            ["item", "pickup", "destination", "weight_kg"])},
        {"name": "track_order", "description": "Live status of an order (default: the customer's active/latest order).",
         "input_schema": _o({"order_id": _i})},
        {"name": "start_payment", "description": "Show the customer a payment QR code (Telebirr or CBE Birr) for an order awaiting payment. The customer scans it with their wallet app; the drone is dispatched automatically once paid.",
         "input_schema": _o({"order_id": _i, "method": {"type": "string", "enum": ["telebirr", "cbebirr"]}}, ["order_id", "method"])},
        {"name": "pay_cash_on_delivery", "description": "Customer will pay cash on delivery: releases the order for dispatch immediately.",
         "input_schema": _o({"order_id": _i}, ["order_id"])},
        {"name": "payment_status", "description": "Whether an order has been paid.", "input_schema": _o({"order_id": _i}, ["order_id"])},
        {"name": "my_orders", "description": "The customer's order history.", "input_schema": _o({})},
        {"name": "cancel_order", "description": "Cancel an order before the package is picked up. The first call only asks for confirmation; call again after the customer says yes.",
         "input_schema": _o({"order_id": _i}, ["order_id"])},
    ]
    return tools, schemas
