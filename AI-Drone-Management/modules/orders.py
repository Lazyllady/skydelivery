"""Customer orders: quote, create + dispatch, track, cancel."""
import json
import random

from ai import controller, planner
from ai.engine import SPEED_KMH, rank_drones
from simulation import flight
from database.db import PLACES, df, execute, log_event, rows
from modules import catalog, missions as ms

MAX_KG = 5.0
STAGES = ["queued", "to_pickup", "in_flight", "delivered"]


def price(km, kg, priority="Normal"):
    p = 40 + 7 * km + 10 * kg
    if priority in ("High", "Critical"):
        p *= 1.5
    return int(round(p / 5) * 5)


def get_or_create_customer(name, phone):
    phone = phone.strip()
    r = rows("SELECT * FROM customers WHERE phone=?", (phone,))
    if r:
        return r[0]
    cid = execute("INSERT INTO customers(name,phone) VALUES(?,?)", (name.strip() or "Customer", phone))
    return rows("SELECT * FROM customers WHERE id=?", (cid,))[0]


def _mission(pickup, dest, kg, priority):
    a, b = PLACES[pickup], PLACES[dest]
    return {"priority": priority, "payload_kg": float(kg), "pickup_lat": a[0], "pickup_lon": a[1],
            "dest_lat": b[0], "dest_lon": b[1]}


def _why_not(cap, kg):
    """Why NO drone can do the job: (reason code, numbers) for a customer-friendly explanation."""
    codes = {r["code"]: {c for c, _t, _n in r["reasons"]} for r in cap}
    if any("weather" in c for c in codes.values()):
        n = next(n for r in cap for c, _t, n in r["reasons"] if c == "weather")
        return "weather", {"wind": n["wind"], "rain": n["rain"]}
    if any("blocked" in c for c in codes.values()):
        n = next(n for r in cap for c, _t, n in r["reasons"] if c == "blocked")
        return "blocked", {"zone": n["zone"]}
    if all("capacity" in c for c in codes.values()):
        return "capacity", {"payload": kg, "max_capacity": max(r["drone"]["capacity_kg"] for r in cap)}
    able = [r for r in cap if "capacity" not in codes[r["code"]]]
    ranged = [r for r in able if "range" in codes[r["code"]]]
    if ranged:
        r = min(ranged, key=lambda x: x["round_trip_km"] - x["usable_range_km"])
        return "range", {"round_trip_km": r["round_trip_km"], "usable_range_km": r["usable_range_km"], "drone": r["code"]}
    r = max(able, key=lambda x: x["battery_after"])
    return "battery", {"battery_after": r["battery_after"], "required": r["required_reserve"], "drone": r["code"]}


def _alternatives(pickup, dest, kg, priority, limit=2):
    """Nearby destinations (closer to the pickup than the refused one) that we CAN serve - used to help the customer."""
    from ai.planner import haversine
    far = haversine(*PLACES[pickup], *PLACES[dest])
    cands = sorted((p for p in PLACES if p not in (pickup, dest) and haversine(*PLACES[pickup], *PLACES[p]) < far * 0.85),
                   key=lambda p: haversine(*PLACES[p], *PLACES[dest]))
    out = []
    for p in cands[:6]:
        if quote(pickup, p, kg, priority, suggest=False)["ok"]:
            out.append(p)
        if len(out) >= limit:
            break
    return out


def quote(pickup, dest, kg, priority="Normal", product=None, suggest=True):
    """Can we do it, how far, how long, how much. reason in: too_heavy too_large handling_wind handling_rain weather range
    blocked capacity battery. A refusal also carries `detail` (the numbers behind it) and `alternatives` (places we can serve).
    `product` (a catalog row) adds its size and handling checks."""
    if kg > MAX_KG:
        return {"ok": False, "reason": "too_heavy", "detail": {"payload": kg, "max_capacity": MAX_KG}}
    if product:
        bad = catalog.handling_check(product)
        if bad:
            return {"ok": False, "reason": bad}
    m = _mission(pickup, dest, kg, priority)
    leg = planner.plan([PLACES[pickup], PLACES[dest]])
    km = planner.length(leg)
    drones = rows("SELECT * FROM drones")
    cap = rank_drones([dict(d, status="Available") for d in drones], m)   # ability, ignoring who is busy
    ok_cap = [r for r in cap if r["eligible"]]
    if not ok_cap:
        reason, detail = _why_not(cap, kg)
        out = {"ok": False, "reason": reason, "detail": detail, "km": round(km, 1)}
        if suggest and reason in ("range", "battery"):
            out["alternatives"] = _alternatives(pickup, dest, kg, priority)
        return out
    now = [r for r in rank_drones(drones, m) if r["eligible"]]
    best = now[0] if now else None
    eta = best["eta_min"] if best else ok_cap[0]["eta_min"] + 10
    return {"ok": True, "km": round(km, 1), "eta_min": int(round(eta)), "price": price(km, kg, priority),
            "drone_now": best["code"] if best else None, "queued": best is None}


def create_order(cid, item, pickup, dest, kg, priority="Normal"):
    """Create the order AWAITING PAYMENT. The drone is dispatched by release_order() once paid (or COD chosen)."""
    q = quote(pickup, dest, kg, priority)
    if not q["ok"]:
        return {"error": q["reason"], "reason": q["reason"]}
    code = str(random.randint(1000, 9999))
    mid = execute(
        "INSERT INTO missions(title,type,pickup_name,pickup_lat,pickup_lon,dest_name,dest_lat,dest_lon,payload_kg,"
        "priority,status,customer_id,item,delivery_code,price,pay_status) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (f"Delivery: {item} ({pickup.split(' (')[0]} to {dest.split(' (')[0]})", "Delivery", pickup, *PLACES[pickup],
         dest, *PLACES[dest], float(kg), priority, "AwaitingPayment", cid, item, code, q["price"], "Unpaid"))
    log_event("INFO", f"Customer order #{mid}: {item} {kg} kg {pickup} to {dest} (awaiting payment)")
    return {"order_id": mid, "code": code, "price": q["price"], "km": q["km"], "eta_min": q["eta_min"],
            "drone": None, "queued": True, "awaiting_payment": True}


def release_order(order_id):
    """Payment confirmed (or COD): hand the mission to the AI controller / best drone."""
    rows_ = rows("SELECT * FROM missions WHERE id=? AND status='AwaitingPayment'", (int(order_id),))
    if not rows_:
        return {"error": "order is not awaiting payment"}
    execute("UPDATE missions SET status='Pending' WHERE id=?", (int(order_id),))
    mission = rows("SELECT * FROM missions WHERE id=?", (int(order_id),))[0]
    ranking = rank_drones(rows("SELECT * FROM drones"), mission)
    ok = [r for r in ranking if r["eligible"]]
    drone = None
    if ok:
        controller.assign_with_reason(mission, ranking, ok[0]["code"])
        drone = ok[0]["code"]
    log_event("INFO", f"Order #{order_id} released for dispatch" + (f" to {drone}" if drone else " (queued)"))
    return {"order_id": int(order_id), "drone": drone, "queued": drone is None}


def order_info(order_id, cid=None):
    """Order + live flight state. With `cid` a customer only ever sees their own orders."""
    r = rows("SELECT * FROM missions WHERE id=?", (int(order_id),))
    if not r or (cid is not None and r[0]["customer_id"] != cid):
        return {"error": f"Order #{order_id} not found"}
    m = r[0]
    last = rows("SELECT id FROM assignments WHERE mission_id=? ORDER BY id DESC LIMIT 1", (m["id"],))
    a = flight._A(last[0]["id"]) if last else None
    info = {"order_id": m["id"], "item": m["item"] or "package", "weight_kg": m["payload_kg"], "pickup": m["pickup_name"],
            "dest": m["dest_name"], "price": m["price"], "code": m["delivery_code"], "priority": m["priority"],
            "created": m["created_at"], "pay_status": m["pay_status"] or "Unpaid", "pay_method": m["pay_method"],
            "drone": a["dcode"] if a else None, "progress": 0.0, "eta_min": None, "flight": None, "flight_active": False}
    live = bool(a and a["status"] == "Active")
    if a:
        info["flight"] = flight.snapshot(a)
        info["flight_active"] = live
        info["lat"], info["lon"] = a["lat"], a["lon"]
    if m["status"] == "Cancelled":
        info["stage"] = "cancelled"
    elif m["status"] == "AwaitingPayment":
        info["stage"] = "awaiting_payment"
    elif m["status"] == "Completed":
        info["stage"], info["progress"] = "delivered", 100.0
    elif live and m["status"] == "In Progress":
        info["stage"] = "to_pickup" if a["state"] == "Assigned" else "in_flight"
        info["progress"] = info["flight"]["progress"]
        info["eta_min"] = info["flight"]["eta_min"]
    else:
        info["stage"] = "queued"
    return info


def customer_orders(cid):
    return [order_info(r["id"]) for r in rows("SELECT id FROM missions WHERE customer_id=? ORDER BY id DESC", (cid,))]


def active_order(cid):
    for o in customer_orders(cid):
        if o["stage"] in ("awaiting_payment", "queued", "to_pickup", "in_flight"):
            return o
    return None


def cancel_order(cid, order_id):
    info = order_info(order_id, cid)
    if "error" in info:
        return info
    if info["stage"] in ("awaiting_payment", "queued", "to_pickup"):
        ms.cancel_mission(int(order_id))
        return {"cancelled": int(order_id)}
    return {"error": "too_late" if info["stage"] == "in_flight" else info["stage"]}


def map_frames(order_id):
    """(drones_df, assignments_df) for fleet_map() showing just this order."""
    a = df("SELECT a.*, m.pickup_lat, m.pickup_lon, m.dest_lat, m.dest_lon FROM assignments a "
           "JOIN missions m ON m.id=a.mission_id WHERE a.mission_id=? ORDER BY a.id DESC LIMIT 1", (int(order_id),))
    if len(a):
        return df("SELECT * FROM drones WHERE id=?", (int(a.iloc[0].drone_id),)), a
    m = df("SELECT id, pickup_lat AS start_lat, pickup_lon AS start_lon, pickup_lat, pickup_lon, dest_lat, dest_lon, "
           "NULL AS route_json FROM missions WHERE id=?", (int(order_id),))
    return df("SELECT * FROM drones WHERE 0"), m


# ---------------------------------------------------------------- live tracking (phase 3)
STATUS_ORDER = ["Preparing", "Assigned", "In Transit", "Arrived", "Delivered", "Returning", "Returned to Warehouse"]


def display_status(info):
    """Customer-facing status: Preparing, Assigned, In Transit, Arrived, Delivered, Returning, Returned to Warehouse."""
    if info.get("stage") == "cancelled":
        return "Cancelled"
    f = info.get("flight")
    if not f or not info.get("flight_active") and info.get("stage") in ("awaiting_payment", "queued"):
        return "Preparing"
    return f["state"]


def nearest_place(lat, lon, within_km=3.0):
    """'Near Bulbula (0.8 km)' for the closest named place, else None."""
    from database.db import PLACES
    if not PLACES:
        return None
    name, d = min(((n, planner.haversine(lat, lon, *p)) for n, p in PLACES.items()), key=lambda x: x[1])
    return (name, round(d, 1)) if d <= within_km else None


def tracking_data(order_id, cid):
    """Everything the live map and info panel need, for ONE order that belongs to customer `cid`.
    Routes are split into completed / remaining / return from the real flight state (nothing is hardcoded)."""
    from database.db import NO_FLY, OBSTACLES
    info = order_info(order_id, cid)
    if "error" in info:
        return info
    m = rows("SELECT * FROM missions WHERE id=?", (int(order_id),))[0]
    last = rows("SELECT id FROM assignments WHERE mission_id=? ORDER BY id DESC LIMIT 1", (m["id"],))
    a = flight._A(last[0]["id"]) if last else None
    data = {"info": info, "status": display_status(info), "dest": (m["dest_lat"], m["dest_lon"]), "dest_name": m["dest_name"],
            "pickup": (m["pickup_lat"], m["pickup_lon"]), "home": None, "drone": None,
            "completed_out": [], "remaining_out": [], "completed_ret": [], "remaining_ret": [], "planned_ret": [],
            "zones": [{"name": n, "lat": la, "lon": lo, "r": r, "kind": "no_fly"} for n, la, lo, r in NO_FLY]
            + [{"name": n, "lat": la, "lon": lo, "r": r, "kind": "obstacle"} for n, la, lo, r in OBSTACLES]}
    if not a:
        return data
    data["home"] = flight._home(a)
    data["drone"] = (a["lat"], a["lon"])
    out = [tuple(p) for p in json.loads(a["route_json"])] if a["route_json"] else []
    ret = [tuple(p) for p in json.loads(a["ret_route_json"])] if a["ret_route_json"] else []
    trail = rows("SELECT lat,lon,phase FROM locations WHERE assignment_id=? ORDER BY id LIMIT 3000", (a["id"],))
    if a["phase"] == "outbound" and a["state"] in ("Assigned", "In Transit", "Arrived"):
        if out:
            done, ahead = flight.split_route(out, a["leg_km"])
            data["completed_out"] = done if not a["replans"] else [(a["start_lat"], a["start_lon"])] + \
                [(r["lat"], r["lon"]) for r in trail if r["phase"] == "outbound"]
            data["remaining_out"] = ahead
        data["planned_ret"] = ret                                   # estimated way home (updated when the return starts)
    else:
        trail_out = [(a["start_lat"], a["start_lon"])] + [(r["lat"], r["lon"]) for r in trail if r["phase"] == "outbound"]
        # a normal delivery flew the whole planned route; an aborted or re-planned one is drawn from its logged positions
        data["completed_out"] = out if (out and not a["aborted"] and not a["replans"]) else trail_out
        if a["state"] == "Returning" and ret:
            done, ahead = flight.split_route(ret, a["leg_km"])
            data["completed_ret"], data["remaining_ret"] = done, ahead
        elif a["state"] == "Returned to Warehouse" and ret:
            data["completed_ret"] = ret
        elif a["state"] == "Delivered":
            data["planned_ret"] = ret
    return data
