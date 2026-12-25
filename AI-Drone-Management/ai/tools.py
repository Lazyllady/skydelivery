"""Actions the AI agent can perform on the drone system."""
from ai import controller, planner
from ai.engine import get_weather, rank_drones
from database.db import PLACES, rows
from modules import drones as dr
from modules import missions as ms
from simulation.sim import advance


def _place(text):
    from ai.places import resolve_place
    return resolve_place(text)


def fleet_status():
    d = dr.list_drones()
    return d[["code", "model", "battery", "status", "capacity_kg", "max_range_km", "flights"]].round(1).to_dict("records")


def battery_alerts(threshold=30):
    return [x for x in fleet_status() if x["battery"] < threshold]


def list_missions(status=None):
    m = ms.list_missions(status or None)
    return m[["id", "title", "type", "pickup_name", "dest_name", "payload_kg", "priority", "status"]].to_dict("records")


def create_mission(title, pickup, destination, payload_kg=1.0, priority="Normal", mission_type="Delivery"):
    p, d = _place(pickup), _place(destination)
    if not p or not d:
        return {"error": f"Unknown place. Known places: {', '.join(PLACES)}"}
    if p == d:
        return {"error": "Pickup and destination must differ"}
    mid = ms.create_mission(title, mission_type, (p, *PLACES[p]), (d, *PLACES[d]), float(payload_kg), priority)
    return {"mission_id": mid, "title": title, "from": p, "to": d, "payload_kg": payload_kg, "priority": priority}


def _mission(mid):
    r = rows("SELECT * FROM missions WHERE id=? AND status='Pending'", (int(mid),))
    return r[0] if r else None


def recommend_drone(mission_id, wind_kmh=None):
    m = _mission(mission_id)
    if not m:
        return {"error": f"No pending mission #{mission_id}"}
    ranking = rank_drones(rows("SELECT * FROM drones"), m, wind_kmh)
    return [{k: v for k, v in r.items() if k != "drone"} for r in ranking]


def assign_best_drone(mission_id, wind_kmh=None):
    m = _mission(mission_id)
    if not m:
        return {"error": f"No pending mission #{mission_id}"}
    ok = [r for r in rank_drones(rows("SELECT * FROM drones"), m, wind_kmh) if r["eligible"]]
    if not ok:
        return {"error": "No drone can safely perform this mission"}
    b = ok[0]
    controller.assign_with_reason(m, ok, b["code"])
    return {"assigned": b["code"], "score": b["score"], "eta_min": b["eta_min"],
            "predicted_battery_use_pct": b["est_use"], "battery_after_pct": b["battery_after"]}


def advance_flights(step_percent=25):
    act = ms.active_assignments()
    if act.empty:
        return {"error": "No active missions"}
    out = []
    for _, a in act.iterrows():
        out.append({"drone": a.drone_code, "mission": a.title, "progress_pct": advance(int(a.id), step_percent)})
    return out


TOOLS = {"fleet_status": fleet_status, "battery_alerts": battery_alerts, "list_missions": list_missions,
         "create_mission": create_mission, "recommend_drone": recommend_drone,
         "assign_best_drone": assign_best_drone, "advance_flights": advance_flights}

_o = lambda props, req=(): {"type": "object", "properties": props, "required": list(req)}
SCHEMAS = [
    {"name": "fleet_status", "description": "Status, battery, capacity and range of every drone.", "input_schema": _o({})},
    {"name": "battery_alerts", "description": "Drones whose battery is below a threshold (default 30%).",
     "input_schema": _o({"threshold": {"type": "number"}})},
    {"name": "list_missions", "description": "List missions, optionally by status (Pending, In Progress, Completed, Cancelled).",
     "input_schema": _o({"status": {"type": "string"}})},
    {"name": "create_mission", "description": "Create a mission between two known places.",
     "input_schema": _o({"title": {"type": "string"}, "pickup": {"type": "string"}, "destination": {"type": "string"},
                         "payload_kg": {"type": "number"},
                         "priority": {"type": "string", "enum": ["Low", "Normal", "High", "Critical"]},
                         "mission_type": {"type": "string", "enum": ["Delivery", "Surveillance"]}},
                        ["title", "pickup", "destination"])},
    {"name": "recommend_drone", "description": "Rank all drones for a pending mission using the ML battery model.",
     "input_schema": _o({"mission_id": {"type": "integer"}, "wind_kmh": {"type": "number"}}, ["mission_id"])},
    {"name": "assign_best_drone", "description": "Assign the best eligible drone to a pending mission.",
     "input_schema": _o({"mission_id": {"type": "integer"}, "wind_kmh": {"type": "number"}}, ["mission_id"])},
    {"name": "advance_flights", "description": "Move all active simulated flights forward by step_percent of the route.",
     "input_schema": _o({"step_percent": {"type": "number"}})},
]


# ------------------------------------------------------------------ advanced tools
from database.db import execute  # noqa: E402

PRIO = {"Critical": 0, "High": 1, "Normal": 2, "Low": 3}


def _drone(code):
    r = rows("SELECT * FROM drones WHERE code=?", (str(code).upper(),))
    return r[0] if r else None


def drone_details(code):
    d = _drone(code)
    if not d:
        return {"error": f"No drone {code}"}
    hist = rows("SELECT m.title,a.status,a.total_km FROM assignments a JOIN missions m ON m.id=a.mission_id "
                "WHERE a.drone_id=? ORDER BY a.id DESC LIMIT 5", (d["id"],))
    d.update({"recent_missions": hist})
    return d


def register_drone(model="Falcon S2", base="Addis Ababa", capacity_kg=2.0, max_range_km=80.0, battery=100.0, code=None):
    p = _place(base)
    if not p:
        return {"error": f"Unknown base. Known places: {', '.join(PLACES)}"}
    if not code:
        code = f"DR-{rows('SELECT COALESCE(MAX(id),0)+1 AS n FROM drones')[0]['n']:03d}"
    try:
        dr.add_drone(str(code).upper(), model, battery, capacity_kg, max_range_km, *PLACES[p])
    except Exception as e:
        return {"error": f"Could not register: {e}"}
    return {"registered": str(code).upper(), "model": model, "base": p, "capacity_kg": capacity_kg,
            "max_range_km": max_range_km}


def charge_drone(code):
    d = _drone(code)
    if not d:
        return {"error": f"No drone {code}"}
    if d["status"] == "On Mission":
        return {"error": f"{d['code']} is on a mission and cannot be charged now"}
    execute("UPDATE drones SET battery=100,status='Available' WHERE id=?", (d["id"],))
    return {"code": d["code"], "battery": 100, "status": "Available"}


def set_maintenance(code, on=True):
    d = _drone(code)
    if not d:
        return {"error": f"No drone {code}"}
    if d["status"] == "On Mission":
        return {"error": f"{d['code']} is on a mission"}
    execute("UPDATE drones SET status=? WHERE id=?", ("Maintenance" if on else "Available", d["id"]))
    return {"code": d["code"], "status": "Maintenance" if on else "Available"}


def cancel_mission(mission_id):
    r = rows("SELECT status FROM missions WHERE id=?", (int(mission_id),))
    if not r:
        return {"error": f"No mission #{mission_id}"}
    if r[0]["status"] in ("Completed", "Cancelled"):
        return {"error": f"Mission #{mission_id} is already {r[0]['status']}"}
    ms.cancel_mission(int(mission_id))
    return {"cancelled": int(mission_id)}


def what_if(pickup, destination, payload_kg=1.0, wind_kmh=None):
    p, d = _place(pickup), _place(destination)
    if not p or not d:
        return {"error": f"Unknown place. Known places: {', '.join(PLACES)}"}
    m = {"priority": "Normal", "payload_kg": float(payload_kg), "pickup_lat": PLACES[p][0], "pickup_lon": PLACES[p][1],
         "dest_lat": PLACES[d][0], "dest_lon": PLACES[d][1]}
    return {"route": f"{p} to {d}", "ranking": [{k: v for k, v in r.items() if k != "drone"}
                                                for r in rank_drones(rows("SELECT * FROM drones"), m, wind_kmh)]}


def assign_drone(mission_id, drone_code, wind_kmh=None):
    m = _mission(mission_id)
    if not m:
        return {"error": f"No pending mission #{mission_id}"}
    ranking = rank_drones(rows("SELECT * FROM drones"), m, wind_kmh)
    for r in ranking:
        if r["code"] == str(drone_code).upper():
            if not r["eligible"]:
                return {"error": f"{r['code']} cannot do it: {r['note']}"}
            controller.assign_with_reason(m, ranking, r["code"])
            return {"assigned": r["code"], "score": r["score"], "eta_min": r["eta_min"],
                    "battery_after_pct": r["battery_after"]}
    return {"error": f"No drone {drone_code}"}


def dispatch_all(wind_kmh=None):
    """Optimal (Hungarian) assignment of ALL pending missions at once."""
    return controller.optimal_dispatch(wind_kmh)


def complete_all_flights():
    done = 0
    for _ in range(40):
        if ms.active_assignments().empty:
            break
        advance_flights(25)
        done += 1
    return {"steps_simulated": done, "active_left": int(len(ms.active_assignments()))}


def analytics():
    d = dr.list_drones()
    m = rows("SELECT status, COUNT(*) n FROM missions GROUP BY status")
    km = rows("SELECT COALESCE(SUM(total_km),0) k FROM assignments WHERE status='Completed'")[0]["k"]
    top = rows("SELECT d.code, COUNT(*) n FROM assignments a JOIN drones d ON d.id=a.drone_id "
               "WHERE a.status='Completed' GROUP BY d.code ORDER BY n DESC LIMIT 1")
    return {"drones": len(d), "available": int((d.status == "Available").sum()),
            "on_mission": int((d.status == "On Mission").sum()), "maintenance": int((d.status == "Maintenance").sum()),
            "avg_battery": round(float(d.battery.mean()), 1) if len(d) else 0,
            "missions_by_status": {r["status"]: r["n"] for r in m}, "km_flown": round(km, 1),
            "busiest_drone": top[0]["code"] if top else None}


def daily_briefing():
    recs = []
    for m in sorted(rows("SELECT * FROM missions WHERE status='Pending'"), key=lambda m: PRIO[m["priority"]]):
        ok = [r for r in rank_drones(rows("SELECT * FROM drones"), m) if r["eligible"]]
        recs.append({"mission_id": m["id"], "title": m["title"], "priority": m["priority"],
                     "best_drone": ok[0]["code"] if ok else None, "eta_min": ok[0]["eta_min"] if ok else None})
    return {"analytics": analytics(), "low_battery": [x["code"] + f" ({x['battery']}%)" for x in battery_alerts()],
            "pending": recs}


TOOLS.update({"drone_details": drone_details, "register_drone": register_drone, "charge_drone": charge_drone,
              "set_maintenance": set_maintenance, "cancel_mission": cancel_mission, "what_if": what_if,
              "assign_drone": assign_drone, "dispatch_all": dispatch_all, "complete_all_flights": complete_all_flights,
              "analytics": analytics, "daily_briefing": daily_briefing})
_s = {"type": "string"}
_n = {"type": "number"}
_i = {"type": "integer"}
SCHEMAS += [
    {"name": "drone_details", "description": "Full details and recent missions of one drone, e.g. DR-001.",
     "input_schema": _o({"code": _s}, ["code"])},
    {"name": "register_drone", "description": "Register a new drone. Code is auto-generated if omitted.",
     "input_schema": _o({"model": _s, "base": _s, "capacity_kg": _n, "max_range_km": _n, "battery": _n, "code": _s})},
    {"name": "charge_drone", "description": "Fully charge a drone that is not on a mission.", "input_schema": _o({"code": _s}, ["code"])},
    {"name": "set_maintenance", "description": "Put a drone into or out of maintenance.",
     "input_schema": _o({"code": _s, "on": {"type": "boolean"}}, ["code"])},
    {"name": "cancel_mission", "description": "Cancel a mission and free its drone. Confirm with the user first.",
     "input_schema": _o({"mission_id": _i}, ["mission_id"])},
    {"name": "what_if", "description": "Ranks drones for a hypothetical route WITHOUT creating a mission.",
     "input_schema": _o({"pickup": _s, "destination": _s, "payload_kg": _n, "wind_kmh": _n}, ["pickup", "destination"])},
    {"name": "assign_drone", "description": "Assign a specific drone to a pending mission (rejects if unsafe).",
     "input_schema": _o({"mission_id": _i, "drone_code": _s, "wind_kmh": _n}, ["mission_id", "drone_code"])},
    {"name": "dispatch_all", "description": "Assign the best drone to every pending mission, most urgent first.",
     "input_schema": _o({"wind_kmh": _n})},
    {"name": "complete_all_flights", "description": "Fast-forward every active flight to completion.", "input_schema": _o({})},
    {"name": "analytics", "description": "Fleet and mission statistics.", "input_schema": _o({})},
    {"name": "daily_briefing", "description": "Overview: stats, low-battery drones and recommended drone per pending mission.",
     "input_schema": _o({})},
]


# ------------------------------------------------------------------ controller tools
from database.db import get_setting, set_setting  # noqa: E402


def plan_route(pickup, destination):
    p, d = _place(pickup), _place(destination)
    if not p or not d:
        return {"error": f"Unknown place. Known places: {', '.join(PLACES)}"}
    pts = [PLACES[p], PLACES[d]]
    wps = planner.plan(pts)
    direct = planner.length(pts)
    return {"route": f"{p} to {d}", "direct_km": round(direct, 1), "planned_km": round(planner.length(wps), 1),
            "detour_km": round(max(0.0, planner.length(wps) - direct), 1), "waypoints": len(wps),
            "avoids": planner.zones_avoided(pts, wps)}


def set_weather(wind_kmh=None, rain=None):
    if wind_kmh is not None:
        set_setting("wind_kmh", float(wind_kmh))
    if rain is not None:
        set_setting("rain", "1" if rain else "0")
    return get_weather()


def weather_status():
    return get_weather()


def run_autopilot(ticks=1):
    ev = []
    for _ in range(max(1, min(int(ticks), 10))):
        ev += controller.autopilot_tick()
    return {"events": ev}


def controller_log(n=10):
    return rows("SELECT ts, level, message FROM events ORDER BY id DESC LIMIT ?", (int(n),))


TOOLS.update({"plan_route": plan_route, "set_weather": set_weather, "weather_status": weather_status,
              "run_autopilot": run_autopilot, "controller_log": controller_log,
              "maintenance_report": controller.maintenance_report,
              "explain_assignment": controller.explain_assignment})
SCHEMAS += [
    {"name": "plan_route", "description": "Plan a route between two places that detours around no-fly zones.",
     "input_schema": _o({"pickup": _s, "destination": _s}, ["pickup", "destination"])},
    {"name": "set_weather", "description": "Set simulated weather. Wind >35 km/h (or rain with wind >25) grounds all flights.",
     "input_schema": _o({"wind_kmh": _n, "rain": {"type": "boolean"}})},
    {"name": "weather_status", "description": "Current simulated weather and whether flights are grounded.", "input_schema": _o({})},
    {"name": "run_autopilot", "description": "Run N autonomous controller cycles: safety check, charging, optimal dispatch, flying, maintenance.",
     "input_schema": _o({"ticks": _i})},
    {"name": "controller_log", "description": "Most recent controller events.", "input_schema": _o({"n": _i})},
    {"name": "maintenance_report", "description": "ML failure-risk estimate per drone with service advice.", "input_schema": _o({})},
    {"name": "explain_assignment", "description": "Explain why a drone was chosen for a mission and what the alternatives were.",
     "input_schema": _o({"mission_id": _i}, ["mission_id"])},
]
