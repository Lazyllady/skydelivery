"""Flight state machine and physics for the simulation.

States: Assigned -> In Transit -> Arrived -> Delivered -> Returning -> Returned to Warehouse
        (+ Emergency Landing when a drone cannot get home).
Every drone moves along its planned route in small steps (<= STEP_KM): position, battery and distances are
updated from the route geometry and the simulation clock. Nothing is ever teleported.

Safe decisions (never "blindly continue"):
  * a new hazard (temporary no-fly zone / blockage) on the remaining route -> re-plan with A* from the current position;
  * the delivery point became a no-fly zone, or there is no safe route, or the battery cannot cover the rest of the
    delivery PLUS the way home -> abort: the drone returns to its home station and the order goes back to the queue;
  * the battery cannot even cover the way home -> emergency landing at the current position.
"""
import json
import math
import random

from ai import anomaly, astar, coordination, planner
from ai.planner import haversine
from database.db import execute, get_setting, log_event, rows

SPEEDS_KMH = {"Scout M3": 50.0, "Falcon S2": 45.0, "SkyHauler X1": 40.0}
DEFAULT_SPEED_KMH = 40.0
LOAD_S, HANDOVER_S = 30.0, 20.0     # holds at the warehouse (loading) and at the customer (hand-over), sim seconds
STEP_KM = 0.2                       # physics step: battery and safety are re-checked every 200 m
RESERVE_PCT = 5.0                   # battery that must remain on landing
FLYING = ("In Transit", "Returning")
DELIVERED_S = 15.0                 # "Delivered" stays visible before the drone turns back
HOLDS = {"Assigned": LOAD_S, "Arrived": HANDOVER_S, "Delivered": DELIVERED_S}


def drone_speed(model):
    return SPEEDS_KMH.get(model, DEFAULT_SPEED_KMH)


def leg_lengths(path):
    return [haversine(*path[i], *path[i + 1]) for i in range(len(path) - 1)]


def point_at_km(path, km):
    """Lat/lon after flying `km` along the polyline."""
    legs = leg_lengths(path)
    km = max(0.0, min(km, sum(legs)))
    for i, leg in enumerate(legs):
        if km <= leg or i == len(legs) - 1:
            f = 0.0 if leg == 0 else min(km / leg, 1.0)
            (la1, lo1), (la2, lo2) = path[i], path[i + 1]
            return (la1 + (la2 - la1) * f, lo1 + (lo2 - lo1) * f)
        km -= leg


def split_route(path, km):
    """(done, ahead): the polyline flown after `km` kilometres, and the part still in front of the drone.
    Both include the drone's exact current position."""
    legs = leg_lengths(path)
    pos = point_at_km(path, km)
    done, ahead, acc = [path[0]], [pos], 0.0
    for i, leg in enumerate(legs):
        acc += leg
        if acc <= km + 1e-9:
            done.append(path[i + 1])
        else:
            ahead.append(path[i + 1])
    return done + [pos], ahead


def gust_factor(t):
    """Deterministic environment model: every 5 simulated minutes a gust may raise battery drain (seeded by time)."""
    r = random.Random(int(t // 300) * 7919 + 17)
    return 1.0 + (r.uniform(0.3, 0.9) if r.random() < 0.25 else 0.0)


def _A(aid):
    r = rows("""SELECT a.*, d.code AS dcode, d.model, d.battery, d.lat, d.lon, d.home_lat, d.home_lon,
                m.dest_lat, m.dest_lon, m.pickup_lat, m.pickup_lon, m.id AS mid
                FROM assignments a JOIN drones d ON d.id=a.drone_id JOIN missions m ON m.id=a.mission_id WHERE a.id=?""", (aid,))
    return r[0] if r else None


def _path(a):
    key = "route_json" if a["phase"] == "outbound" else "ret_route_json"
    return [tuple(p) for p in json.loads(a[key])]


def _set(aid, **kw):
    execute("UPDATE assignments SET " + ",".join(f"{k}=?" for k in kw) + " WHERE id=?", (*kw.values(), aid))


def _rates(a):
    out_km, ret_km = max(a["total_km"] or 0.0, 1e-6), max(a["ret_km"] or 0.0, 1e-6)
    est_out = a["est_out_use"] if a["est_out_use"] is not None else (a["est_battery_use"] or 0.0) * out_km / (out_km + ret_km)
    est_ret = a["est_ret_use"] if a["est_ret_use"] is not None else (a["est_battery_use"] or 0.0) - est_out
    return est_out / out_km, est_ret / ret_km          # battery % per km, outbound (loaded) and return


def _home(a):
    return (a["home_lat"], a["home_lon"]) if a["home_lat"] is not None else (a["start_lat"], a["start_lon"])


def _abort(a, reason, t, ev):
    """Safe decision: stop the delivery and fly home; the order is re-queued for another drone."""
    pos = (a["lat"], a["lon"])
    home = _home(a)
    route = planner.plan([pos, home])
    km = planner.length(route)
    need = km * _rates(a)[1] * 1.1
    mission_back = "UPDATE missions SET status='Pending' WHERE id=? AND status='In Progress'"
    if a["battery"] - need >= 0:
        _set(a["id"], phase="return", state="Returning", state_t=t, ret_route_json=json.dumps(route), ret_km=km, leg_km=0,
             ret_done_km=0, aborted=1, est_ret_use=_rates(a)[1] * km, decision=f"ABORT: {reason} - returning to station")
        execute(mission_back, (a["mid"],))
        ev("ALERT", f"{a['dcode']} aborted mission #{a['mid']}: {reason}. Returning to its station ({km:.1f} km).")
    else:
        _set(a["id"], state="Emergency Landing", status="Failed", state_t=t, aborted=1, sim_end=t,
             decision=f"EMERGENCY: {reason}; battery cannot reach the station")
        execute("UPDATE drones SET status='Maintenance' WHERE id=?", (a["drone_id"],))
        execute(mission_back, (a["mid"],))
        ev("ALERT", f"{a['dcode']} made an emergency landing at {pos[0]:.4f}, {pos[1]:.4f}: {reason}")


def _check_hazards(a, t, ev):
    """Re-plan (or abort) when the hazard map changed since this flight last looked. Returns the fresh row."""
    sig = str(astar.signature())
    if sig == a["hazard_sig"]:
        return a
    _set(a["id"], hazard_sig=sig)
    a["hazard_sig"] = sig
    pos = (a["lat"], a["lon"])
    end = (a["dest_lat"], a["dest_lon"]) if a["phase"] == "outbound" else _home(a)
    if a["phase"] == "outbound" and planner.in_zone(*end):
        _abort(a, "delivery point is now inside a restricted zone", t, ev)
        return _A(a["id"])
    path = _path(a)
    done = a["leg_km"]
    ahead, acc = [pos], 0.0                                           # waypoints still in front of the drone
    for i, leg in enumerate(leg_lengths(path)):
        acc += leg
        if acc > done + 1e-9:
            ahead.append(path[i + 1])
    if len(ahead) < 2 or not astar.first_hazard_on(ahead):
        return a
    new = planner.plan([pos, end])
    if astar.first_hazard_on(new):
        _abort(a, "no safe route to the destination", t, ev) if a["phase"] == "outbound" else None
        return _A(a["id"])
    key, dkey = ("route_json", "out_done_km") if a["phase"] == "outbound" else ("ret_route_json", "ret_done_km")
    kmkey = "total_km" if a["phase"] == "outbound" else "ret_km"
    new_km = planner.length(new)
    rate_out, rate_ret = _rates(a)
    energy = {"est_out_use": rate_out * (a[dkey] + done + new_km)} if a["phase"] == "outbound" else {"est_ret_use": rate_ret * new_km}
    _set(a["id"], **{key: json.dumps(new), dkey: a[dkey] + done, "leg_km": 0, kmkey: a[dkey] + done + new_km,
                     "replans": a["replans"] + 1, "decision": "Route blocked - re-planned with A*", **energy})
    ev("INFO", f"{a['dcode']} re-planned its route around a new obstacle (re-plan #{a['replans'] + 1})")
    return _A(a["id"])


def _fly(a, t, t1, ev, drain_mult=1.0):
    """Move along the current leg from time t until t1 or the end of the leg. Returns (new_t, reached_end)."""
    path = _path(a)
    total = sum(leg_lengths(path))
    v = drone_speed(a["model"])
    rate_out, rate_ret = _rates(a)
    rate = rate_out if a["phase"] == "outbound" else rate_ret
    leg_km, battery = a["leg_km"], a["battery"]
    done_key = "out_done_km" if a["phase"] == "outbound" else "ret_done_km"
    base = a[done_key]
    km_budget = v * (t1 - t) / 3600.0
    flown = 0.0
    hits, faulty = a["anomaly_hits"], a["anomaly"]
    drain_mult *= float(get_setting(f"fault_{a['dcode']}", 1) or 1)
    while flown < km_budget - 1e-12 and leg_km < total - 1e-12:
        d = min(STEP_KM, km_budget - flown, total - leg_km)
        used = d * rate * gust_factor(t + flown / v * 3600.0) * drain_mult
        if d > 0.05 and rate > 0:
            hits = hits + 1 if anomaly.is_anomaly(used / (d * rate)) else 0
            if hits >= anomaly.CONFIRM and not faulty:
                faulty = 1
                ev("ALERT", f"{a['dcode']}: abnormal battery drain ({used / (d * rate):.1f}x expected)")
        battery = max(0.0, battery - used)
        leg_km += d
        flown += d
        if battery <= 0.0:
            break
        remaining = total - leg_km
        need = remaining * rate + (a["ret_km"] * rate_ret if a["phase"] == "outbound" else 0.0)
        if a["phase"] == "outbound" and battery - need * 1.1 < RESERVE_PCT:
            break                                                      # decide below (abort / emergency)
    t_new = t + flown / v * 3600.0
    lat, lon = point_at_km(path, leg_km)
    execute("UPDATE drones SET lat=?,lon=?,battery=? WHERE id=?", (lat, lon, battery, a["drone_id"]))
    execute("INSERT INTO locations(drone_id,lat,lon,assignment_id,phase,sim_t) VALUES(?,?,?,?,?,?)",
            (a["drone_id"], lat, lon, a["id"], a["phase"], t_new))
    upd = {"leg_km": leg_km, "anomaly": faulty, "anomaly_hits": hits}
    a.update(anomaly=faulty, anomaly_hits=hits)
    if a["phase"] == "outbound":
        upd["progress"] = min(100.0, (base + leg_km) / max(base + total, 1e-9) * 100.0)
    _set(a["id"], **upd)
    a.update(lat=lat, lon=lon, battery=battery, leg_km=leg_km)
    return t_new, leg_km >= total - 1e-9


def _finish_return(a, t, ev):
    status = "Aborted" if a["aborted"] else "Completed"
    _set(a["id"], status=status, state="Returned to Warehouse", state_t=t, sim_end=t, completed_at=None, progress=100.0 if not a["aborted"] else a["progress"])
    execute("UPDATE assignments SET completed_at=CURRENT_TIMESTAMP WHERE id=?", (a["id"],))
    hl, ho = _home(a)
    execute("UPDATE drones SET status='Available',lat=?,lon=?,flights=flights+1 WHERE id=?", (hl, ho, a["drone_id"]))
    if a["anomaly"]:
        execute("UPDATE drones SET status='Maintenance' WHERE id=?", (a["drone_id"],))
        execute("DELETE FROM settings WHERE key=?", (f"fault_{a['dcode']}",))
        ev("ALERT", f"{a['dcode']} sent to maintenance after a battery anomaly")
    ev("INFO", f"{a['dcode']} is back at its home station ({'aborted mission' if a['aborted'] else 'delivery complete'})")


def advance_one(aid, t0, t1, ev, drain_mult=1.0):
    """Run one assignment's state machine over simulated time [t0, t1]."""
    a = _A(aid)
    if not a or a["status"] != "Active":
        return
    if a["state_t"] is None:
        _set(aid, state_t=t0)
        a["state_t"] = t0
    if a["sim_start"] is None:
        _set(aid, sim_start=t0)
    t = t0
    for _ in range(12):                                   # a few transitions can happen inside one interval
        if t >= t1 or a["status"] != "Active":
            break
        st = a["state"]
        if st in HOLDS:
            end = a["state_t"] + HOLDS[st]
            if end > t1:
                break
            t = max(t, end)
            if st == "Assigned":
                _set(aid, state="In Transit", state_t=t, decision="Following the planned route")
                a = _A(aid)
                a = _check_hazards(a, t, ev)
            elif st == "Arrived":                         # hand-over done -> Delivered (only ever reached at the destination)
                execute("UPDATE missions SET status='Completed' WHERE id=?", (a["mid"],))
                ev("INFO", f"Order #{a['mid']} delivered by {a['dcode']}")
                _set(aid, state="Delivered", state_t=t, decision="Delivered - package handed over")
                a = _A(aid)
            else:                                         # Delivered -> Returning: plan the way home with the current hazard map
                dest = (a["dest_lat"], a["dest_lon"])
                route = planner.plan([dest, _home(a)])
                _set(aid, state="Returning", phase="return", state_t=t, ret_route_json=json.dumps(route),
                     ret_km=planner.length(route), leg_km=0, ret_done_km=0, decision="Delivered - flying back to the warehouse")
                a = _A(aid)
        elif st in FLYING:
            a = _check_hazards(a, t, ev)
            if a["status"] != "Active" or a["state"] not in FLYING:
                continue
            t, end = _fly(a, t, t1, ev, drain_mult)
            if end:
                if a["phase"] == "outbound":
                    _set(aid, state="Arrived", state_t=t, decision="At the delivery point - handing over")
                    ev("INFO", f"{a['dcode']} arrived at the delivery point of order #{a['mid']}")
                    a = _A(aid)
                else:
                    _finish_return(a, t, ev)
                    break
            else:
                if a["anomaly"] and a["phase"] == "outbound":
                    _abort(a, "abnormal battery drain detected", t, ev)
                    break
                rate_out, rate_ret = _rates(a)
                if a["battery"] <= 0.0:
                    _abort(a, "battery exhausted", t, ev)
                    break
                need = (a["total_km"] - a["out_done_km"] - a["leg_km"]) * rate_out + a["ret_km"] * rate_ret
                if a["phase"] == "outbound" and a["battery"] - need * 1.1 < RESERVE_PCT:
                    _abort(a, f"battery {a['battery']:.0f}% cannot cover the rest of the delivery and the way home", t, ev)
                break
        else:
            break


def step(t0, t1):
    """Advance every active flight over [t0, t1]. Returns event strings."""
    log = []

    def ev(level, msg):
        log_event(level, msg)
        log.append(f"[{level}] {msg}")

    expire_zones(t1)
    if t1 > t0:
        n = min(360, max(1, math.ceil((t1 - t0) / 10.0)))        # short slices so drone agents can see each other
        dt = (t1 - t0) / n
        for i in range(n):
            coordination.resolve(ev)
            for a in rows("SELECT id FROM assignments WHERE status='Active' ORDER BY id"):
                advance_one(a["id"], t0 + i * dt, t1 if i == n - 1 else t0 + (i + 1) * dt, ev)
    return log


def expire_zones(t):
    gone = rows("SELECT id FROM zones WHERE active=1 AND expires_t IS NOT NULL AND expires_t<=?", (t,))
    if gone:
        execute("UPDATE zones SET active=0 WHERE active=1 AND expires_t IS NOT NULL AND expires_t<=?", (t,))
        from database.db import reload_geo
        reload_geo()


def snapshot(a):
    """Everything the tracking page shows, computed from the simulation state (never hardcoded)."""
    v = drone_speed(a["model"])
    out_total = a["total_km"] or 0.0
    out_done = (a["out_done_km"] or 0.0) + (a["leg_km"] if a["phase"] == "outbound" else (out_total - (a["out_done_km"] or 0.0)))
    out_done = min(out_done, out_total)
    ret_total = a["ret_km"] or 0.0
    ret_done = (a["ret_done_km"] or 0.0) + (a["leg_km"] if a["phase"] == "return" else 0.0)
    ret_done = min(ret_done, ret_total) if a["state"] in ("Returning", "Returned to Warehouse") else 0.0
    remaining = (out_total - out_done) if a["phase"] == "outbound" and a["state"] in ("Assigned", "In Transit", "Arrived") \
        else (ret_total - ret_done if a["state"] == "Returning" else 0.0)
    out_remaining = max(0.0, out_total - out_done)
    ret_remaining = max(0.0, ret_total - ret_done) if a["state"] != "Returned to Warehouse" else 0.0
    return {"state": a["state"], "phase": a["phase"], "drone": a["dcode"], "lat": a["lat"], "lon": a["lon"],
            "battery": round(a["battery"], 1), "speed_kmh": v, "replans": a["replans"], "decision": a["decision"],
            "out_total_km": round(out_total, 2), "out_done_km": round(out_done, 2), "out_remaining_km": round(out_remaining, 2),
            "ret_total_km": round(ret_total, 2), "ret_done_km": round(ret_done, 2), "ret_remaining_km": round(ret_remaining, 2),
            "remaining_km": round(max(0.0, remaining), 2), "eta_min": round(max(0.0, remaining) / v * 60, 1),
            "aborted": bool(a["aborted"]), "progress": round(a["progress"] or 0.0, 1)}
