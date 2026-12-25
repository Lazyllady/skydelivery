"""AI controller: optimal dispatch, autopilot loop, in-flight safety and maintenance prediction."""
from functools import lru_cache

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ai.engine import explain_ranking, get_weather, rank_drones
from database.db import execute, get_setting, log_event, rows, set_setting
from modules import missions as ms
from simulation import clock, flight

PRIO_W = {"Critical": 2.0, "High": 1.5, "Normal": 1.0, "Low": 0.8}


def assign_with_reason(mission, ranking, code):
    """Assign drone `code`; store the route plus the FULL comparison (every drone, score components, rejection reasons)."""
    r = next(x for x in ranking if x["code"] == code)
    ex = explain_ranking(ranking, mission)
    why = {o["code"]: o for o in ex["others"]}
    top = []
    for x in ranking:
        row = {"code": x["code"], "score": x["score"], "eligible": x["eligible"], "note": x["note"],
               "battery_after": x["battery_after"], "to_pickup_km": x["to_pickup_km"],
               "components": x["components"], "weights": x["weights"],
               "reasons": [t for _c, t, _n in x["reasons"]]}
        if x["code"] == code:
            row["selected"] = True
            row["summary"] = ex["summary"] if ex["selected"] == code else \
                f"{code} was chosen by the operator/optimiser (score {x['score']}); the top-ranked drone was {ex['selected']}."
        else:
            row["verdict"] = why.get(x["code"], {}).get("verdict")
            row["why"] = why.get(x["code"], {}).get("why", [])
        top.append(row)
    ms.assign(int(mission["id"]), r["drone"], r["score"], r["est_use"], r["total_km"], r["route"], top,
              r["ret_route"], r["return_km"], r["use_out"], r["use_ret"])
    log_event("INFO", f"Mission #{mission['id']} assigned to {code} (score {r['score']}, ETA {r['eta_min']} min)")
    return r


def optimal_dispatch(wind_kmh=None):
    """Assign ALL pending missions at once, maximising total priority-weighted score (Hungarian algorithm)."""
    pend = rows("SELECT * FROM missions WHERE status='Pending'")
    if not pend:
        return [{"error": "No pending missions"}]
    w = get_weather()
    if wind_kmh is None and w["grounded"]:
        log_event("WARN", "Dispatch blocked: weather grounding")
        return [{"error": f"Fleet grounded by weather (wind {w['wind_kmh']:.0f} km/h{', rain' if w['rain'] else ''})"}]
    drones = rows("SELECT * FROM drones WHERE status='Available'")
    if not drones:
        return [{"error": "No available drones"}]
    S = np.full((len(pend), len(drones)), -1e6)
    ranks = {}
    for i, m in enumerate(pend):
        ranks[m["id"]] = rank_drones(drones, m, wind_kmh)
        for r in ranks[m["id"]]:
            if r["eligible"]:
                S[i, [d["code"] for d in drones].index(r["code"])] = r["score"] * PRIO_W[m["priority"]]
    ri, cj = linear_sum_assignment(-S)
    chosen = {pend[i]["id"]: drones[j]["code"] for i, j in zip(ri, cj) if S[i, j] > -1e5}
    out = []
    for m in sorted(pend, key=lambda m: (-PRIO_W[m["priority"]], m["id"])):
        if m["id"] in chosen:
            r = assign_with_reason(m, ranks[m["id"]], chosen[m["id"]])
            out.append({"mission_id": m["id"], "priority": m["priority"], "assigned": r["code"], "score": r["score"],
                        "eta_min": r["eta_min"], "detour_km": r["detour_km"]})
        else:
            out.append({"mission_id": m["id"], "priority": m["priority"], "error": "No eligible drone"})
    return out


def explain_assignment(mission_id):
    import json
    r = rows("SELECT a.*, d.code FROM assignments a JOIN drones d ON d.id=a.drone_id "
             "WHERE a.mission_id=? ORDER BY a.id DESC LIMIT 1", (int(mission_id),))
    if not r:
        return {"error": f"Mission #{mission_id} has no assignment"}
    r = r[0]
    compared = json.loads(r["reason_json"]) if r["reason_json"] else []
    chosen = next((c for c in compared if c.get("selected")), {})
    return {"mission_id": int(mission_id), "chosen": r["code"], "score": r["score"], "status": r["status"],
            "predicted_battery_use_pct": r["est_battery_use"], "route_km": round(r["total_km"], 1),
            "summary": chosen.get("summary"),
            "why_not_the_others": {c["code"]: c.get("why") or c.get("reasons") for c in compared if not c.get("selected")},
            "compared": compared}



@lru_cache(maxsize=1)
def _risk_model():
    rng = np.random.default_rng(7)
    flights = rng.uniform(0, 200, 2000)
    battery = rng.uniform(10, 100, 2000)
    km = flights * rng.uniform(10, 40, 2000)
    y = (flights / 60 + (100 - battery) / 120 + km / 6000 + rng.normal(0, 0.25, 2000)) > 1.5
    return make_pipeline(StandardScaler(), LogisticRegression()).fit(np.column_stack([flights, battery, km]), y)


def maintenance_report():
    out = []
    for d in rows("SELECT * FROM drones ORDER BY code"):
        km = rows("SELECT COALESCE(SUM(total_km),0) k FROM assignments WHERE drone_id=? AND status='Completed'",
                  (d["id"],))[0]["k"]
        p = float(_risk_model().predict_proba([[d["flights"], d["battery"], km]])[0][1])
        out.append({"code": d["code"], "flights": d["flights"], "battery": round(d["battery"]), "km_flown": round(km, 1),
                    "risk_pct": round(p * 100, 1),
                    "advice": "Service now" if p > 0.85 else "Service soon" if p > 0.5 else "OK"})
    return sorted(out, key=lambda r: -r["risk_pct"])


def autopilot_tick():
    """One control cycle: advance the simulation clock and every flight, charge idle drones, dispatch, maintenance.

    Time-driven and idempotent: calling it more often (several viewers, several tabs) never makes flights faster."""
    with clock.LOCK:
        log = []

        def ev(level, msg):
            log_event(level, msg)
            log.append(f"[{level}] {msg}")

        t0, t1 = clock.sync()
        w = get_weather()
        # 1. fly: every active drone follows its route; hazards, battery and safe-abort decisions happen inside
        log += flight.step(t0, t1)
        # 2. idle drones charge at their station (3 % per simulated minute)
        if t1 > t0:
            execute("UPDATE drones SET battery=MIN(100,battery+?) WHERE status='Available' AND battery<100", ((t1 - t0) / 60 * 3,))
        # 3. optimal dispatch of pending missions (not while the weather grounds the fleet)
        if w["grounded"]:
            ev("WARN", f"Weather hold: wind {w['wind_kmh']:.0f} km/h{' + rain' if w['rain'] else ''} - no new dispatches")
        elif rows("SELECT id FROM missions WHERE status='Pending'"):
            for r in optimal_dispatch():
                if "error" in r:
                    ev("WARN", f"Mission #{r.get('mission_id', '?')}: {r['error']}")
                else:
                    ev("INFO", f"Dispatched mission #{r['mission_id']} ({r['priority']}) to {r['assigned']}"
                               f"{' with ' + str(r['detour_km']) + ' km no-fly detour' if r['detour_km'] > 0.5 else ''}")
        # 4. predictive maintenance
        risk = {r["code"]: r for r in maintenance_report()}
        for d in rows("SELECT * FROM drones WHERE status='Available'"):
            if risk[d["code"]]["risk_pct"] > 85:
                execute("UPDATE drones SET status='Maintenance' WHERE id=?", (d["id"],))
                ev("ALERT", f"{d['code']} failure risk {risk[d['code']]['risk_pct']}% - sent to maintenance")
        if not log:
            ev("INFO", "Nothing to do - fleet idle" if not rows("SELECT id FROM assignments WHERE status='Active'")
               else f"Simulation running at {clock.speed():.0f}x - t = {clock.fmt(t1)}")
        return log
