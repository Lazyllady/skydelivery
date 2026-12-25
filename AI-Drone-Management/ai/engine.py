"""AI decision engine (explainable).

1. A scikit-learn regression model predicts battery use from distance, payload, wind and rain. Its hold-out error
   (RMSE) is measured on a separate test set and is added to the reserve as an uncertainty margin.
2. A route planner detours around no-fly zones, so distance (and battery use) are for the REAL path.
3. Weather is graded: calm / caution (shorter usable range, bigger reserve) / grounded.
4. Every drone is checked against ALL rules (payload, range, battery incl. the way home, reserve, status, weather);
   every failed rule is reported with numbers.
5. Eligible drones get a dynamic score: weights change with priority, weather and payload size, and each component is
   returned so the decision can be explained (`explain_ranking`).
"""
from functools import lru_cache

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import train_test_split

from ai import planner
from ai.planner import haversine  # noqa: F401  (re-exported)
from database.db import get_setting

BASE_RESERVE = 20.0   # % battery that must remain after delivery AND return, in calm weather
MIN_RESERVE = BASE_RESERVE  # backwards-compatible name
SPEED_KMH = 40        # default cruise speed; per-model speeds live in simulation/flight.py
WEAR_PER_FLIGHT = 0.0015   # usable battery capacity lost per flight (capped at MAX_WEAR)
MAX_WEAR = 0.15
LOAD_RANGE_LOSS = 0.15     # a drone carrying its full capacity loses this share of its range


def get_weather():
    wind = float(get_setting("wind_kmh", 10))
    rain = get_setting("rain", "0") == "1"
    return {"wind_kmh": wind, "rain": rain, "grounded": wind > 35 or (rain and wind > 25)}


def weather_state(wind, rain):
    """Graded weather: calm / caution / grounded, with the range and reserve penalties each level applies."""
    wind, rain = float(wind), bool(rain)
    if wind > 35 or (rain and wind > 25):
        return {"level": "grounded", "range_factor": 0.0, "reserve_add": 0.0, "wind_kmh": wind, "rain": rain,
                "text": f"wind {wind:.0f} km/h{' with rain' if rain else ''} is above the flight limit"}
    range_factor, add = 1.0, 0.0
    if wind > 25:
        range_factor, add = range_factor * 0.90, add + 5.0
    elif wind > 15:
        range_factor, add = range_factor * 0.95, add + 2.0
    if rain:
        range_factor, add = range_factor * 0.90, add + 4.0
    level = "caution" if add else "calm"
    return {"level": level, "range_factor": range_factor, "reserve_add": add, "wind_kmh": wind, "rain": rain,
            "text": (f"wind {wind:.0f} km/h{' and rain' if rain else ''}: range x{range_factor:.2f}, reserve +{add:.0f}%"
                     if add else f"wind {wind:.0f} km/h, no rain")}


# ------------------------------------------------------------------ battery model
def true_battery_use(dist, payload, wind, rain):
    """Noise-free simulated physics the battery model is trained on (battery %): cruise energy per km grows with payload,
    wind (quadratic drag term) and rain, plus a fixed take-off / landing / hover overhead."""
    per_km = (0.6 + 0.15 * payload) * (1 + 0.012 * wind + 0.00035 * wind ** 2) * (1 + 0.18 * rain)
    return dist * per_km + 1.5 + 0.4 * payload


def _simulate(rng, n):
    """Simulated flights (the only data we have): distance, payload, wind, rain -> battery use % (+ sensor noise)."""
    dist = rng.uniform(1, 150, n)
    payload = rng.uniform(0, 5, n)
    wind = rng.uniform(0, 40, n)
    rain = rng.integers(0, 2, n).astype(float)
    return np.column_stack([dist, payload, wind, rain]), true_battery_use(dist, payload, wind, rain) + rng.normal(0, 0.8, n)


@lru_cache(maxsize=1)
def _fit():
    rng = np.random.default_rng(42)
    X, y = _simulate(rng, 12000)
    keep = y <= 120                       # a drone cannot use more than a full battery: train on the operating range only
    X, y = X[keep][:4000], y[keep][:4000]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=0)
    model = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.08, random_state=0).fit(Xtr, ytr)
    err = model.predict(Xte) - yte
    return model, {"mae": float(np.mean(np.abs(err))), "rmse": float(np.sqrt(np.mean(err ** 2))), "n_test": len(yte)}


def battery_model():
    return _fit()[0]


def battery_model_error():
    """Hold-out error of the battery model (train/test split): {'mae', 'rmse', 'n_test'} in battery %."""
    return dict(_fit()[1])


def health_factor(flights):
    """Share of the nominal battery capacity still usable after `flights` flights (simple linear wear model)."""
    return 1.0 - min(MAX_WEAR, WEAR_PER_FLIGHT * max(0, int(flights or 0)))


def predict_battery_use(km, payload_kg, wind_kmh=10, rain=False, flights=0):
    base = float(max(1.0, battery_model().predict([[km, payload_kg, wind_kmh, 1.0 if rain else 0.0]])[0]))
    return base / health_factor(flights)


def plan_legs(drone, m):
    leg1 = planner.plan([(drone["lat"], drone["lon"]), (m["pickup_lat"], m["pickup_lon"])])
    leg2 = planner.plan([(m["pickup_lat"], m["pickup_lon"]), (m["dest_lat"], m["dest_lon"])])
    return leg1, leg2


# ------------------------------------------------------------------ dynamic scoring
def score_weights(priority, ws, payload_ratio):
    """Weights (sum 1) that change with the situation: urgent -> speed matters; bad weather -> margin and efficiency;
    a heavy load -> pick a drone that is sized for it."""
    w = {"battery_margin": 0.30, "proximity": 0.25, "efficiency": 0.15, "health": 0.15, "payload_fit": 0.15}
    if priority in ("High", "Critical"):
        w["proximity"] += 0.15
        w["health"] -= 0.05
        w["payload_fit"] -= 0.05
        w["efficiency"] -= 0.05
    if ws["level"] == "caution":
        w["battery_margin"] += 0.10
        w["efficiency"] += 0.05
        w["proximity"] -= 0.10
        w["health"] -= 0.05
    if payload_ratio > 0.7:
        w["payload_fit"] += 0.05
        w["health"] -= 0.05
    tot = sum(w.values())
    return {k: v / tot for k, v in w.items()}


def _components(d, left, required, d1, use, best_use, payload_ratio):
    spare = max(0.0, left - required)
    return {"battery_margin": min(1.0, spare / 40.0),
            "proximity": 1.0 / (1.0 + d1 / 10.0),
            "efficiency": min(1.0, best_use / max(use, 1e-6)),
            "health": health_factor(d["flights"]) ** 3 if d["flights"] else 1.0,
            "payload_fit": 1.0 - 0.6 * abs(1.0 - min(payload_ratio, 1.0)) if payload_ratio else 0.6}


# ------------------------------------------------------------------ ranking
def rank_drones(drones, mission, wind_kmh=None, rain=None):
    """Best-first list of dicts: score + components, route, battery forecast, eligibility and ALL failed rules."""
    w = get_weather()
    wind = w["wind_kmh"] if wind_kmh is None else float(wind_kmh)
    rain = w["rain"] if rain is None else rain
    ws = weather_state(wind, rain)
    grounded = ws["level"] == "grounded"
    err = battery_model_error()
    uncertainty = 1.64 * err["rmse"]                       # ~95 % one-sided safety margin for the forecast
    required = BASE_RESERVE + ws["reserve_add"] + uncertainty
    bad_end = planner.in_zone(mission["pickup_lat"], mission["pickup_lon"]) or \
        planner.in_zone(mission["dest_lat"], mission["dest_lon"])
    out = []
    for d in drones:
        leg1, leg2 = plan_legs(d, mission)
        home = (d.get("home_lat") or d["lat"], d.get("home_lon") or d["lon"])
        leg3 = planner.plan([(mission["dest_lat"], mission["dest_lon"]), home])      # the way back to the home station
        d1, d2, d3 = planner.length(leg1), planner.length(leg2), planner.length(leg3)
        total, round_trip = d1 + d2, d1 + d2 + d3
        direct = haversine(d["lat"], d["lon"], mission["pickup_lat"], mission["pickup_lon"]) + \
            haversine(mission["pickup_lat"], mission["pickup_lon"], mission["dest_lat"], mission["dest_lon"])
        payload = float(mission["payload_kg"])
        use_out = predict_battery_use(total, payload, wind, rain, d["flights"])       # loaded
        use_ret = predict_battery_use(d3, 0.0, wind, rain, d["flights"])              # empty on the way home
        use = use_out + use_ret
        left = d["battery"] - use                                                     # battery left AFTER delivery AND return
        ratio = payload / max(d["capacity_kg"], 1e-6)
        eff_range = d["max_range_km"] * (1 - LOAD_RANGE_LOSS * min(ratio, 1.0)) * (ws["range_factor"] or 1.0)
        reasons = []                                                                  # [(code, text, numbers)]
        if grounded:
            reasons.append(("weather", f"Grounded by weather ({ws['text']})", {"wind": wind, "rain": bool(rain)}))
        if bad_end:
            reasons.append(("blocked", f"Endpoint inside {bad_end}", {"zone": bad_end}))
        if d["status"] != "Available":
            reasons.append(("status", f"Status is {d['status']}", {"status": d["status"]}))
        if payload > d["capacity_kg"]:
            reasons.append(("capacity", f"Payload {payload:g} kg exceeds capacity {d['capacity_kg']:g} kg",
                            {"payload": payload, "capacity": d["capacity_kg"]}))
        if not grounded and round_trip > eff_range:
            reasons.append(("range", f"Round trip {round_trip:.1f} km exceeds usable range {eff_range:.0f} km "
                                     f"(rated {d['max_range_km']:g} km, reduced for load/weather)",
                            {"round_trip": round_trip, "usable_range": eff_range, "rated_range": d["max_range_km"]}))
        if d["battery"] - use < required and not any(r[0] in ("range", "weather") for r in reasons):
            reasons.append(("battery", f"Battery would drop to {left:.0f}% after delivery and return "
                                       f"(needs {required:.0f}%: base {BASE_RESERVE:.0f} + weather {ws['reserve_add']:.0f} + "
                                       f"forecast error {uncertainty:.1f})",
                            {"battery": d["battery"], "left": left, "required": required, "use": use}))
        out.append({"drone": d, "code": d["code"], "eligible": not reasons, "reasons": reasons,
                    "to_pickup_km": round(d1, 1), "total_km": round(total, 1),
                    "detour_km": round(max(0.0, total - direct), 1), "est_use": round(use, 1),
                    "battery_after": round(left, 1), "eta_min": round(total / SPEED_KMH * 60, 1),
                    "note": reasons[0][1] if reasons else "Eligible", "route": leg1 + leg2[1:],
                    "return_km": round(d3, 1), "round_trip_km": round(round_trip, 1), "ret_route": leg3,
                    "use_out": use_out, "use_ret": use_ret, "required_reserve": round(required, 1),
                    "usable_range_km": round(eff_range, 1), "payload_ratio": round(ratio, 2), "_use": use,
                    "_d1": d1, "_left": left, "_ratio": ratio, "score": 0.0, "components": {}, "weights": {}})
    ok = [r for r in out if r["eligible"]]
    if ok:
        best_use = min(r["_use"] for r in ok)
        wts = score_weights(mission["priority"], ws, max(r["_ratio"] for r in ok))
        for r in ok:
            comp = _components(r["drone"], r["_left"], required, r["_d1"], r["_use"], best_use, r["_ratio"])
            r["components"] = {k: round(v, 3) for k, v in comp.items()}
            r["weights"] = {k: round(v, 3) for k, v in wts.items()}
            r["score"] = round(100 * sum(wts[k] * comp[k] for k in wts), 1)
    for r in out:
        for k in ("_use", "_d1", "_left", "_ratio"):
            r.pop(k)
    out.sort(key=lambda r: (r["eligible"], r["score"]), reverse=True)
    return out


# ------------------------------------------------------------------ explanations
_LABEL = {"battery_margin": "battery to spare", "proximity": "distance to the pickup", "efficiency": "energy efficiency",
          "health": "battery health (fewer flights)", "payload_fit": "fit between payload and capacity"}


def _lead(a, b):
    """The two components where `a` beats `b` the most (a, b are eligible ranking rows)."""
    diffs = sorted(((a["weights"][k] * (a["components"][k] - b["components"][k]), k) for k in a["components"]), reverse=True)
    return [k for g, k in diffs[:2] if g > 0.002]


def _facts(a, b, k):
    if k == "proximity":
        return f"closer to the pickup ({a['to_pickup_km']} vs {b['to_pickup_km']} km)"
    if k == "battery_margin":
        return f"more battery left after the round trip ({a['battery_after']:.0f}% vs {b['battery_after']:.0f}%)"
    if k == "efficiency":
        return f"lower predicted energy use ({a['est_use']}% vs {b['est_use']}%)"
    if k == "health":
        return f"fewer flights ({a['drone']['flights']} vs {b['drone']['flights']})"
    if k == "payload_fit":
        return (f"payload better matched to its {a['drone']['capacity_kg']:g} kg capacity "
                f"({a['payload_ratio']:.0%} vs {b['payload_ratio']:.0%} of capacity)")
    return _LABEL[k]


def explain_ranking(ranking, mission=None, wind_kmh=None, rain=None):
    """Plain-language, defensible explanation: why the winner won, why every other drone lost or was rejected."""
    ok = [r for r in ranking if r["eligible"]]
    w = get_weather()
    ws = weather_state(w["wind_kmh"] if wind_kmh is None else wind_kmh, w["rain"] if rain is None else rain)
    if not ok:
        reasons = sorted({r["reasons"][0][1].split(" (")[0] for r in ranking if r["reasons"]})
        return {"selected": None, "summary": "No drone can fly this mission safely: " + "; ".join(reasons) + ".",
                "others": [{"code": r["code"], "verdict": "rejected", "why": [t for _c, t, _n in r["reasons"]]} for r in ranking]}
    best = ok[0]
    top_w = sorted(best["weights"].items(), key=lambda kv: -kv[1])[:2]
    summary = (f"{best['code']} was selected (score {best['score']}). After the delivery and the flight back to its station it "
               f"keeps {best['battery_after']:.0f}% battery, against a required reserve of {best['required_reserve']:.0f}%. "
               f"Weather: {ws['text']}. The scoring weighted {_LABEL[top_w[0][0]]} ({top_w[0][1]:.0%}) and "
               f"{_LABEL[top_w[1][0]]} ({top_w[1][1]:.0%}) the most for this mission.")
    others = []
    for r in ranking:
        if r is best:
            continue
        if r["eligible"]:
            lead = _lead(best, r)
            why = [f"scored {r['score']}, {best['score'] - r['score']:.1f} below {best['code']}"]
            why += [f"{best['code']}: " + _facts(best, r, k) for k in lead]
            others.append({"code": r["code"], "verdict": "eligible, lower score", "why": why})
        else:
            others.append({"code": r["code"], "verdict": "rejected", "why": [t for _c, t, _n in r["reasons"]]})
    return {"selected": best["code"], "summary": summary, "others": others}
