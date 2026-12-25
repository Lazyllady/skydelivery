"""AI performance metrics. Operational numbers come from the database; model tests use fresh SIMULATED data."""
import numpy as np

from ai import anomaly, engine, planner, qlearning
from database.db import rows

ROUTES = ("Bole", "Addis Ababa (Piassa)"), ("Bole", "Bulbula"), ("Megenagna", "Mexico")


def operations():
    a = rows("SELECT * FROM assignments")
    done = [x for x in a if x["status"] == "Completed"]
    ended = [x for x in a if x["status"] != "Active"]
    times = [(x["sim_end"] - x["sim_start"]) / 60 for x in done if x["sim_end"] is not None and x["sim_start"] is not None]
    return {"flights ended": len(ended), "completed": len(done),
            "success_pct": round(100 * len(done) / len(ended), 1) if ended else None,
            "avg_mission_min": round(float(np.mean(times)), 1) if times else None,
            "replans": sum(x["replans"] or 0 for x in a), "anomalies": sum(x["anomaly"] or 0 for x in a)}


def battery_error(n=500, seed=123):
    """Mean absolute error (battery %) on unseen samples from the same simulated physics (operating range: use <= 120 %)."""
    rng = np.random.default_rng(seed)
    m = n * 4
    d, p, w = rng.uniform(1, 150, m), rng.uniform(0, 5, m), rng.uniform(0, 40, m)
    r = rng.integers(0, 2, m).astype(float)
    true = engine.true_battery_use(d, p, w, r)
    k = np.flatnonzero(true <= 120)[:n]
    X = np.column_stack([d, p, w, r])[k]
    return float(np.mean(np.abs(engine.battery_model().predict(X) - true[k])))


def anomaly_scores(n=200, seed=321):
    """Detection rate per fault strength, and false alarm rate on normal flight (including gusts)."""
    rng = np.random.default_rng(seed)

    def sample():                      # same environment as the simulation: 25 % of steps are in a gust
        return np.where(rng.random(n) < 0.25, rng.uniform(1.3, 1.9, n), 1.0)

    out = {"false alarms (normal)": 100 * np.mean([anomaly.is_anomaly(r) for r in sample()])}
    for mult in (1.5, 2.0, 3.0):
        out[f"detected ({mult}x fault)"] = 100 * np.mean([anomaly.is_anomaly(r) for r in sample() * mult])
    return {k: round(float(v), 1) for k, v in out.items()}


def route_comparison():
    places = {p["name"]: (p["lat"], p["lon"]) for p in rows("SELECT * FROM places")}
    out = []
    for a, b in ROUTES:
        if a in places and b in places:
            r = qlearning.train(places[a], places[b])
            out.append({"route": f"{a} - {b}", "straight_km": round(planner.haversine(*places[a], *places[b]), 2),
                        "astar_km": round(r["astar_km"], 2), "qlearning_km": round(r["km"], 2) if r["reached"] else None})
    return out
