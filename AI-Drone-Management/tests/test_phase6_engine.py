"""Phase 6: decision engine - dynamic scoring, reserve margins, weather levels, explanations."""
from ai import controller, engine
from database.db import rows
from modules import orders


def mission(pickup="Bole", dest="Bulbula", kg=1.0, priority="Normal"):
    m = orders._mission(pickup, dest, kg, priority)
    return dict(m, id=1, title="t")


def rank(db, m, wind=10, rain=False, drones=None):
    return engine.rank_drones(drones or rows("SELECT * FROM drones"), m, wind, rain)


def test_battery_model_is_validated_on_held_out_data(db):
    e = engine.battery_model_error()
    assert e["n_test"] >= 500 and e["rmse"] >= e["mae"] and e["rmse"] < 4.0


def test_rain_wind_and_wear_raise_predicted_energy(db):
    base = engine.predict_battery_use(30, 1.0, 10, False)
    assert engine.predict_battery_use(30, 1.0, 10, True) > base * 1.05
    assert engine.predict_battery_use(30, 1.0, 30, False) > base * 1.1
    assert engine.predict_battery_use(30, 1.0, 10, False, flights=100) > base * 1.1
    assert engine.predict_battery_use(30, 3.0, 10, False) > base


def test_reserve_includes_weather_and_forecast_error(db):
    calm = rank(db, mission(), wind=5)[0]
    windy = rank(db, mission(), wind=30)[0]
    err = engine.battery_model_error()["rmse"]
    assert abs(calm["required_reserve"] - (engine.BASE_RESERVE + 1.64 * err)) < 0.2
    assert windy["required_reserve"] > calm["required_reserve"] + 4
    assert windy["usable_range_km"] < calm["usable_range_km"]


def test_weather_levels():
    assert engine.weather_state(10, False)["level"] == "calm"
    assert engine.weather_state(30, False)["level"] == "caution"
    assert engine.weather_state(10, True)["level"] == "caution"
    assert engine.weather_state(36, False)["level"] == "grounded"
    assert engine.weather_state(26, True)["level"] == "grounded"


def test_grounded_weather_rejects_everything_with_the_reason(db):
    r = rank(db, mission(), wind=40)
    assert not any(x["eligible"] for x in r)
    assert all(x["reasons"][0][0] == "weather" and "40" in x["note"] for x in r)


def test_battery_covers_delivery_and_return_to_station(db):
    r = rank(db, mission("Bole", "Bulbula"))
    best = r[0]
    assert best["return_km"] > 0
    assert abs(best["battery_after"] - (best["drone"]["battery"] - best["use_out"] - best["use_ret"])) < 0.2


def test_all_failed_rules_are_reported_with_numbers(db):
    drones = [dict(d, status="Maintenance") for d in rows("SELECT * FROM drones WHERE code='DR-005'")]   # 1 kg scout
    r = engine.rank_drones(drones, mission(kg=3.0), 10, False)[0]
    codes = [c for c, _t, _n in r["reasons"]]
    assert "status" in codes and "capacity" in codes
    assert "3 kg exceeds capacity 1 kg" in r["note"] + " ".join(t for _c, t, _n in r["reasons"])


def test_range_is_reduced_by_load(db):
    d = next(x for x in rows("SELECT * FROM drones") if x["capacity_kg"] == 5)
    light = engine.rank_drones([d], mission(kg=0.5), 10, False)[0]
    heavy = engine.rank_drones([d], mission(kg=5.0), 10, False)[0]
    assert heavy["usable_range_km"] < light["usable_range_km"]


def test_scoring_weights_are_dynamic(db):
    normal = rank(db, mission(priority="Normal"))[0]["weights"]
    urgent = rank(db, mission(priority="High"))[0]["weights"]
    storm = rank(db, mission(priority="Normal"), wind=30)[0]["weights"]
    assert abs(sum(normal.values()) - 1) < 0.01 and abs(sum(urgent.values()) - 1) < 0.01
    assert urgent["proximity"] > normal["proximity"]
    assert storm["battery_margin"] > normal["battery_margin"]


def test_score_is_the_weighted_sum_of_components(db):
    best = rank(db, mission())[0]
    total = 100 * sum(best["weights"][k] * best["components"][k] for k in best["weights"])
    assert abs(best["score"] - total) < 0.15 and 0 < best["score"] <= 100


def test_a_closer_fresher_drone_beats_a_far_worn_one(db):
    ds = rows("SELECT * FROM drones WHERE code IN ('DR-009','DR-004')")
    near = dict(ds[0], lat=8.9930, lon=38.7900, flights=0, battery=100)
    far = dict(ds[1], lat=9.03, lon=38.75, flights=150, battery=70)
    r = engine.rank_drones([far, near], mission(), 10, False)
    assert r[0]["drone"] is near and r[0]["score"] > r[1]["score"]


def test_explanation_says_why_selected_and_why_each_other_lost(db):
    m = mission()
    r = rank(db, m)
    ex = engine.explain_ranking(r, m, 10, False)
    assert ex["selected"] == r[0]["code"] and "reserve" in ex["summary"] and "%" in ex["summary"]
    assert len(ex["others"]) == len(r) - 1
    assert all(o["why"] for o in ex["others"])
    lower = next(o for o in ex["others"] if o["verdict"].startswith("eligible"))
    assert "below" in lower["why"][0]


def test_explanation_when_nobody_can_fly(db):
    m = mission("Bole", "Hawassa", 1.0)
    r = rank(db, m)
    ex = engine.explain_ranking(r, m, 10, False)
    assert ex["selected"] is None and "Round trip" in ex["summary"]
    assert all(o["verdict"] == "rejected" and "exceeds usable range" in " ".join(o["why"]) for o in ex["others"])


def test_assignment_stores_a_defensible_explanation(db):
    cust = orders.get_or_create_customer("A", "0911000009")
    o = orders.create_order(cust["id"], "food", "Bole", "Bulbula", 1.0)
    orders.release_order(o["order_id"])
    e = controller.explain_assignment(o["order_id"])
    assert e["summary"] and e["chosen"] in e["summary"]
    assert len(e["compared"]) == len(rows("SELECT * FROM drones"))                   # every drone is on record
    assert all(v for v in e["why_not_the_others"].values())
    sel = next(c for c in e["compared"] if c.get("selected"))
    assert set(sel["components"]) == set(sel["weights"])


def test_quote_refusal_carries_numbers_and_alternatives(db):
    q = orders.quote("Bole", "Hawassa", 1.0)
    assert not q["ok"] and q["reason"] == "range"
    assert q["detail"]["round_trip_km"] > q["detail"]["usable_range_km"] > 0
    assert q["alternatives"] and "Hawassa" not in q["alternatives"]
    assert orders.quote("Bole", q["alternatives"][0], 1.0)["ok"]
