import json
import math

from ai import astar
from ai.engine import rank_drones
from ai.planner import haversine
from database.db import execute, rows
from modules import locations, orders
from simulation import clock, flight
from tests.conftest import place_order, run_flight

ORDER = ["Assigned", "In Transit", "Arrived", "Delivered", "Returning", "Returned to Warehouse"]


def _states(snaps):
    seq = []
    for _t, i in snaps:
        s = i["flight"]["state"]
        if not seq or seq[-1] != s:
            seq.append(s)
    return seq


def test_full_lifecycle_bole_to_bulbula(db):
    cid, oid = place_order()
    snaps = run_flight(oid, cid, dt=5.0)
    seq = _states(snaps)
    assert seq == ["Assigned", "In Transit", "Arrived", "Delivered", "Returning", "Returned to Warehouse"]
    last = snaps[-1][1]
    f = last["flight"]
    assert last["stage"] == "delivered"
    # the drone is back at its original home station, available again
    d = rows("SELECT * FROM drones WHERE code=?", (f["drone"],))[0]
    assert (d["lat"], d["lon"]) == (d["home_lat"], d["home_lon"]) and d["status"] == "Available" and d["flights"] == 1
    a = rows("SELECT * FROM assignments WHERE mission_id=?", (oid,))[0]
    assert a["status"] == "Completed" and a["sim_end"] > a["sim_start"]
    # distances are tracked separately for the two legs and match the routes
    assert abs(f["out_done_km"] - f["out_total_km"]) < 0.01 and abs(f["ret_done_km"] - f["ret_total_km"]) < 0.01
    assert f["out_total_km"] > 5 and f["ret_total_km"] > 5 and f["remaining_km"] == 0


def test_delivery_only_after_reaching_destination_and_no_teleporting(db):
    cid, oid = place_order()
    m = rows("SELECT * FROM missions WHERE id=?", (oid,))[0]
    seen = []

    def watch(t, info):
        f = info["flight"]
        seen.append((t, f["lat"], f["lon"], f["state"], info["stage"], f["out_remaining_km"]))

    run_flight(oid, cid, dt=20.0, on_step=watch)
    v = flight.drone_speed(rows("SELECT model FROM drones WHERE id=(SELECT drone_id FROM assignments WHERE mission_id=?)", (oid,))[0]["model"])
    for (t0, la0, lo0, *_), (t1, la1, lo1, *_) in zip(seen, seen[1:]):
        assert haversine(la0, lo0, la1, lo1) <= v * (t1 - t0) / 3600 + 0.01      # never faster than the drone's speed
    for t, la, lo, state, stage, rem in seen:
        if stage == "delivered":                                  # delivery is only reported after arriving
            break
        assert stage != "delivered" and state in ("Assigned", "In Transit", "Arrived")
    arrived = next(s for s in seen if s[3] == "Arrived")
    assert haversine(arrived[1], arrived[2], m["dest_lat"], m["dest_lon"]) < 0.01 and arrived[5] < 0.01
    moving = [s for s in seen if s[3] == "In Transit"]
    assert len(moving) > 10                                       # many intermediate positions, not a jump


def test_values_come_from_simulation_state(db):
    cid, oid = place_order()
    samples = []
    run_flight(oid, cid, on_step=lambda t, i: samples.append(i["flight"]))
    flying = [s for s in samples if s["state"] == "In Transit"]
    assert flying[0]["out_done_km"] < flying[-1]["out_done_km"] and flying[0]["out_remaining_km"] > flying[-1]["out_remaining_km"]
    assert flying[0]["battery"] > flying[-1]["battery"]
    for s in flying:
        assert abs(s["out_done_km"] + s["out_remaining_km"] - s["out_total_km"]) < 0.02
        assert abs(s["eta_min"] - s["remaining_km"] / s["speed_kmh"] * 60) < 0.2


def test_round_trip_battery_is_required(db):
    m = {"priority": "Normal", "payload_kg": 0.5, "pickup_lat": db.PLACES["Bole"][0], "pickup_lon": db.PLACES["Bole"][1],
         "dest_lat": db.PLACES["Bulbula"][0], "dest_lon": db.PLACES["Bulbula"][1]}
    d = rows("SELECT * FROM drones WHERE code='DR-009'")[0]
    best = rank_drones([d], m)[0]
    assert best["eligible"] and best["return_km"] > 5
    assert abs(best["battery_after"] - (d["battery"] - best["use_out"] - best["use_ret"])) < 0.2
    one_way_only = dict(d, battery=20 + best["use_out"] + 2)            # enough to deliver, not enough to come back
    r = rank_drones([one_way_only], m)[0]
    assert not r["eligible"] and "after delivery and return" in r["note"]


def fly_until(oid, cid, km, dt=20.0):
    """Advance the clock until the outbound leg has flown `km` kilometres; returns the sim time."""
    t = clock.sim_time()
    for _ in range(500):
        flight.step(t, t + dt)
        t += dt
        f = orders.order_info(oid, cid)["flight"]
        if f["state"] == "In Transit" and f["out_done_km"] >= km:
            break
    from database.db import set_setting
    set_setting("sim_t", t)
    return t


def test_reroute_when_new_obstacle_blocks_the_route(db):
    cid, oid = place_order()
    a = rows("SELECT * FROM assignments WHERE mission_id=?", (oid,))[0]
    path = json.loads(a["route_json"])
    t = clock.sim_time()
    for _ in range(40):                                           # fly a bit first
        flight.step(t, t + 20)
        t += 20
        if orders.order_info(oid, cid)["flight"]["out_done_km"] > 1.5:
            break
    f0 = orders.order_info(oid, cid)["flight"]
    ahead = flight.point_at_km(path, f0["out_done_km"] + 1.5)
    locations.add_zone("Temporary blockage", ahead[0], ahead[1], 0.35, kind="obstacle", duration_s=3600)
    run_flight(oid, cid)
    a = rows("SELECT * FROM assignments WHERE mission_id=?", (oid,))[0]
    assert a["replans"] >= 1 and a["status"] == "Completed"
    assert not astar.first_hazard_on([tuple(p) for p in json.loads(a["route_json"])])


def test_abort_when_destination_becomes_no_fly(db):
    cid, oid = place_order()
    t = fly_until(oid, cid, 2.0)
    assert orders.order_info(oid, cid)["flight"]["state"] == "In Transit"
    dest = db.PLACES["Bulbula"]
    locations.add_zone("Sudden no-fly", dest[0], dest[1], 1.0, kind="no_fly")
    flight.step(t, t + 20)
    f = orders.order_info(oid, cid)["flight"]
    assert f["state"] == "Returning" and f["aborted"]
    from database.db import set_setting
    set_setting("sim_t", t + 20)
    run_flight(oid, cid)
    a = rows("SELECT * FROM assignments WHERE mission_id=?", (oid,))[0]
    m = rows("SELECT * FROM missions WHERE id=?", (oid,))[0]
    d = rows("SELECT * FROM drones WHERE id=?", (a["drone_id"],))[0]
    assert a["status"] == "Aborted" and m["status"] == "Pending"           # never marked delivered
    assert (d["lat"], d["lon"]) == (d["home_lat"], d["home_lon"]) and d["status"] == "Available"


def test_low_battery_makes_a_safe_decision(db):
    cid, oid = place_order()
    t = fly_until(oid, cid, 2.0)
    drone_id = rows("SELECT drone_id FROM assignments WHERE mission_id=?", (oid,))[0]["drone_id"]
    execute("UPDATE drones SET battery=6 WHERE id=?", (drone_id,))
    flight.step(t, t + 20)
    f = orders.order_info(oid, cid)["flight"]
    assert f["state"] in ("Returning", "Emergency Landing") and f["aborted"]
    assert rows("SELECT status FROM missions WHERE id=?", (oid,))[0]["status"] != "Completed"


def test_multiple_drones_fly_simultaneously(db):
    c1, o1 = place_order("Bole", "Bulbula", 0.5)
    c2, o2 = place_order("Megenagna", "Kazanchis", 0.5, priority="Normal")
    drones = {r["drone_id"] for r in rows("SELECT drone_id FROM assignments WHERE status='Active'")}
    assert len(drones) == 2
    t, both_flying = clock.sim_time(), False
    for _ in range(3000):
        flight.step(t, t + 20)
        t += 20
        states = {orders.order_info(o, c)["flight"]["state"] for o, c in ((o1, c1), (o2, c2))}
        both_flying = both_flying or states == {"In Transit"}
        if not rows("SELECT id FROM assignments WHERE status='Active'"):
            break
    assert both_flying
    for o in (o1, o2):
        assert rows("SELECT status FROM missions WHERE id=?", (o,))[0]["status"] == "Completed"
    assert all((d["lat"], d["lon"]) == (d["home_lat"], d["home_lon"]) for d in rows("SELECT * FROM drones WHERE flights>0"))


def test_customers_only_see_their_own_orders(db):
    cid, oid = place_order()
    other = orders.get_or_create_customer("Someone Else", "0922000000")
    assert "error" in orders.order_info(oid, other["id"])
    assert "error" not in orders.order_info(oid, cid)
    assert orders.customer_orders(other["id"]) == []


def test_clock_speed_pause_and_gap_cap(db):
    clock.set_speed(0)
    t0, t1 = clock.sync(now=1000.0)
    t0, t1 = clock.sync(now=1005.0)
    assert t1 == t0                                              # paused
    clock.set_speed(10)
    a, b = clock.sync(now=1006.0)
    a, b = clock.sync(now=1008.0)
    assert abs((b - a) - 20.0) < 1e-6                            # 2 wall seconds x 10
    a, b = clock.sync(now=5000.0)
    assert abs((b - a) - clock.MAX_GAP_S * 10) < 1e-6            # a long gap is not simulated


def test_autopilot_drives_the_whole_delivery(db, monkeypatch):
    from ai import controller
    cid, oid = place_order()
    clock.set_speed(60)
    fake = {"t": 10_000.0}
    monkeypatch.setattr(clock.time, "time", lambda: fake["t"])
    for _ in range(2000):
        fake["t"] += 3.0
        controller.autopilot_tick()
        if orders.order_info(oid, cid)["flight"]["state"] == "Returned to Warehouse":
            break
    assert orders.order_info(oid, cid)["stage"] == "delivered"
    assert orders.order_info(oid, cid)["flight"]["state"] == "Returned to Warehouse"
