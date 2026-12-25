import maps
from database.db import rows
from modules import orders
from simulation import clock, flight
from tests.conftest import place_order, run_flight


def fly_until(oid, cid, km, dt=10.0):
    t = clock.sim_time()
    for _ in range(1000):
        flight.step(t, t + dt)
        t += dt
        f = orders.order_info(oid, cid)["flight"]
        if f["state"] == "In Transit" and f["out_done_km"] >= km:
            break
    from database.db import set_setting
    set_setting("sim_t", t)


def test_all_seven_statuses_appear_in_order(db):
    cust = orders.get_or_create_customer("Abebe Kebede", "0911000000")
    o = orders.create_order(cust["id"], "Paracetamol", "Bole", "Bulbula", 0.5, "Normal")
    assert orders.display_status(orders.order_info(o["order_id"], cust["id"])) == "Preparing"   # created, not yet dispatched
    orders.release_order(o["order_id"])
    seen = []
    run_flight(o["order_id"], cust["id"], dt=5.0, on_step=lambda t, i: seen.append(orders.display_status(i)))
    ordered = [s for k, s in enumerate(seen) if k == 0 or s != seen[k - 1]]
    assert ordered == orders.STATUS_ORDER[1:]                       # Assigned ... Returned to Warehouse


def test_tracking_data_is_private(db):
    cid, oid = place_order()
    other = orders.get_or_create_customer("Someone Else", "0922000000")
    assert "error" in orders.tracking_data(oid, other["id"])
    assert "error" not in orders.tracking_data(oid, cid)


def test_routes_are_split_from_the_real_flight_state(db):
    cid, oid = place_order()
    fly_until(oid, cid, 2.5)
    d = orders.tracking_data(oid, cid)
    f = d["info"]["flight"]
    assert d["status"] == "In Transit"
    assert d["completed_out"][-1] == d["remaining_out"][0] == d["drone"]          # both pieces meet at the drone
    assert d["completed_out"][0] == d["home"] and d["remaining_out"][-1] == d["dest"]
    done, rest = flight.leg_lengths(d["completed_out"]), flight.leg_lengths(d["remaining_out"])
    assert abs(sum(done) - f["out_done_km"]) < 0.02 and abs(sum(rest) - f["out_remaining_km"]) < 0.02
    assert d["completed_ret"] == [] and d["planned_ret"]                           # return is tracked separately


def test_return_leg_is_its_own_route(db):
    cid, oid = place_order()
    t = clock.sim_time()
    for _ in range(2000):
        flight.step(t, t + 10)
        t += 10
        if orders.order_info(oid, cid)["flight"]["ret_done_km"] > 1.5:
            break
    d = orders.tracking_data(oid, cid)
    f = d["info"]["flight"]
    assert d["status"] == "Returning" and d["info"]["stage"] == "delivered"
    assert d["completed_ret"][0] == d["dest"] and d["remaining_ret"][-1] == d["home"]
    assert abs(sum(flight.leg_lengths(d["remaining_ret"])) - f["ret_remaining_km"]) < 0.02
    assert f["remaining_km"] == f["ret_remaining_km"] and f["out_remaining_km"] == 0


def test_nearest_place_text(db):
    lat, lon = db.PLACES["Bulbula"]
    assert orders.nearest_place(lat + 0.001, lon)[0] == "Bulbula"
    assert orders.nearest_place(7.5, 40.0, within_km=3) is None


def test_map_contains_route_layers_hazards_and_drone(db):
    cid, oid = place_order()
    fly_until(oid, cid, 2.5)
    d = orders.tracking_data(oid, cid)
    html = maps.build_tracking_map(d, prev=d["drone"], labels={"home": "Warehouse X"}).get_root().render()
    for needle in ["Warehouse X", "Delivery location", "Completed route", "Remaining route", "Planned return route",
                   "Restricted Zone A", "Simulated Towers", "requestAnimationFrame", "divIcon"]:
        assert needle in html, needle
