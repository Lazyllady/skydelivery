import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@pytest.fixture()
def db(tmp_path, monkeypatch):
    import database.db as d
    monkeypatch.setattr(d, "DB_PATH", str(tmp_path / "test.db"))
    d.init_db()
    return d


def run_flight(order_id, cid, dt=20.0, max_steps=3000, on_step=None):
    """Drive the simulation clock manually; returns the list of snapshots (one per step)."""
    from modules import orders
    from simulation import clock, flight
    t, snaps = clock.sim_time(), []
    for _ in range(max_steps):
        flight.step(t, t + dt)
        t += dt
        info = orders.order_info(order_id, cid)
        snaps.append((t, info))
        if on_step:
            on_step(t, info)
        f = info["flight"]
        if f and f["state"] in ("Returned to Warehouse", "Emergency Landing"):
            break
    from database.db import set_setting
    set_setting("sim_t", t)
    return snaps


def place_order(pickup="Bole", dest="Bulbula", kg=0.5, item="Paracetamol", priority="Normal"):
    from modules import orders
    cust = orders.get_or_create_customer("Abebe Kebede", "0911000000")
    o = orders.create_order(cust["id"], item, pickup, dest, kg, priority)
    assert "order_id" in o, o
    orders.release_order(o["order_id"])
    return cust["id"], o["order_id"]
