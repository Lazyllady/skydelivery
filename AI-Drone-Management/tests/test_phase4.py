from ai import anomaly, coordination, qlearning
from database.db import rows, set_setting
from tests.conftest import place_order, run_flight


def test_detector_ignores_gusts_and_flags_faults():
    assert not any(anomaly.is_anomaly(r) for r in (1.0, 1.3, 1.9))
    assert anomaly.is_anomaly(3.0)


def test_fault_aborts_and_grounds_the_drone(db):
    cid, oid = place_order()
    code = rows("SELECT d.code FROM assignments a JOIN drones d ON d.id=a.drone_id WHERE a.mission_id=?", (oid,))[0]["code"]
    set_setting(f"fault_{code}", 3)
    run_flight(oid, cid, dt=5.0)
    a = rows("SELECT * FROM assignments WHERE mission_id=?", (oid,))[0]
    assert a["anomaly"] == 1 and a["aborted"] == 1
    assert rows("SELECT status FROM drones WHERE code=?", (code,))[0]["status"] == "Maintenance"


def test_close_drones_get_different_altitudes(db):
    place_order()
    place_order()
    db.execute("UPDATE assignments SET state='In Transit'")
    db.execute("UPDATE drones SET lat=9.0, lon=38.75")
    coordination.resolve(lambda *_: None)
    assert sorted(r["altitude_m"] for r in rows("SELECT altitude_m FROM assignments")) == [60, 90]


def test_q_learning_reaches_goal(db):
    r = qlearning.train((8.99, 38.79), (9.03, 38.75))
    assert r["reached"] and r["km"] < r["astar_km"] * 1.5
