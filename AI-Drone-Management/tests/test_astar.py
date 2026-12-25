import math

from ai import astar, planner


def test_route_avoids_obstacle_and_is_not_shorter_than_straight_line(db):
    a, b = db.PLACES["Bole"], db.PLACES["Bulbula"]
    direct = planner.haversine(*a, *b)
    assert astar.first_hazard_on([a, b]) is not None          # the straight line crosses the simulated towers
    r = planner.plan([a, b])
    assert astar.first_hazard_on(r) is None
    assert r[0] == a and r[-1] == b and planner.length(r) >= direct - 1e-9


def test_route_avoids_no_fly_zone(db):
    a, b = db.PLACES["Sebeta"], db.PLACES["Adama"]
    r = planner.plan([a, b])
    assert astar.first_hazard_on(r) is None
    for _n, la, lo, rad in db.NO_FLY:
        for p in r:
            assert planner.haversine(*p, la, lo) >= rad * 0.98


def test_extra_hazard_forces_detour(db):
    a, b = db.PLACES["Mexico"], db.PLACES["Kazanchis"]
    mid = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
    extra = (("storm", mid[0], mid[1], 0.8),)
    base = planner.length(planner.plan([a, b]))
    r = planner.plan([a, b], extra)
    assert astar.first_hazard_on(r, extra) is None and planner.length(r) > base


def test_endpoint_inside_hazard_is_tolerated(db):
    a = db.PLACES["Bole"]
    extra = (("home", a[0], a[1], 0.3),)
    assert planner.plan([a, db.PLACES["Megenagna"]], extra)[0] == a
