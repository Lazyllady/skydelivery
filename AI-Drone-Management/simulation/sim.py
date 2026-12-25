"""Flight simulation entry points (compatibility layer over simulation/flight.py and simulation/clock.py)."""
import json

from ai.planner import haversine
from database.db import rows
from simulation import flight


def _path(a):
    if a.get("route_json"):
        return [tuple(p) for p in json.loads(a["route_json"])]
    return [(a["start_lat"], a["start_lon"]), (a["pickup_lat"], a["pickup_lon"]), (a["dest_lat"], a["dest_lon"])]


def position_at(path, pct):
    """Position after `pct` percent of the polyline's length."""
    return flight.point_at_km(path, sum(flight.leg_lengths(path)) * pct / 100)


def advance(assignment_id, step=10, drain_mult=1.0):
    """Manual step used by the operator page: fly `step`% of the current leg (physics identical to the clock-driven sim).
    Returns the outbound progress in percent (100 once the delivery is done), or None if the flight is not active."""
    a = flight._A(int(assignment_id))
    if not a or a["status"] != "Active":
        return None
    path = flight._path(a) if a["state"] in flight.FLYING else None
    if path is None:                                   # holding at the warehouse / customer: skip the hold
        dt = flight.HOLDS.get(a["state"], 0.0) + 1.0
    else:
        dt = sum(flight.leg_lengths(path)) * step / 100.0 / flight.drone_speed(a["model"]) * 3600.0
    t0 = float(a["state_t"] if a["state_t"] is not None else 0.0)
    flight.advance_one(int(assignment_id), t0, t0 + dt, lambda *_: None, drain_mult)
    a = flight._A(int(assignment_id))
    return 100.0 if a["state"] not in ("Assigned", "In Transit", "Arrived") else a["progress"]
