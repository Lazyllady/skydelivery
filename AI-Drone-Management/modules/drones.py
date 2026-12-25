"""Drone CRUD operations."""
from database.db import df, execute, rows


def list_drones():
    return df("SELECT * FROM drones ORDER BY code")


def add_drone(code, model, battery, capacity, rng, lat, lon):
    return execute("INSERT INTO drones(code,model,battery,capacity_kg,max_range_km,lat,lon)"
                   " VALUES(?,?,?,?,?,?,?)", (code, model, battery, capacity, rng, lat, lon))


def update_drone(did, model, battery, capacity, rng, status):
    execute("UPDATE drones SET model=?,battery=?,capacity_kg=?,max_range_km=?,status=? WHERE id=?",
            (model, battery, capacity, rng, status, did))


def delete_drone(did):
    execute("DELETE FROM drones WHERE id=?", (did,))


def get(did):
    r = rows("SELECT * FROM drones WHERE id=?", (did,))
    return r[0] if r else None
