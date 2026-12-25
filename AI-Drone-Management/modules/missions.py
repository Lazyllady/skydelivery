"""Mission management and assignment records."""
from database.db import df, execute, rows


def create_mission(title, mtype, pickup, dest, payload, priority):
    """pickup / dest are (name, lat, lon)."""
    return execute(
        "INSERT INTO missions(title,type,pickup_name,pickup_lat,pickup_lon,dest_name,dest_lat,dest_lon,"
        "payload_kg,priority) VALUES(?,?,?,?,?,?,?,?,?,?)",
        (title, mtype, *pickup, *dest, payload, priority))


def list_missions(status=None):
    base = "SELECT m.*, c.name AS customer FROM missions m LEFT JOIN customers c ON c.id=m.customer_id"
    if status:
        return df(base + " WHERE m.status=? ORDER BY m.id DESC", (status,))
    return df(base + " ORDER BY m.id DESC")


def delete_mission(mid):
    execute("DELETE FROM missions WHERE id=?", (mid,))


def cancel_mission(mid):
    for a in rows("SELECT * FROM assignments WHERE mission_id=? AND status='Active'", (mid,)):
        if (a["state"] or "Assigned") == "Assigned":          # still on the ground: stand down
            execute("UPDATE drones SET status='Available' WHERE id=?", (a["drone_id"],))
            execute("UPDATE assignments SET status='Cancelled' WHERE id=?", (a["id"],))
        # a drone that is already airborne (e.g. returning after an abort) finishes its flight home
    execute("UPDATE missions SET status='Cancelled' WHERE id=?", (mid,))


def assign(mission_id, drone, score, est_use, total_km, route=None, reason=None, ret_route=None, ret_km=0.0,
           est_out=None, est_ret=None):
    """Create the flight record. `est_use` is the predicted battery use for delivery AND return; total_km is the outbound route."""
    import json
    from ai.planner import length
    from simulation import clock
    if route:                       # store exact route lengths (the ranking table shows rounded values)
        total_km = length(route)
    if ret_route:
        ret_km = length(ret_route)
    aid = execute(
        "INSERT INTO assignments(mission_id,drone_id,start_lat,start_lon,score,est_battery_use,total_km,route_json,reason_json,"
        "phase,state,state_t,ret_route_json,ret_km,battery_start,est_out_use,est_ret_use) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (mission_id, drone["id"], drone["lat"], drone["lon"], score, est_use, total_km,
         json.dumps(route) if route else None, json.dumps(reason) if reason else None, "outbound", "Assigned",
         clock.sim_time(), json.dumps(ret_route) if ret_route else None, ret_km, drone["battery"], est_out, est_ret))
    execute("UPDATE missions SET status='In Progress' WHERE id=?", (mission_id,))
    execute("UPDATE drones SET status='On Mission' WHERE id=?", (drone["id"],))
    return aid


def active_assignments():
    return df("""SELECT a.*, m.title, m.pickup_lat, m.pickup_lon, m.dest_lat, m.dest_lon,
                 d.code AS drone_code, d.battery, d.lat, d.lon
                 FROM assignments a JOIN missions m ON m.id=a.mission_id
                 JOIN drones d ON d.id=a.drone_id WHERE a.status='Active'""")
