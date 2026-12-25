"""Multi-agent deconfliction: each drone is an agent; close pairs are separated by altitude.

Priority rule: higher mission priority keeps the cruise layer, ties go to the older assignment. The other drone
climbs to the upper layer. Nobody stops, so there is no deadlock. Climb energy and time are not modelled.
"""
from ai.planner import haversine
from database.db import execute, rows

SEPARATION_KM = 0.5
CRUISE_M, UPPER_M = 60, 90
RANK = {"Critical": 0, "High": 1, "Normal": 2, "Low": 3}


def resolve(ev):
    flying = rows("""SELECT a.id, a.altitude_m, d.code, d.lat, d.lon, m.priority FROM assignments a
                     JOIN drones d ON d.id=a.drone_id JOIN missions m ON m.id=a.mission_id
                     WHERE a.status='Active' AND a.state IN ('In Transit','Returning')""")
    flying.sort(key=lambda f: (RANK.get(f["priority"], 2), f["id"]))
    placed = []                                            # (drone, layer)
    for f in flying:
        near = [(o, layer) for o, layer in placed if haversine(f["lat"], f["lon"], o["lat"], o["lon"]) < SEPARATION_KM]
        layer = CRUISE_M
        while layer in [l for _o, l in near]:
            layer += UPPER_M - CRUISE_M
        placed.append((f, layer))
        if layer != f["altitude_m"]:
            execute("UPDATE assignments SET altitude_m=? WHERE id=?", (layer, f["id"]))
            if layer > f["altitude_m"]:
                ev("INFO", f"{f['code']} climbed to {layer} m to keep separation from {near[0][0]['code']}")
