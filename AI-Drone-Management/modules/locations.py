"""Places (cities / neighborhoods), warehouse stations and hazard zones - all stored in the database."""
from database.db import execute, reload_geo, rows
from simulation import clock


def list_places():
    return rows("SELECT * FROM places WHERE active=1 ORDER BY city, name")


def cities():
    return [r["city"] for r in rows("SELECT DISTINCT city FROM places WHERE active=1 ORDER BY city")]


def places_in(city):
    return rows("SELECT * FROM places WHERE active=1 AND city=? ORDER BY name", (city,))


def add_place(name, city, lat, lon, name_am="", kind="neighborhood"):
    if not (-90 <= float(lat) <= 90 and -180 <= float(lon) <= 180):
        raise ValueError("invalid coordinates")
    pid = execute("INSERT INTO places(name,name_am,city,kind,lat,lon) VALUES(?,?,?,?,?,?)",
                  (name.strip(), name_am, city.strip(), kind, float(lat), float(lon)))
    reload_geo()
    return pid


def remove_place(pid):
    execute("UPDATE places SET active=0 WHERE id=?", (int(pid),))
    reload_geo()


def stations():
    return rows("SELECT * FROM stations WHERE active=1 ORDER BY name")


def add_station(name, city, lat, lon):
    return execute("INSERT INTO stations(name,city,lat,lon) VALUES(?,?,?,?)", (name.strip(), city, float(lat), float(lon)))


def set_drone_home(drone_id, station_id):
    s = rows("SELECT * FROM stations WHERE id=?", (int(station_id),))[0]
    execute("UPDATE drones SET home_station_id=?,home_lat=?,home_lon=? WHERE id=?", (s["id"], s["lat"], s["lon"], int(drone_id)))


def zones(kind=None):
    return rows("SELECT * FROM zones WHERE active=1" + (" AND kind=?" if kind else "") + " ORDER BY id", (kind,) if kind else ())


def add_zone(name, lat, lon, radius_km, kind="no_fly", duration_s=None):
    """Permanent zone, or a temporary blockage that expires after `duration_s` simulated seconds."""
    exp = clock.sim_time() + float(duration_s) if duration_s else None
    zid = execute("INSERT INTO zones(name,lat,lon,radius_km,kind,expires_t) VALUES(?,?,?,?,?,?)",
                  (name.strip(), float(lat), float(lon), float(radius_km), kind, exp))
    reload_geo()
    return zid


def remove_zone(zid):
    execute("UPDATE zones SET active=0 WHERE id=?", (int(zid),))
    reload_geo()
