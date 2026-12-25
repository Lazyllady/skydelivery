"""SQLite database: schema, seed data and small query helpers."""
import hashlib
import os
import sqlite3

import pandas as pd

DB_PATH = os.path.join(os.path.dirname(__file__), "drones.db")

SCHEMA = """
CREATE TABLE IF NOT EXISTS users(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT UNIQUE NOT NULL,
    password_hash TEXT NOT NULL,
    role TEXT NOT NULL DEFAULT 'admin');
CREATE TABLE IF NOT EXISTS drones(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    code TEXT UNIQUE NOT NULL,
    model TEXT, battery REAL NOT NULL DEFAULT 100,
    status TEXT NOT NULL DEFAULT 'Available',
    capacity_kg REAL NOT NULL DEFAULT 2,
    max_range_km REAL NOT NULL DEFAULT 30,
    flights INTEGER NOT NULL DEFAULT 0,
    lat REAL NOT NULL, lon REAL NOT NULL);
CREATE TABLE IF NOT EXISTS missions(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL, type TEXT NOT NULL,
    pickup_name TEXT, pickup_lat REAL, pickup_lon REAL,
    dest_name TEXT, dest_lat REAL, dest_lon REAL,
    payload_kg REAL NOT NULL DEFAULT 0,
    priority TEXT NOT NULL DEFAULT 'Normal',
    status TEXT NOT NULL DEFAULT 'Pending',
    customer_id INTEGER, item TEXT, delivery_code TEXT, price REAL,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS payments(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    mission_id INTEGER NOT NULL REFERENCES missions(id) ON DELETE CASCADE,
    method TEXT, token TEXT UNIQUE, amount REAL,
    status TEXT NOT NULL DEFAULT 'Pending', ref TEXT, payer_phone TEXT,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP, paid_at TEXT);
CREATE TABLE IF NOT EXISTS customers(
    id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL, phone TEXT UNIQUE NOT NULL,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS assignments(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    mission_id INTEGER NOT NULL REFERENCES missions(id) ON DELETE CASCADE,
    drone_id INTEGER NOT NULL REFERENCES drones(id) ON DELETE CASCADE,
    start_lat REAL, start_lon REAL,
    score REAL, est_battery_use REAL, total_km REAL,
    progress REAL NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'Active',
    route_json TEXT, reason_json TEXT,
    assigned_at TEXT DEFAULT CURRENT_TIMESTAMP, completed_at TEXT);
CREATE TABLE IF NOT EXISTS events(
    id INTEGER PRIMARY KEY AUTOINCREMENT, level TEXT, message TEXT, ts TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS settings(key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS locations(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    drone_id INTEGER NOT NULL REFERENCES drones(id) ON DELETE CASCADE,
    lat REAL, lon REAL, ts TEXT DEFAULT CURRENT_TIMESTAMP);
"""

SCHEMA_V2 = """
CREATE TABLE IF NOT EXISTS places(
    id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT UNIQUE NOT NULL, name_am TEXT DEFAULT '',
    city TEXT NOT NULL, kind TEXT NOT NULL DEFAULT 'neighborhood',
    lat REAL NOT NULL, lon REAL NOT NULL, active INTEGER NOT NULL DEFAULT 1);
CREATE TABLE IF NOT EXISTS stations(
    id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT UNIQUE NOT NULL, city TEXT,
    lat REAL NOT NULL, lon REAL NOT NULL, active INTEGER NOT NULL DEFAULT 1);
CREATE TABLE IF NOT EXISTS zones(
    id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT UNIQUE NOT NULL,
    lat REAL NOT NULL, lon REAL NOT NULL, radius_km REAL NOT NULL,
    kind TEXT NOT NULL DEFAULT 'no_fly',          -- no_fly | obstacle
    active INTEGER NOT NULL DEFAULT 1, expires_t REAL);   -- expires_t = simulation seconds (temporary blockage)
CREATE TABLE IF NOT EXISTS categories(
    id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT UNIQUE NOT NULL, active INTEGER NOT NULL DEFAULT 1);
CREATE TABLE IF NOT EXISTS products(
    id INTEGER PRIMARY KEY AUTOINCREMENT, category_id INTEGER NOT NULL REFERENCES categories(id),
    name TEXT UNIQUE NOT NULL, weight_kg REAL NOT NULL, length_cm REAL, width_cm REAL, height_cm REAL,
    requirements TEXT DEFAULT '', restrictions TEXT DEFAULT '', max_wind_kmh REAL NOT NULL DEFAULT 35,
    fragile INTEGER NOT NULL DEFAULT 0, active INTEGER NOT NULL DEFAULT 1);
"""

# Seed data. The live containers below (NO_FLY, OBSTACLES, PLACES, PLACES_AM) are filled from the database by
# reload_geo(); they are mutated in place so every module that did `from database.db import PLACES` stays current.
_SEED_ZONES = [("Restricted Zone A", 8.82, 38.78, 5.0, "no_fly"), ("Restricted Zone B", 9.09, 38.89, 4.5, "no_fly"),
               # simulated tall-building clusters (not surveyed data)
               ("Simulated Towers - Bole/Bulbula", 8.968, 38.790, 0.5, "obstacle"),
               ("Simulated Towers - Bole/Megenagna", 9.005, 38.793, 0.5, "obstacle"),
               ("Simulated Towers - Piassa/Kazanchis", 9.022, 38.762, 0.4, "obstacle")]

# (name, Amharic names, city, kind, lat, lon)
_SEED_PLACES = [
    ("Addis Ababa (Piassa)", "አዲስ አበባ,ፒያሳ", "Addis Ababa", "neighborhood", 9.0300, 38.7500),
    ("Bole Airport", "ቦሌ", "Addis Ababa", "neighborhood", 8.9779, 38.7993),
    ("Adama", "አዳማ,ናዝሬት", "Adama", "city", 8.5400, 39.2700),
    ("Bishoftu", "ቢሾፍቱ,ደብረ ዘይት", "Bishoftu", "city", 8.7500, 38.9800),
    ("Sebeta", "ሰበታ", "Sebeta", "city", 8.9100, 38.6200), ("Sendafa", "ሰንዳፋ", "Sendafa", "city", 9.1500, 39.0300),
    ("Dukem", "ዱከም", "Dukem", "city", 8.8000, 38.8800), ("Legetafo", "ለገጣፎ", "Legetafo", "city", 9.0000, 38.9000),
    ("Merkato", "መርካቶ", "Addis Ababa", "neighborhood", 9.0350, 38.7400),
    ("Megenagna", "መገናኛ", "Addis Ababa", "neighborhood", 9.0200, 38.8000),
    ("Kazanchis", "ካዛንቺስ", "Addis Ababa", "neighborhood", 9.0150, 38.7700),
    ("CMC", "ሲኤምሲ", "Addis Ababa", "neighborhood", 9.0300, 38.8350),
    ("Mexico", "ሜክሲኮ", "Addis Ababa", "neighborhood", 9.0100, 38.7400),
    ("Sarbet", "ሳርቤት", "Addis Ababa", "neighborhood", 8.9850, 38.7250),
    ("Bole", "", "Addis Ababa", "neighborhood", 8.9960, 38.7860),
    ("Bulbula", "ቡልቡላ", "Addis Ababa", "neighborhood", 8.9440, 38.7930),
    ("Hawassa", "ሀዋሳ,አዋሳ", "Hawassa", "city", 7.0621, 38.4763),
    ("Dire Dawa", "ድሬዳዋ", "Dire Dawa", "city", 9.5931, 41.8661),
]
# (station name, city, lat, lon). Every drone has one of these as its home / warehouse.
_SEED_STATIONS = [("Bole Warehouse", "Addis Ababa", 8.9930, 38.7900), ("Piassa Hub", "Addis Ababa", 9.0300, 38.7500),
                  ("Adama Hub", "Adama", 8.5400, 39.2700), ("Bishoftu Hub", "Bishoftu", 8.7500, 38.9800),
                  ("Bole Airport Hub", "Addis Ababa", 8.9779, 38.7993), ("Sebeta Hub", "Sebeta", 8.9100, 38.6200),
                  ("Megenagna Hub", "Addis Ababa", 9.0200, 38.8000), ("Dukem Hub", "Dukem", 8.8000, 38.8800),
                  ("Merkato Hub", "Addis Ababa", 9.0350, 38.7400), ("Hawassa Hub", "Hawassa", 7.0621, 38.4763),
                  ("Dire Dawa Hub", "Dire Dawa", 9.5931, 41.8661)]

# (category, [(product, kg, L, W, H cm, requirements, restrictions, max_wind_kmh, fragile)])  - simulated defaults, admin-editable
_SEED_CATALOG = {
    "Medicine": [("Paracetamol", 0.1, 10, 6, 4, "Keep dry", "", 35, 0), ("Antibiotics", 0.15, 12, 8, 5, "Keep dry, below 25 C", "No express in rain", 30, 0),
                 ("First-aid kit", 0.8, 25, 18, 10, "Keep dry", "", 35, 0), ("Medical supplies", 1.5, 30, 22, 15, "Sealed package", "", 30, 0)],
    "Electronics": [("Smartphone", 0.3, 18, 10, 4, "Padded box", "Fragile", 30, 1), ("Laptop", 2.2, 40, 28, 8, "Padded box", "Fragile", 28, 1),
                    ("Tablet", 0.6, 28, 20, 4, "Padded box", "Fragile", 30, 1), ("Headphones", 0.4, 22, 20, 9, "Padded box", "Fragile", 30, 1)],
    "Food": [("Pizza", 0.8, 35, 35, 5, "Keep flat and level", "Deliver fast; no flight in strong wind", 25, 0),
             ("Burgers", 0.4, 20, 15, 10, "Keep upright", "Deliver fast", 25, 0), ("Groceries", 3.0, 38, 28, 24, "Bagged", "", 30, 0),
             ("Drinks", 2.0, 30, 20, 24, "Keep upright", "", 30, 0)],
    "General Packages": [("Documents", 0.2, 32, 23, 2, "Waterproof sleeve", "", 35, 0), ("Clothes", 1.0, 35, 28, 10, "Bagged", "", 35, 0),
                         ("Books", 1.5, 25, 18, 12, "Bagged", "", 35, 0), ("Other package", 1.0, 30, 20, 15, "", "", 35, 0)],
}
# extra demo drones: (code, model, battery, capacity kg, range km, home station)
_SEED_EXTRA_DRONES = [("DR-009", "Falcon S2", 100, 2, 100, "Bole Warehouse"), ("DR-010", "SkyHauler X1", 100, 5, 150, "Bole Warehouse")]

NO_FLY, OBSTACLES, PLACES, PLACES_AM = [], [], {}, {}
BAY_CM = (40, 40, 30)          # simulated cargo-bay size every drone shares


def hash_pw(pw: str) -> str:
    return hashlib.sha256(pw.encode()).hexdigest()


def conn():
    c = sqlite3.connect(DB_PATH)
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA foreign_keys=ON")
    return c


def execute(sql, params=()):
    with conn() as c:
        return c.execute(sql, params).lastrowid


def df(sql, params=()):
    with conn() as c:
        return pd.read_sql_query(sql, c, params=params)


def rows(sql, params=()):
    with conn() as c:
        return [dict(r) for r in c.execute(sql, params).fetchall()]


def get_setting(key, default=None):
    r = rows("SELECT value FROM settings WHERE key=?", (key,))
    return r[0]["value"] if r else default


def set_setting(key, value):
    execute("INSERT INTO settings(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (key, str(value)))


def log_event(level, message):
    execute("INSERT INTO events(level,message) VALUES(?,?)", (level, message))


def _nearest(lat, lon, stations):
    import math
    def d(st):
        return math.hypot((st["lat"] - lat) * 111.0, (st["lon"] - lon) * 109.9)
    return min(stations, key=d)


def reload_geo():
    """Refill NO_FLY / OBSTACLES / PLACES / PLACES_AM (in place) from the database."""
    with conn() as c:
        z = [dict(r) for r in c.execute("SELECT * FROM zones WHERE active=1")]
        pl = [dict(r) for r in c.execute("SELECT * FROM places WHERE active=1 ORDER BY id")]
    NO_FLY[:] = [(r["name"], r["lat"], r["lon"], r["radius_km"]) for r in z if r["kind"] == "no_fly"]
    OBSTACLES[:] = [(r["name"], r["lat"], r["lon"], r["radius_km"]) for r in z if r["kind"] == "obstacle"]
    PLACES.clear()
    PLACES.update({r["name"]: (r["lat"], r["lon"]) for r in pl})
    PLACES_AM.clear()
    PLACES_AM.update({r["name"]: [a.strip() for a in (r["name_am"] or "").split(",") if a.strip()] for r in pl
                      if r["name_am"]})


def _add_cols(c, table, cols):
    have = [r[1] for r in c.execute(f"PRAGMA table_info({table})")]
    for col, typ in cols:
        if col not in have:
            c.execute(f"ALTER TABLE {table} ADD COLUMN {col} {typ}")


def init_db():
    with conn() as c:
        c.executescript(SCHEMA)
        c.executescript(SCHEMA_V2)
        # additive migrations: older databases keep working
        _add_cols(c, "missions", [("customer_id", "INTEGER"), ("item", "TEXT"), ("delivery_code", "TEXT"), ("price", "REAL"),
                                  ("pay_status", "TEXT"), ("pay_method", "TEXT"), ("product_id", "INTEGER"),
                                  ("dest_address", "TEXT")])
        _add_cols(c, "assignments", [("route_json", "TEXT"), ("reason_json", "TEXT"), ("phase", "TEXT DEFAULT 'outbound'"),
                                     ("state", "TEXT DEFAULT 'Assigned'"), ("state_t", "REAL"), ("ret_route_json", "TEXT"),
                                     ("ret_km", "REAL DEFAULT 0"), ("leg_km", "REAL DEFAULT 0"), ("out_done_km", "REAL DEFAULT 0"),
                                     ("ret_done_km", "REAL DEFAULT 0"), ("replans", "INTEGER DEFAULT 0"), ("decision", "TEXT"),
                                     ("hazard_sig", "TEXT"), ("battery_start", "REAL"), ("aborted", "INTEGER DEFAULT 0"),
                                     ("sim_start", "REAL"), ("sim_end", "REAL"), ("est_out_use", "REAL"),
                                     ("est_ret_use", "REAL")])
        _add_cols(c, "assignments", [("altitude_m", "INTEGER DEFAULT 60"), ("anomaly", "INTEGER DEFAULT 0"),
                                     ("anomaly_hits", "INTEGER DEFAULT 0")])
        _add_cols(c, "locations", [("assignment_id", "INTEGER"), ("phase", "TEXT"), ("sim_t", "REAL")])
        _add_cols(c, "drones", [("home_station_id", "INTEGER"), ("home_lat", "REAL"), ("home_lon", "REAL")])
        _add_cols(c, "customers", [("house_number", "TEXT"), ("city", "TEXT"), ("neighborhood", "TEXT"), ("address", "TEXT"),
                                   ("lat", "REAL"), ("lon", "REAL")])
        if c.execute("SELECT COUNT(*) FROM users").fetchone()[0] == 0:
            c.execute("INSERT INTO users(username,password_hash,role) VALUES(?,?,?)", ("admin", hash_pw("admin123"), "admin"))
        if c.execute("SELECT COUNT(*) FROM zones").fetchone()[0] == 0:
            c.executemany("INSERT INTO zones(name,lat,lon,radius_km,kind) VALUES(?,?,?,?,?)", _SEED_ZONES)
        if c.execute("SELECT COUNT(*) FROM places").fetchone()[0] == 0:
            c.executemany("INSERT INTO places(name,name_am,city,kind,lat,lon) VALUES(?,?,?,?,?,?)",
                          [(n, am, city, kind, la, lo) for n, am, city, kind, la, lo in _SEED_PLACES])
        if c.execute("SELECT COUNT(*) FROM stations").fetchone()[0] == 0:
            c.executemany("INSERT INTO stations(name,city,lat,lon) VALUES(?,?,?,?)", _SEED_STATIONS)
        if c.execute("SELECT COUNT(*) FROM categories").fetchone()[0] == 0:
            for cat, prods in _SEED_CATALOG.items():
                cid = c.execute("INSERT INTO categories(name) VALUES(?)", (cat,)).lastrowid
                c.executemany("INSERT INTO products(category_id,name,weight_kg,length_cm,width_cm,height_cm,requirements,"
                              "restrictions,max_wind_kmh,fragile) VALUES(?,?,?,?,?,?,?,?,?,?)", [(cid, *p) for p in prods])
        stations = [dict(r) for r in c.execute("SELECT * FROM stations")]
        by_name = {s["name"]: s for s in stations}
        if c.execute("SELECT COUNT(*) FROM drones").fetchone()[0] == 0:
            seed = [("DR-001", "SkyHauler X1", 98, 5, 150, "Piassa Hub"), ("DR-002", "SkyHauler X1", 95, 5, 150, "Adama Hub"),
                    ("DR-003", "Falcon S2", 92, 2, 100, "Bishoftu Hub"), ("DR-004", "Falcon S2", 100, 2, 100, "Bole Airport Hub"),
                    ("DR-005", "Scout M3", 94, 1, 120, "Sebeta Hub"), ("DR-006", "SkyHauler X1", 97, 5, 150, "Megenagna Hub"),
                    ("DR-007", "Falcon S2", 90, 2, 100, "Dukem Hub"), ("DR-008", "Scout M3", 96, 1, 120, "Merkato Hub")]
            for code, model, bat, cap, rng, st in seed + _SEED_EXTRA_DRONES:
                s_ = by_name[st]
                c.execute("INSERT INTO drones(code,model,battery,capacity_kg,max_range_km,lat,lon,home_station_id,home_lat,home_lon)"
                          " VALUES(?,?,?,?,?,?,?,?,?,?)", (code, model, bat, cap, rng, s_["lat"], s_["lon"], s_["id"], s_["lat"], s_["lon"]))
        else:
            # older database: give every drone a home station, and repair drones the old simulator left at a destination
            for d in [dict(r) for r in c.execute("SELECT * FROM drones WHERE home_lat IS NULL")]:
                s_ = _nearest(d["lat"], d["lon"], stations)
                c.execute("UPDATE drones SET home_station_id=?,home_lat=?,home_lon=? WHERE id=?", (s_["id"], s_["lat"], s_["lon"], d["id"]))
            c.execute("UPDATE drones SET lat=home_lat,lon=home_lon WHERE status='Available' AND NOT EXISTS"
                      " (SELECT 1 FROM assignments a WHERE a.drone_id=drones.id AND a.status='Active')")
            for code, model, bat, cap, rng, st in _SEED_EXTRA_DRONES:
                if not c.execute("SELECT 1 FROM drones WHERE code=?", (code,)).fetchone():
                    s_ = by_name[st]
                    c.execute("INSERT INTO drones(code,model,battery,capacity_kg,max_range_km,lat,lon,home_station_id,home_lat,home_lon)"
                              " VALUES(?,?,?,?,?,?,?,?,?,?)", (code, model, bat, cap, rng, s_["lat"], s_["lon"], s_["id"], s_["lat"], s_["lon"]))
    reload_geo()
