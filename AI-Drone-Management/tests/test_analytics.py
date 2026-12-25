import sqlite3

import pandas as pd

from database import db
from modules import analytics


def _make_test_db(tmp_path, monkeypatch):
    path = tmp_path / "analytics_test.db"
    monkeypatch.setattr(db, "DB_PATH", str(path))
    with sqlite3.connect(path) as con:
        con.executescript("""
        CREATE TABLE drones(id INTEGER PRIMARY KEY, code TEXT, model TEXT, status TEXT);
        CREATE TABLE missions(id INTEGER PRIMARY KEY, price REAL, created_at TEXT);
        CREATE TABLE payments(id INTEGER PRIMARY KEY, mission_id INTEGER, amount REAL, status TEXT);
        CREATE TABLE assignments(
            id INTEGER PRIMARY KEY, mission_id INTEGER, drone_id INTEGER, status TEXT,
            assigned_at TEXT, completed_at TEXT, sim_start REAL, sim_end REAL,
            total_km REAL, ret_km REAL, replans INTEGER, anomaly INTEGER
        );
        INSERT INTO drones VALUES(1,'DR-001','Test Model','Available');
        INSERT INTO drones VALUES(2,'DR-002','Test Model','Maintenance');
        INSERT INTO missions VALUES(1,500,'2099-01-01 10:00:00');
        INSERT INTO payments VALUES(1,1,500,'Paid');
        INSERT INTO assignments VALUES(1,1,1,'Completed','2099-01-01 10:00:00','2099-01-01 10:10:00',0,600,5,5,1,0);
        """)
    return path


def test_fleet_summary(tmp_path, monkeypatch):
    _make_test_db(tmp_path, monkeypatch)
    result = analytics.fleet_summary()
    assert result["total_drones"] == 2
    assert result["drone_status"] == {"Available": 1, "Maintenance": 1}


def test_efficiency_metrics(tmp_path, monkeypatch):
    _make_test_db(tmp_path, monkeypatch)
    result = analytics.operational_efficiency(30)
    assert result["completed_deliveries"] == 1
    assert result["success_rate_pct"] == 100.0
    assert result["planned_round_trip_km"] == 10.0
    assert result["average_simulated_minutes"] == 10.0


def test_finance_requires_explicit_costs(tmp_path, monkeypatch):
    _make_test_db(tmp_path, monkeypatch)
    result = analytics.revenue_cost_summary(30)
    assert result["collected_revenue_etb"] == 500.0
    assert result["estimated_profit_on_collected_revenue_etb"] is None
    estimated = analytics.revenue_cost_summary(30, 2, 10)
    assert estimated["estimated_operating_cost_etb"] == 30.0
    assert estimated["estimated_profit_on_collected_revenue_etb"] == 470.0


def test_drone_utilization_rows(tmp_path, monkeypatch):
    _make_test_db(tmp_path, monkeypatch)
    result = analytics.drone_utilization(30)
    row = result.loc[result["drone_code"] == "DR-001"].iloc[0]
    assert int(row["assigned_flights"]) == 1
    assert float(row["simulated_flight_minutes"]) == 10.0


def test_forecast_requires_history(tmp_path, monkeypatch):
    _make_test_db(tmp_path, monkeypatch)
    result = analytics.forecast_deliveries(7, 30)
    assert result["available"] is False
