"""Read-only analytics for SkyDeliver.

All figures are derived from the existing SQLite tables. This module does not
create tables, seed data, update records, or alter the existing workflows.
"""
from __future__ import annotations

from datetime import date, timedelta
from typing import Any

import numpy as np
import pandas as pd

from database.db import df


def _empty_frame(columns=()):
    return pd.DataFrame(columns=list(columns))


def _safe_query(sql: str, params=(), columns=()):
    """Return a DataFrame, using an empty frame if the DB is not initialized yet."""
    try:
        return df(sql, params)
    except Exception as exc:
        message = str(exc).lower()
        if "no such table" in message or "unable to open database file" in message:
            return _empty_frame(columns)
        raise


def _number(value, default=0.0):
    try:
        if pd.isna(value):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def fleet_summary() -> dict[str, Any]:
    """Current fleet count grouped by the status stored in drones."""
    data = _safe_query(
        "SELECT status, COUNT(*) AS total FROM drones GROUP BY status ORDER BY status",
        columns=("status", "total"),
    )
    statuses = {str(r.status): int(r.total) for r in data.itertuples(index=False)}
    return {"total_drones": int(data["total"].sum()) if not data.empty else 0,
            "drone_status": statuses}


def drone_utilization(days: int = 30) -> pd.DataFrame:
    """Per-drone workload in the selected calendar window.

    Flight duration uses the simulator's own clock and is therefore labelled
    simulated minutes, not measured real-world flight time. Utilization is
    reported as workload, not a percentage, because the project does not store
    each drone's scheduled/available operating hours.
    """
    days = max(1, int(days))
    return _safe_query(
        """SELECT d.id AS drone_id, d.code AS drone_code, d.model,
                  COUNT(a.id) AS assigned_flights,
                  SUM(CASE WHEN a.status='Completed' THEN 1 ELSE 0 END) AS completed_flights,
                  SUM(CASE WHEN a.status IN ('Failed','Aborted') THEN 1 ELSE 0 END) AS unsuccessful_flights,
                  ROUND(SUM(CASE WHEN a.sim_start IS NOT NULL AND a.sim_end IS NOT NULL
                       THEN MAX(0, a.sim_end-a.sim_start)/60.0 ELSE 0 END), 2) AS simulated_flight_minutes,
                  ROUND(SUM(COALESCE(a.total_km,0)+COALESCE(a.ret_km,0)), 2) AS planned_round_trip_km
           FROM drones d
           LEFT JOIN assignments a ON a.drone_id=d.id
                AND date(a.assigned_at) >= date('now', ?)
           GROUP BY d.id, d.code, d.model
           ORDER BY assigned_flights DESC, d.code""",
        (f"-{days-1} days",),
        columns=("drone_id", "drone_code", "model", "assigned_flights", "completed_flights",
                 "unsuccessful_flights", "simulated_flight_minutes", "planned_round_trip_km"),
    )


def operational_efficiency(days: int = 30) -> dict[str, Any]:
    """Delivery completion, success, distance and duration metrics."""
    days = max(1, int(days))
    data = _safe_query(
        """SELECT status, sim_start, sim_end, total_km, ret_km, replans, anomaly
           FROM assignments WHERE date(assigned_at) >= date('now', ?)""",
        (f"-{days-1} days",),
        columns=("status", "sim_start", "sim_end", "total_km", "ret_km", "replans", "anomaly"),
    )
    if data.empty:
        return {"assignments": 0, "completed_deliveries": 0, "unsuccessful_flights": 0,
                "active_flights": 0, "success_rate_pct": None, "average_simulated_minutes": None,
                "planned_round_trip_km": 0.0, "replans": 0, "anomalies": 0}
    status = data["status"].fillna("").astype(str)
    completed = int((status == "Completed").sum())
    unsuccessful = int(status.isin(["Failed", "Aborted"]).sum())
    ended = completed + unsuccessful
    duration = (pd.to_numeric(data["sim_end"], errors="coerce") -
                pd.to_numeric(data["sim_start"], errors="coerce")) / 60.0
    duration = duration[(status == "Completed") & duration.notna() & (duration >= 0)]
    km = (pd.to_numeric(data["total_km"], errors="coerce").fillna(0) +
          pd.to_numeric(data["ret_km"], errors="coerce").fillna(0)).sum()
    return {"assignments": int(len(data)), "completed_deliveries": completed,
            "unsuccessful_flights": unsuccessful,
            "active_flights": int((status == "Active").sum()),
            "success_rate_pct": round(100 * completed / ended, 1) if ended else None,
            "average_simulated_minutes": round(float(duration.mean()), 2) if not duration.empty else None,
            "planned_round_trip_km": round(float(km), 2),
            "replans": int(pd.to_numeric(data.get("replans", 0), errors="coerce").fillna(0).sum()),
            "anomalies": int(pd.to_numeric(data.get("anomaly", 0), errors="coerce").fillna(0).sum())}


def daily_deliveries(days: int = 30) -> pd.DataFrame:
    """Daily completed delivery counts based on recorded completed_at timestamps."""
    days = max(1, int(days))
    data = _safe_query(
        """SELECT date(completed_at) AS day, COUNT(*) AS deliveries
           FROM assignments
           WHERE status='Completed' AND completed_at IS NOT NULL
             AND date(completed_at) >= date('now', ?)
           GROUP BY date(completed_at) ORDER BY day""",
        (f"-{days-1} days",), columns=("day", "deliveries"),
    )
    if data.empty:
        return data
    data["day"] = pd.to_datetime(data["day"], errors="coerce")
    return data.dropna(subset=["day"])


def revenue_cost_summary(days: int = 30, cost_per_km_etb: float | None = None,
                         fixed_cost_per_flight_etb: float | None = None) -> dict[str, Any]:
    """Revenue and optional cost estimate using cost assumptions supplied by the operator.

    Paid payments count as collected. COD is reported separately as due/expected.
    Costs are not guessed: if no cost assumptions are supplied, profit is None.
    """
    days = max(1, int(days))
    missions = _safe_query(
        """SELECT m.id, COALESCE(m.price,0) AS quoted_price,
                  COALESCE(paid.paid_amount,0) AS paid_amount,
                  COALESCE(paid.cod_due,0) AS cod_due,
                  COALESCE(a.round_trip_km,0) AS round_trip_km,
                  COALESCE(a.assigned_flights,0) AS has_assignment
           FROM missions m
           LEFT JOIN (
               SELECT mission_id,
                      SUM(CASE WHEN lower(COALESCE(status,''))='paid' THEN COALESCE(amount,0) ELSE 0 END) AS paid_amount,
                      MAX(CASE WHEN upper(COALESCE(status,''))='COD' THEN COALESCE(amount,0) ELSE 0 END) AS cod_due
               FROM payments GROUP BY mission_id
           ) paid ON paid.mission_id=m.id
           LEFT JOIN (
               SELECT mission_id, COUNT(*) AS assigned_flights,
                      SUM(COALESCE(total_km,0)+COALESCE(ret_km,0)) AS round_trip_km
               FROM assignments GROUP BY mission_id
           ) a ON a.mission_id=m.id
           WHERE date(m.created_at) >= date('now', ?)""",
        (f"-{days-1} days",),
        columns=("id", "quoted_price", "paid_amount", "cod_due", "round_trip_km", "has_assignment"),
    )
    quoted = float(pd.to_numeric(missions.get("quoted_price", pd.Series(dtype=float)), errors="coerce").fillna(0).sum())
    paid = float(pd.to_numeric(missions.get("paid_amount", pd.Series(dtype=float)), errors="coerce").fillna(0).sum())
    cod = float(pd.to_numeric(missions.get("cod_due", pd.Series(dtype=float)), errors="coerce").fillna(0).sum())
    km = float(pd.to_numeric(missions.get("round_trip_km", pd.Series(dtype=float)), errors="coerce").fillna(0).sum())
    flights = int(pd.to_numeric(missions.get("has_assignment", pd.Series(dtype=float)), errors="coerce").fillna(0).sum())
    assumptions_given = cost_per_km_etb is not None and fixed_cost_per_flight_etb is not None
    estimated_cost = None
    estimated_profit = None
    if assumptions_given:
        per_km = max(0.0, float(cost_per_km_etb))
        per_flight = max(0.0, float(fixed_cost_per_flight_etb))
        estimated_cost = km * per_km + flights * per_flight
        estimated_profit = paid - estimated_cost
    return {"missions": int(len(missions)), "quoted_revenue_etb": round(quoted, 2),
            "collected_revenue_etb": round(paid, 2), "cod_due_etb": round(cod, 2),
            "planned_round_trip_km": round(km, 2), "assigned_flights": flights,
            "estimated_operating_cost_etb": round(estimated_cost, 2) if estimated_cost is not None else None,
            "estimated_profit_on_collected_revenue_etb": round(estimated_profit, 2) if estimated_profit is not None else None,
            "cost_assumptions_used": assumptions_given}


def forecast_deliveries(days_ahead: int = 7, history_days: int = 30) -> dict[str, Any]:
    """Simple transparent trend forecast of daily completed deliveries.

    Requires at least 3 days of completed-delivery history. This is a baseline
    forecast, not a claim of a trained or highly accurate AI model.
    """
    horizon = max(1, min(30, int(days_ahead)))
    history = max(3, min(365, int(history_days)))
    actual = daily_deliveries(history)
    if actual.empty:
        return {"available": False, "reason": "No completed-delivery history is available yet.",
                "forecast": _empty_frame(("day", "predicted_deliveries")), "history_days": 0,
                "model": "Not enough data"}
    end = pd.Timestamp(date.today())
    start = end - pd.Timedelta(days=history - 1)
    series = actual.set_index("day")["deliveries"].astype(float).reindex(
        pd.date_range(start, end, freq="D"), fill_value=0.0)
    nonzero_days = int((series > 0).sum())
    if len(series) < 3 or nonzero_days < 3:
        return {"available": False,
                "reason": "At least 3 separate days with completed deliveries are needed for a basic forecast.",
                "forecast": _empty_frame(("day", "predicted_deliveries")),
                "history_days": nonzero_days, "model": "Not enough data"}
    x = np.arange(len(series), dtype=float)
    slope, intercept = np.polyfit(x, series.to_numpy(), 1)
    recent_average = float(series.tail(min(7, len(series))).mean())
    predicted = []
    for step in range(1, horizon + 1):
        trend_value = max(0.0, intercept + slope * (len(series) - 1 + step))
        # Blend trend with a recent 7-day baseline to reduce extreme extrapolation.
        value = max(0.0, 0.5 * trend_value + 0.5 * recent_average)
        predicted.append({"day": (end + pd.Timedelta(days=step)).date(),
                          "predicted_deliveries": round(value, 1)})
    forecast = pd.DataFrame(predicted)
    return {"available": True, "reason": None, "forecast": forecast,
            "history_days": nonzero_days,
            "average_daily_deliveries": round(float(series.mean()), 2),
            "recent_7_day_average": round(recent_average, 2),
            "model": "Linear trend blended with recent 7-day average",
            "confidence_note": "Exploratory estimate. Accuracy depends on having representative historical records."}
