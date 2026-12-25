from modules import evaluation


def test_metrics(db):
    assert evaluation.operations()["success_pct"] is None
    assert evaluation.battery_error() < 10
    s = evaluation.anomaly_scores()
    assert s["false alarms (normal)"] < 5 and s["detected (3.0x fault)"] > 95
    assert all(r["astar_km"] >= r["straight_km"] * 0.99 for r in evaluation.route_comparison())
