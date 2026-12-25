"""AI-Based Drone Management System - Streamlit app.  Run: streamlit run app.py"""
import json
import os
import time

import pandas as pd
import streamlit as st

from ai.agent import HELP, respond
from ai import controller
from ai.engine import BASE_RESERVE, explain_ranking, get_weather, rank_drones, weather_state
from database.db import NO_FLY, PLACES, df, get_setting, hash_pw, init_db, rows, set_setting
from modules import drones as dr
from modules import missions as ms
from simulation.sim import advance
from maps import STATUS_COLOR, TILES, fleet_map  # noqa: F401
from modules import orders
from ui import feature_cards, hero, inject_css, landing_hero
import customer_portal
import admin_pages
from modules import customers, locations

st.set_page_config(page_title="AI Drone Management", page_icon="🚁", layout="wide")
init_db()
inject_css()


# ---------------------------------------------------------------- landing / login
def landing():
    landing_hero()
    feature_cards([("💬", "Tell the AI", "Say what to deliver and where - in English or አማርኛ."),
                   ("🧠", "AI controller dispatches", "The best drone is chosen and routed around no-fly zones."),
                   ("📍", "Track it live", "Watch your drone on the map and receive with a secure code.")])
    st.write("")
    t1, t2 = st.tabs(["🛍️ Customer / ደንበኛ", "🛠️ Operator"])
    with t1:
        with st.form("cust"):
            c = st.columns(2)
            name = c[0].text_input("Your name / ስምዎ")
            phone = c[1].text_input("Phone / ስልክ ቁጥር", placeholder="09...")
            st.caption("Delivery address (new customers) / የመላኪያ አድራሻ")
            a = st.columns(3)
            house = a[0].text_input("House number / የቤት ቁጥር", placeholder="House 125")
            area = a[1].selectbox("City - area / ከተማ", locations.list_places(), format_func=lambda p: f"{p['city']} - {p['name']}")
            addr = a[2].text_input("Specific address / ዝርዝር አድራሻ", placeholder="Near ...")
            if st.form_submit_button("Start / ጀምር", type="primary"):
                known = rows("SELECT id FROM customers WHERE phone=?", (phone.strip(),))
                if not (name.strip() and phone.strip()):
                    st.error("Enter name and phone / ስም እና ስልክ ያስገቡ")
                elif not known and not house.strip():
                    st.error("Enter your house number / የቤት ቁጥር ያስገቡ")
                else:
                    cust = orders.get_or_create_customer(name, phone)
                    if not known:
                        customers.save_address(cust["id"], house, area["city"], area["name"], addr)
                    st.session_state.customer = customers.get(cust["id"])
                    st.rerun()
    with t2:
        with st.form("login"):
            u = st.text_input("Username")
            p = st.text_input("Password", type="password")
            st.caption("Demo operator account: admin / admin123")
            if st.form_submit_button("Sign in"):
                if rows("SELECT * FROM users WHERE username=? AND password_hash=?", (u, hash_pw(p))):
                    st.session_state.user = u
                    st.rerun()
                else:
                    st.error("Invalid credentials")


if "customer" in st.session_state:
    customer_portal.render(st.session_state.customer)
    st.stop()
if "user" not in st.session_state:
    landing()
    st.stop()


# ---------------------------------------------------------------- pages
def page_dashboard():
    hero("📊 Dashboard")
    d = dr.list_drones()
    m = ms.list_missions()
    c = st.columns(4)
    c[0].metric("Total Drones", len(d))
    c[1].metric("Available Drones", int((d.status == "Available").sum()))
    c[2].metric("Active Missions", int((m.status == "In Progress").sum()) if len(m) else 0)
    c[3].metric("Completed Missions", int((m.status == "Completed").sum()) if len(m) else 0)
    biz = rows("SELECT COUNT(CASE WHEN customer_id IS NOT NULL THEN 1 END) n, "
               "COALESCE(SUM(CASE WHEN status='Completed' THEN price END),0) rev, "
               "COUNT(DISTINCT customer_id) cust FROM missions")[0]
    c2 = st.columns(3)
    c2[0].metric("Customer orders", biz["n"])
    c2[1].metric("Customers", biz["cust"])
    c2[2].metric("Revenue (ETB)", f"{biz['rev']:.0f}")
    st.divider()
    left, right = st.columns([3, 2])
    with left:
        st.subheader("Fleet map")
        fleet_map(d)
    with right:
        st.subheader("Battery levels")
        st.bar_chart(d.set_index("code")["battery"])
        low = d[d.battery < 30]
        for _, r in low.iterrows():
            st.warning(f"{r.code} battery low ({r.battery:.0f}%) - needs charging")
    st.subheader("Fleet overview")
    st.dataframe(d[["code", "model", "battery", "status", "capacity_kg", "max_range_km", "flights"]],
                 width="stretch", hide_index=True)


def page_drones():
    hero("🛩️ Drone Management")
    t1, t2, t3, t4 = st.tabs(["Fleet", "Register", "Edit", "Delete"])
    d = dr.list_drones()
    with t1:
        st.dataframe(d, width="stretch", hide_index=True)
    with t2:
        with st.form("add"):
            c = st.columns(3)
            code = c[0].text_input("Drone code", f"DR-{len(d) + 1:03d}")
            model = c[1].text_input("Model", "Falcon S2")
            place = c[2].selectbox("Base location", list(PLACES))
            c = st.columns(3)
            bat = c[0].slider("Battery %", 0, 100, 100)
            cap = c[1].number_input("Capacity (kg)", 0.5, 20.0, 2.0)
            rng = c[2].number_input("Max range (km)", 5.0, 300.0, 80.0)
            if st.form_submit_button("Register drone"):
                try:
                    dr.add_drone(code.strip(), model, bat, cap, rng, *PLACES[place])
                    st.success(f"{code} registered")
                    st.rerun()
                except Exception as e:
                    st.error(f"Could not register (duplicate code?): {e}")
    with t3:
        if len(d):
            sel = st.selectbox("Drone", d.code, key="edit_sel")
            r = d[d.code == sel].iloc[0]
            with st.form("edit"):
                c = st.columns(3)
                model = c[0].text_input("Model", r.model)
                bat = c[1].slider("Battery %", 0, 100, int(r.battery))
                status = c[2].selectbox("Status", ["Available", "On Mission", "Maintenance"],
                                        ["Available", "On Mission", "Maintenance"].index(r.status))
                cap = c[0].number_input("Capacity (kg)", 0.5, 20.0, float(r.capacity_kg))
                rng = c[1].number_input("Max range (km)", 5.0, 200.0, float(r.max_range_km))
                if st.form_submit_button("Save changes"):
                    dr.update_drone(int(r.id), model, bat, cap, rng, status)
                    st.success("Updated")
                    st.rerun()
    with t4:
        if len(d):
            sel = st.selectbox("Drone to delete", d.code, key="del_sel")
            if st.button("Delete drone", type="primary"):
                dr.delete_drone(int(d[d.code == sel].iloc[0].id))
                st.rerun()


def page_missions():
    hero("📦 Mission Management")
    t1, t2 = st.tabs(["Create mission", "All missions"])
    with t1:
        with st.form("mission"):
            c = st.columns(3)
            title = c[0].text_input("Title", "Medical supplies delivery")
            mtype = c[1].selectbox("Type", ["Delivery", "Surveillance"])
            prio = c[2].selectbox("Priority", ["Low", "Normal", "High", "Critical"], 1)
            c = st.columns(3)
            pu = c[0].selectbox("Pickup / start area", list(PLACES), 0)
            de = c[1].selectbox("Destination", list(PLACES), 3)
            pay = c[2].number_input("Payload (kg)", 0.0, 20.0, 1.0)
            if st.form_submit_button("Create mission"):
                if pu == de:
                    st.error("Pickup and destination must differ")
                else:
                    ms.create_mission(title, mtype, (pu, *PLACES[pu]), (de, *PLACES[de]), pay, prio)
                    st.success("Mission created - go to AI Decision Engine to assign a drone")
    with t2:
        m = ms.list_missions()
        st.dataframe(m, width="stretch", hide_index=True)
        if len(m):
            c = st.columns(2)
            mid = c[0].selectbox("Mission id", m.id)
            if c[1].button("Cancel mission"):
                ms.cancel_mission(int(mid))
                st.rerun()
            if c[1].button("Delete mission"):
                ms.delete_mission(int(mid))
                st.rerun()


def page_ai():
    hero("🧠 AI Decision Engine")
    pend = ms.list_missions("Pending")
    if pend.empty:
        st.info("No pending missions. Create one in Mission Management.")
        return
    mid = st.selectbox("Pending mission", pend.id,
                       format_func=lambda i: f"#{i} - {pend[pend.id == i].iloc[0].title}")
    mission = pend[pend.id == mid].iloc[0].to_dict()
    wind = st.slider("Wind speed (km/h)", 0, 50, int(get_weather()["wind_kmh"]))
    ranking = rank_drones(rows("SELECT * FROM drones"), mission, wind)
    ws = weather_state(wind, get_weather()["rain"])
    st.caption(f"Eligibility rules: Available, payload fits, round trip within usable range (reduced for load and weather), "
               f"battery after delivery AND return above the reserve ({BASE_RESERVE:.0f}% + weather + forecast error). "
               f"Weather level: **{ws['level']}** ({ws['text']}). Battery use predicted by a Gradient Boosting model.")
    table = pd.DataFrame([{k: v for k, v in r.items() if k not in ("drone", "route", "ret_route", "reasons", "components", "weights",
                                                                    "use_out", "use_ret")} for r in ranking])
    st.dataframe(table.rename(columns={"to_pickup_km": "To pickup (km)", "total_km": "Total (km)",
                                       "est_use": "Predicted battery use %", "battery_after": "Battery after %", "detour_km": "No-fly detour (km)",
                                       "eta_min": "ETA (min)"}),
                 width="stretch", hide_index=True)
    eligible = [r for r in ranking if r["eligible"]]
    if not eligible:
        st.error("No drone can safely perform this mission.")
        return
    best = eligible[0]
    st.success(f"Recommended: **{best['code']}** (score {best['score']}, ETA {best['eta_min']} min)")
    ex = explain_ranking(ranking, mission, wind)
    with st.expander("Why this drone? Why not the others?", expanded=True):
        st.write(ex["summary"])
        st.dataframe(pd.DataFrame([{"component": k, "weight": best["weights"][k], "score 0-1": best["components"][k]}
                                   for k in best["components"]]), hide_index=True, width="stretch")
        for o in ex["others"]:
            st.markdown(f"**{o['code']}** - {o['verdict']}: " + "; ".join(o["why"]))
    choice = st.selectbox("Assign to", [r["code"] for r in eligible])
    if st.button("Assign drone", type="primary"):
        r = next(x for x in eligible if x["code"] == choice)
        controller.assign_with_reason(mission, eligible, choice)
        st.success(f"{choice} assigned. Open Live Tracking to watch the flight.")
        st.rerun()


def page_tracking():
    hero("📡 Live Tracking (simulation)")
    act = ms.active_assignments()
    if act.empty:
        st.info("No active missions. Assign a drone first.")
        fleet_map(dr.list_drones())
        return
    c = st.columns(3)
    step = c[0].slider("Step size (% of route)", 5, 50, 10)
    if c[1].button("▶ Advance one step"):
        for aid in act.id:
            advance(int(aid), step)
        st.rerun()
    run = c[2].button("⏩ Run to completion")
    box = st.empty()
    if run:
        bar = st.progress(0)
        for _ in range(2 * int(100 / step) + 8):      # outbound + holds + return
            for aid in act.id:
                advance(int(aid), step)
            cur = ms.active_assignments()
            bar.progress(min(100, int(cur.progress.min())) if len(cur) else 100)
            time.sleep(0.4)
            if cur.empty:
                break
        st.rerun()
    for _, a in act.iterrows():
        st.write(f"**{a.drone_code}** - {a.title} | battery {a.battery:.0f}%")
        st.progress(int(a.progress))
    fleet_map(dr.list_drones(), act)


def page_reports():
    hero("📑 Reports")
    hist = df("""SELECT a.id, m.title, m.type, m.priority, d.code AS drone, a.total_km, a.est_battery_use,
                 a.score, a.status, a.assigned_at, a.completed_at
                 FROM assignments a JOIN missions m ON m.id=a.mission_id JOIN drones d ON d.id=a.drone_id
                 ORDER BY a.id DESC""")
    st.subheader("Mission history")
    st.dataframe(hist, width="stretch", hide_index=True)
    if len(hist):
        st.download_button("Download CSV", hist.to_csv(index=False), "mission_history.csv", "text/csv")
        done = hist[hist.status == "Completed"]
        if len(done):
            st.subheader("Drone performance")
            perf = done.groupby("drone").agg(missions=("id", "count"), total_km=("total_km", "sum"),
                                             avg_battery_use=("est_battery_use", "mean")).round(1)
            st.dataframe(perf, width="stretch")
            st.bar_chart(perf["missions"])




def page_analytics():
    """Integrated, read-only analytics inside the main SkyDeliver operator app."""
    from modules.analytics import (
        drone_utilization, fleet_summary, forecast_deliveries,
        operational_efficiency, revenue_cost_summary,
    )

    hero("📈 SkyDeliver Analytics", "Fleet utilization, delivery performance, financial estimates and demand forecasting")
    days = st.selectbox("Analysis period", [7, 14, 30, 60, 90], index=2,
                        format_func=lambda value: f"Last {value} days", key="analytics_period")
    try:
        fleet = fleet_summary()
        efficiency = operational_efficiency(days)
        utilization = drone_utilization(days)
    except Exception as exc:
        st.error("Analytics could not read the existing SkyDeliver database.")
        st.exception(exc)
        return

    st.subheader("Fleet overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total drones", fleet["total_drones"])
    c2.metric("Completed deliveries", efficiency["completed_deliveries"])
    c3.metric("Active flights", efficiency["active_flights"])
    c4.metric("Unsuccessful flights", efficiency["unsuccessful_flights"])
    if fleet["drone_status"]:
        st.caption("Drone status breakdown")
        st.json(fleet["drone_status"])

    st.divider()
    st.subheader(f"Operational efficiency — last {days} days")
    a, b, c, d = st.columns(4)
    a.metric("Flight success rate", f"{efficiency['success_rate_pct']}%" if efficiency["success_rate_pct"] is not None else "Not available")
    b.metric("Average simulated flight time", f"{efficiency['average_simulated_minutes']} min" if efficiency["average_simulated_minutes"] is not None else "Not available")
    c.metric("Planned round-trip distance", f"{efficiency['planned_round_trip_km']} km")
    d.metric("Route replans", efficiency["replans"])
    st.caption("Flight duration uses SkyDeliver's accelerated simulation clock, not real-world flight telemetry.")

    st.divider()
    st.subheader("Drone utilization / workload")
    st.caption("Workload is measured using assigned flights, simulated flight minutes and planned distance. A utilization percentage is not shown because scheduled operating hours are not stored.")
    if utilization.empty:
        st.info("No drone workload records are available for this period.")
    else:
        st.dataframe(utilization, use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("Revenue and estimated operating result")
    with st.expander("Set optional operating-cost assumptions", expanded=False):
        st.caption("Enter your own estimates. The system does not invent operating costs.")
        cost_per_km = st.number_input("Estimated operating cost per km (ETB)", min_value=0.0, value=0.0, step=1.0, key="analytics_cost_km")
        fixed_per_flight = st.number_input("Other fixed cost per assigned flight (ETB)", min_value=0.0, value=0.0, step=1.0, key="analytics_cost_flight")
        use_costs = st.checkbox("Calculate estimated cost and profit", value=False, key="analytics_use_costs")
    finance = revenue_cost_summary(days,
        cost_per_km_etb=cost_per_km if use_costs else None,
        fixed_cost_per_flight_etb=fixed_per_flight if use_costs else None)
    x, y, z = st.columns(3)
    x.metric("Quoted mission value", f"{finance['quoted_revenue_etb']:,.2f} ETB")
    y.metric("Collected payments", f"{finance['collected_revenue_etb']:,.2f} ETB")
    z.metric("Cash on delivery due", f"{finance['cod_due_etb']:,.2f} ETB")
    if use_costs:
        st.metric("Estimated operating cost", f"{finance['estimated_operating_cost_etb']:,.2f} ETB")
        st.metric("Estimated profit on collected revenue", f"{finance['estimated_profit_on_collected_revenue_etb']:,.2f} ETB")
        st.caption("Estimate only. Costs use the assumptions you entered; COD is not counted as collected revenue.")
    else:
        st.info("Profit is not calculated until you enter operating-cost assumptions.")

    st.divider()
    st.subheader("Future delivery forecast")
    horizon = st.slider("Forecast horizon (days)", min_value=1, max_value=30, value=7, key="analytics_horizon")
    forecast = forecast_deliveries(horizon, max(days, 30))
    if not forecast["available"]:
        st.warning(forecast["reason"])
    else:
        st.caption(f"Method: {forecast['model']}. Based on {forecast['history_days']} days with recorded completed deliveries.")
        st.metric("Average deliveries per day in history", forecast["average_daily_deliveries"])
        st.dataframe(forecast["forecast"], use_container_width=True, hide_index=True)
        st.caption(forecast["confidence_note"])
    st.caption("Analytics are read-only. Forecasts and cost calculations are estimates, not guarantees.")


def page_controller():
    hero("🧭 AI Controller", "Autonomous control: optimal dispatch, weather rules, no-fly routing, in-flight safety, predictive maintenance")
    w = get_weather()
    c = st.columns([3, 1, 1])
    wind = c[0].slider("Wind speed (km/h)", 0, 50, int(w["wind_kmh"]), key="ctl_wind")
    rain = c[1].checkbox("Rain", w["rain"], key="ctl_rain")
    if wind != w["wind_kmh"] or rain != w["rain"]:
        set_setting("wind_kmh", wind)
        set_setting("rain", "1" if rain else "0")
        st.rerun()
    c[2].metric("Flight status", "GROUNDED" if w["grounded"] else "GO")
    st.caption("Rules: wind > 35 km/h, or rain with wind > 25 km/h, grounds the fleet. Rain adds 20% battery use. "
               "Random gusts may drain extra battery - the controller then aborts and re-plans.")
    b = st.columns(4)
    out = None
    if b[0].button("⚡ Optimal dispatch", width="stretch"):
        out = ("Optimal dispatch", pd.DataFrame(controller.optimal_dispatch()))
    if b[1].button("🤖 Autopilot: 1 cycle", width="stretch"):
        out = ("Autopilot events", pd.DataFrame({"event": controller.autopilot_tick()}))
    if b[2].button("⏩ Autopilot: 5 cycles", width="stretch"):
        ev = []
        for _ in range(5):
            ev += controller.autopilot_tick()
        out = ("Autopilot events", pd.DataFrame({"event": ev}))
    if b[3].button("🔋 Charge all idle", width="stretch"):
        from ai import tools as _t
        out = ("Charged", pd.DataFrame([_t.charge_drone(d["code"]) for d in rows("SELECT * FROM drones WHERE status='Available'")]))
    if out:
        st.subheader(out[0])
        st.dataframe(out[1], width="stretch", hide_index=True)
    left, right = st.columns([3, 2])
    with left:
        st.subheader("Live map")
        fleet_map(dr.list_drones(), ms.active_assignments())
    with right:
        st.subheader("Predictive maintenance")
        st.dataframe(pd.DataFrame(controller.maintenance_report()), width="stretch", hide_index=True)
        st.subheader("Controller log")
        st.dataframe(df("SELECT ts, level, message FROM events ORDER BY id DESC LIMIT 15"), width="stretch", hide_index=True)


def _show_trace(trace):
    for t in trace:
        st.markdown(f'<span class="badge">⚙ {t["tool"]}</span>', unsafe_allow_html=True)
    if trace:
        with st.expander(f"Agent actions ({len(trace)})"):
            for t in trace:
                st.code(f'{t["tool"]}({t["args"]})', language="python")
                st.json(t["result"], expanded=False)


def page_assistant():
    hero("🤖 AI Fleet Assistant", "A tool-using agent: it reads live data and acts - missions, dispatch, charging, flights")
    key = st.session_state.get("api_key") or os.getenv("ANTHROPIC_API_KEY")
    st.caption("🟢 Mode: Claude AI agent (natural language, multi-step reasoning)" if key else
               "🟡 Mode: built-in agent (command phrases). Add an Anthropic API key in the sidebar for free-form natural language.")
    hist = st.session_state.setdefault("chat", [{"role": "assistant", "content": "Hello! I'm your drone operations agent.\n\n" + HELP}])
    ctx = st.session_state.setdefault("ctx", {})
    for m in hist:
        with st.chat_message(m["role"], avatar="🤖" if m["role"] == "assistant" else "🧑"):
            st.markdown(m["content"])
            _show_trace(m.get("trace", []))
    quick = None
    quicks = ["Daily briefing", "Dispatch all pending", "Run autopilot", "Maintenance risk",
              "Complete all flights", "Battery alerts", "Weather status", "Show controller log",
              "Show pending missions", "Fleet status", "Fly", "Clear chat"]
    for row in (quicks[:4], quicks[4:8], quicks[8:]):
        for c, q in zip(st.columns(4), row):
            if c.button(q, width="stretch"):
                quick = q
    if quick == "Clear chat":
        st.session_state.pop("chat", None)
        st.session_state.pop("ctx", None)
        st.rerun()
    prompt = st.chat_input("Ask or command the drone fleet...") or quick
    if prompt:
        hist.append({"role": "user", "content": prompt})
        with st.chat_message("user", avatar="🧑"):
            st.markdown(prompt)
        with st.chat_message("assistant", avatar="🤖"):
            with st.spinner("Thinking..."):
                reply, trace, _ = respond([{"role": m["role"], "content": m["content"]} for m in hist], key, ctx)
            st.markdown(reply)
            _show_trace(trace)
        hist.append({"role": "assistant", "content": reply, "trace": trace})


PAGES = {"AI Assistant": page_assistant, "AI Controller": page_controller, "Dashboard": page_dashboard, "Drone Management": page_drones, "Mission Management": page_missions,
         "AI Decision Engine": page_ai, "Live Tracking": page_tracking, "Product Catalog": admin_pages.page_catalog,
         "Map Data & Simulation": admin_pages.page_geo, "AI Lab": admin_pages.page_ai_lab, "AI Performance": admin_pages.page_performance, "Reports": page_reports, "Analytics": page_analytics}

st.sidebar.title("🚁 SkyDeliver Ops")
st.sidebar.caption(f"Signed in as {st.session_state.user}")
choice = st.sidebar.radio("Module", list(PAGES))
st.sidebar.selectbox("Map style", list(TILES), key="map_style")
st.sidebar.text_input("Anthropic API key (optional)", type="password", key="api_key",
                      help="Enables the full Claude agent. Without it the built-in agent is used.")
if st.sidebar.button("Sign out"):
    del st.session_state["user"]
    st.rerun()
PAGES[choice]()
