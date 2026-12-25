"""Operator pages: product catalog, places / stations / zones, and the simulation clock."""
import pandas as pd
import streamlit as st

from database.db import rows
from modules import catalog, locations
from simulation import clock
from ui import hero


def page_catalog():
    hero("🛍️ Product Catalog", "Categories, products, weight, size and handling rules")
    cats = catalog.categories()
    c1, c2 = st.columns([2, 1])
    with c1.form("addcat", clear_on_submit=True):
        name = st.text_input("New category")
        if st.form_submit_button("Add category") and name.strip():
            try:
                catalog.add_category(name)
                st.rerun()
            except Exception as e:                                   # duplicate name
                st.error(str(e))
    if cats:
        rm = c2.selectbox("Remove category", [""] + [c["name"] for c in cats])
        if rm and c2.button("Remove (hides its products)"):
            catalog.remove_category(next(c["id"] for c in cats if c["name"] == rm))
            st.rerun()
    prods = catalog.products()
    st.subheader("Products")
    if prods:
        df = pd.DataFrame(prods)[["id", "category", "name", "weight_kg", "length_cm", "width_cm", "height_cm",
                                  "requirements", "restrictions", "max_wind_kmh", "fragile"]]
        df["remove"] = False
        edited = st.data_editor(df, hide_index=True, disabled=["id", "category"], key="prod_editor", width="stretch")
        if st.button("Save product changes", type="primary"):
            for _, r in edited.iterrows():
                if r["remove"]:
                    catalog.remove_product(r["id"])
                else:
                    catalog.update_product(r["id"], name=r["name"], weight_kg=r["weight_kg"], length_cm=r["length_cm"],
                                           width_cm=r["width_cm"], height_cm=r["height_cm"], requirements=r["requirements"],
                                           restrictions=r["restrictions"], max_wind_kmh=r["max_wind_kmh"], fragile=int(bool(r["fragile"])))
            st.success("Saved")
            st.rerun()
    st.subheader("Add product")
    with st.form("addprod", clear_on_submit=True):
        a = st.columns(3)
        cat = a[0].selectbox("Category", cats, format_func=lambda c: c["name"]) if cats else None
        name = a[1].text_input("Name")
        kg = a[2].number_input("Weight (kg)", 0.01, 5.0, 0.5)
        b = st.columns(4)
        L, W, H = (b[i].number_input(n, 1.0, 200.0, 20.0) for i, n in enumerate(["Length cm", "Width cm", "Height cm"]))
        wind = b[3].number_input("Max wind (km/h)", 5.0, 60.0, 35.0)
        req, res = st.text_input("Delivery requirements"), st.text_input("Handling restrictions (e.g. 'No express in rain')")
        if st.form_submit_button("Add product") and cat and name.strip():
            try:
                catalog.add_product(cat["id"], name, kg, L, W, H, req, res, wind, 0)
                st.rerun()
            except Exception as e:
                st.error(str(e))
    st.caption("Weights and sizes are simulated defaults - edit them to match your real products. Every drone shares a "
               "simulated cargo bay; items larger than the bay or heavier than a drone's capacity are refused.")


def page_geo():
    hero("🗺️ Map Data & Simulation", "Places, warehouse stations, restricted zones and the simulation clock")
    t_clock, t_places, t_st, t_zones = st.tabs(["⏱️ Simulation clock", "📍 Places", "🏭 Stations", "⛔ Zones & obstacles"])
    with t_clock:
        sp = clock.speed()
        new = st.select_slider("Simulation speed (x real time, 0 = paused)", [0, 1, 5, 10, 20, 60, 120, 200], value=min([0, 1, 5, 10, 20, 60, 120, 200], key=lambda x: abs(x - sp)))
        if new != sp:
            clock.set_speed(new)
            st.rerun()
        st.metric("Simulated time", clock.fmt(clock.sim_time()))
        st.caption("All positions are SIMULATED GPS produced by this program - no real drone hardware, GPS receiver or flight is "
                   "connected. The clock only advances while a page is open and refreshing.")
    with t_places:
        st.dataframe(pd.DataFrame(locations.list_places())[["name", "name_am", "city", "kind", "lat", "lon"]], hide_index=True, width="stretch")
        with st.form("addplace", clear_on_submit=True):
            c = st.columns(5)
            n, city = c[0].text_input("Name"), c[1].text_input("City")
            lat, lon = c[2].number_input("Latitude", -90.0, 90.0, 9.0, format="%.5f"), c[3].number_input("Longitude", -180.0, 180.0, 38.75, format="%.5f")
            am = c[4].text_input("Amharic name(s), comma separated")
            if st.form_submit_button("Add place") and n.strip() and city.strip():
                try:
                    locations.add_place(n, city, lat, lon, am)
                    st.rerun()
                except Exception as e:
                    st.error(str(e))
        pl = locations.list_places()
        rm = st.selectbox("Remove place", [""] + [p["name"] for p in pl])
        if rm and st.button("Remove place"):
            locations.remove_place(next(p["id"] for p in pl if p["name"] == rm))
            st.rerun()
    with t_st:
        st.dataframe(pd.DataFrame(locations.stations())[["name", "city", "lat", "lon"]], hide_index=True, width="stretch")
        with st.form("addstation", clear_on_submit=True):
            c = st.columns(4)
            n, city = c[0].text_input("Station name"), c[1].text_input("City")
            lat, lon = c[2].number_input("Lat", -90.0, 90.0, 9.0, format="%.5f"), c[3].number_input("Lon", -180.0, 180.0, 38.75, format="%.5f")
            if st.form_submit_button("Add station") and n.strip():
                locations.add_station(n, city, lat, lon)
                st.rerun()
        d = rows("SELECT d.id, d.code, s.name AS home FROM drones d LEFT JOIN stations s ON s.id=d.home_station_id ORDER BY d.code")
        st.dataframe(pd.DataFrame(d)[["code", "home"]], hide_index=True, width="stretch")
        c = st.columns(3)
        dr = c[0].selectbox("Drone", d, format_func=lambda x: x["code"])
        stn = c[1].selectbox("New home station", locations.stations(), format_func=lambda x: x["name"])
        if c[2].button("Set home station"):
            locations.set_drone_home(dr["id"], stn["id"])
            st.success("Home station updated (applies from the drone's next return).")
    with t_zones:
        zs = locations.zones()
        st.dataframe(pd.DataFrame(zs)[["name", "kind", "lat", "lon", "radius_km", "expires_t"]] if zs else pd.DataFrame(), hide_index=True, width="stretch")
        st.caption("no_fly = restricted airspace (delivery points inside are refused). obstacle = buildings / blockages (routes go around them). "
                   "A temporary blockage added while drones are flying makes the AI re-plan (or abort safely).")
        with st.form("addzone", clear_on_submit=True):
            c = st.columns(6)
            n, kind = c[0].text_input("Name"), c[1].selectbox("Kind", ["obstacle", "no_fly"])
            lat, lon = c[2].number_input("Lat", -90.0, 90.0, 9.0, format="%.5f"), c[3].number_input("Lon", -180.0, 180.0, 38.75, format="%.5f")
            r, mins = c[4].number_input("Radius (km)", 0.05, 10.0, 0.5), c[5].number_input("Lasts (sim min, 0 = permanent)", 0, 600, 0)
            if st.form_submit_button("Add zone") and n.strip():
                try:
                    locations.add_zone(n, lat, lon, r, kind, mins * 60 or None)
                    st.rerun()
                except Exception as e:
                    st.error(str(e))
        rm = st.selectbox("Remove zone", [""] + [z["name"] for z in zs])
        if rm and st.button("Remove zone"):
            locations.remove_zone(next(z["id"] for z in zs if z["name"] == rm))
            st.rerun()


def page_ai_lab():
    from ai import qlearning
    from database.db import set_setting
    hero("AI Lab", "Anomaly detection, Q-learning and multi-drone coordination (simulated data)")
    st.subheader("Inject a battery fault (demo)")
    code = st.selectbox("Drone", [d["code"] for d in rows("SELECT code FROM drones ORDER BY code")])
    if st.button("Make this drone drain 3x faster"):
        set_setting(f"fault_{code}", 3)
        st.success("Fault set. It is detected while the drone is flying.")
    st.subheader("Active flights")
    st.dataframe(pd.DataFrame(rows("SELECT d.code, a.state, a.altitude_m, a.anomaly FROM assignments a "
                                   "JOIN drones d ON d.id=a.drone_id WHERE a.status='Active'")))
    st.subheader("Q-learning vs A*")
    places = {p["name"]: (p["lat"], p["lon"]) for p in rows("SELECT * FROM places")}
    a, b = st.selectbox("From", list(places)), st.selectbox("To", list(places), index=1)
    if st.button("Train agent") and a != b:
        r = qlearning.train(places[a], places[b])
        st.write(f"A*: {r['astar_km']:.2f} km | Q-learning: " +
                 (f"{r['km']:.2f} km" if r["reached"] else "did not reach the goal"))
        st.line_chart(r["success_curve"])
        st.caption("Goal reached per 100 training episodes")


def page_performance():
    from modules import evaluation as ev
    hero("AI Performance", "Measured from this database and from tests on simulated data")
    st.subheader("Operations")
    ops = ev.operations()
    for col, (k, v) in zip(st.columns(3) + st.columns(3), ops.items()):
        col.metric(k.replace("_", " "), "-" if v is None else v)
    st.subheader("Model tests")
    st.metric("Battery model mean absolute error (battery %)", f"{ev.battery_error():.2f}")
    st.table(pd.DataFrame(ev.anomaly_scores().items(), columns=["anomaly test", "% flagged"]))
    if st.button("Compare route planners (trains Q-learning)"):
        st.dataframe(pd.DataFrame(ev.route_comparison()))
