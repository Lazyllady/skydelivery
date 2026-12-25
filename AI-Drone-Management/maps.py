"""Map helpers: interactive Folium map (several tile styles) and a tile-free offline map."""
import json

import altair as alt
import folium
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from database.db import NO_FLY

STATUS_COLOR = {"Available": "green", "On Mission": "blue", "Maintenance": "orange"}

TILES = {"Street (OpenStreetMap)": "OpenStreetMap", "Dark (CartoDB)": "CartoDB dark_matter",
         "Satellite (Esri)": "Esri", "Offline (no internet needed)": None}


def _route(a):
    rj = a.get("route_json")
    if isinstance(rj, str) and rj:
        return [tuple(p) for p in json.loads(rj)]
    return [(a.start_lat, a.start_lon), (a.pickup_lat, a.pickup_lon), (a.dest_lat, a.dest_lon)]


def _circle(lat, lon, r_km, n=60):
    import math
    return [(lat + r_km / 111.0 * math.sin(2 * math.pi * i / n),
             lon + r_km / (111.32 * 0.9877) * math.cos(2 * math.pi * i / n)) for i in range(n + 1)]


def _offline_map(drones_df, assignments, height):
    """Tile-free map drawn with Altair: always works, even with blocked internet."""
    X = alt.X("lon:Q", title="Longitude", scale=alt.Scale(zero=False))
    Y = alt.Y("lat:Q", title="Latitude", scale=alt.Scale(zero=False))
    layers = []
    zr = pd.DataFrame([{"zone": n, "i": i, "lat": la, "lon": lo} for n, zl, zo, r in NO_FLY
                       for i, (la, lo) in enumerate(_circle(zl, zo, r))])
    layers.append(alt.Chart(zr).mark_line(color="#ef4444", strokeWidth=2).encode(x=X, y=Y, detail="zone:N", order="i:Q"))
    if assignments is not None and len(assignments):
        rt = pd.DataFrame([{"route": int(a.id), "o": o, "lat": la, "lon": lo}
                           for _, a in assignments.iterrows() for o, (la, lo) in enumerate(_route(a))])
        layers.append(alt.Chart(rt).mark_line(color="#fbbf24", strokeDash=[6, 4], strokeWidth=3).encode(
            x=X, y=Y, detail="route:N", order="o:Q"))
        ends = pd.DataFrame([{"lat": a.dest_lat, "lon": a.dest_lon} for _, a in assignments.iterrows()])
        layers.append(alt.Chart(ends).mark_point(shape="diamond", size=180, color="#f87171", filled=True).encode(x=X, y=Y))
    color = alt.Color("status:N", scale=alt.Scale(domain=list(STATUS_COLOR), range=["#22c55e", "#38bdf8", "#f59e0b"]))
    base = alt.Chart(drones_df).encode(x=X, y=Y)
    layers.append(base.mark_circle(size=320, opacity=0.9).encode(
        color=color, tooltip=["code", "status", alt.Tooltip("battery:Q", format=".0f"), "model"]))
    layers.append(base.mark_text(dy=-16, color="#e6edf7", fontWeight="bold").encode(text="code:N"))
    st.altair_chart(alt.layer(*layers).properties(height=height).interactive(), width="stretch")
    st.caption("Red circles = no-fly zones, dashed yellow = planned routes (detours around zones).")


def fleet_map(drones_df, assignments=None, height=450):
    style = st.session_state.get("map_style", "Street (OpenStreetMap)")
    if TILES[style] is None:
        return _offline_map(drones_df, assignments, height)
    try:
        if style.startswith("Satellite"):
            m = folium.Map(location=[8.9, 38.9], zoom_start=9, tiles=None)
            folium.TileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
                             attr="Esri", name="Satellite").add_to(m)
        else:
            m = folium.Map(location=[8.9, 38.9], zoom_start=9, tiles=TILES[style])
        for n, zl, zo, r in NO_FLY:
            folium.Circle([zl, zo], radius=r * 1000, color="red", fill=True, fill_opacity=0.25, tooltip=n).add_to(m)
        for _, d in drones_df.iterrows():
            folium.Marker([d.lat, d.lon], tooltip=f"{d.code} | {d.status} | {d.battery:.0f}%",
                          icon=folium.Icon(color=STATUS_COLOR.get(d.status, "gray"), icon="plane", prefix="fa")).add_to(m)
        if assignments is not None:
            for _, a in assignments.iterrows():
                folium.PolyLine(_route(a), color="orange", weight=3, dash_array="6").add_to(m)
                folium.CircleMarker([a.pickup_lat, a.pickup_lon], radius=6, color="orange", fill=True, tooltip="Pickup").add_to(m)
                folium.CircleMarker([a.dest_lat, a.dest_lon], radius=6, color="red", fill=True, tooltip="Destination").add_to(m)
        html = m.get_root().render()
        if hasattr(st, "iframe"):          # newer Streamlit
            st.iframe(html, height=height)
        else:                              # older Streamlit
            components.html(html, height=height)
        st.caption("Red circles = no-fly zones. Map blank? Your network may block map tiles - pick **Offline** in the sidebar.")
    except Exception as e:
        st.warning(f"Interactive map failed ({type(e).__name__}); showing offline map.")
        _offline_map(drones_df, assignments, height)




# ---------------------------------------------------------------- live tracking map (customer)
_TILE_URL = {"Satellite (Esri)": "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"}


def _show_html(html, height):
    if hasattr(st, "iframe"):          # newer Streamlit
        st.iframe(html, height=height)
    else:
        components.html(html, height=height)


def build_tracking_map(data, style="Street (OpenStreetMap)", prev=None, labels=None):
    """Folium map for one order: warehouse, destination, completed / remaining / return routes, hazards and the drone.
    `prev` (lat, lon) is where the drone was drawn last time - the marker glides from there to its new position."""
    L = {"home": "Warehouse (home station)", "dest": "Delivery location", "drone": "Drone (simulated GPS)"}
    L.update(labels or {})
    pts = [p for k in ("completed_out", "remaining_out", "completed_ret", "remaining_ret", "planned_ret") for p in data[k]]
    pts += [data["dest"]] + ([data["home"]] if data["home"] else []) + ([data["drone"]] if data["drone"] else [])
    centre = [sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)]
    tiles = None if style.startswith("Satellite") else TILES.get(style) or "OpenStreetMap"
    m = folium.Map(location=centre, zoom_start=12, tiles=tiles)
    if style.startswith("Satellite"):
        folium.TileLayer(_TILE_URL[style], attr="Esri", name="Satellite").add_to(m)
    for z in data["zones"]:
        col = "red" if z["kind"] == "no_fly" else "#b45309"
        folium.Circle([z["lat"], z["lon"]], radius=z["r"] * 1000, color=col, fill=True, fill_opacity=0.25,
                      tooltip=f"{z['name']} ({'restricted zone' if z['kind'] == 'no_fly' else 'obstacle'})").add_to(m)
    for key, color, dash, tip in (("planned_ret", "#9ca3af", "6", "Planned return route"),
                                  ("remaining_out", "#2563eb", None, "Remaining route"),
                                  ("completed_out", "#16a34a", None, "Completed route"),
                                  ("remaining_ret", "#f59e0b", "6", "Return route (remaining)"),
                                  ("completed_ret", "#84cc16", None, "Return route (completed)")):
        if len(data[key]) > 1:
            folium.PolyLine(data[key], color=color, weight=4, opacity=0.9, dash_array=dash, tooltip=tip).add_to(m)
    if data["home"]:
        folium.Marker(data["home"], tooltip=L["home"], icon=folium.Icon(color="green", icon="home", prefix="fa")).add_to(m)
    folium.Marker(data["dest"], tooltip=f"{L['dest']}: {data['dest_name']}", icon=folium.Icon(color="red", icon="flag", prefix="fa")).add_to(m)
    if data["drone"]:
        cur = data["drone"]
        start = prev if prev and abs(prev[0] - cur[0]) + abs(prev[1] - cur[1]) < 0.5 else cur
        icon = folium.DivIcon(html='<div style="font-size:26px;line-height:26px;margin:-13px 0 0 -13px;filter:drop-shadow(0 0 3px #000)">🚁</div>')
        mk = folium.Marker(start, tooltip=L["drone"], icon=icon, z_index_offset=1000).add_to(m)
        js = ("<script>window.addEventListener('load',function(){var mk=%s,a=[%f,%f],b=[%f,%f],t0=null,dur=1800;"
              "function step(ts){if(t0===null)t0=ts;var f=Math.min(1,(ts-t0)/dur);"
              "mk.setLatLng([a[0]+(b[0]-a[0])*f,a[1]+(b[1]-a[1])*f]);if(f<1)requestAnimationFrame(step);}"
              "requestAnimationFrame(step);});</script>") % (mk.get_name(), start[0], start[1], cur[0], cur[1])
        m.get_root().html.add_child(folium.Element(js))
    m.fit_bounds([[min(p[0] for p in pts), min(p[1] for p in pts)], [max(p[0] for p in pts), max(p[1] for p in pts)]], padding=(30, 30))
    return m


def tracking_map(data, order_id, height=420, labels=None):
    """Render the live tracking map (Folium); falls back to the offline Altair map when tiles are unavailable."""
    style = st.session_state.get("map_style", "Street (OpenStreetMap)")
    key = f"prev_pos_{order_id}"
    try:
        if TILES.get(style, "x") is None:
            raise RuntimeError("offline map selected")
        m = build_tracking_map(data, style, st.session_state.get(key), labels)
        _show_html(m.get_root().render(), height)
    except Exception:
        pos = data["drone"] or data["home"] or data["dest"]
        dr = pd.DataFrame([{"code": (data["info"].get("drone") or "drone"), "status": "On Mission", "battery": (data["info"].get("flight") or {}).get("battery", 0),
                            "model": "", "lat": pos[0], "lon": pos[1]}])
        route = data["completed_out"] + data["remaining_out"] + data["remaining_ret"]
        asg = pd.DataFrame([{"id": int(order_id), "route_json": json.dumps(route or [pos, data["dest"]]),
                             "dest_lat": data["dest"][0], "dest_lon": data["dest"][1]}])
        _offline_map(dr, asg, height)
    if data["drone"]:
        st.session_state[key] = data["drone"]
