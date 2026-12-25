"""Customer portal: chat with the AI (Amharic / English), quick order, live tracking, order history."""
import os

import pandas as pd
import streamlit as st

from ai import controller
from ai.customer_agent import ITEM_AM, STAGE, _released_reply, payment_received_message, respond
from ai.places import label
from database.db import PLACES
from maps import TILES, fleet_map, tracking_map
from modules import orders, payments
from ui import hero, pill, timeline

UI = {
    "en": {"chat": "💬 Order with AI", "form": "🧾 Quick order", "track": "📍 Track delivery", "orders": "📦 My orders",
           "signed": "Signed in as", "lang": "Language", "signout": "Sign out", "map": "Map style",
           "key": "Anthropic API key (optional)", "key_help": "Enables full Claude AI. Without it the built-in assistant is used.",
           "chat_t": "Order with AI", "chat_s": "Describe what to deliver and where - in English or አማርኛ",
           "type": "Type your request... / መልዕክትዎን ይጻፉ...", "form_t": "Quick order", "form_s": "Prefer a form? Fill it in and order",
           "from": "Pickup", "to": "Destination", "item": "What are you sending?", "kg": "Weight (kg)", "express": "⚡ Express (x1.5)",
           "quote": "Quote", "order_now": "Order now", "track_t": "Track delivery", "track_s": "Your drone, live on the map",
           "none": "No orders yet - place one first.", "pick": "Choose order", "live": "▶ Live simulation",
           "stage": "Status", "progress": "Progress", "eta": "ETA", "drone": "Drone", "code": "Delivery code - give it to the receiver",
           "steps": ["Order placed", "Drone assigned", "Package picked up", "Delivered"], "min": "min",
           "arrived": "🎉 Your package has arrived!", "orders_t": "My orders", "orders_s": "Your delivery history",
           "n_orders": "Orders", "n_done": "Delivered", "spent": "Spent (ETB)", "cur": "ETB", "track_btn": "📍 Track it now",
           "cancel": "Cancel order", "rate": "Rate this delivery", "queued_hint": "Waiting for a free drone - the AI controller will send one automatically.",
                      "pay_t": "Pay for your order", "pay_scan": "Scan with your {m} app to pay {amt} ETB", "pay_with": "Pay with",
           "pay_cod": "💵 Cash on delivery instead", "pay_demo": "Demo wallet (simulates the {m} app)", "pay_phone": "Wallet phone number",
           "pay_pin": "Wallet PIN (4+ digits, demo)", "pay_btn": "Confirm payment", "pay_bad": "Enter a PIN of at least 4 digits.",
           "pay_note": "Demo mode: no real money moves. In production this is replaced by the Telebirr / CBE Birr callback.",
           "paid_ok": "✅ Payment received - your drone is being dispatched.", "cod_ok": "✅ Cash on delivery set - your drone is being dispatched.",
           "no_quote": "Cannot deliver:", "ex": ["Send 2 kg of medicine from Bole to Adama", "Deliver food from Merkato to Megenagna, urgent",
                                              "Where is my order?"]},
    "am": {"chat": "💬 በAI ማዘዝ", "form": "🧾 ፈጣን ትዕዛዝ", "track": "📍 ማድረስ ተከታተል", "orders": "📦 ትዕዛዞቼ",
           "signed": "የገቡት እንደ", "lang": "ቋንቋ", "signout": "ውጣ", "map": "የካርታ ዓይነት",
           "key": "የAnthropic ቁልፍ (አማራጭ)", "key_help": "ሙሉ Claude AI ያስችላል። ያለ እሱ አብሮ የተሰራው ረዳት ይሰራል።",
           "chat_t": "በAI ማዘዝ", "chat_s": "ምን እንዲደርስ እና የት እንደሚደርስ ይንገሩኝ - በአማርኛ ወይም በእንግሊዝኛ",
           "type": "መልዕክትዎን ይጻፉ... / Type your request...", "form_t": "ፈጣን ትዕዛዝ", "form_s": "ፎርም ይመርጣሉ? ሞልተው ያዝዙ",
           "from": "መውሰጃ", "to": "መድረሻ", "item": "ምን እየላኩ ነው?", "kg": "ክብደት (ኪሎ)", "express": "⚡ አስቸኳይ (×1.5)",
           "quote": "ዋጋ", "order_now": "አሁን እዘዝ", "track_t": "ማድረስ ተከታተል", "track_s": "ድሮንዎ በካርታ ላይ በቀጥታ",
           "none": "እስካሁን ትዕዛዝ የለም - መጀመሪያ ያዝዙ።", "pick": "ትዕዛዝ ይምረጡ", "live": "▶ ቀጥታ ማስመሰል",
           "stage": "ሁኔታ", "progress": "እድገት", "eta": "የሚደርስበት", "drone": "ድሮን", "code": "የማስረከቢያ ኮድ - ለተቀባዩ ይስጡ",
           "steps": ["ትዕዛዝ ተሰጥቷል", "ድሮን ተመድቧል", "እቃ ተወስዷል", "ደርሷል"], "min": "ደቂቃ",
           "arrived": "🎉 እቃዎ ደርሷል!", "orders_t": "ትዕዛዞቼ", "orders_s": "የማድረስ ታሪክዎ",
           "n_orders": "ትዕዛዞች", "n_done": "የደረሱ", "spent": "ወጪ (ብር)", "cur": "ብር", "track_btn": "📍 አሁን ተከታተል",
           "cancel": "ትዕዛዝ ሰርዝ", "rate": "ይህን ማድረስ ደረጃ ይስጡ", "queued_hint": "ነጻ ድሮን በመጠበቅ ላይ - የAI ተቆጣጣሪው በራሱ ይልካል።",
                      "pay_t": "ለትዕዛዝዎ ይክፈሉ", "pay_scan": "{amt} ብር ለመክፈል በ{m} መተግበሪያ ይቃኙ", "pay_with": "የመክፈያ መንገድ",
           "pay_cod": "💵 ሲደርስ በጥሬ ገንዘብ", "pay_demo": "ማሳያ የኪስ ቦርሳ ({m} መተግበሪያን ያስመስላል)", "pay_phone": "የቦርሳ ስልክ ቁጥር",
           "pay_pin": "የቦርሳ ፒን (4+ አሃዝ፣ ማሳያ)", "pay_btn": "ክፍያ አረጋግጥ", "pay_bad": "ቢያንስ 4 አሃዝ ያለው ፒን ያስገቡ።",
           "pay_note": "የማሳያ ሁነታ፦ እውነተኛ ገንዘብ አይንቀሳቀስም። በእውነተኛ አገልግሎት በቴሌብር / ሲቢኢ ብር ጥሪ ይተካል።",
           "paid_ok": "✅ ክፍያ ደርሷል - ድሮንዎ እየተላከ ነው።", "cod_ok": "✅ ሲደርስ በጥሬ ገንዘብ ተመርጧል - ድሮንዎ እየተላከ ነው።",
           "no_quote": "ማድረስ አይቻልም፦", "ex": ["ከቦሌ ወደ አዳማ 2 ኪሎ መድሃኒት ላክ", "ከመርካቶ ወደ መገናኛ ምግብ ላክ፣ አስቸኳይ",
                                              "ትዕዛዜ የት ደረሰ?"]},
}
PAGES = ["chat", "form", "track", "orders"]


def _L():
    return st.session_state.get("ui_lang", "en")


def _name(p, lang):
    return label(p, lang)


def _item_label(item, lang):
    return ITEM_AM.get(item, item) if lang == "am" else item


# ------------------------------------------------------------------ pages

def payment_panel(order_id, cust, lang, u):
    """QR payment (Telebirr / CBE Birr) or cash on delivery. Returns 'paid', 'cod' or None."""
    o = orders.order_info(order_id, cust["id"])
    if o.get("stage") != "awaiting_payment":
        return None
    p = payments.get_payment(order_id) or payments.start(order_id, o["pay_method"] if o["pay_method"] in ("telebirr", "cbebirr") else "telebirr")
    method = p["method"] if p["method"] in ("telebirr", "cbebirr") else "telebirr"
    with st.container(border=True):
        st.markdown(f"**💳 {u['pay_t']} - #{order_id} - {o['price']:.0f} {u['cur']}**")
        choice = st.radio(u["pay_with"], ["telebirr", "cbebirr"], index=["telebirr", "cbebirr"].index(method), horizontal=True,
                          key=f"pm{order_id}", format_func=lambda m: payments.METHODS[m]["am" if lang == "am" else "en"])
        if choice != method:
            payments.start(order_id, choice)
            p = payments.get_payment(order_id)
        name = payments.METHODS[choice]["am" if lang == "am" else "en"]
        c = st.columns([1, 2])
        c[0].image(payments.qr_png(order_id), width=190)
        c[1].markdown(u["pay_scan"].format(m=name, amt=f"{o['price']:.0f}"))
        with c[1].expander(u["pay_demo"].format(m=name)):
            phone = st.text_input(u["pay_phone"], value=cust["phone"], key=f"pph{order_id}")
            pin = st.text_input(u["pay_pin"], type="password", key=f"ppin{order_id}")
            if st.button(u["pay_btn"], type="primary", key=f"pgo{order_id}"):
                r = payments.confirm(p["token"], choice, phone, pin)
                if r.get("error") == "bad_pin":
                    st.error(u["pay_bad"])
                elif "error" not in r:
                    return "paid"
            st.caption(u["pay_note"])
        if st.button(u["pay_cod"], key=f"pcod{order_id}"):
            payments.choose_cod(order_id)
            return "cod"
    return None

def page_chat(cust, lang, u):
    hero(u["chat_t"], u["chat_s"])
    key = st.session_state.get("c_key") or os.getenv("ANTHROPIC_API_KEY")
    ctx = st.session_state.setdefault("c_ctx", {})
    first = respond([{"role": "user", "content": "hi" if lang == "en" else "ሰላም"}], cust, None, {}, lang)[0]
    hist = st.session_state.setdefault("c_chat", [{"role": "assistant", "content": first}])
    for m in hist:
        with st.chat_message(m["role"], avatar="🤖" if m["role"] == "assistant" else "🧑"):
            st.markdown(m["content"])
    quick = None
    if len(hist) <= 1:
        for col, ex in zip(st.columns(3), u["ex"]):
            if col.button(ex, width="stretch"):
                quick = ex
    prompt = st.chat_input(u["type"]) or quick
    if prompt:
        hist.append({"role": "user", "content": prompt})
        with st.chat_message("user", avatar="🧑"):
            st.markdown(prompt)
        with st.chat_message("assistant", avatar="🤖"):
            with st.spinner("..."):
                reply, _, _ = respond([{"role": m["role"], "content": m["content"]} for m in hist], cust, key, ctx, lang)
            st.markdown(reply)
        hist.append({"role": "assistant", "content": reply})
        pl = ctx.pop("placed", None)
        if pl and orders.order_info(pl).get("stage") != "awaiting_payment":
            st.session_state["new_order"] = True
    po = ctx.get("pay_order")
    if po:
        done = payment_panel(po, cust, lang, u)
        if done:
            hist.append({"role": "assistant", "content": payment_received_message(po, lang) if done == "paid"
                         else _released_reply(po, lang, cod=True)})
            ctx.pop("pay_order", None)
            st.session_state["new_order"] = True
            st.rerun()
        elif orders.order_info(po, cust["id"]).get("stage") != "awaiting_payment":
            ctx.pop("pay_order", None)
    if st.session_state.get("new_order"):
        st.markdown('<div class="okcard">✅ ' + ("Order placed! Your drone is being dispatched." if lang == "en" else
                    "ትዕዛዝ ተሰጥቷል! ድሮንዎ እየተላከ ነው።") + "</div>", unsafe_allow_html=True)
        if st.button(u["track_btn"], type="primary"):
            st.session_state.pop("new_order", None)
            st.session_state["goto"] = "track"
            st.rerun()


def page_form(cust, lang, u):
    hero(u["form_t"], u["form_s"])
    c = st.columns(2)
    names = list(PLACES)
    a = c[0].selectbox(u["from"], names, 1, format_func=lambda p: _name(p, lang))
    b = c[1].selectbox(u["to"], names, 3, format_func=lambda p: _name(p, lang))
    c = st.columns(3)
    item = c[0].selectbox(u["item"], list(ITEM_AM), 0, format_func=lambda k: _item_label(k, lang))
    kg = c[1].slider(u["kg"], 0.5, 5.0, 1.0, 0.5)
    express = c[2].checkbox(u["express"])
    if a == b:
        st.warning("Pickup and destination are the same." if lang == "en" else "መውሰጃና መድረሻ አንድ ነው።")
        return
    q = orders.quote(a, b, kg, "High" if express else "Normal")
    if not q["ok"]:
        from ai.customer_agent import _refusal
        st.error(_refusal(q, lang, {"pickup": a, "dest": b}))      # the same detailed explanation the chat gives
        return
    m = st.columns(3)
    m[0].metric("km", q["km"])
    m[1].metric(u["eta"], f"~{q['eta_min']} {u['min']}")
    m[2].metric(u["quote"], f"{q['price']} {u['cur']}")
    if q["queued"]:
        st.info(u["queued_hint"])
    if st.button(u["order_now"], type="primary"):
        r = orders.create_order(cust["id"], item, a, b, kg, "High" if express else "Normal")
        if "error" in r:
            st.error(r["error"])
        else:
            st.session_state["last_new"] = r
            st.session_state["goto"] = "track"
            st.rerun()


TR = {
    "en": {"steps": ["Preparing", "Assigned", "In Transit", "Arrived", "Delivered", "Returning", "Returned"],
           "status": {"Preparing": "Preparing", "Assigned": "Assigned", "In Transit": "In Transit", "Arrived": "Arrived",
                      "Delivered": "Delivered", "Returning": "Returning", "Returned to Warehouse": "Returned to Warehouse",
                      "Emergency Landing": "Emergency landing", "Cancelled": "Cancelled"},
           "status_l": "Delivery status", "drone": "Drone", "battery": "Battery", "progress": "Delivery progress",
           "loc": "Current location", "near": "Near {n} ({d} km)", "enroute": "En route", "traveled": "Distance traveled",
           "remaining": "Distance remaining", "eta": "Estimated arrival", "eta_ret": "Estimated return",
           "out_leg": "Delivery leg", "ret_leg": "Return leg", "ret_l": "Return to warehouse", "ret_wait": "Not started",
           "ret_going": "On the way back - {k} km left", "ret_done": "Back at the warehouse ✅", "ret_na": "Cancelled",
           "aborted": "⚠️ The AI stopped this delivery for safety and is flying the drone back. Your order will be sent again.",
           "emergency": "🚨 The drone made a safe emergency landing. Our team has been notified.",
           "replans": "Route re-planned {n}x around new obstacles", "decision": "AI decision",
           "legend": "🟩 completed · 🟦 remaining · ⬜ planned return · 🟧 return · 🟥 restricted zone · 🟫 obstacle",
           "gps": "Simulated GPS - this is a simulation, no real drone or GPS is connected.",
           "clock": "Simulation time {t} at {x}x speed", "arrived": "🎉 Your package has been delivered!",
           "map_home": "Warehouse (home station)", "map_dest": "Delivery location", "map_drone": "Drone (simulated GPS)",
           "min": "min", "sim": "simulated", "wall": "≈ {s} s at this speed", "prep_hint": "Your order is being prepared - a drone will be assigned shortly."},
    "am": {"steps": ["በመዘጋጀት ላይ", "ተመድቧል", "በመንገድ ላይ", "ደርሷል", "ተላልፏል", "በመመለስ ላይ", "ተመልሷል"],
           "status": {"Preparing": "በመዘጋጀት ላይ", "Assigned": "ድሮን ተመድቧል", "In Transit": "በመንገድ ላይ", "Arrived": "መድረሻ ላይ ደርሷል",
                      "Delivered": "ተላልፏል", "Returning": "ወደ መጋዘን በመመለስ ላይ", "Returned to Warehouse": "መጋዘን ተመልሷል",
                      "Emergency Landing": "ድንገተኛ ማረፊያ", "Cancelled": "ተሰርዟል"},
           "status_l": "የመላኪያ ሁኔታ", "drone": "ድሮን", "battery": "ባትሪ", "progress": "የመላኪያ እድገት",
           "loc": "አሁን ያለበት ቦታ", "near": "{n} አጠገብ ({d} ኪ.ሜ)", "enroute": "በመንገድ ላይ", "traveled": "የተጓዘ ርቀት",
           "remaining": "የቀረ ርቀት", "eta": "የሚደርስበት ጊዜ", "eta_ret": "የሚመለስበት ጊዜ",
           "out_leg": "የመላኪያ ጉዞ", "ret_leg": "የመመለሻ ጉዞ", "ret_l": "ወደ መጋዘን መመለስ", "ret_wait": "አልተጀመረም",
           "ret_going": "በመመለስ ላይ - {k} ኪ.ሜ ቀርቷል", "ret_done": "መጋዘን ተመልሷል ✅", "ret_na": "ተሰርዟል",
           "aborted": "⚠️ AI ለደህንነት ሲል ይህን መላኪያ አቋርጦ ድሮኑን እየመለሰ ነው። ትዕዛዝዎ እንደገና ይላካል።",
           "emergency": "🚨 ድሮኑ በደህና ድንገተኛ ማረፊያ አድርጓል። ቡድናችን ተነግሯል።",
           "replans": "መንገዱ በአዳዲስ መሰናክሎች ምክንያት {n} ጊዜ ተቀይሯል", "decision": "የ AI ውሳኔ",
           "legend": "🟩 የተጓዘ · 🟦 የቀረ · ⬜ የታቀደ መመለሻ · 🟧 መመለሻ · 🟥 የተከለከለ ዞን · 🟫 መሰናክል",
           "gps": "ይህ የተመሰለ (simulated) GPS ነው - እውነተኛ ድሮን ወይም GPS አልተገናኘም።",
           "clock": "የማስመሰያ ሰዓት {t} በ {x}x ፍጥነት", "arrived": "🎉 እቃዎ ደርሷል!",
           "map_home": "መጋዘን (መነሻ ጣቢያ)", "map_dest": "የመድረሻ ቦታ", "map_drone": "ድሮን (የተመሰለ GPS)",
           "min": "ደቂቃ", "sim": "የተመሰለ", "wall": "≈ {s} ሰከንድ በዚህ ፍጥነት", "prep_hint": "ትዕዛዝዎ በመዘጋጀት ላይ ነው - በቅርቡ ድሮን ይመደባል።"},
}
FINISHED = ("Returned to Warehouse", "Emergency Landing", "Cancelled")


def _live(order_id, cid, lang):
    """Live tracking panel + map. Runs as a fragment (re-run every 2 s) so the page itself is never reloaded."""
    from simulation import clock
    u, T = UI[lang], TR[lang]
    if st.session_state.get("sim_on", True):
        o0 = orders.order_info(order_id, cid)
        if o0.get("stage") in ("queued", "to_pickup", "in_flight") or o0.get("flight_active"):
            controller.autopilot_tick()           # advance the simulation clock and every flight
    data = orders.tracking_data(order_id, cid)    # only ever this customer's own order
    if "error" in data:
        st.error(data["error"])
        return
    o, status, f = data["info"], data["status"], data["info"].get("flight")
    idx = orders.STATUS_ORDER.index(status) if status in orders.STATUS_ORDER else 0
    timeline(T["steps"], idx if status != "Returned to Warehouse" else len(T["steps"]))
    if f and f["aborted"]:
        st.warning(T["emergency"] if status == "Emergency Landing" else T["aborted"])
    if status in ("Delivered", "Returning", "Returned to Warehouse") and o["stage"] == "delivered" and not (f and f["aborted"]):
        st.success(T["arrived"])
        if st.session_state.get("celebrated") != order_id:
            st.session_state["celebrated"] = order_id
            st.balloons()
    c = st.columns(4)
    c[0].markdown(f"**{T['status_l']}**<br>{pill(o['stage'], T['status'].get(status, status))}", unsafe_allow_html=True)
    c[1].metric(T["drone"], o["drone"] or "-")
    c[2].metric(T["battery"], f"{f['battery']:.0f}%" if f else "-")
    c[3].metric(T["progress"], f"{o['progress']:.0f}%")
    st.progress(int(o["progress"]))
    if not f or status == "Preparing":
        st.info(T["prep_hint"])
    else:
        sp = clock.speed()
        out_l = f"{f['out_done_km']:.1f} / {f['out_total_km']:.1f} km"
        ret_l = f"{f['ret_done_km']:.1f} / {f['ret_total_km']:.1f} km" if status in ("Returning", "Returned to Warehouse") else T["ret_wait"]
        near = orders.nearest_place(f["lat"], f["lon"])
        d = st.columns(4)
        d[0].metric(T["loc"], f"{f['lat']:.4f}, {f['lon']:.4f}")
        d[0].caption(T["near"].format(n=near[0].split(" (")[0], d=near[1]) if near else T["enroute"])
        d[1].metric(T["traveled"], f"{f['out_done_km'] if status != 'Returning' else f['ret_done_km']:.1f} km")
        d[1].caption(f"{T['out_leg']}: {out_l}" + (f" · {T['ret_leg']}: {ret_l}" if status in ("Returning", "Returned to Warehouse") else ""))
        d[2].metric(T["remaining"], f"{f['remaining_km']:.1f} km")
        eta_wall = int(f["eta_min"] * 60 / sp) if sp > 0 else None
        d[3].metric(T["eta_ret"] if status == "Returning" else T["eta"], f"{f['eta_min']:.0f} {T['min']}" if f["remaining_km"] > 0 else "-")
        d[3].caption(f"({T['sim']}) " + (T["wall"].format(s=eta_wall) if eta_wall is not None and f["remaining_km"] > 0 else ""))
        ret_state = (T["ret_done"] if status == "Returned to Warehouse" else T["ret_going"].format(k=f"{f['ret_remaining_km']:.1f}")
                     if status == "Returning" else T["ret_wait"])
        st.markdown(f"**{T['ret_l']}:** {ret_state}")
        if f["decision"]:
            st.caption(f"🧠 {T['decision']}: {f['decision']}" + (f" · {T['replans'].format(n=f['replans'])}" if f["replans"] else ""))
        st.caption(T["clock"].format(t=clock.fmt(clock.sim_time()), x=f"{sp:.0f}") + " · " + T["gps"])
    if o["stage"] != "cancelled":
        st.markdown(f'<div class="code">{o["code"]}</div>', unsafe_allow_html=True)
        st.caption(u["code"])
    if status != "Cancelled":
        tracking_map(data, order_id, 420, {"home": T["map_home"], "dest": T["map_dest"], "drone": T["map_drone"]})
        st.caption(T["legend"])
    if status in FINISHED and st.session_state.get("fin_rerun") != order_id:   # stop polling once the flight is over
        st.session_state["fin_rerun"] = order_id
        st.rerun()


def page_track(cust, lang, u):
    hero(u["track_t"], u["track_s"])
    os_ = orders.customer_orders(cust["id"])
    if not os_:
        st.info(u["none"])
        return
    default = next((i for i, o in enumerate(os_) if o.get("flight_active") or o["stage"] in ("queued", "to_pickup", "in_flight")), 0)
    new = st.session_state.pop("last_new", None)
    if new:
        default = next((i for i, o in enumerate(os_) if o["order_id"] == new["order_id"]), default)
    sel = st.selectbox(u["pick"], os_, default, format_func=lambda o: f"#{o['order_id']} - {_item_label(o['item'], lang)} - "
                       f"{_name(o['pickup'], lang)} ➜ {_name(o['dest'], lang)}")
    c = st.columns([1, 3])
    on = c[0].toggle(u["live"], value=True, key="sim_on")
    if sel["stage"] in ("awaiting_payment", "to_pickup", "queued") and c[1].button(u["cancel"]):
        orders.cancel_order(cust["id"], sel["order_id"])
        st.rerun()
    if sel["stage"] == "awaiting_payment":
        done = payment_panel(sel["order_id"], cust, lang, u)
        if done:
            st.session_state["last_new"] = {"order_id": sel["order_id"]}
            st.rerun()
        return
    finished = orders.display_status(sel) in FINISHED
    if st.session_state.get("fin_rerun") == sel["order_id"] and not finished:
        st.session_state.pop("fin_rerun")                 # a re-queued order starts polling again
    frag = st.fragment(run_every=2 if on and not finished else None)(_live)
    frag(sel["order_id"], cust["id"], lang)


def page_orders(cust, lang, u):
    hero(u["orders_t"], u["orders_s"])
    os_ = orders.customer_orders(cust["id"])
    c = st.columns(3)
    c[0].metric(u["n_orders"], len(os_))
    c[1].metric(u["n_done"], sum(o["stage"] == "delivered" for o in os_))
    c[2].metric(u["spent"], f"{sum(o['price'] or 0 for o in os_ if o['stage'] != 'cancelled'):.0f}")
    if not os_:
        st.info(u["none"])
    for o in os_:
        with st.container(border=True):
            c = st.columns([3, 2, 1])
            c[0].markdown(f"**#{o['order_id']} - {_item_label(o['item'], lang)}** ({o['weight_kg']:g} kg)<br>"
                          f"{_name(o['pickup'], lang)} ➜ {_name(o['dest'], lang)}", unsafe_allow_html=True)
            c[1].markdown(pill(o["stage"], STAGE[o["stage"]][lang == "am"].format(d=o.get("drone") or "")), unsafe_allow_html=True)
            c[2].markdown(f"**{o['price']:.0f} {u['cur']}**")


RENDER = {"chat": page_chat, "form": page_form, "track": page_track, "orders": page_orders}


def _profile(cust, sb):
    """Saved delivery address (house number, city, area) - editable. GPS coordinates are simulated from the chosen area."""
    from modules import customers, locations
    cust = customers.get(cust["id"]) or cust
    with sb.expander("📍 My delivery address"):
        places = locations.list_places()
        cur = next((i for i, p in enumerate(places) if p["name"] == cust.get("neighborhood")), 0)
        house = st.text_input("House number", cust.get("house_number") or "", key="pf_house")
        area = st.selectbox("City - area", places, cur, format_func=lambda p: f"{p['city']} - {p['name']}", key="pf_area")
        addr = st.text_input("Specific address", cust.get("address") or "", key="pf_addr")
        st.caption(f"Phone: {cust['phone']} (name and phone are stored separately from the address)")
        if st.button("Save address", key="pf_save"):
            customers.save_address(cust["id"], house, area["city"], area["name"], addr)
            st.session_state.customer = customers.get(cust["id"])
            st.success("Saved")


def render(cust):
    if st.session_state.get("goto"):
        st.session_state["cpage"] = st.session_state.pop("goto")
    sb = st.sidebar
    lang = "am" if sb.radio("🌐", ["English", "አማርኛ"], horizontal=True, key="lang_choice",
                              index=1 if st.session_state.get("ui_lang") == "am" else 0) == "አማርኛ" else "en"
    st.session_state["ui_lang"] = lang
    u = UI[lang]
    sb.title("🚁 SkyDeliver")
    sb.caption(f"{u['signed']} **{cust['name']}**")
    page = sb.radio("menu", PAGES, key="cpage", format_func=lambda p: u[p], label_visibility="collapsed")
    _profile(cust, sb)
    sb.selectbox(u["map"], list(TILES), key="map_style")
    sb.text_input(u["key"], type="password", key="c_key", help=u["key_help"])
    if sb.button(u["signout"]):
        for k in ["customer", "c_chat", "c_ctx", "cpage", "new_order", "last_new"]:
            st.session_state.pop(k, None)
        st.rerun()
    RENDER[page](cust, lang, u)
