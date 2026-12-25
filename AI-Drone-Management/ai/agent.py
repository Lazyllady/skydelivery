"""AI fleet assistant: Claude tool-calling agent, with a built-in offline agent (intent classifier + entities)."""
import json
import re

from ai import nlu, tools
from database.db import PLACES

MODEL = "claude-sonnet-5-5"
SYSTEM = (
    "You are the AI operations agent of a drone fleet management system in Ethiopia. You can read live data and act "
    "with tools: create/cancel missions, assign drones (best or specific), optimal dispatch of all pending missions, "
    "plan routes around no-fly zones, set simulated weather, run the autonomous controller (autopilot), read the "
    "controller log, predict maintenance risk, explain past decisions, charge drones, set maintenance, register "
    "drones, and run flights. Rules: never invent data - call a tool; chain several tools when a request needs it "
    "(e.g. check weather, then dispatch, then fly); for risky actions (cancel, dispatch all) state what you will do; "
    "after acting, explain briefly WHY (battery, distance, priority, weather, detours). Be concise; use short lists "
    "or tables. Known places: " + ", ".join(PLACES) + ".")

HELP = """I'm your drone operations agent and I understand natural phrasing. Examples:
- **Overview:** "daily briefing", "details DR-002", "maintenance risk", "show controller log"
- **Missions:** "create mission from Addis Ababa to Adama with 3 kg critical and assign", "cancel mission 2"
- **Dispatch:** "dispatch all pending", "recommend a drone for mission 1", "assign DR-004 to mission 1", "why was DR-004 chosen?"
- **Planning:** "can we deliver 4 kg from Sebeta to Adama?", "plan a route from Sebeta to Adama"
- **Controller:** "run autopilot for 3 rounds", "wind is 40 and raining", "is it safe to fly?"
- **Fleet care:** "charge DR-003", "maintenance DR-005", "register drone Falcon S2 at Dukem range 90 km"
- **Flights:** "fly", "complete all flights", "battery alerts\""""


def _call(name, args):
    try:
        return tools.TOOLS[name](**args)
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}


def run_claude(history, api_key, ctx):
    import anthropic
    client = anthropic.Anthropic(api_key=api_key)
    snap = json.dumps({"fleet": tools.analytics(), "weather": tools.weather_status()})
    msgs = [{"role": m["role"], "content": m["content"]} for m in history]
    trace = []
    for _ in range(10):
        r = client.messages.create(model=MODEL, max_tokens=1500, tools=tools.SCHEMAS, messages=msgs,
                                   system=SYSTEM + "\nLive snapshot: " + snap)
        if r.stop_reason != "tool_use":
            return "".join(b.text for b in r.content if b.type == "text"), trace
        msgs.append({"role": "assistant", "content": r.content})
        results = []
        for b in r.content:
            if b.type == "tool_use":
                out = _call(b.name, dict(b.input))
                if b.name == "create_mission" and "mission_id" in out:
                    ctx["mission"] = out["mission_id"]
                trace.append({"tool": b.name, "args": dict(b.input), "result": out})
                results.append({"type": "tool_result", "tool_use_id": b.id, "content": json.dumps(out, default=str)})
        msgs.append({"role": "user", "content": results})
    return "I couldn't finish that request.", trace


# ------------------------------------------------------------------ offline agent
def _table(rows_, cols):
    if not rows_:
        return "_Nothing to show._"
    return ("| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n" +
            "\n".join("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |" for r in rows_))


def _code(t):
    m = re.search(r"\b(?:dr[-\s]?|drone\s*#?\s*)(\d{1,3})\b", t)
    return f"DR-{int(m.group(1)):03d}" if m else None


def _num(t, unit):
    m = re.search(r"(\d+(?:\.\d+)?)\s*" + unit, t)
    return float(m.group(1)) if m else None


def run_offline(text, ctx):
    t = text.lower().strip()
    trace = []

    def call(name, **kw):
        out = _call(name, kw)
        trace.append({"tool": name, "args": kw, "result": out})
        return out

    err = lambda r: isinstance(r, dict) and "error" in r
    hits = []
    for p in PLACES:
        base = p.lower().split(" (")[0]
        for al in {base, base.split()[0]}:
            m_ = re.search(r"\b" + re.escape(al) + r"\b", t)
            if m_:
                hits.append((m_.start(), p))
                break
    found = []
    for _, p in sorted(hits):
        if p not in found:
            found.append(p)
    code = _code(t)
    if code:
        ctx["drone"] = code
    elif re.search(r"\b(it|her|him|that drone)\b", t):
        code = ctx.get("drone")
    mid = re.search(r"(?:mission\s*#?\s*|#)(\d+)", t)
    mid = int(mid.group(1)) if mid else None
    if mid is None and re.search(r"\b(it|that|this|last|latest)\b", t):
        mid = ctx.get("mission")
    pend = lambda: (tools.list_missions("Pending") or [{}])[-1].get("id")
    kg, wind = _num(t, "kg"), _num(t, r"km\s*/?\s*h|kph")

    intent, conf, top = nlu.classify(t)
    # entity-based corrections
    if len(found) >= 2 and intent in ("fleet", "missions", "details", "recommend", "assign", "help"):
        intent = "create"
    if code and mid and re.search(r"assign|send|use|give", t) and intent in ("assign", "recommend", "create"):
        intent = "assign_specific"
    if code and intent in ("fleet", "missions") and not re.search(r"mission", t):
        intent = "details"
    if conf < 0.25 and intent != "help":
        sug = ", ".join(f"*{i.replace('_', ' ')}*" for i, _ in top[:2])
        return f"I'm not sure what you mean (closest intents: {sug}). Type **help** to see what I can do.", trace

    if intent == "help":
        return HELP, trace

    if intent == "briefing":
        b = call("daily_briefing")
        a = b["analytics"]
        w = call("weather_status")
        s = (f"### Fleet briefing\n- Drones: **{a['drones']}** ({a['available']} available, {a['on_mission']} on mission, "
             f"{a['maintenance']} maintenance) | avg battery **{a['avg_battery']}%**\n"
             f"- Missions: {a['missions_by_status'] or 'none yet'} | distance flown **{a['km_flown']} km**"
             f"{' | busiest: ' + a['busiest_drone'] if a['busiest_drone'] else ''}\n"
             f"- Weather: wind {w['wind_kmh']:.0f} km/h{', rain' if w['rain'] else ''} - "
             f"**{'GROUNDED' if w['grounded'] else 'flyable'}**\n"
             f"- Low battery: {', '.join(b['low_battery']) or 'none'}\n")
        if b["pending"]:
            s += "\n**Pending missions - suggested drone:**\n" + "\n".join(
                f"- #{p['mission_id']} {p['title']} ({p['priority']}): " +
                (f"**{p['best_drone']}** (ETA {p['eta_min']} min)" if p["best_drone"] else "no drone can do it safely")
                for p in b["pending"])
        return s, trace

    if intent == "dispatch":
        r = call("dispatch_all")
        if err(r[0]):
            return r[0]["error"], trace
        return "Optimal dispatch (all missions solved together, urgent weighted higher):\n" + "\n".join(
            f"- #{x['mission_id']} ({x['priority']}): " + (x["error"] if "error" in x else
            f"**{x['assigned']}**, ETA {x['eta_min']} min" + (f", detour {x['detour_km']} km" if x['detour_km'] else ""))
            for x in r), trace

    if intent == "complete":
        r = call("complete_all_flights")
        return f"Simulated {r['steps_simulated']} steps. Active flights left: {r['active_left']}.", trace

    if intent in ("charge", "maintenance_set"):
        if not code:
            return "Which drone? e.g. *charge DR-003*.", trace
        if intent == "charge":
            r = call("charge_drone", code=code)
            return r["error"] if err(r) else f"**{code}** charged to 100% and set Available.", trace
        r = call("set_maintenance", code=code, on=not re.search(r"remove|end|finish|back|out of", t))
        return r["error"] if err(r) else f"**{code}** is now **{r['status']}**.", trace

    if intent == "register":
        model = re.search(r"(falcon s2|skyhauler x1|scout m3)", t)
        r = call("register_drone", model=model.group(1).title() if model else "Falcon S2",
                 base=found[0] if found else "Addis Ababa", capacity_kg=kg or 2.0, max_range_km=_num(t, "km") or 80.0)
        return r["error"] if err(r) else f"Registered **{r['registered']}** ({r['model']}) at {r['base']}.", trace

    if intent == "cancel":
        if not (mid or ctx.get("mission")):
            return "Which mission? e.g. *cancel mission 2*.", trace
        r = call("cancel_mission", mission_id=mid or ctx.get("mission"))
        return r["error"] if err(r) else f"Mission **#{r['cancelled']}** cancelled and its drone freed.", trace

    if intent in ("whatif", "route", "create") and len(found) < 2:
        return f"Tell me the pickup and destination, e.g. *from Sebeta to Adama*. Places: {', '.join(PLACES)}.", trace

    if intent == "route":
        r = call("plan_route", pickup=found[0], destination=found[1])
        if err(r):
            return r["error"], trace
        return (f"**{r['route']}**: direct {r['direct_km']} km, planned **{r['planned_km']} km** "
                f"({r['waypoints']} waypoints, detour {r['detour_km']} km). " +
                (f"Avoids: {', '.join(r['avoids'])}." if r["avoids"] else "No restricted zone on this path.")), trace

    if intent == "whatif":
        r = call("what_if", pickup=found[0], destination=found[1], payload_kg=kg or 1.0, wind_kmh=wind)
        if err(r):
            return r["error"], trace
        ok = [x for x in r["ranking"] if x["eligible"]]
        head = (f"Yes - best option **{ok[0]['code']}**, ETA {ok[0]['eta_min']} min, battery after {ok[0]['battery_after']}%."
                if ok else "No drone can safely do this right now (see reasons).")
        return f"**{r['route']}** ({kg or 1.0} kg): {head}\n\n" + _table(
            r["ranking"], ["code", "score", "total_km", "detour_km", "est_use", "battery_after", "note"]), trace

    if intent == "create":
        prio = "Critical" if re.search(r"critical|emergency", t) else "High" if re.search(r"urgent|high", t) else \
            "Low" if "low priority" in t else "Normal"
        mtype = "Surveillance" if re.search(r"surveil|patrol|survey", t) else "Delivery"
        a, b = found[0], found[1]
        r = call("create_mission", title=f"{mtype}: {a.split(' (')[0]} to {b.split(' (')[0]}", pickup=a,
                 destination=b, payload_kg=kg or 1.0, priority=prio, mission_type=mtype)
        if err(r):
            return r["error"], trace
        ctx["mission"] = r["mission_id"]
        msg = f"Created mission **#{r['mission_id']}**: {a} to {b}, {kg or 1.0} kg, **{prio}** priority."
        if re.search(r"assign|best drone|and go|dispatch", t):
            r2 = call("assign_best_drone", mission_id=r["mission_id"], wind_kmh=wind)
            msg += "\n\n" + (r2["error"] if err(r2) else
                             f"Assigned **{r2['assigned']}** (score {r2['score']}, ETA {r2['eta_min']} min, "
                             f"battery after {r2['battery_after_pct']}%).")
        else:
            msg += " Say *assign it* and I'll pick the best drone."
        return msg, trace

    if intent == "assign_specific" and code:
        m = mid or pend()
        r = call("assign_drone", mission_id=m, drone_code=code, wind_kmh=wind) if m else {"error": "No pending missions."}
        return r["error"] if err(r) else f"Assigned **{r['assigned']}** to mission #{m} (score {r['score']}, ETA {r['eta_min']} min).", trace

    if intent == "recommend":
        m = mid or pend()
        r = call("recommend_drone", mission_id=m, wind_kmh=wind) if m else {"error": "No pending missions."}
        if err(r):
            return r["error"], trace
        return f"Ranking for mission #{m}:\n\n" + _table(r, ["code", "score", "to_pickup_km", "total_km", "detour_km",
                                                            "est_use", "battery_after", "note"]), trace

    if intent in ("assign", "assign_specific"):
        m = mid or pend()
        r = call("assign_best_drone", mission_id=m, wind_kmh=wind) if m else {"error": "No pending missions."}
        return r["error"] if err(r) else (f"Assigned **{r['assigned']}** to mission #{m} - score {r['score']}, "
                                          f"ETA {r['eta_min']} min, predicted battery use "
                                          f"{r['predicted_battery_use_pct']}%."), trace

    if intent == "explain":
        m = mid or ctx.get("mission")
        if not m and code:
            row = tools.rows("SELECT a.mission_id FROM assignments a JOIN drones d ON d.id=a.drone_id "
                             "WHERE d.code=? ORDER BY a.id DESC LIMIT 1", (code,))
            m = row[0]["mission_id"] if row else None
        if not m:
            return "Which mission? e.g. *explain mission 1*.", trace
        r = call("explain_assignment", mission_id=m)
        if err(r):
            return r["error"], trace
        others = "\n".join(f"- **{c}**: " + "; ".join(w) for c, w in r.get("why_not_the_others", {}).items() if w)
        return (f"Mission #{m} went to **{r['chosen']}** (score {r['score']}, route {r['route_km']} km, predicted "
                f"battery use {r['predicted_battery_use_pct']}%).\n\n{r.get('summary') or ''}\n\n**Why not the others**\n{others}\n\n" +
                _table(r["compared"], ["code", "score", "battery_after", "to_pickup_km", "note"])), trace

    if intent == "fly":
        r = call("advance_flights", step_percent=25)
        if err(r):
            return r["error"], trace
        return "Flights advanced:\n" + "\n".join(f"- **{x['drone']}** - {x['mission']}: {x['progress_pct']:.0f}%" for x in r), trace

    if intent == "weather_set":
        rain = False if re.search(r"no rain|clear|calm|sunny|stop", t) else True if re.search(r"rain|storm", t) else None
        w_ = wind if wind is not None else _num(t, "")
        if re.search(r"calm|clear|sunny", t) and w_ is None:
            w_ = 5
        if re.search(r"storm|strong", t) and w_ is None:
            w_ = 40
        r = call("set_weather", wind_kmh=w_, rain=rain)
        return (f"Weather set: wind **{r['wind_kmh']:.0f} km/h**{', rain' if r['rain'] else ''} - "
                f"fleet is **{'GROUNDED' if r['grounded'] else 'cleared to fly'}**."), trace

    if intent == "weather_status":
        r = call("weather_status")
        return (f"Wind {r['wind_kmh']:.0f} km/h{', rain' if r['rain'] else ''} - "
                f"**{'GROUNDED (wind > 35, or rain with wind > 25)' if r['grounded'] else 'flights allowed'}**."), trace

    if intent == "autopilot":
        n = re.search(r"(\d+)\s*(?:ticks?|steps?|times|rounds?|cycles?)", t) or re.search(r"for\s*(\d+)", t)
        r = call("run_autopilot", ticks=int(n.group(1)) if n else 1)
        return "Autopilot events:\n" + "\n".join(f"- {e}" for e in r["events"]), trace

    if intent == "log":
        r = call("controller_log", n=10)
        return _table(r, ["ts", "level", "message"]) if r else "No controller events yet.", trace

    if intent == "risk":
        r = call("maintenance_report")
        return "Predicted failure risk (ML model):\n\n" + _table(r, ["code", "flights", "battery", "km_flown", "risk_pct", "advice"]), trace

    if intent == "battery":
        r = call("battery_alerts")
        return ("All drones have healthy batteries." if not r else
                "Low battery:\n" + "\n".join(f"- **{x['code']}**: {x['battery']}%" for x in r)), trace

    if intent == "details":
        if not code:
            return _table(call("fleet_status"), ["code", "model", "battery", "status", "capacity_kg", "max_range_km"]), trace
        r = call("drone_details", code=code)
        if err(r):
            return r["error"], trace
        s = (f"**{r['code']}** - {r['model']}\n- Status: {r['status']} | battery **{r['battery']:.0f}%**\n"
             f"- Capacity {r['capacity_kg']} kg | range {r['max_range_km']} km | flights {r['flights']}\n"
             f"- Position: {r['lat']:.3f}, {r['lon']:.3f}")
        if r["recent_missions"]:
            s += "\n- Recent: " + "; ".join(f"{m['title']} ({m['status']})" for m in r["recent_missions"])
        return s, trace

    if intent == "missions":
        st_ = next((s for s in ["pending", "completed", "in progress", "cancelled"] if s in t), None)
        r = call("list_missions", status=st_.title() if st_ else None)
        return _table(r, ["id", "title", "priority", "status"]), trace

    return _table(call("fleet_status"), ["code", "model", "battery", "status", "capacity_kg", "max_range_km"]), trace


def respond(history, api_key=None, ctx=None):
    """Returns (reply, trace, mode)."""
    ctx = ctx if ctx is not None else {}
    if api_key:
        try:
            reply, trace = run_claude(history, api_key, ctx)
            return reply, trace, "Claude agent"
        except Exception as e:
            reply, trace = run_offline(history[-1]["content"], ctx)
            return f"_(Claude API unavailable: {type(e).__name__}. Using built-in agent.)_\n\n{reply}", trace, "Offline agent"
    reply, trace = run_offline(history[-1]["content"], ctx)
    return reply, trace, "Offline agent"
