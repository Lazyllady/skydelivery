"""Phase 6: customer agent - Amharic/English slot extraction, typo tolerance, safe confirmation, explained refusals."""
import time

import pytest

from ai import customer_agent as ca
from ai import slots
from ai.places import route_from_text
from modules import orders


@pytest.fixture()
def cust(db):
    return orders.get_or_create_customer("Abebe", "0911000001")


def chat(cust, msgs, ctx=None):
    ctx = {} if ctx is None else ctx
    out = []
    for m in msgs:
        reply, _ = ca.run_offline(m, ctx, cust)
        out.append(reply)
    return out, ctx


# ---------------------------------------------------------------- slots
@pytest.mark.parametrize("text,kg", [
    ("2 kg medicine", 2.0), ("2,5kg", 2.5), ("500 gram food", 0.5), ("500g", 0.5), ("half a kilo", 0.5), ("1/2 kg", 0.5),
    ("two and a half kg", 2.5), ("a kilo of food", 1.0), ("ሁለት ኪሎ ተኩል", 2.5), ("አንድ ተኩል ኪሎ", 1.5), ("ግማሽ ኪሎ", 0.5),
    ("፪ ኪሎ", 2.0), ("ሦስት ኪሎ", 3.0), ("አሥር ኪሎ", 10.0), ("hulet kilo", 2.0), ("5 km away", None), ("2 kilometers", None)])
def test_weight_parsing(text, kg):
    assert slots.parse_weight(text) == kg


def test_bare_weight_only_when_asked():
    assert slots.parse_weight("2", "weight") == 2.0 and slots.parse_weight("two", "weight") == 2.0
    assert slots.parse_weight("2") is None


def test_amharic_spelling_variants_are_normalised():
    assert slots.normalize("መድኃኒት") == slots.normalize("መድሃኒት")
    assert slots.find_item("መድኃኒት") == "medicine" and slots.find_item("medcine") == "medicine"


def test_places_typos_and_bole_disambiguation(db):
    r = route_from_text("from adma to bishofu 1kg")
    assert (r["pickup"], r["dest"]) == ("Adama", "Bishoftu") and set(r["fixed"]) == {"Adama", "Bishoftu"}
    r = route_from_text("ከሰባታ ወደ ዱከም")
    assert (r["pickup"], r["dest"]) == ("Sebeta", "Dukem") and "Sebeta" in r["fixed"]
    assert route_from_text("ከቦሌ ወደ አዳማ")["pickup"] == "Bole"             # the area, not the airport
    assert route_from_text("from bole airport to mexico")["pickup"] == "Bole Airport"
    assert route_from_text("from bole to bulbula")["pickup"] == "Bole"


@pytest.mark.parametrize("text,expected", [
    ("yes", "yes"), ("ok", "yes"), ("Yess!!", "yes"), ("እሺ ላክ", "yes"), ("awo", "yes"), ("no", "no"), ("አይ ተወው", "no"),
    ("don't send it", "no"), ("maybe", "hedge"), ("I think so", "hedge"), ("hmm ok", "hedge"),
    ("ok but make it 3 kg", None), ("yes to Dukem", None), ("yes but express", None), ("no rush", None),
    ("ok send it to adama", None)])
def test_affirmation_is_strict(text, expected):
    assert slots.affirmation(text) == expected


# ---------------------------------------------------------------- conversations
def test_natural_order_without_repeating_details(db, cust):
    out, ctx = chat(cust, ["I want to send medicine", "from bole", "bulbula", "2 kg"])
    assert "Bole ➜ Bulbula" in out[-1] and "2 kg" in out[-1] and ctx["awaiting"] == "confirm"
    assert orders.customer_orders(cust["id"]) == []                        # nothing is ordered before a yes


def test_confirm_with_a_change_never_places_the_order(db, cust):
    out, ctx = chat(cust, ["send 2 kg food from bole to bulbula", "ok but make it 3 kg"])
    assert "3 kg" in out[-1] and orders.customer_orders(cust["id"]) == []
    out2, _ = chat(cust, ["yes to dukem"], ctx)                           # a change of destination: re-quoted, not ordered
    assert orders.customer_orders(cust["id"]) == [] and "Dukem" in out2[0]
    chat(cust, ["yes"], ctx)                                              # only now is the (changed) order placed
    o = orders.customer_orders(cust["id"])
    assert len(o) == 1 and o[0]["weight_kg"] == 3.0 and o[0]["dest"] == "Dukem"


def test_hesitation_does_not_order(db, cust):
    out, ctx = chat(cust, ["send 1 kg food from bole to bulbula", "hmm maybe", "I think so"])
    assert "yes" in out[-1].lower() and orders.customer_orders(cust["id"]) == []


def test_stale_quote_is_checked_again(db, cust):
    _, ctx = chat(cust, ["send 1 kg food from bole to bulbula"])
    ctx["quote_ts"] -= ca.QUOTE_TTL + 5
    out, _ = chat(cust, ["yes"], ctx)
    assert "checked it again" in out[0] and orders.customer_orders(cust["id"]) == []
    out, _ = chat(cust, ["yes"], ctx)
    assert len(orders.customer_orders(cust["id"])) == 1


def test_amharic_order_end_to_end(db, cust):
    out, ctx = chat(cust, ["ከቦሌ ወደ ቡልቡላ መድሃኒት ላክ", "፪ ኪሎ", "ስንት ብር ነው?", "አዎ"])
    assert "ዋጋ" in out[2] and "ትዕዛዝ" in out[3]
    assert orders.customer_orders(cust["id"])[0]["weight_kg"] == 2.0


def test_typo_is_reported_back(db, cust):
    out, _ = chat(cust, ["send 1 kg food from merkto to bulbula"])
    assert "Merkato" in out[0] and "merkto" in out[0]


def test_price_and_eta_questions_keep_the_quote(db, cust):
    out, ctx = chat(cust, ["send 1 kg food from bole to bulbula", "how much?", "how long?"])
    assert "ETB" in out[1] and "min" in out[2] and ctx["awaiting"] == "confirm"


def test_cancel_needs_confirmation_and_draft_cancel_is_safe(db, cust):
    cid = cust["id"]
    o = orders.create_order(cid, "food", "Bole", "Bulbula", 1.0)
    out, ctx = chat(cust, ["send 1 kg food from bole to bulbula", "never mind"])
    assert "dropped" in out[-1] and orders.order_info(o["order_id"], cid)["stage"] == "awaiting_payment"
    out, ctx = chat(cust, ["cancel my order"])
    assert "really want to cancel" in out[0]
    out, _ = chat(cust, ["no"], ctx)
    assert "kept" in out[0] and orders.order_info(o["order_id"], cid)["stage"] == "awaiting_payment"
    out, ctx = chat(cust, ["cancel my order"])
    out, _ = chat(cust, ["yes"], ctx)
    assert "cancelled" in out[0]


def test_side_question_keeps_the_pending_question(db, cust):
    out, _ = chat(cust, ["send food from bole", "how heavy can the package be?"])
    assert "5 kg" in out[1] and "Where should it be delivered" in out[1]


def test_repeat_and_follow_up(db, cust):
    cid = cust["id"]
    o = orders.create_order(cid, "food", "Bole", "Bulbula", 1.0)
    out, ctx = chat(cust, ["same again but 2 kg"])
    assert "2 kg" in out[0] and "Bole ➜ Bulbula" in out[0]


# ---------------------------------------------------------------- explained refusals
def test_range_refusal_has_numbers_and_alternatives(db, cust):
    out, ctx = chat(cust, ["send 1 kg food from bole to hawassa"])
    assert "round trip" in out[0] and "km" in out[0] and "Places I can deliver" in out[0]
    assert ctx["awaiting"] == "dest" and ctx["draft"]["weight"] == 1.0          # details are kept


def test_weather_refusal_then_try_again(db, cust):
    db.set_setting("wind_kmh", 40)
    out, ctx = chat(cust, ["send 1 kg food from bole to bulbula"])
    assert "40 km/h" in out[0] and "try again" in out[0]
    db.set_setting("wind_kmh", 10)
    out, _ = chat(cust, ["try again"], ctx)
    assert "delivery quote" in out[0]


def test_blocked_zone_refusal_names_the_zone(db, cust):
    from database.db import NO_FLY
    n, la, lo, _r = NO_FLY[0]
    q = {"ok": False, "reason": "blocked", "detail": {"zone": n}}
    assert n in ca._refusal(q, "en", {"pickup": "Bole", "dest": "Bulbula"})
    assert "ዞን" in ca._refusal(q, "am", {"pickup": "Bole", "dest": "Bulbula"})


def test_too_heavy_is_explained(db, cust):
    out, _ = chat(cust, ["send 8 kg food from bole to bulbula"])
    assert "8 kg" in out[0] and "5" in out[0]


def test_claude_mode_guard_blocks_unquoted_or_hesitant_orders(db, cust):
    from ai import customer_tools
    ctx = {"last_user": "yes"}
    tools, _ = customer_tools.build(cust["id"], ctx)
    assert tools["place_order"]("food", "Bole", "Bulbula", 1.0)["error"] == "not_quoted"
    assert tools["quote_delivery"]("Bole", "Bulbula", 1.0)["ok"]
    ctx["last_user"] = "I think so"
    assert tools["place_order"]("food", "Bole", "Bulbula", 1.0)["error"] == "not_confirmed"
    ctx["last_user"] = "yes"
    assert "order_id" in tools["place_order"]("food", "Bole", "Bulbula", 1.0)
    assert tools["cancel_order"](1)["error"] == "not_confirmed"
