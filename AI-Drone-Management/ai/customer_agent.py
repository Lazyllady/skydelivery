"""Bilingual (Amharic / English) customer delivery agent with payments, FAQs, small talk and an Amharic phrasebook.

Offline mode: trained intent classifier + slot filling -> quote -> (edit) -> confirm -> order -> payment (QR / cash).
Claude mode: the same tools via tool calling; Claude writes in the customer's language.
"""
import json
import re
import time

import ethiopia
from ai import chat_nlu, customer_tools, nlu, slots
from ai.engine import get_weather
from ai.places import label, route_from_text
from database.db import PLACES, PLACES_AM, log_event
from modules import orders, payments

MODEL = "claude-sonnet-5-5"
MAX_KG = orders.MAX_KG
QUOTE_TTL = 600          # seconds a quote may be confirmed; after that the agent quotes again (price/weather may have changed)


# ------------------------------------------------------------------ language
LATIN_AM = {"selam", "ameseginalehu", "awo", "eshi", "ebakwo", "yistilign", "dehna", "betam", "endemin", "endet", "madres",
            "melak", "efeligalehu", "tizaz", "tizazie", "kifiya", "yikirta", "aydelem", "ayi", "medhanit", "eshig", "wede",
            "sint", "irdata", "chaw", "kilo"}


def is_amharic(text):
    et = sum(1 for c in text if "\u1200" <= c <= "\u137f")
    letters = sum(1 for c in text if c.isalpha())
    return letters > 0 and et / letters >= 0.3


def detect_lang(text):
    """'am' for Ethiopic script OR Amharic typed in Latin letters, else 'en'."""
    if is_amharic(text):
        return "am"
    words = set(re.findall(r"[a-z']+", text.lower()))
    return "am" if len(words & (LATIN_AM - {"kilo"})) >= 1 else "en"


# ------------------------------------------------------------------ vocabulary
ITEM_KW = slots.ITEM_KW
ITEM_AM = {"medicine": "መድሃኒት", "food": "ምግብ", "documents": "ሰነድ", "gift": "ስጦታ", "electronics": "ኤሌክትሮኒክስ",
           "package": "እሽግ"}
STAGE = {"awaiting_payment": ("Waiting for payment", "ክፍያ በመጠበቅ ላይ"),
         "queued": ("Waiting for a drone", "ድሮን በመጠበቅ ላይ"),
         "to_pickup": ("Drone {d} is heading to the pickup point", "ድሮን {d} ወደ መውሰጃ ቦታ እየሄደ ነው"),
         "in_flight": ("Package picked up - flying to the destination", "እቃው ተወስዷል - ወደ መድረሻ በመብረር ላይ"),
         "delivered": ("Delivered ✅", "ደርሷል ✅"), "cancelled": ("Cancelled", "ተሰርዟል")}
REASON = {"weather": ("wind or rain makes flying unsafe right now", "ነፋስ ወይም ዝናብ ለበረራ አስተማማኝ አይደለም"),
          "range": ("the destination is beyond our drones' range", "መድረሻው ከድሮኖቻችን የበረራ ክልል ውጭ ነው"),
          "blocked": ("the location is inside a restricted flight zone", "ቦታው በበረራ ክልከላ ዞን ውስጥ ነው"),
          "capacity": ("the package is heavier than our drones can carry", "እቃው ከድሮኖቻችን የመሸከም አቅም ይበልጣል"),
          "battery": ("our drones do not have enough battery right now", "ድሮኖቹ አሁን በቂ ባትሪ የላቸውም"),
          "too_heavy": ("the package is too heavy", "እቃው በጣም ከባድ ነው")}

PHRASES = [  # English, Amharic, how to say it
    ("Hello", "ሰላም", "selam"), ("Good morning", "እንደምን አደሩ", "endemin aderu"), ("How are you? (polite)", "እንደምን ነዎት?", "endemin newot?"),
    ("I'm fine, thank you", "ደህና ነኝ፣ አመሰግናለሁ", "dehna negn, ameseginalehu"), ("Thank you", "አመሰግናለሁ", "ameseginalehu"),
    ("Please", "እባክዎ", "ebakwo"), ("Yes / No / OK", "አዎ / አይ / እሺ", "awo / ay / eshi"), ("Sorry / Excuse me", "ይቅርታ", "yikirta"),
    ("How much is it?", "ስንት ነው?", "sint new?"), ("Where is it?", "የት ነው?", "yet new?"), ("Package", "እሽግ", "eshig"),
    ("Delivery", "ማድረስ", "madres"), ("Address", "አድራሻ", "adrasha"), ("Phone number", "ስልክ ቁጥር", "silk kuter"),
    ("Payment / money", "ክፍያ / ገንዘብ", "kifiya / genzeb"), ("I want to send a package", "እሽግ መላክ እፈልጋለሁ", "eshig melak efeligalehu"),
    ("It has arrived", "ደርሷል", "dersual"), ("Wait a moment", "ትንሽ ይጠብቁ", "tinish yitebku"),
    ("I don't understand", "አልገባኝም", "algebagnm"), ("Goodbye", "ደህና ሁኑ", "dehna hunu")]

T = {
 "en": {
  "bad_weight": "A package must weigh more than 0 kg - how heavy is it (kg)? e.g. *2 kg*, *500 g*, *half a kilo*.",
  "no_weight": "I didn't catch the weight. Please send it like *2 kg*, *500 g* or *half a kilo* (max {max} kg).",
  "no_place": "I didn't recognise that place. Places I know: {places}.",
  "fixed": "ℹ️ I read “{typed}” as **{name}**.",
  "alts": "Places I can deliver to from there instead: **{places}**.",
  "r_range": "Sorry, I can't deliver {a} ➜ {b}. The drone must also fly back to its station, so the round trip is about **{rt} km**, but our best drone can only fly about **{rng} km** with this load in today's weather.",
  "r_battery": "Sorry, I can't deliver {a} ➜ {b} right now: after delivering and flying back, our drones would have only **{left}%** battery left, below the **{req}%** safety reserve.",
  "r_weather": "Sorry, flights are paused: wind is **{wind} km/h**{rain}, above our safe limit (35 km/h, or 25 km/h with rain). Say *try again* when the weather improves and I'll re-check your request.",
  "r_blocked": "Sorry, **{zone}** is a restricted flight zone, so I can't deliver inside it. Please choose a point outside it.",
  "r_capacity": "Sorry, {w} kg is heavier than our largest drone can carry ({max} kg). Please split it into smaller packages.",
  "confirm_again": "I want to be sure before I place the order. Shall I place it? Reply **yes** to confirm or **no** to drop it - or tell me what to change.",
  "stale": "That quote is a few minutes old, so I checked it again:\n\n",
  "q_price": "Price = 40 ETB + 7 ETB × {km} km + 10 ETB × {w} kg{x} ≈ **{price} ETB**. Shall I place the order? (**yes** / **no**)",
  "q_eta": "About **{eta} min** from dispatch. Shall I place the order? (**yes** / **no**)",
  "retry_none": "There's no request to re-check. What would you like to deliver?",
  "why_none": "I haven't refused anything recently. Tell me what you'd like to send!",
  "cancel_ask": "Do you really want to cancel order **#{id}** ({item}, {price} ETB)? (**yes** / **no**)",
  "cancel_keep": "OK, I kept order **#{id}**.",
  "draft_dropped": "OK, I dropped that request. Tell me if you want to send something else.",
  "still_need": "I didn't catch that. {ask}",
  "welcome": "{g}, {name}! 👋 I'm your SkyDeliver assistant. Tell me **what** to deliver and **where** - for example: *Send 2 kg of medicine from Bole to Adama.* You can pay with **Telebirr**, **CBE Birr** or cash. I speak English and አማርኛ 🇪🇹",
  "greet": "{g}, {name}! 😊 What would you like to deliver today?",
  "ask_pickup": "Where should the drone pick it up? (e.g. Bole, Merkato, Sebeta)",
  "ask_dest": "Where should it be delivered?",
  "ask_weight": "How heavy is the package (kg)? Our drones carry up to {max} kg.",
  "too_heavy": "Sorry, {w} kg is more than our drones can carry (max {max} kg). Could you split it into smaller packages?",
  "same": "Pickup and delivery are the same place. Please choose a different destination.",
  "quote": "Here is your delivery quote:\n\n- 📦 {item}, {w} kg{express}\n- 📍 {a} ➜ {b} ({km} km)\n- ⏱ About **{eta} min**\n- 💰 **{price} ETB**\n\nShall I place the order? (**yes** / **no**) - or change anything, e.g. *make it express* or *to Dukem*.",
  "express": " - ⚡ express",
  "cant": "Sorry, I can't do this delivery right now: {why}.",
  "queued": "All drones are busy, so your order is in the queue - the AI controller will dispatch the next free drone automatically.",
  "placed_pay": "✅ Order **#{id}** created! Total **{price} ETB**. To send the drone, pay now: scan the QR code below with **Telebirr** or **CBE Birr** - or say *cash on delivery*.\n\n🔐 Delivery code: **{code}**",
  "qr_telebirr": "Scan the QR below with the **Telebirr** app to pay **{price} ETB** (order #{id}). I'll dispatch your drone the moment payment arrives.",
  "qr_cbebirr": "Scan the QR below with the **CBE Birr** app to pay **{price} ETB** (order #{id}). I'll dispatch your drone the moment payment arrives.",
  "placed": "🚁 Order **#{id}** is confirmed! Drone **{drone}** is on its way. ETA ~{eta} min.\n\n🔐 Delivery code: **{code}** - give it to the receiver.\n\nOpen **Track Delivery** to watch it live.",
  "placed_q": "✅ Order **#{id}** is confirmed! {queued}\n\n🔐 Delivery code: **{code}**\n\nOpen **Track Delivery** to follow it.",
  "cod_note": "\n\n💵 Please have **{price} ETB** ready - you pay cash on delivery.",
  "paid": "✅ Payment received ({method}, ref {ref})! Drone **{drone}** is on its way - ETA ~{eta} min.\n\n🔐 Delivery code: **{code}**",
  "paid_q": "✅ Payment received ({method}, ref {ref})! {queued}\n\n🔐 Delivery code: **{code}**",
  "no_unpaid": "You have no order waiting for payment.",
  "pay_ok": "✅ Yes - payment for order **#{id}** was received ({method}, ref {ref}).",
  "pay_cod": "Order **#{id}** is set to **cash on delivery** - pay {price} ETB when it arrives.",
  "pay_wait": "Not yet - order **#{id}** is still waiting for **{price} ETB**. Scan the QR code with Telebirr or CBE Birr, or choose cash on delivery.",
  "pay_help": "You can pay with **Telebirr** or **CBE Birr** by scanning the QR code I generate for your order, or choose **cash on delivery**. The drone is dispatched as soon as payment is confirmed.",
  "receipt": "🧾 **Receipt - order #{id}**\n- {item}, {w} kg\n- {a} ➜ {b}\n- **{price} ETB** via {method} ({status})\n- Ref: {ref}",
  "no_receipt": "I couldn't find a paid order yet.",
  "code": "Your delivery code for order **#{id}** is **{code}** - give it to the receiver.",
  "support": "I'm sorry for the trouble 🙏 I've alerted our support team - an agent will call you on **{phone}**.",
  "track": "Order **#{id}** ({item}): {stage}.{extra}",
  "extra": " Progress {p}%, about {eta} min left.",
  "no_orders": "You have no orders yet. Tell me what you'd like to send!",
  "cancel_ok": "Order **#{id}** is cancelled.",
  "cancel_late": "Sorry, the package was already picked up, so it can't be cancelled.",
  "cancel_none": "You have no order that can be cancelled.",
  "thanks": "You're welcome! 😊 Tell me if you need another delivery.",
  "declined": "No problem, I dropped that request. Tell me if you want to send something else.",
  "nothing": "There's nothing waiting for confirmation. What would you like to deliver?",
  "orders": "Your orders:",
  "reorder_none": "You have no previous order to repeat.",
  "price": "Price = 40 ETB + 7 ETB per km + 10 ETB per kg; express delivery x1.5. Tell me pickup and destination for an exact quote.",
  "how": "I'm doing great, thanks for asking! 😊 Ready to get your package moving - what shall we deliver?",
  "identity": "I'm SkyDeliver's AI delivery assistant 🤖. I take your order, quote the price, take payment (Telebirr / CBE Birr / cash) and the AI controller sends a drone. I speak English and አማርኛ.",
  "bye": "Goodbye! 👋 Come back whenever you need a delivery.",
  "coverage": "We deliver between these places: {places}. Longer routes depend on drone range and battery.",
  "hours": "You can order any time, 24/7. Flights pause automatically when wind or rain makes flying unsafe.",
  "safety": "Safety first 🛡️: drones avoid restricted no-fly zones, keep a battery reserve, don't fly in unsafe weather, and your package is handed over only with your 4-digit delivery code.",
  "how_it": "How it works:\n1. Tell me what to deliver and where\n2. I quote the price and ETA - you confirm\n3. Pay by Telebirr / CBE Birr QR or cash\n4. The AI controller picks the best drone and routes it around no-fly zones\n5. Track it live and receive with your code 🔐",
  "limits": "Each order carries up to **{max} kg** (one package). Heavier loads: please split them into several orders.",
  "speed": "A typical city delivery takes about 10-25 minutes; longer routes take more. You get the exact ETA in your quote.",
  "weather": "Weather now: wind {wind} km/h{rain}. {status}",
  "w_ok": "Flights are running ✅", "w_no": "Flights are paused ⚠️ until it improves.", "rain": ", rain",
  "phrase_h": "Here are some useful Amharic phrases 🇪🇹", "phrase_cols": "| English | አማርኛ | Say it |",
  "what": "I didn't catch that. Try: *Send 2 kg of food from Merkato to Bole* - or ask me about prices, payment, safety, or Amharic phrases.",
 },
 "am": {
  "bad_weight": "እሽግ ከ0 ኪሎ በላይ መመዘን አለበት - ስንት ኪሎ ነው? ለምሳሌ *2 ኪሎ*፣ *500 ግራም*፣ *ግማሽ ኪሎ*።",
  "no_weight": "ክብደቱን አልያዝኩትም። እባክዎ እንደ *2 ኪሎ*፣ *500 ግራም* ወይም *ግማሽ ኪሎ* ብለው ይላኩ (ከፍተኛ {max} ኪሎ)።",
  "no_place": "ያንን ቦታ አላወቅኩትም። የማውቃቸው ቦታዎች፦ {places}።",
  "fixed": "ℹ️ “{typed}”ን እንደ **{name}** ተረድቻለሁ።",
  "alts": "ከዚያ ተነስተው በምትኩ ማድረስ የምንችልባቸው ቦታዎች፦ **{places}**።",
  "r_range": "ይቅርታ፣ ከ{a} ወደ {b} ማድረስ አልችልም። ድሮኑ ወደ ጣቢያው መመለስም ስላለበት አጠቃላይ በረራው ወደ **{rt} ኪ.ሜ** ነው፤ ምርጡ ድሮናችን ግን ዛሬ ባለው የአየር ሁኔታ በዚህ ክብደት ወደ **{rng} ኪ.ሜ** ብቻ መብረር ይችላል።",
  "r_battery": "ይቅርታ፣ ከ{a} ወደ {b} አሁን ማድረስ አልችልም፤ ከማድረስና ከመመለስ በኋላ ድሮኖቻችን **{left}%** ባትሪ ብቻ ይቀራቸዋል፣ ይህ ከ**{req}%** የደህንነት ተጠባባቂ ያነሰ ነው።",
  "r_weather": "ይቅርታ፣ በረራዎች ቆመዋል፦ ነፋሱ **{wind} ኪ.ሜ/ሰ**{rain} ነው፣ ይህ ከደህንነት ገደባችን (35 ኪ.ሜ/ሰ፤ ከዝናብ ጋር 25) በላይ ነው። አየሩ ሲሻሻል *እንደገና ሞክር* ይበሉ፣ ጥያቄዎን እንደገና እመለከታለሁ።",
  "r_blocked": "ይቅርታ፣ **{zone}** የበረራ ክልከላ ዞን ስለሆነ በውስጡ ማድረስ አልችልም። ከዞኑ ውጭ ያለ ቦታ ይምረጡ።",
  "r_capacity": "ይቅርታ፣ {w} ኪሎ ትልቁ ድሮናችን ከሚሸከመው ({max} ኪሎ) ይበልጣል። በትናንሽ እሽጎች ይከፋፍሉት።",
  "confirm_again": "ትዕዛዙን ከመስጠቴ በፊት እርግጠኛ መሆን እፈልጋለሁ። ልስጥ? ለማረጋገጥ **አዎ**፣ ለመተው **አይ** ይበሉ - ወይም የሚቀየር ነገር ይንገሩኝ።",
  "stale": "ያ የዋጋ ዝርዝር ጥቂት ደቂቃ አልፎታል፣ ስለዚህ እንደገና አረጋግጫለሁ፦\n\n",
  "q_price": "ዋጋ = 40 ብር + 7 ብር × {km} ኪ.ሜ + 10 ብር × {w} ኪሎ{x} ≈ **{price} ብር**። ትዕዛዙን ልስጥ? (**አዎ** / **አይ**)",
  "q_eta": "ከተላከ ወደ **{eta} ደቂቃ** ይወስዳል። ትዕዛዙን ልስጥ? (**አዎ** / **አይ**)",
  "retry_none": "እንደገና የምመለከተው ጥያቄ የለም። ምን ማድረስ ይፈልጋሉ?",
  "why_none": "በቅርቡ ያልተቀበልኩት ጥያቄ የለም። ምን መላክ እንደሚፈልጉ ይንገሩኝ!",
  "cancel_ask": "ትዕዛዝ **#{id}** ({item}፣ {price} ብር) በእርግጥ መሰረዝ ይፈልጋሉ? (**አዎ** / **አይ**)",
  "cancel_keep": "እሺ፣ ትዕዛዝ **#{id}**ን አቆይቼዋለሁ።",
  "draft_dropped": "እሺ፣ ጥያቄውን ትቼዋለሁ። ሌላ ነገር መላክ ከፈለጉ ይንገሩኝ።",
  "still_need": "አልገባኝም። {ask}",
  "welcome": "{g}፣ {name}! 👋 እኔ የስካይዴሊቨር ረዳትዎ ነኝ። **ምን** እንዲደርስ እና **የት** እንደሚደርስ ይንገሩኝ - ለምሳሌ፦ *ከቦሌ ወደ አዳማ 2 ኪሎ መድሃኒት ላክ።* በ**ቴሌብር**፣ በ**ሲቢኢ ብር** ወይም በጥሬ ገንዘብ መክፈል ይችላሉ። አማርኛና እንግሊዝኛ እናገራለሁ 🇪🇹",
  "greet": "{g}፣ {name}! 😊 ዛሬ ምን ማድረስ ይፈልጋሉ?",
  "ask_pickup": "ድሮኑ እቃውን ከየት ይውሰድ? (ለምሳሌ፦ ቦሌ፣ መርካቶ፣ ሰበታ)",
  "ask_dest": "እቃው የት ይድረስ?",
  "ask_weight": "እቃው ስንት ኪሎ ይመዝናል? ድሮኖቻችን እስከ {max} ኪሎ ይሸከማሉ።",
  "too_heavy": "ይቅርታ፣ {w} ኪሎ ድሮኖቻችን ከሚሸከሙት (ከፍተኛ {max} ኪሎ) ይበልጣል። በትናንሽ እሽጎች ቢከፋፍሉት?",
  "same": "የመውሰጃ እና የማድረሻ ቦታ አንድ ነው። እባክዎ የተለየ መድረሻ ይምረጡ።",
  "quote": "የማድረስ ዋጋ ዝርዝር፦\n\n- 📦 {item}፣ {w} ኪሎ{express}\n- 📍 {a} ➜ {b} ({km} ኪ.ሜ)\n- ⏱ ወደ **{eta} ደቂቃ**\n- 💰 **{price} ብር**\n\nትዕዛዙን ልስጥ? (**አዎ** / **አይ**) - ወይም ማንኛውንም ይቀይሩ፣ ለምሳሌ *አስቸኳይ አድርገው* ወይም *ወደ ዱከም*።",
  "express": " - ⚡ አስቸኳይ",
  "cant": "ይቅርታ፣ ይህን ማድረስ አሁን አንችልም፦ {why}።",
  "queued": "ሁሉም ድሮኖች አሁን ስራ ላይ ናቸው፤ ትዕዛዝዎ በሰልፍ ተይዟል። የAI ተቆጣጣሪው ድሮን እንደተለቀቀ በራሱ ይልካል።",
  "placed_pay": "✅ ትዕዛዝ **#{id}** ተፈጥሯል! ጠቅላላ **{price} ብር**። ድሮኑ እንዲላክ አሁን ይክፈሉ፦ ከታች ያለውን QR ኮድ በ**ቴሌብር** ወይም በ**ሲቢኢ ብር** መተግበሪያ ይቃኙ - ወይም *ሲደርስ በጥሬ ገንዘብ* ይበሉ።\n\n🔐 የማስረከቢያ ኮድ፦ **{code}**",
  "qr_telebirr": "ከታች ያለውን QR ኮድ በ**ቴሌብር** መተግበሪያ ይቃኙና **{price} ብር** ይክፈሉ (ትዕዛዝ #{id})። ክፍያው እንደደረሰ ድሮንዎን እልካለሁ።",
  "qr_cbebirr": "ከታች ያለውን QR ኮድ በ**ሲቢኢ ብር** መተግበሪያ ይቃኙና **{price} ብር** ይክፈሉ (ትዕዛዝ #{id})። ክፍያው እንደደረሰ ድሮንዎን እልካለሁ።",
  "placed": "🚁 ትዕዛዝ **#{id}** ተረጋግጧል! ድሮን **{drone}** እየመጣ ነው። የሚደርስበት ጊዜ ወደ {eta} ደቂቃ።\n\n🔐 የማስረከቢያ ኮድ፦ **{code}** - ለተቀባዩ ይስጡ።\n\nበቀጥታ ለመከታተል **ማድረስ ተከታተል** ይክፈቱ።",
  "placed_q": "✅ ትዕዛዝ **#{id}** ተረጋግጧል! {queued}\n\n🔐 የማስረከቢያ ኮድ፦ **{code}**\n\nለመከታተል **ማድረስ ተከታተል** ይክፈቱ።",
  "cod_note": "\n\n💵 ሲደርስ **{price} ብር** በጥሬ ገንዘብ ለመክፈል ዝግጁ ያድርጉ።",
  "paid": "✅ ክፍያ ደርሷል ({method}፣ ማጣቀሻ {ref})! ድሮን **{drone}** እየመጣ ነው - ወደ {eta} ደቂቃ።\n\n🔐 የማስረከቢያ ኮድ፦ **{code}**",
  "paid_q": "✅ ክፍያ ደርሷል ({method}፣ ማጣቀሻ {ref})! {queued}\n\n🔐 የማስረከቢያ ኮድ፦ **{code}**",
  "no_unpaid": "ክፍያ የሚጠብቅ ትዕዛዝ የለዎትም።",
  "pay_ok": "✅ አዎ - የትዕዛዝ **#{id}** ክፍያ ደርሷል ({method}፣ ማጣቀሻ {ref})።",
  "pay_cod": "ትዕዛዝ **#{id}** **ሲደርስ በጥሬ ገንዘብ** ይከፈላል - እቃው ሲደርስ {price} ብር ይክፈሉ።",
  "pay_wait": "ገና አልደረሰም - ትዕዛዝ **#{id}** አሁንም **{price} ብር** እየጠበቀ ነው። QR ኮዱን በቴሌብር ወይም በሲቢኢ ብር ይቃኙ፣ ወይም ሲደርስ በጥሬ ገንዘብ ይምረጡ።",
  "pay_help": "ለትዕዛዝዎ የምፈጥረውን QR ኮድ በ**ቴሌብር** ወይም በ**ሲቢኢ ብር** በመቃኘት መክፈል ይችላሉ፤ ወይም **ሲደርስ በጥሬ ገንዘብ** ይምረጡ። ክፍያው እንደተረጋገጠ ድሮኑ ይላካል።",
  "receipt": "🧾 **ደረሰኝ - ትዕዛዝ #{id}**\n- {item}፣ {w} ኪሎ\n- {a} ➜ {b}\n- **{price} ብር** በ{method} ({status})\n- ማጣቀሻ፦ {ref}",
  "no_receipt": "እስካሁን የተከፈለ ትዕዛዝ አላገኘሁም።",
  "code": "የትዕዛዝ **#{id}** የማስረከቢያ ኮድ **{code}** ነው - ለተቀባዩ ይስጡ።",
  "support": "ስለተፈጠረው ችግር ይቅርታ 🙏 ለድጋፍ ቡድናችን አሳውቄያለሁ - ወኪል በ**{phone}** ይደውልልዎታል።",
  "track": "ትዕዛዝ **#{id}** ({item})፦ {stage}።{extra}",
  "extra": " እድገት {p}%፣ ወደ {eta} ደቂቃ ቀርቷል።",
  "no_orders": "እስካሁን ምንም ትዕዛዝ የለዎትም። ምን መላክ እንደሚፈልጉ ይንገሩኝ!",
  "cancel_ok": "ትዕዛዝ **#{id}** ተሰርዟል።",
  "cancel_late": "ይቅርታ፣ እቃው ቀድሞ ስለተወሰደ መሰረዝ አይቻልም።",
  "cancel_none": "ሊሰረዝ የሚችል ትዕዛዝ የለዎትም።",
  "thanks": "ምንም አይደለም! 😊 ሌላ ማድረስ ከፈለጉ ይንገሩኝ።",
  "declined": "እሺ፣ ጥያቄውን ትቼዋለሁ። ሌላ ነገር መላክ ከፈለጉ ይንገሩኝ።",
  "nothing": "ለማረጋገጥ የሚጠብቅ ነገር የለም። ምን ማድረስ ይፈልጋሉ?",
  "orders": "ትዕዛዞችዎ፦",
  "reorder_none": "ለመድገም የቀደመ ትዕዛዝ የለዎትም።",
  "price": "ዋጋ = 40 ብር + 7 ብር በኪ.ሜ + 10 ብር በኪሎ፤ አስቸኳይ ማድረስ ×1.5። መውሰጃና መድረሻ ከነገሩኝ ትክክለኛ ዋጋ እነግርዎታለሁ።",
  "how": "ደህና ነኝ፣ ስለጠየቁ አመሰግናለሁ! 😊 እቃዎን ለማንቀሳቀስ ዝግጁ ነኝ - ምን እናድርስ?",
  "identity": "እኔ የስካይዴሊቨር የAI ማድረስ ረዳት ነኝ 🤖። ትዕዛዝዎን እቀበላለሁ፣ ዋጋ እነግርዎታለሁ፣ ክፍያ (ቴሌብር / ሲቢኢ ብር / በጥሬ ገንዘብ) እቀበላለሁ፣ የAI ተቆጣጣሪውም ድሮን ይልካል። አማርኛና እንግሊዝኛ እናገራለሁ።",
  "bye": "ደህና ሁኑ! 👋 ማድረስ በፈለጉ ጊዜ ተመልሰው ይምጡ።",
  "coverage": "በእነዚህ አካባቢዎች መካከል እናደርሳለን፦ {places}። ረጅም መንገዶች በድሮኑ የበረራ ክልልና ባትሪ ይወሰናሉ።",
  "hours": "በማንኛውም ሰዓት፣ ቀንና ሌሊት ማዘዝ ይችላሉ። ነፋስ ወይም ዝናብ ለበረራ አስተማማኝ ካልሆነ በረራዎች በራስ-ሰር ይቆማሉ።",
  "safety": "ደህንነት ቅድሚያ 🛡️፦ ድሮኖቻችን የበረራ ክልከላ ዞኖችን ያልፋሉ፣ የባትሪ ተጠባባቂ ይይዛሉ፣ ባልተመቸ የአየር ሁኔታ አይበሩም፤ እቃዎ የሚሰጠው በ4 አሃዝ የማስረከቢያ ኮድ ብቻ ነው።",
  "how_it": "እንዴት እንደሚሰራ፦\n1. ምን እና የት እንደሚደርስ ይንገሩኝ\n2. ዋጋና ሰዓት እነግርዎታለሁ - ያረጋግጣሉ\n3. በቴሌብር / ሲቢኢ ብር QR ወይም በጥሬ ገንዘብ ይክፈሉ\n4. የAI ተቆጣጣሪው ምርጡን ድሮን መርጦ ከክልከላ ዞኖች ዞሮ ይልካል\n5. በቀጥታ ይከታተሉ፣ በኮድዎ ይረከቡ 🔐",
  "limits": "እያንዳንዱ ትዕዛዝ እስከ **{max} ኪሎ** (አንድ እሽግ) ይይዛል። የሚከብድ ከሆነ በበርካታ ትዕዛዞች ይከፋፍሉት።",
  "speed": "የተለመደ የከተማ ውስጥ ማድረስ ከ10-25 ደቂቃ ይወስዳል፤ ረጅም መንገድ ይረዝማል። ትክክለኛውን ሰዓት በዋጋ ዝርዝሩ ውስጥ ያገኛሉ።",
  "weather": "የአየር ሁኔታ አሁን፦ ነፋስ {wind} ኪ.ሜ/ሰ{rain}። {status}",
  "w_ok": "በረራዎች እየሰሩ ነው ✅", "w_no": "በረራዎች እስኪሻሻል ድረስ ቆመዋል ⚠️", "rain": "፣ ዝናብ",
  "phrase_h": "ጠቃሚ የአማርኛ ሐረጎች 🇪🇹", "phrase_cols": "| English | አማርኛ | አነባበብ |",
  "what": "አልገባኝም። ለምሳሌ፦ *ከመርካቶ ወደ ቦሌ 2 ኪሎ ምግብ ላክ* ይበሉ - ወይም ስለ ዋጋ፣ ክፍያ፣ ደህንነት ወይም የአማርኛ ሐረጎች ይጠይቁኝ።",
 },
}
FAQ = {"how_are_you": "how", "identity": "identity", "bye": "bye", "hours": "hours", "safety": "safety",
       "howitworks": "how_it", "limits": "limits", "speed": "speed", "pay_help": "pay_help", "price": "price"}


def tr(lang, key, **kw):
    return T[lang][key].format(**kw)


def welcome(customer, lang):
    return tr(lang, "welcome", g=ethiopia.greeting(lang), name=customer["name"])


def _item_name(item, lang):
    return ITEM_AM.get(item, item) if lang == "am" else item


def _method_name(m, lang):
    return payments.METHODS.get(m, {"en": m or "-", "am": m or "-"})["am" if lang == "am" else "en"]


_EDIT_NUM = re.compile(r"(?:make it|change(?: it)? to|actually|instead|it is|it's|ወደ|አድርገው|ነው)\s*(\d+(?:[.,]\d+)?)\s*$")


def _weight(t, awaiting):
    w = slots.parse_weight(t, awaiting)
    if w is None and awaiting == "confirm":                  # "make it 3" while looking at a quote
        m = _EDIT_NUM.search(slots.normalize(t).strip(" .!"))
        if m:
            w = float(m.group(1).replace(",", "."))
    return w


def extract(t, awaiting=None):
    t = slots.normalize(t)
    prio = "High" if re.search(r"urgent|express|asap|fast|quick|emergency|አስቸኳይ|በፍጥነት|ፈጣን", t) else None
    return {"item": slots.find_item(t), "weight": _weight(t, awaiting), "priority": prio, **route_from_text(t)}


def pay_method(t):
    if re.search(r"telebirr|tele ?birr|ቴሌብር|ቴሌ ብር", t):
        return "telebirr"
    if re.search(r"\bcbe\b|cbe ?birr|ሲቢኢ|ንግድ ባንክ|commercial bank", t):
        return "cbebirr"
    if re.search(r"\bcash\b|\bcod\b|በጥሬ|ሲደርስ|በእጅ|ጥሬ ገንዘብ", t):
        return "cod"
    return None


def _stage_text(o, lang):
    return STAGE[o["stage"]][lang == "am"].format(d=o.get("drone") or "")


def _track_reply(o, lang):
    extra = tr(lang, "extra", p=round(o["progress"]), eta=round(o["eta_min"])) if o.get("eta_min") else ""
    return tr(lang, "track", id=o["order_id"], item=_item_name(o["item"], lang), stage=_stage_text(o, lang), extra=extra)


def _ask(ctx, lang):
    d = ctx["draft"]
    for slot, key in (("pickup", "ask_pickup"), ("dest", "ask_dest"), ("weight", "ask_weight")):
        if d.get(slot) is None:
            ctx["awaiting"] = slot
            return tr(lang, key, max=f"{MAX_KG:g}")
    return None


def _refusal(q, lang, d):
    """Explain WHY a request was refused, with the numbers behind it, and offer places we can serve instead."""
    r, det = q["reason"], q.get("detail") or {}
    a, b = label(d["pickup"], lang), label(d["dest"], lang)
    if r == "range" and det:
        msg = tr(lang, "r_range", a=a, b=b, rt=round(det["round_trip_km"]), rng=round(det["usable_range_km"]))
    elif r == "battery" and det:
        msg = tr(lang, "r_battery", a=a, b=b, left=f"{max(det['battery_after'], 0):.0f}", req=f"{det['required']:.0f}")
    elif r == "weather" and det:
        msg = tr(lang, "r_weather", wind=f"{det['wind']:.0f}", rain=tr(lang, "rain") if det["rain"] else "")
    elif r == "blocked" and det:
        msg = tr(lang, "r_blocked", zone=det["zone"])
    elif r in ("capacity", "too_heavy") and det:
        msg = tr(lang, "r_capacity", w=f"{det['payload']:g}", max=f"{det['max_capacity']:g}")
    else:
        msg = tr(lang, "cant", why=REASON.get(r, REASON["battery"])[lang == "am"])
    if q.get("alternatives"):
        msg += " " + tr(lang, "alts", places=", ".join(label(p, lang) for p in q["alternatives"]))
    return msg


def _quote_reply(ctx, lang, trace, prefix=""):
    d = ctx["draft"]
    if d["pickup"] == d["dest"]:
        d["dest"], ctx["awaiting"] = None, "dest"
        return tr(lang, "same")
    if d["weight"] <= 0:
        d["weight"], ctx["awaiting"] = None, "weight"
        return tr(lang, "bad_weight")
    if d["weight"] > MAX_KG:
        w, d["weight"], ctx["awaiting"] = d["weight"], None, "weight"
        return tr(lang, "too_heavy", w=f"{w:g}", max=f"{MAX_KG:g}")
    q = orders.quote(d["pickup"], d["dest"], d["weight"], d.get("priority") or "Normal")
    trace.append({"tool": "quote_delivery", "args": dict(d), "result": q})
    if not q["ok"]:
        ctx["last_refusal"] = (q, dict(d))
        why = _refusal(q, lang, d)
        r = q["reason"]
        if r in ("range", "blocked", "battery"):          # keep the details, just ask for another place
            d["dest"], ctx["awaiting"] = None, "dest"
            return why + " " + tr(lang, "ask_dest")
        if r in ("capacity", "too_heavy"):
            d["weight"], ctx["awaiting"] = None, "weight"
            return why
        if r == "weather":                                # temporary: remember the request so "try again" re-checks it
            ctx["retry_draft"] = dict(d)
        ctx.pop("draft", None), ctx.pop("awaiting", None)
        return why
    ctx["quote"], ctx["awaiting"], ctx["quote_ts"] = q, "confirm", time.time()
    ctx["last_pickup"], ctx["last_dest"] = d["pickup"], d["dest"]
    ctx.pop("retry_draft", None)
    ctx.pop("last_refusal", None)
    msg = tr(lang, "quote", item=_item_name(d.get("item") or "package", lang), w=f"{d['weight']:g}", a=label(d["pickup"], lang),
             b=label(d["dest"], lang), km=q["km"], eta=q["eta_min"], price=q["price"],
             express=T[lang]["express"] if d.get("priority") == "High" else "")
    notes = [tr(lang, "fixed", typed=ty, name=label(n, lang)) for n, ty in (ctx.get("fixed") or {}).items() if n in (d["pickup"], d["dest"])]
    return prefix + (("\n".join(notes) + "\n\n") if notes else "") + msg + ("\n\n_" + tr(lang, "queued") + "_" if q["queued"] else "")


def _released_reply(order_id, lang, cod=False, price=None):
    o = orders.order_info(order_id)
    code = o["code"]
    if o["stage"] == "queued":
        msg = tr(lang, "placed_q", id=order_id, queued=tr(lang, "queued"), code=code)
    else:
        msg = tr(lang, "placed", id=order_id, drone=o["drone"], eta=round(o["eta_min"] or 0), code=code)
    return msg + (tr(lang, "cod_note", price=f"{(price or o['price']):.0f}") if cod else "")


def payment_received_message(order_id, lang):
    """Shown in the chat when the customer's QR payment is confirmed."""
    o = orders.order_info(order_id)
    p = payments.get_payment(order_id) or {}
    m = _method_name(p.get("method"), lang)
    if o["stage"] == "queued":
        return tr(lang, "paid_q", method=m, ref=p.get("ref"), queued=tr(lang, "queued"), code=o["code"])
    return tr(lang, "paid", method=m, ref=p.get("ref"), drone=o["drone"], eta=round(o["eta_min"] or 0), code=o["code"])


def _phrasebook(lang):
    rows_ = "\n".join(f"| {e} | **{a}** | _{s}_ |" for e, a, s in PHRASES)
    return tr(lang, "phrase_h") + "\n\n" + tr(lang, "phrase_cols") + "\n|---|---|---|\n" + rows_


_SLOTS = ("pickup", "dest", "weight")
_INFO = set(FAQ) | {"weather", "coverage", "phrasebook", "help", "thanks", "greet"}


def _clear_draft(ctx):
    for k in ("draft", "quote", "awaiting", "quote_ts", "fixed", "last_refusal"):
        ctx.pop(k, None)


def _with_ask(ctx, lang, msg):
    """After answering a side question in the middle of an order, ask for the missing detail again."""
    if ctx.get("draft") is not None and ctx.get("awaiting") in _SLOTS:
        return msg + "\n\n" + _ask(ctx, lang)
    return msg


def _changes(ex, t):
    return bool(ex["weight"] or ex["pickup"] or ex["dest"] or ex["others"] or chat_nlu.priority_cue(t))


def run_offline(text, ctx, customer):
    lang = chat_nlu.sticky_lang(text, detect_lang(text), ctx)
    t = slots.normalize(text).strip()
    trace = []
    cid = customer["id"]
    awaiting = ctx.get("awaiting")
    my = orders.customer_orders(cid)
    unpaid = next((o for o in my if o["stage"] == "awaiting_payment"), None)
    aff = slots.affirmation(t)

    # --- confirming a cancellation (an order is only cancelled after an explicit yes)
    if awaiting == "cancel_confirm":
        oid = ctx.pop("cancel_order", None)
        ctx.pop("awaiting", None)
        awaiting = None
        if oid and aff == "yes":
            r = orders.cancel_order(cid, oid)
            trace.append({"tool": "cancel_order", "args": {"order_id": oid}, "result": r})
            if "cancelled" in r:
                ctx.pop("pay_order", None)
                return tr(lang, "cancel_ok", id=oid), trace
            return tr(lang, "cancel_late" if r.get("error") == "too_late" else "cancel_none"), trace
        if oid and aff in ("no", "hedge"):
            return tr(lang, "cancel_keep", id=oid), trace

    # --- confirming a quote: ONLY a plain yes places the order ('ok but make it 3 kg' is a change, not a confirmation)
    if awaiting == "confirm" and ctx.get("draft"):
        if aff == "yes":
            if time.time() - ctx.get("quote_ts", 0) > QUOTE_TTL:
                return _quote_reply(ctx, lang, trace, prefix=tr(lang, "stale")), trace
            d = ctx["draft"]
            r = orders.create_order(cid, d.get("item") or "package", d["pickup"], d["dest"], d["weight"], d.get("priority") or "Normal")
            trace.append({"tool": "place_order", "args": dict(d), "result": r})
            _clear_draft(ctx)
            if "error" in r:
                return _refusal({"reason": r["reason"], "detail": r.get("detail")}, lang, d), trace
            ctx["last_order"] = ctx["pay_order"] = ctx["placed"] = r["order_id"]
            return tr(lang, "placed_pay", id=r["order_id"], price=f"{r['price']:.0f}", code=r["code"]), trace
        if aff == "no":
            _clear_draft(ctx)
            return tr(lang, "declined"), trace
        if aff == "hedge":
            return tr(lang, "confirm_again"), trace
        ex0 = extract(t, awaiting)
        if not _changes(ex0, t) and ctx.get("quote"):                     # questions about the quote itself
            q, d = ctx["quote"], ctx["draft"]
            if slots.PRICE_CUE.search(t):
                return tr(lang, "q_price", km=q["km"], w=f"{d['weight']:g}", price=q["price"],
                          x=" × 1.5 (express)" if d.get("priority") == "High" else ""), trace
            if slots.ETA_CUE.search(t):
                return tr(lang, "q_eta", eta=q["eta_min"]), trace

    # --- a draft in progress is dropped by 'no' / 'cancel' (it must never cancel a real order by accident)
    if ctx.get("draft") is not None and awaiting in _SLOTS and (aff == "no" or re.fullmatch(r"(cancel|stop|ተወው|ሰርዝ)( it)?[.!]*", t)):
        _clear_draft(ctx)
        return tr(lang, "draft_dropped"), trace

    # --- choosing how to pay for an order that waits for payment
    meth = pay_method(t)
    if meth and unpaid and awaiting != "confirm":
        oid = unpaid["order_id"]
        if meth == "cod":
            payments.choose_cod(oid)
            trace.append({"tool": "pay_cash_on_delivery", "args": {"order_id": oid}, "result": "ok"})
            ctx.pop("pay_order", None)
            ctx["placed"] = oid
            return _released_reply(oid, lang, cod=True, price=unpaid["price"]), trace
        payments.start(oid, meth)
        ctx["pay_order"] = oid
        trace.append({"tool": "start_payment", "args": {"order_id": oid, "method": meth}, "result": "qr"})
        return tr(lang, "qr_" + meth, id=oid, price=f"{unpaid['price']:.0f}"), trace

    ex = extract(t, awaiting)
    if ex["fixed"]:
        ctx.setdefault("fixed", {}).update(ex["fixed"])
    # --- "try again" after a weather refusal, "why?" after any refusal
    if not _changes(ex, t) and awaiting != "confirm":
        if slots.RETRY_CUE.search(t) and ctx.get("retry_draft"):
            ctx["draft"] = ctx.pop("retry_draft")
            return _quote_reply(ctx, lang, trace), trace
        if slots.WHY_CUE.search(t) and ctx.get("last_refusal"):
            q_, d_ = ctx["last_refusal"]
            return _refusal(q_, lang, d_), trace
    # --- "again" / "same as last time" (optionally with a change: "again but to Dukem")
    if slots.REPEAT_CUE.search(t) and not slots.RETRY_CUE.search(t) and my and awaiting != "confirm":
        o = my[0]
        d = ctx["draft"] = {"item": o["item"], "pickup": o["pickup"], "dest": o["dest"], "weight": o["weight_kg"],
                            "priority": o["priority"] if o["priority"] == "High" else None}
        for k in ("item", "weight", "priority", "pickup", "dest"):
            if ex[k] is not None:
                d[k] = ex[k]
        for p_ in ex["others"]:
            d[chat_nlu.role_cue(t) or "dest"] = p_
        return _quote_reply(ctx, lang, trace), trace
    # --- "from there": the pickup is where the last delivery went
    if slots.THERE_CUE.search(t) and ctx.get("last_dest") and ex["pickup"] is None:
        ex["pickup"] = ctx["last_dest"]
    # --- tweak a pending quote: "make it express", "no rush"
    if ctx.get("draft") and awaiting == "confirm":
        pr = chat_nlu.priority_cue(t)
        if pr:
            ctx["draft"]["priority"] = "High" if pr == "High" else None
            if not (ex["pickup"] or ex["dest"] or ex["weight"] or ex["others"]):
                return _quote_reply(ctx, lang, trace), trace
    intent, conf, _ = nlu.classify_customer(t)
    has_entities = any(ex[k] for k in ("pickup", "dest", "weight", "item")) or ex["others"]
    side_question = intent in _INFO and conf >= 0.6 and not _changes(ex, t)
    if has_entities and not side_question and (ctx.get("draft") or awaiting in _SLOTS or intent in ("order", "price") or conf < 0.45):
        d = ctx.setdefault("draft", {})
        for k in ("item", "weight", "priority", "pickup", "dest"):
            if ex[k] is not None:
                d[k] = ex[k]
        for p in ex["others"]:
            slot = awaiting if awaiting in ("pickup", "dest") else (chat_nlu.role_cue(t) or ("dest" if d.get("dest") is None else "pickup"))
            d[slot] = p
        if any(d.get(k) for k in _SLOTS):
            return (_ask(ctx, lang) or _quote_reply(ctx, lang, trace)), trace
    # --- still waiting for a detail and this message did not give it: say so instead of a generic answer
    if awaiting in _SLOTS and ctx.get("draft") is not None and not has_entities and not (intent in _INFO and conf >= 0.6):
        if awaiting == "weight":
            return tr(lang, "no_weight", max=f"{MAX_KG:g}"), trace
        if len(t.split()) <= 3:
            return tr(lang, "no_place", places=", ".join(label(p, lang) for p in PLACES)), trace
        return tr(lang, "still_need", ask=_ask(ctx, lang)), trace
    if conf < 0.3:
        return tr(lang, "what"), trace

    if intent == "order":
        ctx["draft"] = ctx.get("draft") or {}
        if ex["item"]:
            ctx["draft"]["item"] = ex["item"]
        return _ask(ctx, lang), trace
    if intent == "greet":
        return tr(lang, "greet", g=ethiopia.greeting(lang), name=customer["name"]), trace
    if intent in FAQ:
        return _with_ask(ctx, lang, tr(lang, FAQ[intent], max=f"{MAX_KG:g}")), trace
    if intent == "help":
        return welcome(customer, lang), trace
    if intent == "thanks":
        return tr(lang, "thanks"), trace
    if intent == "phrasebook":
        return _phrasebook(lang), trace
    if intent == "coverage":
        return _with_ask(ctx, lang, tr(lang, "coverage", places=", ".join(label(p, lang) for p in PLACES))), trace
    if intent == "weather":
        w = get_weather()
        return tr(lang, "weather", wind=f"{w['wind_kmh']:.0f}", rain=tr(lang, "rain") if w["rain"] else "",
                  status=tr(lang, "w_no" if w["grounded"] else "w_ok")), trace
    if intent == "pay_now":
        if not unpaid:
            return tr(lang, "no_unpaid"), trace
        ctx["pay_order"] = unpaid["order_id"]
        m_ = unpaid["pay_method"] if unpaid["pay_method"] in ("telebirr", "cbebirr") else "telebirr"
        payments.start(unpaid["order_id"], m_)
        return tr(lang, "qr_" + m_, id=unpaid["order_id"], price=f"{unpaid['price']:.0f}"), trace
    if intent == "pay_status":
        o = my[0] if my else None
        if not o:
            return tr(lang, "no_orders"), trace
        if o["pay_status"] == "Paid":
            p = payments.get_payment(o["order_id"])
            return tr(lang, "pay_ok", id=o["order_id"], method=_method_name(p["method"], lang), ref=p["ref"]), trace
        if o["pay_status"] == "COD":
            return tr(lang, "pay_cod", id=o["order_id"], price=f"{o['price']:.0f}"), trace
        return tr(lang, "pay_wait", id=o["order_id"], price=f"{o['price']:.0f}"), trace
    if intent == "receipt":
        o = next((x for x in my if x["pay_status"] in ("Paid", "COD")), None)
        if not o:
            return tr(lang, "no_receipt"), trace
        p = payments.get_payment(o["order_id"])
        return tr(lang, "receipt", id=o["order_id"], item=_item_name(o["item"], lang), w=f"{o['weight_kg']:g}", a=label(o["pickup"], lang),
                  b=label(o["dest"], lang), price=f"{o['price']:.0f}", method=_method_name(p["method"], lang),
                  status=p["status"], ref=p["ref"]), trace
    if intent == "code":
        o = orders.active_order(cid) or (my[0] if my else None)
        return (tr(lang, "code", id=o["order_id"], code=o["code"]) if o else tr(lang, "no_orders")), trace
    if intent == "support":
        log_event("SUPPORT", f"Customer {customer['name']} ({customer['phone']}): {text[:160]}")
        trace.append({"tool": "support_ticket", "args": {"phone": customer["phone"]}, "result": "logged"})
        return tr(lang, "support", phone=customer["phone"]), trace
    if intent == "reorder":
        if not my:
            return tr(lang, "reorder_none"), trace
        o = my[0]
        ctx["draft"] = {"item": o["item"], "pickup": o["pickup"], "dest": o["dest"], "weight": o["weight_kg"],
                        "priority": o["priority"] if o["priority"] == "High" else None}
        return _quote_reply(ctx, lang, trace), trace
    if intent == "track":
        n = re.search(r"(?:order|ትዕዛዝ|#)\s*#?(\d+)", t)
        o = orders.order_info(int(n.group(1)), cid) if n else (orders.active_order(cid) or (my[0] if my else None))
        if not o or "error" in o:
            return tr(lang, "no_orders"), trace
        trace.append({"tool": "track_order", "args": {}, "result": o})
        return _track_reply(o, lang), trace
    if intent == "cancel":
        n = re.search(r"(?:order|ትዕዛዝ|#)\s*#?(\d+)", t)
        o = orders.order_info(int(n.group(1)), cid) if n else orders.active_order(cid)
        if not o or "error" in o:
            return tr(lang, "cancel_none"), trace
        ctx["awaiting"], ctx["cancel_order"] = "cancel_confirm", o["order_id"]
        return tr(lang, "cancel_ask", id=o["order_id"], item=_item_name(o["item"], lang), price=f"{o['price']:.0f}"), trace
    if intent == "my_orders":
        if not my:
            return tr(lang, "no_orders"), trace
        cur = "ብር" if lang == "am" else "ETB"
        lines = [f"- **#{o['order_id']}** {_item_name(o['item'], lang)} - {label(o['pickup'], lang)} ➜ {label(o['dest'], lang)} - "
                 f"{_stage_text(o, lang)} - {o['price']:.0f} {cur}" for o in my[:8]]
        return tr(lang, "orders") + "\n" + "\n".join(lines), trace
    if intent == "yes":
        return tr(lang, "nothing"), trace
    return tr(lang, "what"), trace


# ------------------------------------------------------------------ Claude mode
def _system(customer, ui_lang):
    places = "; ".join(f"{n} ({', '.join(PLACES_AM.get(n, []))})" for n in PLACES)
    return (
        f"You are the delivery assistant of SkyDeliver, an AI drone delivery service in Ethiopia (currency: ETB / ብር). The customer is "
        f"{customer['name']} (phone {customer['phone']}). ALWAYS reply in the language the customer writes in: Amharic (አማርኛ, Ethiopic script) "
        f"or English; if they write Amharic in Latin letters, answer in Amharic script; if unsure use {'Amharic' if ui_lang == 'am' else 'English'}. "
        f"You can chat about anything related to the service (prices, safety, areas, hours, weather, payment, how it works), do small talk, and teach "
        f"Amharic phrases when asked. Delivery goal: learn WHAT, FROM, TO and weight in kg (max {MAX_KG:g}); ask for missing details one at a time. "
        "Then call quote_delivery, show price, distance and ETA, and ask the customer to confirm; if they change something, quote again. "
        "Call place_order ONLY after the customer clearly said yes to the exact quote you showed; 'maybe', 'I think so', a question, or a yes together with a change (\"ok but 3 kg\") is NOT a confirmation - quote again or ask yes/no. "
        "Ask for confirmation before cancel_order. Customers may misspell places or write numbers in Amharic (ሁለት ኪሎ ተኩል = 2.5 kg, 500 ግራም = 0.5 kg): read them carefully and say what you understood. "
        "When quote_delivery refuses, explain the real reason with its numbers (detail) and offer the alternatives it returns; never just say you cannot. "
        "place_order creates the order AWAITING PAYMENT: the drone is dispatched only after payment. Tell the customer to scan the QR code shown below "
        "your message with the Telebirr or CBE Birr app (the app shows it automatically), or choose cash on delivery (call pay_cash_on_delivery). "
        "Use start_payment to switch the QR between telebirr and cbebirr. Use payment_status, track_order, cancel_order, my_orders as needed. "
        "Never invent prices, statuses or payments - use tools. Pricing: 40 ETB + 7 ETB/km + 10 ETB/kg, express x1.5 (priority High). "
        "Be warm, concise, use emojis sparingly. Places (English / Amharic): " + places + ".")


def _state_note(cid, ctx):
    """Tell Claude what the customer already has, so it never asks for order ids or re-quotes."""
    try:
        my = orders.customer_orders(cid)[:3]
    except Exception:
        return ""
    if not my:
        return "\n\nCurrent state: the customer has no orders yet."
    lines = [f"#{o['order_id']} {o['item']} {o['pickup']}->{o['dest']} {o['price']:.0f} ETB stage={o['stage']} pay={o.get('pay_status')}"
             for o in my]
    unpaid = [o for o in my if o["stage"] == "awaiting_payment"]
    hint = f" Order #{unpaid[0]['order_id']} is awaiting payment - remind the customer to pay." if unpaid else ""
    return "\n\nCurrent state (latest orders): " + "; ".join(lines) + "." + hint


def run_claude(history, api_key, ctx, customer, ui_lang):
    import anthropic
    client = anthropic.Anthropic(api_key=api_key, max_retries=3, timeout=45)
    tools_, schemas = customer_tools.build(customer["id"], ctx)
    msgs = [{"role": m["role"], "content": m["content"]} for m in history[-20:]]
    while msgs and msgs[0]["role"] != "user":
        msgs.pop(0)
    system = _system(customer, ui_lang) + _state_note(customer["id"], ctx)
    trace = []
    for _ in range(8):
        r = client.messages.create(model=MODEL, max_tokens=1200, system=system, tools=schemas, messages=msgs)
        if r.stop_reason != "tool_use":
            return "".join(b.text for b in r.content if b.type == "text"), trace
        msgs.append({"role": "assistant", "content": r.content})
        results = []
        for b in r.content:
            if b.type == "tool_use":
                try:
                    out = tools_[b.name](**dict(b.input))
                except Exception as e:
                    out = {"error": str(e)}
                trace.append({"tool": b.name, "args": dict(b.input), "result": out})
                results.append({"type": "tool_result", "tool_use_id": b.id, "content": json.dumps(out, default=str)})
        msgs.append({"role": "user", "content": results})
    return "…", trace


def respond(history, customer, api_key=None, ctx=None, ui_lang="en"):
    ctx = ctx if ctx is not None else {}
    ctx["last_user"] = history[-1]["content"] if history else ""
    if api_key:
        try:
            reply, trace = run_claude(history, api_key, ctx, customer, ui_lang)
            return reply, trace, "Claude"
        except Exception as e:
            reply, trace = run_offline(history[-1]["content"], ctx, customer)
            return f"_(Claude unavailable: {type(e).__name__} - built-in assistant answering)_\n\n{reply}", trace, "Built-in"
    reply, trace = run_offline(history[-1]["content"], ctx, customer)
    return reply, trace, "Built-in"
