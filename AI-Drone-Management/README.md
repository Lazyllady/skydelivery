# SkyDeliver - AI Drone Delivery (Python + Streamlit)

Customers tell the AI **what** to deliver and **where** (English or አማርኛ). The AI controller picks and routes a drone,
flies it, and the customer tracks it live and receives with a delivery code.

## Run
```
python -m venv venv
venv\Scripts\activate            (Mac/Linux: source venv/bin/activate)
python -m pip install -r requirements.txt
python -m streamlit run app.py
```
If pip/venv are blocked on your PC, skip the venv and run: `python -m pip install --user -r requirements.txt`.

## Two portals (sign-in page)
- **Customer / ደንበኛ**: name + phone -> chat with the AI, quick order form, live tracking, order history (UI in English or አማርኛ)
- **Operator**: `admin` / `admin123` -> dashboard, fleet, orders, AI decision engine, **AI Controller**, tracking, reports, ops assistant

## Demo (2 minutes)
1. Sign in as a customer, type: `Send 2 kg of medicine from Bole to Adama` (or `ከቦሌ ወደ አዳማ 2 ኪሎ መድሃኒት ላክ`)
2. Answer the AI's questions, confirm with `yes` / `አዎ` -> order placed, drone dispatched
3. Open **Track delivery** - the drone flies live (around no-fly zones) -> delivered, enter the code
4. Sign in as operator in another browser -> see the order, revenue, controller log, change weather

## Code map
- `app.py` operator portal + sign-in | `customer_portal.py` customer portal | `ui.py` look & feel | `maps.py` maps
- `ai/customer_agent.py` bilingual customer agent (built-in NLU, or Claude with an API key)
- `ai/controller.py` optimal dispatch, autopilot, safety, maintenance risk | `ai/planner.py` no-fly routing
- `ai/engine.py` battery ML model + scoring | `ai/nlu.py` intent classifiers | `modules/orders.py` quotes, orders, tracking

Optional: paste an Anthropic API key in the sidebar for free-form Claude understanding in both languages.

## Customer chatbot (Amharic / English) - v2

- **Payments:** after the customer confirms a quote the order is created *awaiting payment*; a **Telebirr / CBE Birr QR code**
  appears in the chat (or in *Track delivery*) and the drone is dispatched automatically once payment is confirmed. *Cash on delivery*
  releases the order immediately. Receipts, payment status and delivery code can be asked for in chat.
  The wallet is a **simulation** (`modules/payments.py`, demo PIN = any 4+ digits); to go live, replace `payments.confirm()` with a
  verified Telebirr / CBE Birr webhook.
- **Smarter chat:** typo-tolerant places ("adma", "merkto", "debrezeit"), quote editing ("make it express", "no rush",
  "change destination to Dukem", "actually 3 kg"), a refused quote keeps your details and just asks for another place,
  the reply language stays Amharic/English for short answers like "ok", FAQs, small talk, Amharic phrasebook.
- **Claude mode** (optional API key in the sidebar): retries + timeout, last 20 messages only, live order state in the prompt.
- New files: `ai/chat_nlu.py`, `modules/payments.py`, `ethiopia.py`. Install new dependency: `pip install -r requirements.txt`.

## Upgrade: phases 1-2 (data foundation + simulation core)

**Run the tests:** `python -m pip install pytest` then `python -m pytest tests -q`

- **Database-driven geography:** `places` (cities/neighborhoods incl. Bole, Piassa, Megenagna, Kazanchis, Mexico, Bulbula, Adama,
  Bishoftu, Hawassa, Dire Dawa), `stations` (warehouses), `zones` (no-fly zones, building clusters, temporary blockages).
  Add or remove them in the operator page **Map Data & Simulation**. `PLACES` / `NO_FLY` in `database/db.py` are now loaded from these tables.
- **Product catalog** (`modules/catalog.py`, operator page **Product Catalog**): categories and products with weight, dimensions,
  delivery requirements and handling restrictions (max wind, no express in rain). Weights/sizes are simulated defaults.
- **Customers** store name, phone, house number, city, area, specific address and (simulated) coordinates separately; editable in the portal sidebar.
- **Every drone has a home station.** After delivery it flies back and is only "Returned" when it reaches that station.
- **Battery check covers delivery AND return** (`ai/engine.py`).
- **A\* route planning** (`ai/astar.py`) around no-fly zones, building clusters and temporary blockages.
- **Simulation clock** (`simulation/clock.py`): simulated seconds = real seconds x speed (0 pauses). Flights are stepped in 200 m steps by
  `simulation/flight.py`, a state machine: Assigned -> In Transit -> Arrived -> Delivered -> Returning -> Returned to Warehouse.
  Hazard on the route -> re-plan with A\*; delivery point becomes no-fly / no safe route / battery too low -> abort and fly home (or emergency landing).
  The clock only advances while a page is polling.
- All positions are **simulated GPS**. No real drone, GPS receiver, payment network or flight is connected.
- Environment gusts are a deterministic, time-seeded model (not random movement); the battery model is trained on simulated data.

## Upgrade: phase 3 (customer live tracking)

- **Tracking page** (`customer_portal.py`, `modules/orders.py: tracking_data / display_status`): status Preparing -> Assigned -> In Transit -> Arrived ->
  Delivered -> Returning -> Returned to Warehouse, drone id, current simulated position (+ nearest named place), distance traveled and remaining
  (delivery leg and return leg tracked separately), estimated time (simulated minutes and about how many real seconds at the current speed), battery,
  delivery progress and return-to-warehouse status. Every number is computed from the simulation state. English and Amharic.
- **Live map** (`maps.py: build_tracking_map`): warehouse, delivery location, completed / remaining / planned-return routes, restricted zones,
  building clusters and the drone, which glides between updates. The panel is a Streamlit fragment that re-runs every 2 s, so the page is not reloaded;
  polling stops once the drone is back. Customers can only open their own orders.
- **Safe-decision messages:** if the AI aborts a delivery (blocked, no-fly zone, low battery) the customer is told and the order is re-queued.

## Upgrade: phase 4 (advanced AI, operator page **AI Lab**)

- **Anomaly detection** (`ai/anomaly.py`): Isolation Forest plus an upper limit on battery-drain ratio. Outbound flights abort; the drone goes to Maintenance.
- **Q-learning** (`ai/qlearning.py`): tabular, compared with A* for study. Real flights still use A*.
- **Multi-agent deconfliction** (`ai/coordination.py`): close drones are put on different altitude layers (climb energy not modelled).
- All training data and faults are simulated.

## Upgrade: phase 5

Operator page **AI Performance** (`modules/evaluation.py`); algorithm write-ups in `docs/AI_ALGORITHMS.md`.

## Upgrade: phase 6 (customer AI agent + explainable decision engine)

**Customer agent** (`ai/slots.py`, `ai/places.py`, `ai/chat_nlu.py`, `ai/customer_agent.py`)
- **Amharic:** spelling variants are unified (መድኃኒት = መድሃኒት, ሠ = ሰ, ዐ = አ), Ethiopic digits (፪ ኪሎ), number words (ሁለት ኪሎ ተኩል = 2.5 kg, ግማሽ ኪሎ = 0.5 kg),
  Latin-letter Amharic (`hulet kilo`), and misspelled Amharic places (ከሰባታ -> Sebeta). Plain "ቦሌ" is now the Bole area, not the airport.
- **Weights:** `2,5kg`, `500 gram`, `half a kilo`, `two and a half kg`, `1/2 kg`; "5 km" is never read as a weight; a bare number is a weight only when the agent asked for one.
- **Spelling:** places (Latin and Amharic) and items (`medcine`) are fuzzy-matched, and the quote tells the customer what was understood ("I read “merkto” as Merkato").
- **No accidental orders:** an order is created only from a *plain* yes to a fresh quote. `ok but make it 3 kg`, `yes to Dukem`, `maybe`, `I think so` re-quote or ask again.
  Quotes expire after 10 minutes and are re-checked. A customer cancelling a half-finished request never cancels a real order, and cancelling a real order needs a yes.
  In Claude mode the `place_order` tool refuses unless the same details were quoted in this chat and the latest message is not a refusal/hesitation.
- **Context:** missing details are asked once, side questions ("how heavy can it be?") are answered and the pending question is repeated, price/ETA questions are answered from the open quote,
  "same again but 2 kg", "from there", "try again" (after a weather refusal) and "why?" (after any refusal) work.
- **Clear refusals:** every refusal gives the real numbers (round trip vs usable range, battery left vs reserve, wind vs limit, restricted zone name, weight vs capacity) and names
  nearby places we *can* serve. Same text in the chat and the quick-order form.

**Decision engine** (`ai/engine.py`, `ai/controller.py`)
- **Battery model:** now takes distance, payload, wind **and rain** (plus take-off/landing overhead and a battery-wear factor per flight). It is trained on one simulated data split and
  tested on another; the hold-out RMSE (`engine.battery_model_error()`) feeds the safety margin.
- **Reserve:** required = 20 % base + weather add-on + 1.64 x forecast RMSE, checked after delivery **and** the flight back to the home station.
- **Graded weather:** calm / caution (wind > 15 or rain: shorter usable range, bigger reserve) / grounded (wind > 35, or rain and wind > 25).
- **Validation:** payload vs capacity, round trip vs usable range (rated range minus load and weather losses), status, blocked endpoints. *All* failed rules are reported, with numbers.
- **Dynamic scoring:** 5 components (battery margin, proximity, efficiency, battery health, payload fit) with weights that change with priority, weather and load; the components are stored.
- **Explanations:** `explain_ranking()` says why the winner won and why each other drone lost or was rejected. The full comparison (all drones) is saved with every assignment and shown on
  *AI Decision Engine*, in the ops assistant (`explain mission 1`) and via `controller.explain_assignment()`.

Tests: `python -m pytest tests -q` (98 pass; 66 are new in `tests/test_phase6_*.py`).

**Not done yet (next phases):** richer route planning (energy-aware, alternatives), flight simulation (wind/rain, comm-loss, recovery), multi-signal anomaly detection, 3-D coordination,
experiment reports (precision/recall/F1, MAE/RMSE, seeds), security/database hardening, UI polish. The battery model and the simulation still use simulated data only.
