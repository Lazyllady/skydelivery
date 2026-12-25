# AI algorithms in SkyDeliver

All training data, GPS, faults and weather are **simulated**.

| Algorithm | File | Used for | Limitation |
|---|---|---|---|
| Gradient boosting regression | `ai/engine.py` | Predict battery use from distance, payload, wind, rain (+ wear factor); hold-out RMSE sets the reserve margin | Trained on simulated physics plus noise, not real flights; trained on use <= 120 % only |
| Dynamic weighted scoring | `ai/engine.py` | Rank eligible drones on 5 components; weights change with priority, weather, load; every decision is explained | Weights and wear model chosen by hand |
| Hungarian algorithm | `ai/controller.py` | Assign all pending missions to maximise priority-weighted score | Only missions and drones available now |
| Logistic regression | `ai/controller.py` | Maintenance risk from flights, battery, km | Synthetic labels |
| TF-IDF + logistic regression | `ai/nlu.py` | Operator assistant intent | Small example set |
| Fuzzy string matching | `ai/chat_nlu.py`, `ai/slots.py` | Tolerate misspelled places (Latin + Amharic) and items (not machine learning) | Cannot find unknown places; short words can be mis-matched, so the agent says what it understood |
| Rule-based slot extraction | `ai/slots.py` | Amharic/English weights, number words, spelling variants, strict yes/no/hedge detection | Hand-written rules; unusual phrasing falls back to asking |
| A* search | `ai/astar.py` | Route around hazards; f = g + h, octile heuristic, then line-of-sight smoothing | Grid approximation of circular zones |
| Q-learning | `ai/qlearning.py` | Study comparison with A* | Retrains per route; not used for flights |
| Isolation Forest + upper limit | `ai/anomaly.py` | Abnormal battery drain | Mild faults look like wind gusts |
| Rule-based multi-agent priority | `ai/coordination.py` | Separate close drones by altitude | Climb energy not modelled; not learned |

## How to read the dashboard
- **Success %**: completed flights out of all ended flights (aborted and failed count against it).
- **Battery error**: lower is better; it shows fit to the simulation, not to real drones.
- **Detection**: compare detected faults with false alarms. A 1.5x fault is hard because gusts reach 1.9x.

## Reading a drone decision
A decision lists, for every drone: the score and its 5 components (0-1) with the weights used, the battery left after delivery and return, the required reserve
(20 % + weather + 1.64 x model RMSE), the usable range (rated range reduced for load and weather), and every rule it failed. "Why not the others" is generated from these numbers.
