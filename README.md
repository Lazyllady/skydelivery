  SkyDeliver: AI-Assisted Drone Delivery Management System

Overview
SkyDeliver is a web-based AI-assisted drone delivery management prototype developed using Python and Streamlit.

The system demonstrates how artificial intelligence and automation can support delivery request management, intelligent drone assignment, route planning, simulated flight tracking, and operational analytics.

 Main Features

- **Customer Portal:** Submit and track delivery requests in English and Amharic.
- **Drone Management:** Manage drone information, battery status, capacity, and availability.
- **AI-Assisted Drone Assignment:** Select suitable drones based on mission requirements.
- **A* Route Planning:** Plan routes while avoiding configured obstacles and restricted zones.
- **Flight Simulation:** Monitor simulated drone movements and delivery progress.
- **Battery Monitoring:** Estimate battery consumption and identify unusual battery behaviour.
- **Delivery Management:** Manage orders, missions, and delivery confirmation.
- **Analytics Dashboard:** Review delivery performance, workload, estimated costs, revenue, and forecasts.

 Technologies Used

- Python
- Streamlit
- SQLite
- Pandas
- Scikit-learn
- SciPy
- Folium
- Altair

 AI Algorithms

- A* Search
- Hungarian Algorithm
- Gradient Boosting Regression
- Logistic Regression
- TF-IDF
- Q-Learning
- Isolation Forest

 Project Scope

SkyDeliver is an academic software prototype. Drone movement, GPS positions, weather, battery behaviour, and obstacle information are simulated. It does not directly control physical drones or use real onboard sensors.

 Installation

1. Clone the repository.
2. Navigate to the project directory.
3. Install the dependencies:

```bash
pip install -r requirements.txt
```

4. Run the application:

```bash
streamlit run app.py
```

Project Purpose

This project demonstrates the integration of software engineering, artificial intelligence, machine learning, route optimization, simulation, and data analytics in a drone delivery management system.

Future Improvements

- Real drone hardware integration after appropriate safety validation.
- Improved AI models and forecasting.
- Stronger security and authentication.
- Real-time communication and notifications.
- Additional payment integrations.

---

SkyDeliver: Smart Delivery. Anytime Anywhere .
