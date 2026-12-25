# SkyDeliver integrated analytics

Analytics is integrated into the existing operator application as the **Analytics** sidebar page. Start the normal application with:

```powershell
python -m streamlit run app.py
```

No separate analytics server is needed. The analytics page reads existing database records and does not create or alter database tables. Revenue distinguishes collected payments from cash-on-delivery amounts. Profit is shown only when the operator supplies cost assumptions. Forecasts are exploratory estimates and require sufficient completed-delivery history.
