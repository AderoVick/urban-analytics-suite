# Urban Analytics Suite

[Service capacity planner](https://aderovick.github.io/urban-analytics-suite/) · [API reference](app/README.md) · [Victor Odhiambo Adero](https://aderovick.github.io/portfolio/)

How many daily requests can a service team handle before demand exceeds available capacity? Explore water, waste and road requests in three fictional areas. Change capacity, switch forecast methods, and export the resulting seven-day plan. The [756 observations](data/requests.csv) come from a deterministic simulation, with no resident records or live city information.

## What the last week tells us

We hold out 24–30 March 2025, forecasting all seven days from a single point in time. On the combined series, weekday means plus ARMA(1,1) give a mean absolute error of **26.69 requests per day**. Repeating the preceding week gives **35.57**. The tool shows both errors for each filter, including places where the previous week performs better. One test week is a limited comparison.

We then refit on all 84 days to plan 31 March–6 April. The model fits ARMA to deviations from training-set weekday averages and adds the weekday pattern back. Each selection has its own fit. Aggregates can differ from sums of subgroup forecasts. The planner rounds daily demand before calculating spare capacity and excess requests. It assumes work does not carry over. Use different capacity values to test the sensitivity of the plan.

## Reproduce the analysis

Use Python 3.12 in a virtual environment. Run from this directory.

```sh
python -m pip install -r requirements-dev.txt
python -m src.generate
python -m src.forecast
python -m pytest -q
python -m streamlit run ui/Home.py
```

- **Browser** · Run `python -m http.server 8080 --bind 127.0.0.1` and open [localhost](http://127.0.0.1:8080/). The static page reads the two CSV files. No Python service is required on GitHub Pages.
- **Python** · The dashboard and API share [aggregation and forecasting logic](src/forecast.py). Start the API with `python -m uvicorn app.main:app` and use [interactive documentation](http://127.0.0.1:8000/docs). An independent text endpoint demonstrates English stemming for request notes.
- **Results** · [Forecast CSV](data/forecasts.csv) contains 16 area and service combinations, seven test rows and seven projection rows each. Future actuals remain blank.
- **History** · The [original demonstration files](https://github.com/AderoVick/urban-analytics-suite/tree/ed83d3356da0d9b627423620db8661b17df9e510) remain available in Git history.
