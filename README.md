# Urban Analytics Suite

**Forecast next week's municipal service requests, set a team's daily capacity, and know how far to trust the plan**

Victor Odhiambo Adero · independent researcher · working paper, 30 December 2026 · [DOI 10.5281/zenodo.25786007](https://doi.org/10.5281/zenodo.25786007)

[Service capacity planner](https://aderovick.github.io/urban-analytics-suite/) · [Paper (HTML)](https://aderovick.github.io/urban-analytics-suite/paper.html) · [PDF](https://aderovick.github.io/urban-analytics-suite/paper.pdf) · [Brief](https://aderovick.github.io/urban-analytics-suite/brief.html) · [API reference](app/README.md) · [Portfolio](https://aderovick.github.io/portfolio/)

[![Tests](https://github.com/AderoVick/urban-analytics-suite/actions/workflows/pylint.yml/badge.svg)](https://github.com/AderoVick/urban-analytics-suite/actions/workflows/pylint.yml)

How many daily requests can a service team handle before demand exceeds its capacity? The planner forecasts water, waste and road requests in three fictional areas for the coming week, shows how its forecast did on the week just past, and lets you set a daily capacity and export the seven-day plan. Each day shows its chance of overload. The repository has three parts:

1. **The planner**: a static page (`index.html`, `planner.js`, `planner.css`, served by GitHub Pages) that reads two CSV files.
2. **The Python suite**: the data generator and forecasts (`src/`), a Streamlit dashboard (`ui/Home.py`) and a FastAPI service (`app/`).
3. **A research study** (`experiments/`, `results/`, `paper/`): a known-truth evaluation of the planner's forecasts, its one-week check and nine capacity rules on 100 simulated cities, written up as the working paper *Good forecasts, overloaded teams*.

**All data in this repository are synthetic.** The [756 observations](data/requests.csv) come from a deterministic simulation (`src/generate.py`), with no resident records or live city information.

## Key results

<!-- key-results:start -->
A known-truth simulation (100 synthetic cities × 12 weekly forecasts × 16 series, 134,400 daily forecasts per method) scored the planner's two forecasts, weekday means alone and an oracle that knows the true process, and nine ways of setting capacity, against the process that generated the data.

| Series | ARMA: MAE vs previous week | Weekday means only: MAE vs previous week | One week's check names the better of ARMA and previous week | ARMA 80% / 95% range coverage |
|---|---:|---:|---:|---:|
| Area × service teams | 0.73 | 0.73 | 84.5% | 77.7% / 93.3% |
| City total | 0.73 | 0.74 | 82.9% | 76.2% / 92.8% |

* **The planner's forecast is sound.** Weekday means plus ARMA cut the error of the previous-week forecast by about a quarter at every level, and stayed within 4.3% of the oracle's error for teams.
* **The ARMA term adds little to the weekday means.** Weekday means alone were almost as accurate; a single week's check could not tell the two apart (53.0% of one-week checks named the long-run winner, close to a coin toss).
* **The default capacity overloads nearly every week.** Setting capacity to the mean of the last 28 days left a team with at least one overloaded day in 98.6% of weeks. Covering the largest point forecast cut that to 68.1%; covering the largest upper 90% bound cut it to 15.9%, for 1.61× the average demand in capacity.
* **The ranges are slightly narrow but usable.** ARMA's 80% and 95% ranges held the count 77.4% and 93.2% of the time, falling shortest on busy weekdays. The overload chances they imply matched what happened (3.56 predicted against 3.42 observed overloaded days per team-week at the default capacity), so the planner now shows each day's chance of overload.

All data are synthetic. The oracle provides a reference forecast using the true process.
<!-- key-results:end -->

## What the planner shows

The planner holds out 24–30 March 2025 and forecasts all seven days from one point in time. On the combined series, weekday means plus ARMA(1,1) give a mean absolute error of **26.69 requests per day**; repeating the preceding week gives **35.57**. The page shows both errors for each selection, including selections where the previous week did better. The study shows how much one week can tell: see the paper's Section 5.2.

It then refits on all 84 days to plan 31 March–6 April. The model fits ARMA to deviations from the weekday averages of the history and adds the weekday pattern back. Each selection has its own fit, so totals can differ slightly from the sum of their parts. The planner rounds daily demand before computing spare capacity and excess requests, and assumes work does not carry over. Each day also shows the chance that demand exceeds the capacity, from the ARMA model's forecast error, and the page reports the expected number of overloaded days and the capacity that covers every day's upper 90% bound.

## Run the suite

Use Python 3.12 or later in a virtual environment, from this directory.

```sh
python -m pip install -r requirements-dev.txt
python -m src.generate
python -m src.forecast
python -m pytest -q
python -m streamlit run ui/Home.py
```

- **Browser** · Run `python -m http.server 8080 --bind 127.0.0.1` and open [localhost](http://127.0.0.1:8080/). The static page reads the two CSV files; no Python service is needed on GitHub Pages.
- **Python** · The dashboard and API share [aggregation and forecasting logic](src/forecast.py). Start the API with `python -m uvicorn app.main:app` and use its [interactive documentation](http://127.0.0.1:8000/docs). An independent text endpoint demonstrates English stemming for request notes.
- **Results** · The [forecast CSV](data/forecasts.csv) has 16 area and service combinations, with seven test rows and seven planning rows each, and the ARMA model's standard error for each day. Future actuals are blank.
- **History** · The [original demonstration files](https://github.com/AderoVick/urban-analytics-suite/tree/ed83d3356da0d9b627423620db8661b17df9e510) remain in Git history.

## Reproduce the study

```sh
python -m pip install -r requirements-study.txt
python experiments/study.py          # 100 simulated cities, in parallel (about 15 minutes on 12 cores)
python experiments/summarize.py      # results/summary_*.csv and results/key_numbers.json
python experiments/make_figures.py   # figures/
python experiments/build_paper.py    # paper/paper.md and the key results above
python experiments/build_site.py     # paper.html, brief.html, the research section of index.html, paper.pdf
python experiments/build_deposit.py  # deposit/zenodo.json and the paper bundle
```

`study.py` saves one file per city in `results/work/` (not committed) and skips cities already done, then joins them into `results/study_forecasts.csv.gz`. `build_site.py` prints the PDF with Microsoft Edge or Google Chrome. Every number in the paper, the brief, this README and the website comes from `results/key_numbers.json` through named placeholders, and `build_paper.py` stops if a sentence no longer matches the results.

## Cite

Adero, V. O. (2026). *Good forecasts, overloaded teams: a known-truth evaluation of the forecasts, one-week checks and capacity rules of a municipal service planner*. Working paper, AderoVick working papers. https://aderovick.github.io/urban-analytics-suite/paper.html

BibTeX is in [CITATION.bib](CITATION.bib); GitHub's "Cite this repository" button reads [CITATION.cff](CITATION.cff).

## Licence

Code: [MIT](LICENSE). The paper, brief, figures, synthetic data and saved results are under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
