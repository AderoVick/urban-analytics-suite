---
title: "{{paper_title}}"
author: "Victor Odhiambo Adero"
date: "{{date_text}}"
---

# {{paper_title}}

**Victor Odhiambo Adero** · Independent researcher · ORCID [0009-0004-9707-9954](https://orcid.org/0009-0004-9707-9954)  
Working paper · {{date_text}} · Simulation study with known truth  
{{doi_line}}[Live planner]({{base_url}}) · [Code and data]({{repo_url}})

## Abstract

Small planning tools for public services often do three things: forecast next week's demand, check the forecast against the week just past, and let a manager choose a daily capacity. Each step is usually judged on one city's history, where the truth is unknown. I evaluate an open-source municipal service planner on synthetic cities made by its own data generator, so that every forecast, check and capacity rule can be scored against the process that produced the data. In {{seeds}} simulated cities, with forecasts made at {{origins}} weekly origins for the 16 area and service selections the planner offers ({{forecasts_scored}} daily forecasts per method), the planner's forecast (weekday means plus an ARMA(1,1) model) had {{relmae_team_arma}} times the mean absolute error of repeating the previous week for area-and-service teams, and its error was within {{excessmae_team}}% of that of an oracle that knows the true process. Almost all of this gain came from the weekday means: the ARMA term cut the city total's error by {{gainwd_city_1}}% on the first day but changed it by less than 1% from the fourth. A one-week check named the long-run better of the planner's two forecasts in {{agree_arma_vs_baseline_all_1}}% of cases but could not tell ARMA from weekday means alone ({{agree_arma_vs_weekday_all_1}}%). The capacity rule mattered more than the forecast. The planner's default capacity, the mean of the last 28 days, left a team with at least one overloaded day in {{oweek_team_default}}% of weeks, and a capacity equal to the largest point forecast still did so in {{oweek_team_peak_point}}%. Staffing each day to its upper 90% bound overloaded {{oday_team_daily_q90}}% of team-days, against {{oday_team_peak_point}}% for the flat peak, with slightly less capacity. The ARMA ranges were a little narrow (80% ranges held {{cov_arma80_all}}% of counts and 95% ranges {{cov_arma95_all}}%), most of all on busy weekdays, but the overload chances they imply were close to what happened: {{pp_dpred_team_default}} expected against {{pp_dobs_team_default}} observed overloaded days per team-week at the default capacity. The planner now shows these chances. All data are synthetic.

**Keywords** · demand forecasting, capacity planning, municipal services, service requests, forecast evaluation, prediction intervals, calibration, ARMA, simulation study, public-sector operations

## 1. Introduction

City governments receive a steady stream of requests: a missed bin collection, a leaking main, a pothole, a blocked drain. Many cities log these through a single number or portal, often called 311, and the logs have become a common source for urban research (Minkoff 2016; O'Brien, Sampson and Winship 2015; Wang et al. 2017). Behind each request is a crew with a fixed number of hours. A supervisor deciding how many crews to roster next week needs some idea of how many requests will arrive, and on which days.

Large agencies may run statistical forecasting systems of the kind used in call centres, with arrival models, staffing optimisation and dedicated analysts (Gans, Koole and Mandelbaum 2003; Ibrahim et al. 2016). Smaller teams more often use a spreadsheet or a light web tool. Such a tool forecasts next week's daily counts, shows how a simple alternative would have done on the most recent week, and lets the user type in a capacity to see where demand would exceed it. The Urban Analytics Suite is one such tool: an open-source planner, a dashboard and a small web service built around a simulated panel of daily requests for three service types in three areas of a fictional city. Its planner forecasts each day with the mean for that weekday plus an ARMA(1,1) model of the remaining variation, offers the previous week's counts as an alternative, scores both on a held-out test week and suggests a starting capacity equal to the average daily demand over the last four weeks.

Each of these steps rests on an assumption that is rarely checked. The first is that the forecast is good enough to plan with. The second is that a one-week test tells the user which forecast to trust. The third is that a capacity set near the forecast keeps the team out of trouble. With real data, all three are hard to check, because nobody knows the true expected demand for a day, and a single history gives a single, noisy verdict on each method (Tashman 2000).

This paper checks all three on data whose truth is known. The planner ships with its own simulator, which draws daily counts from a stated process: weekday patterns for each service, a persistent random disturbance shared by each service across areas, count noise and a two-day surge. Because the simulator's hidden state is known at every point, an oracle forecast can be computed from the true process, and every method can be compared both with what happened and with the best that was possible. I ran the planner's own forecasting code on {{seeds}} simulated cities of {{days}} days each, at {{origins}} weekly forecast origins and for all {{series}} area and service selections the planner offers, and scored its forecasts, its one-week check and nine capacity rules.

The study asks four questions:

1. How accurate is the planner's forecast, compared with the previous week, with weekday means alone and with the oracle, at each level of aggregation?
2. How often does a check over one week, or over a few weeks, pick the method that is better in the long run?
3. Are the forecast's prediction ranges, which the planner did not previously show, calibrated?
4. Which capacity rules keep a team out of overload, and at what cost in idle capacity?

The answers are, in short: the forecast is good; the one-week check is a fair guide when the methods differ a lot and useless when they differ a little; the ranges are slightly narrow but usable; and the planner's capacity suggestions, which ignore forecast error, overload teams in most weeks. The last finding led to a change in the planner, which now shows the chance of overload for each day and the capacity that covers each day's upper 90% bound. The study also exposed a fault: under the current major version of pandas the forecast stopped with an error, because an array it modified in place had become read-only. That is fixed.

Section 2 reviews related work. Section 3 describes the planner and its data generator, and Section 4 the design of the study. Section 5 reports the results, Section 6 discusses what they mean for the planner and its users, Section 7 sets out the limitations and Section 8 concludes.

## 2. Related work

### 2.1 Forecasting demand for public services

Forecasting arrivals in order to staff a service is a mature problem in call centres. Gans, Koole and Mandelbaum (2003) review how call-centre arrivals are modelled and staffed, and Ibrahim et al. (2016) survey arrival forecasting since then. Two regularities from that literature apply to municipal requests: strong day-of-week patterns, and day-to-day disturbances that persist for a few days. Taylor (2008) compared univariate time series methods for forecasting intraday arrivals at a call centre, and Shen and Huang (2008) showed how forecasts for the coming day can be updated as the day's first arrivals come in. Rostami-Tabar and Hyndman (2025) forecast daily emergency ambulance incidents across a hierarchy of regions and incident types, and found that an ensemble beat any single model, with staff and fleet planning as the stated purpose.

Municipal operations have their own studies. Johnson et al. (2017) forecast weekly refuse tonnage for city sections of New York with gradient boosting on collection, land-use and weather data. Fokker, Koch and Dugundji (2023) forecast the fill of smart containers in six Dutch municipalities and found that exponential smoothing with external variables beat a seasonal naive benchmark in most cases. Addae et al. (2023) fitted ARIMA models to monthly market waste in Kumasi, Ghana. Service-request logs themselves have mostly been studied for what they reveal about neighbourhoods and the people who report: who calls, about what, and where (Minkoff 2016; O'Brien, Sampson and Winship 2015; Wang et al. 2017). Kontokosta and Hong (2021) show that reporting rates differ across socio-spatial groups, so that decisions driven by request counts can be unfair. That warning applies to any planner that allocates crews by forecast demand, including the one studied here.

### 2.2 Evaluating forecasts on short records

Forecasts are usually evaluated out of sample at rolling origins (Tashman 2000), with scale-dependent measures such as the mean absolute error or scaled ones such as the mean absolute scaled error (Hyndman and Koehler 2006). The choice of measure matters: the mean absolute error is minimised by the median of the predictive distribution and the squared error by its mean (Gneiting 2011). For comparing two methods, the Diebold and Mariano (1995) test and its small-sample correction (Harvey, Leybourne and Newbold 1997) treat the loss difference as a time series and ask whether its mean is zero. Cross-validation schemes for time series and their validity are discussed by Bergmeir and Benítez (2012) and Bergmeir, Hyndman and Koo (2018). Large forecasting competitions, such as M4 and M5, have compared dozens of methods on large collections of series (Makridakis, Spiliotis and Assimakopoulos 2020, 2022), and Petropoulos et al. (2022) review the field.

All of this assumes many evaluation points. A planner that scores two methods on one held-out week has seven correlated daily errors per method. How often such a short check reaches the right verdict is a question about the sampling distribution of the check, which can be answered by simulation. Morris, White and Crowther (2019) set out how to design and report simulation studies that evaluate statistical methods. I follow their structure: aims, data-generating mechanisms, estimands, methods and performance measures.

### 2.3 From forecasts to capacity

A forecast is not a plan. When unmet demand and idle capacity have different costs, the best capacity is a quantile of the demand distribution, not its mean: this is the newsvendor result (Qin et al. 2011). In call centres, Gans et al. (2015) combine parametric arrival forecasts with stochastic programming to schedule staff under uncertainty. Both need a predictive distribution, not only a point forecast. A predictive distribution should be calibrated, meaning that events it gives a 10% chance happen about 10% of the time, and as sharp as possible subject to calibration (Gneiting, Balabdaoui and Raftery 2007). Proper scoring rules reward both properties (Gneiting and Raftery 2007), and Czado, Gneiting and Held (2009) adapt the checks to count data.

### 2.4 Aggregation

The planner forecasts each area and service separately, and also each total, with a separate model for each selection. Forecasts made this way need not add up. Hierarchical forecasting reconciles them (Hyndman et al. 2011; Wickramasuriya, Athanasopoulos and Hyndman 2019; Athanasopoulos, Ahmed and Hyndman 2009). A related, older result explains why an ARMA model suits the planner's data: the sum of an autoregressive process and white noise is an ARMA process (Granger and Morris 1976). A team's daily count, after its weekday pattern is removed, is the sum of a persistent disturbance and count noise, which gives it the autocorrelation of an ARMA(1,1) process, though not a constant variance, since count noise grows with the expected count.

## 3. The planner and the simulated city

### 3.1 What the planner does

The planner is a static web page (HTML, CSS and JavaScript) that reads two files: the simulated daily requests and a table of forecasts made by the suite's Python code. A user chooses an area (Central, East, West or all three) and a service (waste, water, roads or all three), which gives 16 selections. For each selection the Python code fits, to all days before the forecast origin:

- **Weekday means plus ARMA (the planner's main forecast).** The mean count for each day of the week is computed from the history and subtracted. An ARMA(1,1) model with a constant is fitted by maximum likelihood to the remaining deviations (statsmodels; Seabold and Perktold 2010; Brockwell and Davis 2016). Its seven-day forecast is added back to the weekday means and clipped at zero.
- **Previous week.** The counts of the last seven days are repeated, a seasonal naive forecast (Hyndman and Athanasopoulos 2021).

The planner holds out the last week of the {{app_days}}-day history as a test week, forecasts it from the preceding days with both methods, and shows each method's mean absolute error (MAE). For all areas and services together, the test week gave an MAE of {{app_mae_arma}} requests per day for weekday means plus ARMA and {{app_mae_baseline}} for the previous week (Figure 1). The planner then refits on all {{app_days}} days, forecasts the following week, and compares each day's rounded forecast with a capacity the user types in. Before this study it showed excess demand, spare capacity, the number of days over capacity and the largest day, and it set the starting capacity to the rounded mean of the last 28 days.

![The planner's test week for all areas and services: three weeks of history, the weekday-means-plus-ARMA forecast with its 80% and 95% ranges, the previous-week forecast, and the counts that arrived](../figures/fig1_week.png)

*Figure 1. The planner's own test week, 24 to 30 March 2025, for all areas and services together. Both forecasts were made from the 77 days before the dashed line. The shaded bands are the ARMA model's 80% and 95% ranges, which the planner did not show before this study.*

### 3.2 How the data are generated

The suite's generator (`src/generate.py`) draws one count per day for each of three areas and three services. For area *a* and service *s* on day *t* the expected count is

<p class="equation">μ<sub>a,s,t</sub> = m<sub>a</sub> (b<sub>s</sub> w<sub>s,d(t)</sub> + e<sub>s,t</sub>),</p>

where m<sub>a</sub> is the area's size multiplier, b<sub>s</sub> the service's base daily count, w<sub>s,d</sub> the service's factor for day of the week *d*, and e<sub>s,t</sub> a disturbance shared by all three areas for that service. The disturbance follows an AR(1) process, e<sub>s,t</sub> = {{phi}} e<sub>s,t−1</sub> + ε<sub>s,t</sub> with ε<sub>s,t</sub> ~ N(0, {{sigma}}²), so its standard deviation is {{effect_sd}} and its correlation falls to {{phi2}} after two days and {{phi7}} after a week. The count is μ<sub>a,s,t</sub> plus normal noise with variance max(μ<sub>a,s,t</sub>, 1), rounded to a whole number and floored at zero, a Poisson-like spread. On days 43 and 44 (a Tuesday and a Wednesday), the expected count for water in the East area is raised by {{shock}} requests per day, a two-day surge such as a burst main. Table 1 gives the parameters.

**Table 1.** The generator's parameters. Weekday factors multiply the base mean; the last three columns give each area's average daily count for the service, before disturbances.

{{table_design_md}}

The bundled panel is one 84-day run of this generator from a fixed seed. For the study the generator was refactored to expose its hidden state (the expected count and the disturbance) without changing a single value of the bundled data; a test checks that the bundled file still matches the generator.

## 4. Study design

### 4.1 Simulated cities and forecast origins

Each simulated city is a fresh run of the same generator with a different seed (seeds 1 to {{all_seeds}}), {{days}} days long and starting on a Monday. Each city therefore has the same structure as the bundled panel, including the two-day surge, but a different history. Forecasts were made at {{origins}} weekly origins, after 84, 91, …, 161 days, with an expanding window: the first origin has the same 84 days of history as the planner, the last 161. At each origin all 16 selections were forecast seven days ahead. Every forecast week therefore runs from Monday to Sunday, as in the planner, so the forecast horizon and the day of the week coincide: day 1 ahead is always a Monday and day 7 a Sunday.

In all, {{seeds}} cities × {{origins}} origins × 16 selections gave {{week_forecasts}} forecast weeks and {{forecasts_scored}} daily forecasts per method. Every ARMA fit converged ({{failed_weeks}} failures).

### 4.2 Methods

Four forecasts were made at every origin.

- **Weekday means + ARMA(1,1)**, the planner's main method, computed by the planner's own function (`forecast_week` in `src/forecast.py`). The function also returns the ARMA model's forecast standard error for each day, which the planner did not use before.
- **Previous week**, the planner's alternative.
- **Weekday means only**, the first half of the planner's method without the ARMA term. It isolates what the ARMA term adds.
- **Oracle.** At each origin the true disturbances on the last observed day are known. From them I simulated {{paths}} seven-day futures of the true process for all nine teams at once, and summed them for the totals. The oracle's point forecast is the mean of these futures, an estimate of the true conditional mean, and their quantiles give prediction ranges and capacity levels that are exact up to simulation error. The mean is the best point forecast under squared error; under absolute error the median is, but scoring the oracle with its median instead changed its MAE by at most {{oracle_median_maxdiff}}% at any level. No forecasting method can beat the oracle on average except by chance, so it marks the error that cannot be removed.

### 4.3 Accuracy and checks

Point forecasts were scored by the MAE and the root mean squared error (RMSE), at four levels of aggregation: the nine area-and-service series (called *teams* below, because each would be served by one crew), the three area totals, the three service totals, and the city total. Relative accuracy is each method's MAE divided by that of the previous week. Because separate models are fitted at each level, I also compared each total's own forecast with the sum of its teams' forecasts.

To study the planner's one-week check, I computed, for each city, selection and forecast week, the difference between the weekly MAE of two methods. The long-run verdict for a selection is the sign of the mean difference over all {{seeds}} cities and {{origins}} weeks. For each run of *k* consecutive weeks within a city (*k* = 1, 2, 4, 8, 12), I then recorded whether the mean difference over those *k* weeks had the same sign as the long-run verdict. The share of agreeing checks is the probability that a *k*-week check names the long-run winner. I did this for the planner's comparison (ARMA against the previous week) and for ARMA against weekday means alone.

### 4.4 Prediction ranges

The planner's ARMA model provides a forecast standard error for each day ahead. I formed central 80% and 95% ranges as the unclipped forecast plus or minus 1.28 and 1.96 standard errors, with the lower end floored at zero, and one-sided upper 90% bounds as the forecast plus 1.28 standard errors. Coverage is the share of counts inside the range. The oracle's ranges, from its simulated quantiles, serve as a reference. For teams, whose counts are small whole numbers, ranges that include their end points cover a little more than their nominal level even when exact; for the city total, whose counts are large, they cover close to it.

### 4.5 Capacity rules

A capacity rule sets the number of requests a team can serve on each day of the coming week. I compared nine rules, six of them flat (one level for the whole week) and three that set a level for each day:

- **Planner default:** the rounded mean daily count over the last 28 days.
- **Peak of point forecasts:** the largest of the seven rounded ARMA forecasts. This is the capacity the planner's message names ("would cover all seven point forecasts"); the message now also names the capacity that covers every day's upper 90% bound.
- **Peak 80%, 90% and 95% bounds:** the largest of the seven upper bounds, the forecast plus 0.84, 1.28 or 1.64 standard errors, rounded up.
- **Oracle flat 90%:** the 90th percentile of the week's largest daily count under the true process, rounded up, so that the chance of any overloaded day in the week is at most 10%.
- **Point forecast each day:** each day's rounded ARMA forecast.
- **90% bound each day:** each day's upper 90% bound, rounded up.
- **Oracle 90% each day:** each day's 90th percentile under the true process, rounded up.

A day is overloaded when its count exceeds that day's capacity. For each rule I report the share of overloaded days, the share of weeks with at least one overloaded day, the excess requests per week, the capacity above average demand, the share of capacity left idle and, under an alternative assumption that unserved requests wait for the next day while spare capacity is lost, the backlog left at the end of the week.

Finally, the chance of overload that the planner can show for a day with forecast μ̂, standard error σ̂ and capacity *c* is 1 − Φ((*c* + 0.5 − μ̂)/σ̂), where Φ is the standard normal distribution function: this is the normal approximation with a continuity correction. I checked its calibration at the planner's default capacity and at two other flat rules, by comparing the mean chance with the observed share of overloaded days and by grouping days by their chance.

### 4.6 Software

The study used the planner's own Python code with Python 3.15, pandas 3.1, NumPy 2.6, SciPy 1.18 and statsmodels 0.15 (Seabold and Perktold 2010). The simulations run in parallel, one city per process, with fixed seeds for the cities and for the oracle's simulated futures; the full study takes about a quarter of an hour on a 12-core desktop computer. `experiments/study.py` runs the simulations, `experiments/summarize.py` computes every number in this paper, and `experiments/make_figures.py` draws the figures.

## 5. Results

### 5.1 Accuracy

The planner's forecast is accurate (Table 2, Figure 2). At every level its MAE was {{relmae_team_arma}} times that of the previous week, a reduction of about a quarter. For a team with {{mean_team}} requests on an average day, the MAE was {{mae_team_arma}} requests ({{pctmae_team_arma}}% of mean demand), against {{mae_team_baseline}} for the previous week and {{mae_team_oracle}} for the oracle. The planner's forecast was {{excessmae_team}}% worse than the oracle for teams and {{excessmae_city}}% worse for the city total, and it closed {{gapclosed_team}}% of the gap between the previous week and the oracle for teams.

**Table 2.** Accuracy of daily forecasts by level of aggregation, over {{seeds}} cities and {{origins}} forecast weeks each. MAE and RMSE in requests per day; mean error is forecast minus count.

{{table_accuracy_md}}

The weekday means did nearly all the work. Without the ARMA term, the MAE rose by less than 1.5% at every level. The ARMA term helped only on the first few days of the week: for the city total it cut the error of weekday means by {{gainwd_city_1}}% on Monday, {{gainwd_city_2}}% on Tuesday and {{gainwd_city_3}}% on Wednesday, and changed it by less than 1% from Thursday on; for teams (Figure 2b) the gains were {{gainwd_team_1}}%, {{gainwd_team_2}}% and {{gainwd_team_3}}%. This follows from the generator. The disturbance that ARMA can predict is shared across areas and keeps only {{phi7}} of its correlation after a week. For a team it is small beside the count noise, while in the city total the disturbances of three areas add up and the noise grows only with the square root of the mean.

The previous week was nearly unbiased. The planner's forecast was slightly too high on average ({{bias_team_arma}} requests per team-day). About {{bias_surge_share}}% of this came from the two-day surge in every history: it lifted the Tuesday and Wednesday means for water in the East area, where the forecast was {{bias_surge_arma}} requests too high on those days. On all other team-days it was {{bias_other_arma}} too high, about the same as the oracle's own mean error ({{bias_team_oracle}}), which can only be sampling noise.

![Two panels. Left: MAE relative to the previous week for each level, about {{relmae_team_arma}} for ARMA and weekday means and {{relmae_team_oracle}} for the oracle. Right: team MAE by day of the week for the four methods; the previous week is highest and ARMA and weekday means nearly coincide just above the oracle](../figures/fig2_accuracy.png)

*Figure 2. (a) MAE relative to the previous week, by level of aggregation. (b) Team MAE by day of the forecast week. Day of the week and days ahead coincide because every forecast week starts on a Monday; weekends have lower counts and so lower errors.*

Separate models for totals did slightly better than adding up the teams' forecasts, but only slightly: the summed forecasts had {{bu_ratio_city}} times the MAE of the city total's own forecast, and the two differed by {{bu_gap_city}} requests per day on average. A user who adds up team plans will not be far from the planner's total.

### 5.2 How much one week of checking tells

The planner shows which of its two forecasts did better in the test week. Against the long-run verdict, which favoured weekday means plus ARMA for all {{longrun_arma_beats_baseline}} selections, a single week's check was right {{agree_arma_vs_baseline_all_1}}% of the time across all selections (Table 3, Figure 3a): about one week in six pointed the wrong way. Two weeks of checking were right {{agree_arma_vs_baseline_all_2}}% of the time, four weeks {{agree_arma_vs_baseline_all_4}}% and eight weeks {{agree_arma_vs_baseline_all_8}}%.

**Table 3.** Share of checks (%) over *k* consecutive weeks whose verdict matched the long-run better method. Each one-week figure is based on {{weeks_scored}} weeks per selection.

{{table_evidence_md}}

The planner's own test week was typical. For the city total, its ratio of ARMA error to previous-week error, {{app_week_ratio}}, sat at the {{app_week_pct_ord}} percentile of the {{weeks_scored}} simulated test weeks, close to the long-run ratio of {{city_ratio_longrun}} (Figure 3b). But simulated weeks ranged widely: 5% had a ratio below {{city_ratio_p05}} and 5% above {{city_ratio_p95}}, and in {{city_baseline_wins}}% of weeks the previous week won. A user who switched to the previous week after one bad week would be switching away from the better method.

![Two panels. Left: the share of checks naming the long-run winner rises from {{agree_arma_vs_baseline_all_1}}% at one week to {{agree_arma_vs_baseline_all_8}}% at eight weeks for ARMA against the previous week, and stays between {{agree_arma_vs_weekday_all_1}}% and {{agree_arma_vs_weekday_all_12}}% for ARMA against weekday means. Right: a histogram of one-week error ratios for the city total, centred near {{city_ratio_p50}} with a long right tail beyond 1](../figures/fig3_evidence.png)

*Figure 3. (a) Share of checks over k consecutive weeks that name the long-run better method, all selections. (b) The ratio of ARMA error to previous-week error in single weeks for the city total, with the long-run ratio and the planner's own test week.*

When the two methods are close, a short check is no guide at all. ARMA and weekday means alone differ by less than 1.5% in the long run, and a one-week check named the better of them {{agree_arma_vs_weekday_all_1}}% of the time, barely better than a coin toss; twelve weeks raised this only to {{agree_arma_vs_weekday_all_12}}%. The consolation is that when the check cannot tell two methods apart, it hardly matters which is used. The lesson is not that the check is useless, but that it can only detect large differences, and it should be read as evidence about the methods, not as a verdict on one week.

### 5.3 Prediction ranges

The ARMA model's ranges were slightly too narrow (Table 4). Over all selections the 80% ranges held {{cov_arma80_all}}% of counts and the 95% ranges {{cov_arma95_all}}%, while the oracle's held {{cov_oracle80_all}}% and {{cov_oracle95_all}}%. The ranges were about as wide as the oracle's: the 95% range for a team averaged {{width_arma95_team}} requests. Misses were balanced between the two ends. The upper 90% bound, which matters for capacity, held {{cov_arma_upper90_all}}% of counts against a nominal 90%.

**Table 4.** Coverage (%) and mean width (requests) of the ARMA model's 80% and 95% ranges, with the oracle's coverage for reference. The last column is the share of counts (%) above the upper end of the ARMA 95% range.

{{table_intervals_md}}

The shortfall depended on the day (Figure 5a). The 80% range held {{covh_arma80_1}}% of Monday counts but {{covh_arma80_7}}% on Sundays; the 95% range {{covh_arma95_1}}% and {{covh_arma95_7}}%. Because each day ahead is also a fixed day of the week in this design, horizon and weekday cannot be fully separated, but the evidence points to the weekday. The model's standard error barely changes over the week (for teams, from {{sd_team_h1}} on Monday to {{sd_team_h7}} on Sunday), so its ranges are about equally wide every day. The ARMA model assumes that the deviations from the weekday means have the same spread every day, while count noise grows with the expected count, so busy weekdays are noisier than quiet weekends. A single spread is too small for Mondays and too large for Sundays. The standard error also ignores the uncertainty in the weekday means themselves, which are estimated from 12 to 23 weeks of history.

### 5.4 Capacity rules

The capacity rules differed far more than the forecasts (Table 5, Figure 4). The planner's default capacity, the mean of the last 28 days, overloaded a team on {{oday_team_default}}% of days and in {{oweek_team_default}}% of weeks at least once, leaving {{excess_team_default}} requests unserved per week. That is the expected result of setting capacity at the average of a demand that varies by day: on busy weekdays demand exceeds the average most of the time. Following the point forecast day by day was barely better ({{oday_team_daily_point}}% of days), because a point forecast is exceeded about half the time.

**Table 5.** Capacity rules for area-and-service teams. Capacity above demand compares the week's total capacity with the week's total requests. Backlog assumes unserved requests wait for the next day.

{{table_capacity_team_md}}

A flat capacity equal to the largest point forecast, which the planner's message names, overloaded {{oday_team_peak_point}}% of days and left at least one overloaded day in {{oweek_team_peak_point}}% of weeks, with {{idle_team_peak_point}}% of capacity idle. Covering the largest upper bound instead cut the share of weeks with an overload to {{oweek_team_peak_q80}}%, {{oweek_team_peak_q90}}% and {{oweek_team_peak_q95}}% for the 80%, 90% and 95% bounds, but a flat level that covers the busiest day of the week is idle on the quiet ones: at the 90% bound, {{idle_team_peak_q90}}% of capacity went unused. The ARMA rules were nearly as efficient as the oracle's: the peak 95% bound overloaded {{oweek_team_peak_q95}}% of weeks with {{capratio_team_peak_q95}} times the average demand in capacity, while the oracle's flat 90% level overloaded {{oweek_team_oracle_flat90}}% with {{capratio_team_oracle_flat90}} times.

![Two scatter panels of weeks with at least one overloaded day against capacity above average demand, for teams and for the city total. The planner default and the daily point forecast overload nearly every week with no extra capacity; the flat ARMA rules fall along a line from the peak point forecast to the peak 95% bound; the 90% bound each day sits well left of the flat rules at the same overload rate](../figures/fig4_capacity.png)

*Figure 4. Capacity rules: share of weeks with at least one overloaded day against capacity above average demand. Blue points are flat ARMA rules, aqua points set a level for each day from the ARMA forecast, grey diamonds are the oracle's rules and the orange square is the planner's default.*

Setting a level for each day did better than any flat rule with similar capacity. The 90% bound each day used {{capratio_team_daily_q90}} times the average demand, a little less than the peak point forecast ({{capratio_team_peak_point}} times), and overloaded {{oday_team_daily_q90}}% of team-days against {{oday_team_peak_point}}%, with {{excess_team_daily_q90}} unserved requests per week against {{excess_team_peak_point}}. It matched the oracle's own 90% rule for each day ({{oday_team_daily_oracle90}}% of days overloaded with {{capratio_team_daily_oracle90}} times demand), so on average the ARMA upper bounds did as well as the oracle's, although Section 5.3 shows that they are too low on busy weekdays and too high at weekends, errors that cancel in this total. The share of weeks with an overload stays high for any rule set day by day at 90% ({{oweek_team_daily_q90}}%), because a week has seven chances to exceed a 90% bound; a team that wants most weeks without any overload needs a flat level or a higher daily quantile.

For the city total the pattern was the same, with smaller margins because relative noise is smaller (Table 6). The default capacity overloaded {{oday_city_default}}% of days and {{oweek_city_default}}% of weeks; the peak 90% bound overloaded {{oweek_city_peak_q90}}% of weeks with {{capratio_city_peak_q90}} times the demand, and the 90% bound each day overloaded {{oday_city_daily_q90}}% of days with {{capratio_city_daily_q90}} times.

**Table 6.** Capacity rules for the city total.

{{table_capacity_city_md}}

### 5.5 The overload chance

If the planner is to show the chance that a day's demand exceeds the capacity, that chance must be calibrated. On average it was (Table 7, Figure 5b). At the default capacity the planner would have shown teams an average chance of {{pp_pred_team_default}}%, and {{pp_obs_team_default}}% of team-days were overloaded; the expected number of overloaded days per week, the sum of the seven daily chances, was {{pp_dpred_team_default}} against {{pp_dobs_team_default}} observed. The chances were least accurate where the ranges were, on busy weekdays. Grouped by their value, the chances shown to teams missed the observed share by at most {{pp_maxgap_team}} percentage points in groups of at least 1,000 days; the largest misses were high chances, which fall on busy days, and they were too high. At the peak 90% bound, where overload happens mainly on the busiest day, the mean chance was {{pp_pred_team_peak_q90}}% against {{pp_obs_team_peak_q90}}% observed.

**Table 7.** The overload chance the planner can show, against the share of days actually overloaded, at three flat capacity rules.

{{table_probability_md}}

![Two panels. Left: coverage of ARMA 80% and 95% ranges by day of the week, below nominal from Monday to Friday and above at the weekend, with the oracle's coverage near nominal. Right: a reliability diagram of the overload chance at the default capacity, close to the diagonal for teams and the city total](../figures/fig5_calibration.png)

*Figure 5. (a) Coverage of the ARMA model's 80% and 95% ranges by day of the forecast week, with the oracle's for reference. (b) The overload chance the planner would show at its default capacity, grouped into bands, against the share of days that were overloaded. Points on the dotted diagonal are perfectly calibrated.*

## 6. Discussion

### 6.1 What changed in the planner

The study changes how the planner should be read, and three changes follow.

First, the forecast is sound and needs no change. The weekday means carry it, and the ARMA term adds a little on the first days of the week. A simpler planner could drop ARMA and lose almost nothing, but ARMA is cheap, it helps the totals early in the week, and its standard errors are what make the next change possible.

Second, the planner now shows forecast uncertainty. Each day of the plan has a chance of overload at the chosen capacity, and the page reports the expected number of overloaded days in the week and the capacity that covers every day's upper 90% bound. For all areas and services together, the default capacity of {{app_cap}} requests per day is below {{app_over_point}} of the seven point forecasts; allowing for forecast error, the page now reports about {{app_over_expected}} expected overloaded days, and says that {{app_safe}} requests per day would cover every day's upper 90% bound, against {{app_peak}} for the largest point forecast. Section 5.5 shows that these chances are close to calibrated in the simulated city, though a little too low at high capacities.

Third, the page now links the one-week test to this study and says plainly what a single week can and cannot show. The planner still shows the test week; it is a fair first look, and it matched the long-run verdict {{agree_arma_vs_baseline_all_1}}% of the time.

The study also fixed a fault that was not visible in the bundled outputs. Under pandas 3, `to_numpy()` can return a read-only view, and the forecast added the ARMA prediction to such an array in place. Four of the suite's tests failed, and the web service returned an error for every forecast. The function now takes a writable copy, and all of the suite's tests pass.

### 6.2 Advice for service teams

The findings suggest four rules of thumb for teams that plan with tools like this one, with the caveat that they come from a simulated city.

1. **Forecast with weekday averages, and plan with ranges.** The weekday pattern is most of what can be known about next week. The rest of the planning problem is uncertainty, which point forecasts hide.
2. **Never staff to the average or to the point forecast.** Either overloads a team on about half its days. Covering the largest point forecast still leaves an overloaded day in {{oweek_team_peak_point}}% of weeks.
3. **Set capacity by the day when the roster allows it.** A level for each day at its upper 90% bound used no more capacity than a flat level at the largest point forecast and halved the overloaded days.
4. **Judge methods over many weeks.** One week names the better of two methods that differ by a quarter in about five cases out of six; telling apart methods that differ by a few per cent needs far more weeks than any team will wait.

These rules are close to what the newsvendor result and the call-centre literature would predict (Qin et al. 2011; Gans et al. 2015). The contribution here is to measure, for one realistic small tool, how large the gaps are and how far its own diagnostics can be trusted.

## 7. Limitations

The data are synthetic, and the generator is the planner's own. The results describe how the planner behaves when its assumptions hold: stable weekday patterns, a stationary disturbance, Poisson-like noise and no trend, holidays or seasons. Real request logs have all of these, plus reporting artefacts and changes in how requests are recorded. Real data would probably be harder to forecast and would favour models that handle trends and holidays, and the gap between the planner and the oracle would probably be larger. The one-week check is unlikely to be more reliable than it was here.

The ARMA model's ranges assume a constant spread; real counts would probably show the same weekday pattern in coverage found in Section 5.3. A model of the count's variance, such as a log transformation or a count distribution, would fix this, but the planner would then need more than one standard error per day.

The capacity analysis treats capacity as a number of requests, and overload as a count above that number. Real crews have travel times, shifts and skills, and requests differ in effort and urgency. The backlog measure is a crude version of carrying work over. The rules are compared on overload and idle capacity, not on cost; a manager who knows the relative cost of an unserved request and an idle hour could pick the matching quantile.

Every simulated history contained the same two-day surge, as in the bundled data. It caused a small bias, described in Section 5.1, but it is one event of one size. Requests are also reported unevenly across neighbourhoods (Kontokosta and Hong 2021), so a plan that follows reported demand may follow reporting, not need.

Finally, the study evaluates one planner. Other tools use other methods and other defaults, and the specific numbers will not carry over. The method will: generate data from a known process, run the tool's own code, and score every step against the truth.

## 8. Conclusion

The planner's forecasts are good: within a few per cent of the best possible in its simulated city, and a quarter better than repeating last week. Its one-week check is a fair but fallible guide when two methods differ a lot and no guide when they differ a little. The weak link was the step from forecast to capacity. Setting capacity at the average or at the point forecast overloads a team in nearly every week, because demand that is forecast correctly on average is above that forecast half the time. The planner now shows the chance of overload for each day and the capacity that covers each day's upper bound, and the simulations show that these chances can be trusted roughly as stated. For small analytics tools in public services, the lesson is that a good forecast is necessary but not sufficient: the tool must also show its uncertainty, in a form a manager can act on.

## Data and code availability

The planner, the data generator, the study code, the saved results and the scripts that produce every number, table and figure in this paper are at {{repo_url}}. The code is under the MIT licence; the paper, figures, synthetic data and saved results are under CC BY 4.0. `python experiments/study.py` reruns the simulations from their seeds, and `python experiments/summarize.py`, `make_figures.py`, `build_paper.py` and `build_site.py` rebuild the tables, figures, paper and website. The planner runs at {{base_url}}. All data are synthetic; no real requests or personal data were used.

**Use of AI tools.** An AI assistant helped write the code, draw the figures and draft the text. The study design, the interpretation and the final text are the author's responsibility. Every number in the paper is computed by the scripts in the repository from the saved results, and every reference was checked against its publisher's record.

**Funding and competing interests.** None.

## References

Addae, G., Oduro-Kwarteng, S., Fei-Baffoe, B., Rockson, M. A. D., Antwi, E., & Ribeiro, J. X. F. (2023). Patterns of waste collection: A time series model for market waste forecasting in the Kumasi Metropolis, Ghana. *Cleaner Waste Systems*, 4, 100086. https://doi.org/10.1016/j.clwas.2023.100086

Athanasopoulos, G., Ahmed, R. A., & Hyndman, R. J. (2009). Hierarchical forecasts for Australian domestic tourism. *International Journal of Forecasting*, 25(1), 146–166. https://doi.org/10.1016/j.ijforecast.2008.07.004

Bergmeir, C., & Benítez, J. M. (2012). On the use of cross-validation for time series predictor evaluation. *Information Sciences*, 191, 192–213. https://doi.org/10.1016/j.ins.2011.12.028

Bergmeir, C., Hyndman, R. J., & Koo, B. (2018). A note on the validity of cross-validation for evaluating autoregressive time series prediction. *Computational Statistics & Data Analysis*, 120, 70–83. https://doi.org/10.1016/j.csda.2017.11.003

Brockwell, P. J., & Davis, R. A. (2016). *Introduction to Time Series and Forecasting* (3rd ed.). Springer. https://doi.org/10.1007/978-3-319-29854-2

Czado, C., Gneiting, T., & Held, L. (2009). Predictive model assessment for count data. *Biometrics*, 65(4), 1254–1261. https://doi.org/10.1111/j.1541-0420.2009.01191.x

Diebold, F. X., & Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business & Economic Statistics*, 13(3), 253–263. https://doi.org/10.1080/07350015.1995.10524599

Fokker, E., Koch, T., & Dugundji, E. R. (2023). Short-term time series forecasting for multi-site municipal solid waste management. *Procedia Computer Science*, 220, 170–179. https://doi.org/10.1016/j.procs.2023.03.024

Gans, N., Koole, G., & Mandelbaum, A. (2003). Telephone call centers: Tutorial, review, and research prospects. *Manufacturing & Service Operations Management*, 5(2), 79–141. https://doi.org/10.1287/msom.5.2.79.16071

Gans, N., Shen, H., Zhou, Y.-P., Korolev, N., McCord, A., & Ristock, H. (2015). Parametric forecasting and stochastic programming models for call-center workforce scheduling. *Manufacturing & Service Operations Management*, 17(4), 571–588. https://doi.org/10.1287/msom.2015.0546

Gneiting, T. (2011). Making and evaluating point forecasts. *Journal of the American Statistical Association*, 106(494), 746–762. https://doi.org/10.1198/jasa.2011.r10138

Gneiting, T., Balabdaoui, F., & Raftery, A. E. (2007). Probabilistic forecasts, calibration and sharpness. *Journal of the Royal Statistical Society: Series B (Statistical Methodology)*, 69(2), 243–268. https://doi.org/10.1111/j.1467-9868.2007.00587.x

Gneiting, T., & Raftery, A. E. (2007). Strictly proper scoring rules, prediction, and estimation. *Journal of the American Statistical Association*, 102(477), 359–378. https://doi.org/10.1198/016214506000001437

Granger, C. W. J., & Morris, M. J. (1976). Time series modelling and interpretation. *Journal of the Royal Statistical Society: Series A (General)*, 139(2), 246–257. https://doi.org/10.2307/2345178

Harvey, D., Leybourne, S., & Newbold, P. (1997). Testing the equality of prediction mean squared errors. *International Journal of Forecasting*, 13(2), 281–291. https://doi.org/10.1016/S0169-2070(96)00719-4

Hyndman, R. J., Ahmed, R. A., Athanasopoulos, G., & Shang, H. L. (2011). Optimal combination forecasts for hierarchical time series. *Computational Statistics & Data Analysis*, 55(9), 2579–2589. https://doi.org/10.1016/j.csda.2011.03.006

Hyndman, R. J., & Athanasopoulos, G. (2021). *Forecasting: Principles and Practice* (3rd ed.). OTexts. https://otexts.com/fpp3/

Hyndman, R. J., & Koehler, A. B. (2006). Another look at measures of forecast accuracy. *International Journal of Forecasting*, 22(4), 679–688. https://doi.org/10.1016/j.ijforecast.2006.03.001

Ibrahim, R., Ye, H., L'Ecuyer, P., & Shen, H. (2016). Modeling and forecasting call center arrivals: A literature survey and a case study. *International Journal of Forecasting*, 32(3), 865–874. https://doi.org/10.1016/j.ijforecast.2015.11.012

Johnson, N. E., Ianiuk, O., Cazap, D., Liu, L., Starobin, D., Dobler, G., & Ghandehari, M. (2017). Patterns of waste generation: A gradient boosting model for short-term waste prediction in New York City. *Waste Management*, 62, 3–11. https://doi.org/10.1016/j.wasman.2017.01.037

Kontokosta, C. E., & Hong, B. (2021). Bias in smart city governance: How socio-spatial disparities in 311 complaint behavior impact the fairness of data-driven decisions. *Sustainable Cities and Society*, 64, 102503. https://doi.org/10.1016/j.scs.2020.102503

Makridakis, S., Spiliotis, E., & Assimakopoulos, V. (2020). The M4 Competition: 100,000 time series and 61 forecasting methods. *International Journal of Forecasting*, 36(1), 54–74. https://doi.org/10.1016/j.ijforecast.2019.04.014

Makridakis, S., Spiliotis, E., & Assimakopoulos, V. (2022). M5 accuracy competition: Results, findings, and conclusions. *International Journal of Forecasting*, 38(4), 1346–1364. https://doi.org/10.1016/j.ijforecast.2021.11.013

Minkoff, S. L. (2016). NYC 311: A tract-level analysis of citizen–government contacting in New York City. *Urban Affairs Review*, 52(2), 211–246. https://doi.org/10.1177/1078087415577796

Morris, T. P., White, I. R., & Crowther, M. J. (2019). Using simulation studies to evaluate statistical methods. *Statistics in Medicine*, 38(11), 2074–2102. https://doi.org/10.1002/sim.8086

O'Brien, D. T., Sampson, R. J., & Winship, C. (2015). Ecometrics in the age of big data: Measuring and assessing "broken windows" using large-scale administrative records. *Sociological Methodology*, 45(1), 101–147. https://doi.org/10.1177/0081175015576601

Petropoulos, F., et al. (2022). Forecasting: theory and practice. *International Journal of Forecasting*, 38(3), 705–871. https://doi.org/10.1016/j.ijforecast.2021.11.001

Qin, Y., Wang, R., Vakharia, A. J., Chen, Y., & Seref, M. M. H. (2011). The newsvendor problem: Review and directions for future research. *European Journal of Operational Research*, 213(2), 361–374. https://doi.org/10.1016/j.ejor.2010.11.024

Rostami-Tabar, B., & Hyndman, R. J. (2025). Hierarchical time series forecasting in emergency medical services. *Journal of Service Research*, 28(2), 278–295. https://doi.org/10.1177/10946705241232169

Seabold, S., & Perktold, J. (2010). Statsmodels: Econometric and statistical modeling with Python. In *Proceedings of the 9th Python in Science Conference* (pp. 92–96). https://doi.org/10.25080/Majora-92bf1922-011

Shen, H., & Huang, J. Z. (2008). Interday forecasting and intraday updating of call center arrivals. *Manufacturing & Service Operations Management*, 10(3), 391–410. https://doi.org/10.1287/msom.1070.0179

Tashman, L. J. (2000). Out-of-sample tests of forecasting accuracy: an analysis and review. *International Journal of Forecasting*, 16(4), 437–450. https://doi.org/10.1016/S0169-2070(00)00065-0

Taylor, J. W. (2008). A comparison of univariate time series methods for forecasting intraday arrivals at a call center. *Management Science*, 54(2), 253–265. https://doi.org/10.1287/mnsc.1070.0786

Wang, L., Qian, C., Kats, P., Kontokosta, C., & Sobolevsky, S. (2017). Structure of 311 service requests as a signature of urban location. *PLOS ONE*, 12(10), e0186314. https://doi.org/10.1371/journal.pone.0186314

Wickramasuriya, S. L., Athanasopoulos, G., & Hyndman, R. J. (2019). Optimal forecast reconciliation for hierarchical and grouped time series through trace minimization. *Journal of the American Statistical Association*, 114(526), 804–819. https://doi.org/10.1080/01621459.2018.1448825
