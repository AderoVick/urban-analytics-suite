# Service request API

Run `python -m uvicorn app.main:app` from the repository root. [Interactive documentation](http://127.0.0.1:8000/docs) includes the accepted inputs. The API reads the bundled synthetic CSV. No remote data or API key is needed.

| Request | Result |
| --- | --- |
| `GET /health` | Process status and current UTC timestamp |
| `GET /forecast` | All areas and services combined |
| `GET /forecast?area=East&category=Water` | The selected subgroup, its test scores and 14 daily rows |
| `POST /stems` with JSON `{"text":"Repairing damaged roads"}` | Porter stems from English words in a short note |

Allowed areas are `All`, `Central`, `East` and `West`. Categories are `All`, `Waste`, `Water` and `Roads`. Unknown selections or invalid note bodies return HTTP 422. A missing or invalid local dataset prevents forecast generation and returns HTTP 503. After replacing the CSV, restart the API to clear previously computed results.

The first seven rows have phase `test`. The final seven have phase `forecast` and null actual counts. Both the mean absolute error and the root mean squared error use only the test week. The ARMA model fits deviations from training-period weekday averages and adds back those weekday values. Negative predictions are clipped to zero. Each row also has `sd`, the ARMA model's forecast standard error for that day (zero when the weekday means already fit exactly). It ignores the uncertainty in the weekday means, so ranges built from it are a little narrow; the [working paper](../paper.html) measures by how much. If deviations are identically zero the weekday means already give the prediction. The benchmark repeats the prior week. Each selected aggregate is fitted separately and predictions need not sum across groups.
