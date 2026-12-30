"""Read-only API backed by the local, synthetic service panel."""
from datetime import datetime, timezone
from functools import lru_cache
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from src.forecast import daily, evaluate, load_data, scores
from src.preprocess import tokenize_stem

app = FastAPI(title="Urban Analytics Suite", version="1.0.0")
Area = Literal["All", "Central", "East", "West"]
Service = Literal["All", "Waste", "Water", "Roads"]


class Health(BaseModel):
    status: str
    ts: str


class Note(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    text: str = Field(min_length=1, max_length=1000, pattern="[A-Za-z]")


@app.get("/health", response_model=Health)
def health():
    """Process liveness. Data checks run on the first forecast request."""
    return Health(status="ok", ts=datetime.now(timezone.utc).isoformat())


@app.post("/stems")
def stems(note: Note):
    """Preview English service-note stems using the local Porter stemmer."""
    return {"stems": tokenize_stem(note.text)}


@lru_cache(maxsize=16)
def _result(area, category):
    series = daily(load_data(), area, category)
    result = evaluate(series)
    rows = []
    for row in result.itertuples():
        rows.append({
            "date": row.date.date().isoformat(),
            "phase": row.phase,
            "actual": int(row.actual) if row.phase == "test" else None,
            "arma": float(row.arma),
            "baseline": int(row.baseline),
            "sd": float(row.sd),
        })
    return {
        "synthetic": True,
        "area": area,
        "category": category,
        "history_days": len(series),
        "scores": scores(result),
        "rows": rows,
    }


@app.get("/forecast")
def forecast(area: Area = "All", category: Service = "All"):
    """Score the last week from one origin and project the following week."""
    try:
        return _result(area, category)
    except (ValueError, OSError) as exc:
        raise HTTPException(status_code=503, detail="Check the local data and model fit.") from exc
