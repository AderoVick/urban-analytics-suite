from fastapi import FastAPI
from pydantic import BaseModel
from datetime import datetime

app = FastAPI(title="Urban Analytics Suite")

class Health(BaseModel):
    status: str
    ts: str

@app.get("/health", response_model=Health)
def health():
    return Health(status="ok", ts=datetime.utcnow().isoformat())
