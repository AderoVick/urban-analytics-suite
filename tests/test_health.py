from datetime import datetime

from httpx import ASGITransport, AsyncClient
import pytest

from app import main

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
async def client():
    main._result.cache_clear()
    async with AsyncClient(transport=ASGITransport(app=main.app), base_url="http://test") as api:
        yield api
    main._result.cache_clear()


async def test_health(client):
    response = await client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert datetime.fromisoformat(response.json()["ts"]).tzinfo


async def test_forecast(client):
    result = await client.get("/forecast", params={"area": "Central", "category": "Water"})
    assert result.status_code == 200
    data = result.json()
    assert data["history_days"] == 84 and data["synthetic"]
    assert data["area"] == "Central" and data["category"] == "Water"
    assert len(data["rows"]) == 14
    assert data["rows"][7]["actual"] is None
    assert data["scores"]["arma"]["mae"] >= 0
    assert all(row["sd"] >= 0 for row in data["rows"])


async def test_bad_group(client):
    assert (await client.get("/forecast?area=Unknown")).status_code == 422
    assert (await client.get("/forecast?category=Unknown")).status_code == 422


async def test_offline_stemming(client):
    result = await client.post("/stems", json={"text": "Repairing damaged roads"})
    assert result.json()["stems"] == ["repair", "damag", "road"]
    for content in ("", "   ", "79", "t" * 1001):
        assert (await client.post("/stems", json={"text": content})).status_code == 422


async def test_missing_data(client, monkeypatch):
    def unavailable():
        raise FileNotFoundError("secret local path")

    monkeypatch.setattr(main, "load_data", unavailable)
    result = await client.get("/forecast")
    assert result.status_code == 503
    assert "secret local path" not in result.text
