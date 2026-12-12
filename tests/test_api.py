"""API contract tests: health, valid prediction, and Pydantic validation of bad inputs."""
import pytest
from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)

WEEKDAY = [30, 15, 8, 6, 8, 20, 60, 110, 150, 120, 100, 105, 115, 110, 120, 140, 180, 230, 260, 240, 210, 190,
           150, 90]
WEEKEND = [120, 90, 60, 35, 20, 15, 18, 30, 55, 80, 110, 130, 150, 160, 165, 170, 180, 190, 200, 190, 180, 175,
           165, 140]


def test_health_ok():
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert len(body["mobility_types"]) == 5


def test_predict_valid_profile():
    r = client.post("/predict", json={"zone_id": 161, "weekday_hourly": WEEKDAY, "weekend_hourly": WEEKEND})
    assert r.status_code == 200
    body = r.json()
    assert body["mobility_type"] in client.get("/health").json()["mobility_types"]
    assert 0 <= body["confidence"] <= 1
    assert abs(sum(body["probabilities"].values()) - 1) < 1e-6


def test_predict_is_scale_invariant():
    """Types describe the daily rhythm, not the volume: x10 counts -> same type."""
    a = client.post("/predict", json={"weekday_hourly": WEEKDAY, "weekend_hourly": WEEKEND}).json()
    b = client.post("/predict", json={"weekday_hourly": [10 * x for x in WEEKDAY],
                                      "weekend_hourly": [10 * x for x in WEEKEND]}).json()
    assert a["cluster_id"] == b["cluster_id"]


@pytest.mark.parametrize("payload", [
    {"weekday_hourly": WEEKDAY[:23], "weekend_hourly": WEEKEND},  # wrong length
    {"weekday_hourly": [-1] + WEEKDAY[1:], "weekend_hourly": WEEKEND},  # negative value
    {"weekday_hourly": [0] * 24, "weekend_hourly": WEEKEND},  # all zeros
    {"weekday_hourly": WEEKDAY, "weekend_hourly": WEEKEND, "zone_id": 999},  # zone id out of range
    {"weekday_hourly": WEEKDAY},  # missing field
    {"weekday_hourly": ["a"] * 24, "weekend_hourly": WEEKEND},  # wrong type
])
def test_predict_rejects_invalid_input(payload):
    assert client.post("/predict", json=payload).status_code == 422


def test_batch_prediction():
    r = client.post("/predict/batch", json={"profiles": [{"weekday_hourly": WEEKDAY, "weekend_hourly": WEEKEND}] * 3})
    assert r.status_code == 200
    assert len(r.json()) == 3


def test_airport_like_profile_is_core_hub():
    """A zone whose demand peaks in the evening and is lower at weekends looks like Midtown/airports."""
    wd = [5, 2, 1, 1, 1, 3, 8, 15, 25, 30, 32, 35, 38, 40, 45, 55, 70, 90, 95, 85, 75, 60, 40, 20]
    we = [x * 0.7 for x in wd]
    body = client.post("/predict", json={"weekday_hourly": wd, "weekend_hourly": we}).json()
    assert body["mobility_type"].startswith("Core hubs")
