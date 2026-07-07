"""End-to-end smoke tests for the AG News API (uses the committed artifact)."""

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_model_info():
    r = client.get("/model/info")
    assert r.status_code == 200
    body = r.json()
    assert body["name"] == "agnews-tfidf-logreg"
    assert set(body["classes"].values()) == {"World", "Sports", "Business", "Sci/Tech"}


def test_predict_sports():
    r = client.post("/predict", json={"text": "The team won the championship final in overtime last night"})
    assert r.status_code == 200
    assert r.json()["category"] == "Sports"


def test_predict_scitech():
    r = client.post("/predict", json={"text": "New smartphone chip doubles AI processing speed, says Intel"})
    assert r.status_code == 200
    body = r.json()
    assert body["category"] in {"Sci/Tech", "Business"}
    assert abs(sum(body["probabilities"].values()) - 1.0) < 1e-3


def test_predict_validation():
    r = client.post("/predict", json={"text": ""})
    assert r.status_code == 422


def test_batch():
    r = client.post("/predict/batch", json={"texts": ["Stocks fall on Wall Street", "Nadal wins the open"]})
    assert r.status_code == 200
    assert len(r.json()["results"]) == 2
