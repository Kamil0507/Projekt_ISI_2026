"""Testy API Flask: rekomendacje, cold start, feedback, test A/B, metryki."""
from __future__ import annotations

from pathlib import Path

import pytest

import db
import train as train_module
from app import create_app


@pytest.fixture(scope="module")
def model_file(tmp_path_factory) -> Path:
    """Model trenowany raz na potrzeby testow API."""
    out = tmp_path_factory.mktemp("models") / "model.joblib"
    train_module.train(k=20, weight=0.2, out=out)
    return out


@pytest.fixture
def client(model_file: Path, tmp_path: Path):
    app = create_app(model_path=model_file, db_path=tmp_path / "test.db")
    app.config.update(TESTING=True)
    return app.test_client()


def test_health_zwraca_metadane_modelu(client):
    data = client.get("/api/health").get_json()
    assert data["status"] == "ok"
    assert data["model"]["movies"] > 0


def test_lista_uzytkownikow_i_filmow(client):
    users = client.get("/api/users").get_json()
    movies = client.get("/api/movies").get_json()
    assert users["total"] > 0
    assert users["users"][0]["ratings"] > 0
    assert len(movies["movies"]) > 0
    assert "overview" in movies["movies"][0]


def test_rekomendacje_dla_znanego_uzytkownika(client):
    data = client.get("/api/recommend?user=1&n=5").get_json()
    assert len(data["items"]) == 5
    assert data["items"][0]["rank"] == 1
    assert sum(data["weights"].values()) == pytest.approx(1.0, abs=0.01)


@pytest.mark.parametrize("engine", ["hybrid", "content", "cf", "popularity"])
def test_kazdy_silnik_odpowiada(client, engine):
    data = client.get(f"/api/recommend?user=1&engine={engine}&n=3").get_json()
    assert len(data["items"]) == 3
    assert data["engine"] == engine


def test_waga_zmienia_sklad_rekomendacji(client):
    a = client.get("/api/recommend?user=1&weight=0&n=5").get_json()
    b = client.get("/api/recommend?user=1&weight=1&n=5").get_json()
    assert [i["movieId"] for i in a["items"]] != [i["movieId"] for i in b["items"]]


def test_nieznany_uzytkownik_i_silnik_koncza_sie_bledem(client):
    assert client.get("/api/recommend?user=999999").status_code == 404
    assert client.get("/api/recommend?user=1&engine=magia").status_code == 400
    assert client.get("/api/recommend").status_code == 400


def test_cold_start_tworzy_uzytkownika_i_poleca(client):
    data = client.post("/api/coldstart", json={"liked": [1, 2, 3], "n": 4}).get_json()
    assert data["userId"] >= db.NEW_USER_OFFSET
    assert len(data["items"]) == 4
    assert not {i["movieId"] for i in data["items"]} & {1, 2, 3}

    # nowy uzytkownik dziala tez w zwyklym endpoincie
    later = client.get(f"/api/recommend?user={data['userId']}&n=3").get_json()
    assert later["newUser"] is True
    assert len(later["items"]) == 3


def test_cold_start_wymaga_trzech_filmow(client):
    assert client.post("/api/coldstart", json={"liked": [1]}).status_code == 400


def test_feedback_zapisuje_sie_i_wplywa_na_rekomendacje(client):
    first = client.get("/api/recommend?user=1&n=3").get_json()["items"][0]
    assert client.post(
        "/api/feedback", json={"userId": 1, "movieId": first["movieId"], "value": -1}
    ).get_json()["ok"]

    after = client.get("/api/recommend?user=1&n=3").get_json()
    assert first["movieId"] not in [i["movieId"] for i in after["items"]]


def test_feedback_waliduje_dane(client):
    assert client.post("/api/feedback", json={"userId": 1}).status_code == 400
    assert client.post(
        "/api/feedback", json={"userId": 1, "movieId": 999999, "value": 1}
    ).status_code == 404


def test_ab_przypisuje_staly_wariant(client):
    first = client.get("/api/ab?user=5").get_json()
    second = client.get("/api/ab?user=5").get_json()
    assert first["variant"] == second["variant"]
    assert first["variant"] in {"A", "B"}
    assert len(first["items"]) == 5


def test_ab_zlicza_wyniki_obu_wariantow(client):
    for user in (2, 3, 4, 5, 6, 7):
        data = client.get(f"/api/ab?user={user}&n=1").get_json()
        client.post(
            "/api/feedback",
            json={
                "userId": user,
                "movieId": data["items"][0]["movieId"],
                "value": 1 if user % 2 else -1,
                "variant": data["variant"],
            },
        )
    variants = client.get("/api/ab/results").get_json()["variants"]
    assert variants
    for row in variants:
        assert row["total"] == row["likes"] + row["dislikes"]
        assert 0.0 <= row["like_rate"] <= 1.0


def test_metryki_zwracaja_tabele_ablacji(client):
    response = client.get("/api/metrics")
    if response.status_code == 404:
        pytest.skip("brak reports/results.json - uruchom python eval.py")
    data = response.get_json()
    assert data["ablation"]
    assert {"full", "no_cf", "no_content"} <= {row["variant"] for row in data["ablation"]}


def test_frontend_sie_serwuje(client):
    assert client.get("/").status_code == 200
    assert client.get("/static/app.js").status_code == 200
