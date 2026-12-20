import pickle
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src import api


class FakeModel:
    """Имитация обученной модели."""

    def predict(self, data):
        return [150.0]


@pytest.fixture
def client(monkeypatch, tmp_path):
    """Создаёт тестовый клиент без загрузки реальной модели."""

    # Создаём временный файл модели
    model_path = tmp_path / "model.pkl"
    model_path.touch()

    # Подменяем путь к модели
    monkeypatch.setattr(api, "MODEL_PATH", model_path)

    # Подменяем загрузку модели
    monkeypatch.setattr(
        pickle,
        "load",
        lambda file: FakeModel()
    )

    with TestClient(api.app) as test_client:
        yield test_client


def test_health(client):
    """Проверяет доступность API."""

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict(client):
    """Проверяет работу эндпоинта прогнозирования."""

    data = {
        "latitude": 52.37,
        "longitude": 4.89,
        "accommodates": 2,
        "bathrooms": 1,
        "bedrooms": 1,
        "beds": 1,
        "minimum_nights": 2,
        "neighbourhood_cleansed": "Centrum",
        "property_type": "Apartment",
        "room_type": "Entire home/apt",
    }

    response = client.post("/predict", json=data)

    assert response.status_code == 200
    assert response.json()["predicted_price"] == 150.0