import pickle

import pandas as pd

from sklearn.model_selection import train_test_split

from src.model import build_pipeline, FEATURES


def create_test_data():
    """Создаёт небольшой искусственный датасет для тестирования."""

    data = {
        "latitude": [52.37, 52.38, 52.36, 52.39, 52.35, 52.40],
        "longitude": [4.89, 4.90, 4.88, 4.91, 4.87, 4.92],
        "accommodates": [2, 3, 4, 2, 5, 3],
        "bathrooms": [1, 1, 2, 1, 2, 1],
        "bedrooms": [1, 1, 2, 1, 3, 2],
        "beds": [1, 2, 3, 1, 3, 2],
        "minimum_nights": [2, 3, 1, 2, 4, 2],
        "neighbourhood_cleansed": [
            "Centrum",
            "West",
            "Noord",
            "Centrum",
            "Oost",
            "West",
        ],
        "property_type": [
            "Apartment",
            "House",
            "Apartment",
            "House",
            "Apartment",
            "House",
        ],
        "room_type": [
            "Entire home/apt",
            "Private room",
            "Entire home/apt",
            "Private room",
            "Entire home/apt",
            "Private room",
        ],
    }

    X = pd.DataFrame(data, columns=FEATURES)
    y = pd.Series([100, 120, 150, 90, 200, 130])

    return X, y


def test_pipeline_training():
    """Проверяет обучение Pipeline."""

    X, y = create_test_data()

    pipeline = build_pipeline(
        n_estimators=10,
        max_depth=5,
        min_samples_leaf=1,
    )

    pipeline.fit(X, y)

    predictions = pipeline.predict(X)

    assert len(predictions) == len(y)


def test_pipeline_prediction():
    """Проверяет получение прогноза."""

    X, y = create_test_data()

    pipeline = build_pipeline(
        n_estimators=10,
        max_depth=5,
        min_samples_leaf=1,
    )

    pipeline.fit(X, y)

    prediction = pipeline.predict(X.head(1))

    assert len(prediction) == 1
    assert prediction[0] > 0


def test_model_save_load(tmp_path):
    """Проверяет сохранение и загрузку модели."""

    X, y = create_test_data()

    pipeline = build_pipeline(
        n_estimators=10,
        max_depth=5,
        min_samples_leaf=1,
    )

    pipeline.fit(X, y)

    model_path = tmp_path / "model.pkl"

    with open(model_path, "wb") as file:
        pickle.dump(pipeline, file)

    with open(model_path, "rb") as file:
        loaded_model = pickle.load(file)

    predictions = loaded_model.predict(X.head(2))

    assert len(predictions) == 2