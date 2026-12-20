
import os
import pickle
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.model import FEATURES


# Определяем путь к сохранённой модели
MODEL_DIR = Path(os.getenv("MODEL_DIR", "models"))
MODEL_PATH = MODEL_DIR / "model.pkl"


# Описываем структуру входных данных
class PredictionRequest(BaseModel):
    latitude: float
    longitude: float
    accommodates: float
    bathrooms: float
    bedrooms: float
    beds: float
    minimum_nights: float
    neighbourhood_cleansed: str
    property_type: str
    room_type: str


# Загружаем модель при запуске приложения
@asynccontextmanager
async def lifespan(app: FastAPI):
    if not MODEL_PATH.exists():
        raise RuntimeError(
            f"Файл модели не найден: {MODEL_PATH}"
        )

    with open(MODEL_PATH, "rb") as file:
        app.state.model = pickle.load(file)

    print(f"Модель успешно загружена: {MODEL_PATH}")

    yield


# Создаём FastAPI-приложение
app = FastAPI(
    title="Airbnb Price Prediction API",
    description="API для прогнозирования стоимости жилья Airbnb",
    version="1.0.0",
    lifespan=lifespan,
)


# Проверка доступности API
@app.get("/health")
def health():
    return {"status": "ok"}


# Получение прогноза стоимости жилья
@app.post("/predict")
def predict(request: PredictionRequest):
    try:
        # Преобразуем входные данные в DataFrame
        data = pd.DataFrame(
            [request.model_dump()],
            columns=FEATURES
        )

        # Получаем прогноз модели
        prediction = app.state.model.predict(data)

        # Возвращаем результат
        return {
            "predicted_price": round(float(prediction[0]), 2)
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Ошибка прогнозирования: {str(error)}"
        )
