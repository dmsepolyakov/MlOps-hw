
import os
import pickle
from pathlib import Path

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from src.data import load_data_from_s3
from src.model import build_pipeline, FEATURES, TARGET


def main():
    # Определяем корневую директорию проекта
    project_root = Path(__file__).resolve().parent.parent

    # Получаем путь для сохранения модели из переменной окружения
    model_dir = Path(os.getenv("MODEL_DIR", project_root / "models"))

    # Создаём директорию, если она отсутствует
    model_dir.mkdir(parents=True, exist_ok=True)

    # Формируем полный путь к файлу модели
    model_path = model_dir / "model.pkl"

    print("Загрузка данных из S3...")

    # Загружаем исходный датасет
    df = load_data_from_s3()

    print(f"Размер датасета: {df.shape}")

    # Проверяем наличие необходимых столбцов
    required_columns = FEATURES + [TARGET]
    missing_columns = set(required_columns) - set(df.columns)

    if missing_columns:
        raise ValueError(f"Отсутствуют столбцы: {missing_columns}")

    # Преобразуем целевую переменную в числовой формат
    df[TARGET] = __import__("pandas").to_numeric(
        df[TARGET], errors="coerce"
    )

    # Удаляем строки с отсутствующей или некорректной стоимостью
    df = df.dropna(subset=[TARGET])

    # Оставляем только объекты с положительной стоимостью
    df = df[df[TARGET] > 0]

    # Выделяем признаки и целевую переменную
    X = df[FEATURES]
    y = df[TARGET]

    # Разделяем данные на обучающую и тестовую выборки
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    print(f"Обучающая выборка: {X_train.shape}")
    print(f"Тестовая выборка: {X_test.shape}")

    # Создаём Pipeline
    pipeline = build_pipeline()

    print("Обучение модели...")

    # Обучаем Pipeline
    pipeline.fit(X_train, y_train)

    # Получаем предсказания на тестовой выборке
    y_pred = pipeline.predict(X_test)

    # Вычисляем метрики качества
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)

    # Выводим результаты обучения
    print("\nРезультаты обучения:")
    print(f"MAE:  {mae:.2f}")
    print(f"MSE:  {mse:.2f}")
    print(f"RMSE: {rmse:.2f}")
    print(f"R²:   {r2:.4f}")

    # Сохраняем обученный Pipeline
    with open(model_path, "wb") as file:
        pickle.dump(pipeline, file)

    print(f"\nМодель успешно сохранена: {model_path}")


if __name__ == "__main__":
    main()
