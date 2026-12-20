
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# Числовые признаки
NUMERIC_FEATURES = [
    "latitude",
    "longitude",
    "accommodates",
    "bathrooms",
    "bedrooms",
    "beds",
    "minimum_nights",
]

# Категориальные признаки
CATEGORICAL_FEATURES = [
    "neighbourhood_cleansed",
    "property_type",
    "room_type",
]

# Все признаки модели
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Целевая переменная
TARGET = "price"


def build_pipeline(
    n_estimators=200,
    max_depth=15,
    min_samples_leaf=5,
    random_state=42
):
    """
    Создаёт полный ML Pipeline:
    предобработка данных + модель Random Forest.

    Параметры:
    n_estimators — количество деревьев;
    max_depth — максимальная глубина деревьев;
    min_samples_leaf — минимальное количество объектов в листе;
    random_state — фиксированное состояние генератора случайных чисел.
    """

    # Обработка числовых признаков
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    # Обработка категориальных признаков
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    # Объединение преобразований
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ]
    )

    # Полный Pipeline
    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "model",
                RandomForestRegressor(
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    min_samples_leaf=min_samples_leaf,
                    random_state=random_state,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    return pipeline