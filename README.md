
# MLOps Project — Rental Price Prediction

## Описание проекта

Проект посвящён разработке ML-системы для прогнозирования
стоимости аренды жилья с использованием Python и инструментов MLOps.

В рамках проекта реализуется полный цикл работы с моделью
машинного обучения:
- загрузка исходных данных из S3;
- предварительная обработка данных;
- обучение модели машинного обучения;
- создание воспроизводимого sklearn Pipeline;
- сохранение и загрузка обученной модели;
- контейнеризация с использованием Docker;
- создание API для получения предсказаний;
- отслеживание экспериментов с помощью MLflow;
- автоматическое тестирование;
- настройка CI через GitHub Actions;
- визуализация результатов с помощью Streamlit.

## Данные

Исходный датасет хранится в S3.

Bucket: `mlops26-course-bucket`
Key: `prepared/listings.csv`

Данные загружаются непосредственно из S3
с использованием библиотеки boto3.

## Используемые технологии

- Python
- Pandas
- NumPy
- Scikit-learn
- Boto3
- Jupyter Notebook
- Docker
- Docker Compose
- FastAPI
- MLflow
- Pytest
- GitHub Actions
- Streamlit

## Структура проекта

mlops-project/
├── notebooks/
├── src/
├── tests/
├── streamlit_app/
├── .github/
├── Dockerfile.train
├── Dockerfile.api
├── compose.yaml
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md

