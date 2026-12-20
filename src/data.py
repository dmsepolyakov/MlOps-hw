
import os
import boto3
import pandas as pd

from io import BytesIO
from dotenv import load_dotenv


def load_data_from_s3():
    """
    Загружает CSV-файл непосредственно из S3-хранилища.
    """

    # Загружаем настройки из локального .env
    load_dotenv()

    # Получаем параметры подключения
    bucket = os.getenv("S3_BUCKET")
    key = os.getenv("S3_KEY")

    access_key = os.getenv("AWS_ACCESS_KEY_ID")
    secret_key = os.getenv("AWS_SECRET_ACCESS_KEY")

    region = os.getenv("AWS_DEFAULT_REGION") or "ru-central1"

    endpoint_url = (
        os.getenv("S3_ENDPOINT_URL")
        or "https://storage.yandexcloud.net"
    )

    # Проверяем наличие обязательных параметров
    if not bucket or not key:
        raise ValueError("Не заданы S3_BUCKET или S3_KEY")

    if not access_key or not secret_key:
        raise ValueError("Не заданы ключи доступа к S3")

    # Создаём S3-клиент
    s3 = boto3.client(
        "s3",
        endpoint_url=endpoint_url,
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
        region_name=region
    )

    # Получаем объект из хранилища
    response = s3.get_object(
        Bucket=bucket,
        Key=key
    )

    # Читаем содержимое CSV
    data = response["Body"].read()

    # Преобразуем CSV в DataFrame
    df = pd.read_csv(BytesIO(data))

    print("Данные успешно загружены из S3")
    print(f"Размер датасета: {df.shape}")

    return df
