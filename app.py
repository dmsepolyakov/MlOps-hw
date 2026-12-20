
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt


# Настройки страницы
st.set_page_config(
    page_title="Airbnb Data Analysis",
    page_icon="🏠",
    layout="wide"
)

# Заголовок приложения
st.title("Анализ данных Airbnb")
st.write(
    "Интерактивное приложение для анализа стоимости "
    "и характеристик жилья Airbnb."
)

# Загрузка CSV-файла
st.sidebar.header("Загрузка данных")

uploaded_file = st.sidebar.file_uploader(
    "Выберите CSV-файл",
    type=["csv"]
)

if uploaded_file is not None:

    # Чтение CSV
    try:
        df = pd.read_csv(uploaded_file)

        # Приведение цены к числовому формату
        if "price" in df.columns:
            df["price"] = pd.to_numeric(
                df["price"].astype(str).str.replace(
                    r"[$,]", "", regex=True
                ),
                errors="coerce"
            )

        st.success("Файл успешно загружен!")

        # Основная информация
        st.header("1. Обзор датасета")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Количество строк", f"{df.shape[0]:,}")

        with col2:
            st.metric("Количество столбцов", df.shape[1])

        with col3:
            st.metric(
                "Пропущенные значения",
                int(df.isna().sum().sum())
            )

        # Просмотр данных
        st.subheader("Первые строки датасета")
        st.dataframe(df.head(10), use_container_width=True)

        # Статистические показатели
        st.header("2. Статистический анализ")

        st.subheader("Описание числовых признаков")

        numeric_columns = df.select_dtypes(
            include="number"
        ).columns.tolist()

        if numeric_columns:
            st.dataframe(
                df[numeric_columns].describe().round(2),
                use_container_width=True
            )
        else:
            st.info("В датасете нет числовых столбцов.")

        # График 1: распределение стоимости
        st.header("3. Визуализация данных")

        if "price" in df.columns:

            price_data = df["price"].dropna()
            price_data = price_data[price_data > 0]

            if not price_data.empty:

                st.subheader("График 1. Распределение стоимости жилья")

                fig, ax = plt.subplots(figsize=(10, 5))

                ax.hist(
                    price_data,
                    bins=30,
                    edgecolor="black"
                )

                ax.set_title("Распределение стоимости жилья Airbnb")
                ax.set_xlabel("Стоимость")
                ax.set_ylabel("Количество объектов")
                ax.grid(axis="y", alpha=0.3)

                st.pyplot(fig)
                plt.close(fig)

            else:
                st.warning("Нет корректных значений стоимости для построения графика.")

        else:
            st.warning("В датасете отсутствует столбец price.")

        # График 2: средняя цена по типу комнаты
        if "price" in df.columns and "room_type" in df.columns:

            st.subheader("График 2. Средняя стоимость по типу комнаты")

            chart_data = df[
                ["room_type", "price"]
            ].dropna()

            chart_data = chart_data[chart_data["price"] > 0]

            average_price = (
                chart_data
                .groupby("room_type")["price"]
                .mean()
                .sort_values(ascending=False)
            )

            if not average_price.empty:

                st.bar_chart(
                    average_price,
                    x_label="Тип комнаты",
                    y_label="Средняя стоимость"
                )

            else:
                st.warning("Недостаточно данных для построения графика.")

        else:
            st.warning(
                "Для второго графика необходимы столбцы "
                "price и room_type."
            )

        # Информация о пропусках
        st.header("4. Анализ пропущенных значений")

        missing_data = df.isna().sum()

        missing_data = missing_data[
            missing_data > 0
        ].sort_values(ascending=False)

        if not missing_data.empty:
            st.dataframe(
                missing_data.rename("Количество пропусков"),
                use_container_width=True
            )
        else:
            st.success("Пропущенные значения отсутствуют.")

    except Exception as error:
        st.error(f"Ошибка при обработке файла: {error}")

else:
    st.info("Загрузите CSV-файл через боковую панель, чтобы начать анализ.")

    st.markdown(
        """
        **Поддерживаемый формат:** CSV.

        Приложение позволяет:
        - просматривать загруженные данные;
        - анализировать числовые показатели;
        - изучать распределение стоимости жилья;
        - сравнивать среднюю стоимость по типам комнат.
        """
    )
