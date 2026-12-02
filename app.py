"""Streamlit-приложение для предсказания стоимости подержанного автомобиля."""

from pathlib import Path
import pickle

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st


st.set_page_config(page_title="Оценка стоимости автомобиля", page_icon="🚗", layout="wide")

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "car_price_model.pickle"
DATA_PATH = BASE_DIR / "cars_train.csv"
DATA_URL = (
    "https://raw.githubusercontent.com/Murcha1990/MLDS_ML_2022/"
    "main/Hometasks/HT1/cars_train.csv"
)


@st.cache_resource
def load_model():
    with MODEL_PATH.open("rb") as file:
        return pickle.load(file)


@st.cache_data(show_spinner=False)
def load_eda_data():
    data = pd.read_csv(DATA_PATH if DATA_PATH.exists() else DATA_URL)
    for column in ["mileage", "engine", "max_power"]:
        if column in data.columns:
            data[column] = pd.to_numeric(
                data[column].astype(str).str.split().str[0], errors="coerce"
            )
    return data


def make_features(raw_car, saved):
    """Повторяет преобразование признаков из задания 16."""
    encoder = saved["encoder"]
    cat_cols = saved["categorical_columns"]
    feature_cols = saved["feature_columns"]

    raw = pd.DataFrame([raw_car])
    missing = [column for column in cat_cols if column not in raw.columns]
    if missing:
        raise ValueError(f"Не хватает категориальных признаков: {missing}")

    encoded = encoder.transform(raw[cat_cols])
    encoded_df = pd.DataFrame(
        encoded, columns=encoder.get_feature_names_out(cat_cols), index=raw.index
    )
    features = pd.concat([raw.drop(columns=cat_cols), encoded_df], axis=1)
    return features.reindex(columns=feature_cols, fill_value=0)


st.title("🚗 Предсказание стоимости автомобиля")
st.write("Приложение использует Ridge-регрессию, обученную в домашнем задании.")

try:
    saved = load_model()
    model = saved["model"]
    encoder = saved["encoder"]
except FileNotFoundError:
    st.error(
        "Не найден car_price_model.pickle. Добавь файл в ту же папку, "
        "что и app.py, затем перезапусти приложение."
    )
    st.stop()
except Exception as error:
    st.error(f"Не удалось загрузить модель: {error}")
    st.stop()

required_keys = {"model", "encoder", "feature_columns", "categorical_columns"}
if not required_keys.issubset(saved):
    st.error("В .pickle отсутствуют необходимые данные для обработки новых автомобилей.")
    st.stop()

page_eda, page_predict, page_coeff = st.tabs(
    ["📊 Анализ данных", "💰 Прогноз цены", "📈 Коэффициенты модели"]
)

with page_eda:
    st.subheader("Основные графики по данным об автомобилях")
    st.caption("Для визуализаций используется обучающий датасет до удаления дубликатов.")
    try:
        df = load_eda_data()
        st.write(f"Автомобилей в исходном наборе: {len(df):,}")
        column_left, column_right = st.columns(2)
        with column_left:
            fig, ax = plt.subplots(figsize=(7, 4))
            prices = pd.to_numeric(df["selling_price"], errors="coerce").dropna()
            ax.hist(prices, bins=40, edgecolor="white")
            ax.set_title("Распределение цен автомобилей")
            ax.set_xlabel("Цена")
            ax.set_ylabel("Количество")
            st.pyplot(fig)
            plt.close(fig)
        with column_right:
            fig, ax = plt.subplots(figsize=(7, 4))
            ax.scatter(df["max_power"], df["selling_price"], alpha=0.25, s=12)
            ax.set_title("Зависимость цены от мощности")
            ax.set_xlabel("Мощность (bhp)")
            ax.set_ylabel("Цена")
            st.pyplot(fig)
            plt.close(fig)

        fig, ax = plt.subplots(figsize=(9, 4))
        types = ["Manual", "Automatic"]
        groups = [
            df.loc[df["transmission"] == item, "selling_price"].dropna()
            for item in types
        ]
        ax.boxplot(groups, tick_labels=types, showfliers=False)
        ax.set_title("Цены автомобилей по типу коробки передач")
        ax.set_ylabel("Цена")
        st.pyplot(fig)
        plt.close(fig)

        st.caption(
            "По результатам анализа мощность положительно связана с ценой; "
            "автомобили с автоматической коробкой передач часто дороже. "
            "Это наблюдения по данным, а не доказательство причинно-следственной связи."
        )
    except Exception as error:
        st.warning(
            "Не удалось загрузить данные для EDA. Можно положить cars_train.csv "
            f"в репозиторий рядом с app.py. Подробности: {error}"
        )

with page_predict:
    st.subheader("Введите характеристики автомобиля")
    st.caption(
        "Поля соответствуют признакам, которые использовались при обучении Ridge. "
        "Цена выводится в денежных единицах исходного датасета (индийские рупии, INR)."
    )

    raw_car = {}
    with st.form("car_form"):
        left, right = st.columns(2)
        with left:
            raw_car["year"] = st.number_input("Год выпуска", min_value=1980, max_value=2030, value=2017, step=1)
            raw_car["km_driven"] = st.number_input("Пробег (км)", min_value=0, value=60000, step=1000)
            raw_car["mileage"] = st.number_input("Экономичность (число из mileage)", min_value=0.0, value=18.0, step=0.1)
            raw_car["engine"] = st.number_input("Объём двигателя (см³)", min_value=0.0, value=1200.0, step=50.0)
            raw_car["max_power"] = st.number_input("Мощность (bhp)", min_value=0.0, value=80.0, step=1.0)

        categories_by_column = {
            name: values
            for name, values in zip(saved["categorical_columns"], encoder.categories_)
        }
        names = {
            "fuel": "Топливо", "seller_type": "Тип продавца",
            "transmission": "Коробка передач", "owner": "Количество владельцев (категория)",
            "seats": "Количество мест",
        }
        with right:
            for column in saved["categorical_columns"]:
                options = list(categories_by_column[column])
                if not options:
                    st.error(f"Для {column} нет допустимых значений в энкодере")
                    st.stop()
                raw_car[column] = st.selectbox(
                    names.get(column, column), options=options,
                    format_func=lambda value: str(int(value)) if isinstance(value, (int, float, np.number)) and float(value).is_integer() else str(value),
                )
        submitted = st.form_submit_button("Рассчитать цену", type="primary")

    if submitted:
        try:
            features = make_features(raw_car, saved)
            price = float(model.predict(features)[0])
            if not np.isfinite(price):
                st.error("Модель вернула некорректное значение.")
            elif price < 0:
                st.warning("Модель предсказала отрицательную цену — такой прогноз нельзя интерпретировать как реальную стоимость.")
                st.metric("Прогноз модели", f"{price:,.0f} INR")
            else:
                st.metric("Прогнозируемая цена", f"{price:,.0f} INR")
                st.info("Оценка приблизительная. В тесте лишь 24,6% прогнозов имели ошибку не больше 10%.")
        except Exception as error:
            st.error(f"Не удалось рассчитать цену: {error}")

with page_coeff:
    st.subheader("Коэффициенты обученной Ridge-регрессии")
    coefficients = np.asarray(model.coef_).ravel()
    feature_names = saved["feature_columns"]
    if len(coefficients) != len(feature_names):
        st.error("Число коэффициентов не совпадает с количеством признаков.")
    else:
        coef_df = pd.DataFrame({"Признак": feature_names, "Коэффициент": coefficients})
        coef_df = coef_df.sort_values("Коэффициент")
        fig, ax = plt.subplots(figsize=(9, max(5, len(coef_df) * 0.32)))
        colors = ["#c14953" if value < 0 else "#4275aa" for value in coef_df["Коэффициент"]]
        ax.barh(coef_df["Признак"], coef_df["Коэффициент"], color=colors)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_xlabel("Коэффициент модели")
        ax.set_title("Положительные и отрицательные коэффициенты")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        st.dataframe(coef_df.sort_values("Коэффициент", ascending=False), hide_index=True)
        st.caption(
            "Признаки здесь не стандартизированы, поэтому напрямую сравнивать "
            "величины коэффициентов разных числовых признаков нельзя. "
            "Коэффициенты категорий интерпретируются относительно базовой категории."
        )
