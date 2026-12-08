#!/usr/bin/env python3
"""CLI-инференс для module-1-titanic.

Загружает сохранённые артефакты и повторяет подготовку признаков из
notebook.ipynb. Не требует запуска Jupyter.

Примеры
-------
python predict.py --demo
python predict.py --pclass 1 --sex female --age 25 --sibsp 1 --parch 0 \
    --fare 100 --embarked C --cabin C85 --name "Doe, Mrs. Jane"
python predict.py --model dt --pclass 3 --sex male --age 30 --fare 7.25 --embarked S
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

MODULE_DIR = Path(__file__).resolve().parent
MODELS_DIR = MODULE_DIR / "models"

TITLE_MAP = {
    "Mr": "Mr", "Mrs": "Mrs", "Miss": "Miss", "Master": "Master",
    "Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs",
    "Lady": "Rare", "Countess": "Rare", "Capt": "Rare", "Col": "Rare",
    "Don": "Rare", "Dr": "Rare", "Major": "Rare", "Rev": "Rare",
    "Sir": "Rare", "Jonkheer": "Rare", "Dona": "Rare",
}

DEMO_PROFILES = [
    {
        "label": "1. Женщина, 1 класс, 25 лет, каюта C85",
        "Pclass": 1, "Sex": "female", "Age": 25, "SibSp": 1, "Parch": 0,
        "Fare": 100.0, "Embarked": "C", "Cabin": "C85", "Name": "Doe, Mrs. Jane",
    },
    {
        "label": "2. Мужчина, 3 класс, 30 лет, без каюты",
        "Pclass": 3, "Sex": "male", "Age": 30, "SibSp": 0, "Parch": 0,
        "Fare": 7.25, "Embarked": "S", "Cabin": None, "Name": "Doe, Mr. John",
    },
    {
        "label": "3. Девочка, 2 класс, 5 лет, семья 5",
        "Pclass": 2, "Sex": "female", "Age": 5, "SibSp": 3, "Parch": 1,
        "Fare": 30.0, "Embarked": "S", "Cabin": None, "Name": "Doe, Miss. Anna",
    },
    {
        "label": "4. Мужчина, 1 класс, 60 лет, дорогой билет",
        "Pclass": 1, "Sex": "male", "Age": 60, "SibSp": 0, "Parch": 0,
        "Fare": 200.0, "Embarked": "C", "Cabin": "B22", "Name": "Doe, Mr. Old",
    },
    {
        "label": "5. Женщина, 3 класс, 22 года, порт Q",
        "Pclass": 3, "Sex": "female", "Age": 22, "SibSp": 0, "Parch": 0,
        "Fare": 8.0, "Embarked": "Q", "Cabin": None, "Name": "Doe, Miss. Kate",
    },
    {
        "label": "6. Пропуски: возраст, тариф, порт",
        "Pclass": 2, "Sex": "male", "Age": None, "SibSp": 0, "Parch": 0,
        "Fare": None, "Embarked": None, "Cabin": None, "Name": "Doe, Master. Child",
    },
]


def extract_title(name):
    """Извлекает титул из имени; None, если имени нет."""
    if pd.isna(name):
        return None
    match = re.search(r",\s*([^\.]+)\.", str(name))
    return match.group(1).strip() if match else None


def transform_preprocessor(df: pd.DataFrame, params: dict, feature_cols: list[str]) -> pd.DataFrame:
    """Повторяет подготовку признаков из ноутбука без использования target."""
    d = df.copy()

    # --- Типы: одна строка с None не должна ломать log1p ---
    d["Age"] = pd.to_numeric(d["Age"], errors="coerce")
    d["Fare"] = pd.to_numeric(d["Fare"], errors="coerce")
    d["SibSp"] = pd.to_numeric(d["SibSp"], errors="coerce").fillna(0).astype(int)
    d["Parch"] = pd.to_numeric(d["Parch"], errors="coerce").fillna(0).astype(int)
    d["Pclass"] = pd.to_numeric(d["Pclass"], errors="coerce").fillna(3).astype(int)

    # --- Title: из имени, иначе по полу и возрасту ---
    d["Title"] = d["Name"].map(extract_title).map(TITLE_MAP)
    d.loc[d["Title"].isna() & (d["Sex"] == "female") & (d["Age"] < 16), "Title"] = "Miss"
    d.loc[d["Title"].isna() & (d["Sex"] == "male") & (d["Age"] < 16), "Title"] = "Master"
    d.loc[d["Title"].isna() & (d["Sex"] == "female"), "Title"] = "Mrs"
    d.loc[d["Title"].isna() & (d["Sex"] == "male"), "Title"] = "Mr"
    d["Title"] = d["Title"].fillna("Rare")

    # --- Производные признаки ---
    d["Has_Cabin"] = d["Cabin"].notna().astype(int)
    d["Family_Size"] = d["SibSp"] + d["Parch"] + 1
    d["Is_Alone"] = (d["Family_Size"] == 1).astype(int)

    # --- Age: групповая медиана train, fallback — медиана уже заполненных ---
    def age_fill(row):
        if pd.notna(row["Age"]):
            return row["Age"]
        return params["age_median"].get(f"{int(row['Pclass'])}|{row['Sex']}", np.nan)

    d["Age"] = d.apply(age_fill, axis=1)
    d["Age"] = d["Age"].fillna(d["Age"].median())

    # --- Fare: медиана train; log1p после заполнения ---
    d["Fare"] = d["Fare"].fillna(params["fare_median"])
    d["Fare_Log"] = np.log1p(d["Fare"].astype(float))

    # --- Embarked: мода train ---
    d["Embarked"] = d["Embarked"].fillna(params["embarked_mode"])

    # --- Пол и взаимодействие ---
    d["Sex_Encoded"] = d["Sex"].map(params["sex_map"]).fillna(0).astype(int)
    d["Pclass_Sex"] = d["Pclass"] * d["Sex_Encoded"]

    # --- One-hot и стабильный порядок признаков ---
    d = pd.get_dummies(d, columns=["Embarked", "Title"], prefix=["Embarked", "Title"])
    for col in feature_cols:
        if col not in d.columns:
            d[col] = 0.0
        d[col] = pd.to_numeric(d[col], errors="coerce").fillna(0.0).astype(float)
    return d


def load_artifacts(model_name: str):
    """Загружает модель, scaler (для LR), список признаков и prep_params."""
    feature_cols = json.loads((MODELS_DIR / "feature_cols.json").read_text(encoding="utf-8"))
    params = json.loads((MODELS_DIR / "prep_params.json").read_text(encoding="utf-8"))
    if model_name == "lr":
        model = joblib.load(MODELS_DIR / "lr_model.pkl")
        scaler = joblib.load(MODELS_DIR / "scaler.pkl")
    elif model_name == "dt":
        model = joblib.load(MODELS_DIR / "dt_model.pkl")
        scaler = None
    else:
        raise ValueError(f"Неизвестная модель: {model_name}")
    return model, scaler, feature_cols, params


def predict_passenger(passenger_data: dict, model, scaler, feature_cols, params,
                      use_scaling: bool = True, threshold: float = 0.5):
    """Возвращает (класс, вероятность) для одного пассажира."""
    row = {
        "PassengerId": passenger_data.get("PassengerId", 0),
        "Pclass": passenger_data.get("Pclass", 3),
        "Name": passenger_data.get("Name"),
        "Sex": passenger_data.get("Sex", "male"),
        "Age": passenger_data.get("Age"),
        "SibSp": passenger_data.get("SibSp", 0),
        "Parch": passenger_data.get("Parch", 0),
        "Ticket": passenger_data.get("Ticket"),
        "Fare": passenger_data.get("Fare"),
        "Cabin": passenger_data.get("Cabin"),
        "Embarked": passenger_data.get("Embarked"),
    }
    frame = pd.DataFrame([row])
    features = transform_preprocessor(frame, params, feature_cols)
    X_new = features.reindex(columns=feature_cols, fill_value=0.0).astype(float)
    if use_scaling:
        if scaler is None:
            raise ValueError("Для use_scaling=True нужен scaler.")
        X_new = scaler.transform(X_new)
    probability = float(model.predict_proba(X_new)[0, 1])
    prediction = int(probability >= threshold)
    return prediction, probability


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Инференс Titanic по сохранённым артефактам module-1-titanic."
    )
    parser.add_argument("--model", choices=["lr", "dt"], default="lr",
                        help="lr — Logistic Regression (по умолчанию), dt — Decision Tree")
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="Порог вероятности для класса 1 (по умолчанию 0.5)")
    parser.add_argument("--pclass", type=int, default=3, choices=[1, 2, 3])
    parser.add_argument("--sex", choices=["male", "female"], default="male")
    parser.add_argument("--age", type=float, default=None)
    parser.add_argument("--sibsp", type=int, default=0)
    parser.add_argument("--parch", type=int, default=0)
    parser.add_argument("--fare", type=float, default=None)
    parser.add_argument("--embarked", choices=["C", "Q", "S"], default=None)
    parser.add_argument("--cabin", type=str, default=None)
    parser.add_argument("--name", type=str, default=None)
    parser.add_argument("--demo", action="store_true",
                        help="Прогнать шесть демонстрационных профилей")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    model, scaler, feature_cols, params = load_artifacts(args.model)
    use_scaling = args.model == "lr"

    if args.demo:
        rows = []
        for profile in DEMO_PROFILES:
            prediction, probability = predict_passenger(
                profile, model, scaler, feature_cols, params,
                use_scaling=use_scaling, threshold=args.threshold,
            )
            rows.append({
                "profile": profile["label"],
                "prediction": prediction,
                "survived": bool(prediction),
                "probability": round(probability, 6),
            })
        print(json.dumps({
            "model": "logistic_regression" if args.model == "lr" else "decision_tree",
            "threshold": args.threshold,
            "results": rows,
        }, ensure_ascii=False, indent=2))
        return

    payload = {
        "Pclass": args.pclass,
        "Sex": args.sex,
        "Age": args.age,
        "SibSp": args.sibsp,
        "Parch": args.parch,
        "Fare": args.fare,
        "Embarked": args.embarked,
        "Cabin": args.cabin,
        "Name": args.name,
    }
    prediction, probability = predict_passenger(
        payload, model, scaler, feature_cols, params,
        use_scaling=use_scaling, threshold=args.threshold,
    )
    print(json.dumps({
        "model": "logistic_regression" if args.model == "lr" else "decision_tree",
        "threshold": args.threshold,
        "passenger": payload,
        "prediction": prediction,
        "survived": bool(prediction),
        "probability": round(probability, 6),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
