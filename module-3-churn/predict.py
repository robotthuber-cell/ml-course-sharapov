#!/usr/bin/env python3
"""CLI-инференс для module-3-churn.

Загружает Optuna-LightGBM, LabelEncoder'ы и prep_params, повторяет
подготовку признаков из notebook.ipynb и печатает вероятность оттока.

Примеры
-------
python predict.py --demo
python predict.py --contract Month-to-month --tenure 2 --internet-service "Fiber optic" \
    --online-security No --tech-support No --payment-method "Electronic check" \
    --monthly-charges 95 --total-charges 190
python predict.py --contract "Two year" --tenure 60 --internet-service DSL \
    --online-security Yes --tech-support Yes --monthly-charges 55 --total-charges 3300
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

MODULE_DIR = Path(__file__).resolve().parent
MODELS_DIR = MODULE_DIR / "models"

DEMO_PROFILES = [
    {
        "label": "1. Высокий риск: месяц, fiber, 2 месяца, без поддержки",
        "Contract": "Month-to-month", "tenure": 2, "InternetService": "Fiber optic",
        "OnlineSecurity": "No", "TechSupport": "No", "PaymentMethod": "Electronic check",
        "PaperlessBilling": "Yes", "MonthlyCharges": 95.0, "TotalCharges": 190.0,
        "SeniorCitizen": 0, "PhoneService": "Yes", "MultipleLines": "Yes",
        "OnlineBackup": "No", "DeviceProtection": "No", "StreamingTV": "Yes",
        "StreamingMovies": "Yes", "gender": "Female", "Partner": "No", "Dependents": "No",
    },
    {
        "label": "2. Средний риск: месяц, DSL, 12 месяцев, есть Security",
        "Contract": "Month-to-month", "tenure": 12, "InternetService": "DSL",
        "OnlineSecurity": "Yes", "TechSupport": "No", "PaymentMethod": "Electronic check",
        "PaperlessBilling": "Yes", "MonthlyCharges": 60.0, "TotalCharges": 720.0,
        "SeniorCitizen": 0, "PhoneService": "Yes", "MultipleLines": "No",
        "OnlineBackup": "No", "DeviceProtection": "No", "StreamingTV": "No",
        "StreamingMovies": "No", "gender": "Male", "Partner": "No", "Dependents": "No",
    },
    {
        "label": "3. Низкий риск: два года, DSL, 60 месяцев, поддержка",
        "Contract": "Two year", "tenure": 60, "InternetService": "DSL",
        "OnlineSecurity": "Yes", "TechSupport": "Yes", "PaymentMethod": "Credit card (automatic)",
        "PaperlessBilling": "No", "MonthlyCharges": 55.0, "TotalCharges": 3300.0,
        "SeniorCitizen": 0, "PhoneService": "Yes", "MultipleLines": "No",
        "OnlineBackup": "Yes", "DeviceProtection": "Yes", "StreamingTV": "No",
        "StreamingMovies": "No", "gender": "Female", "Partner": "Yes", "Dependents": "Yes",
    },
    {
        "label": "4. Семья: год, fiber, 24 месяца, поддержка",
        "Contract": "One year", "tenure": 24, "InternetService": "Fiber optic",
        "OnlineSecurity": "Yes", "TechSupport": "Yes", "PaymentMethod": "Bank transfer (automatic)",
        "PaperlessBilling": "No", "MonthlyCharges": 80.0, "TotalCharges": 1920.0,
        "SeniorCitizen": 0, "PhoneService": "Yes", "MultipleLines": "Yes",
        "OnlineBackup": "Yes", "DeviceProtection": "Yes", "StreamingTV": "Yes",
        "StreamingMovies": "Yes", "gender": "Male", "Partner": "Yes", "Dependents": "Yes",
    },
    {
        "label": "5. Новый пенсионер: месяц, fiber, 1 месяц",
        "Contract": "Month-to-month", "tenure": 1, "InternetService": "Fiber optic",
        "OnlineSecurity": "No", "TechSupport": "No", "PaymentMethod": "Electronic check",
        "PaperlessBilling": "Yes", "MonthlyCharges": 100.0, "TotalCharges": 100.0,
        "SeniorCitizen": 1, "PhoneService": "Yes", "MultipleLines": "No",
        "OnlineBackup": "No", "DeviceProtection": "No", "StreamingTV": "No",
        "StreamingMovies": "No", "gender": "Male", "Partner": "No", "Dependents": "No",
    },
]


def add_features(frame: pd.DataFrame, service_cols: list[str]) -> pd.DataFrame:
    """Повторяет Feature Engineering из ноутбука."""
    d = frame.copy()
    d["TenureYears"] = d["tenure"] / 12
    d["AvgMonthlyCharge"] = d["TotalCharges"] / (d["tenure"] + 1)
    d["ChargeGap"] = d["MonthlyCharges"] - d["AvgMonthlyCharge"]
    d["IsNewClient"] = (d["tenure"] <= 6).astype(int)
    d["NumServices"] = d[service_cols].apply(
        lambda row: sum(value == "Yes" for value in row), axis=1
    )
    d["HasSupport"] = ((d["OnlineSecurity"] == "Yes") | (d["TechSupport"] == "Yes")).astype(int)
    d["SupportCount"] = ((d["OnlineSecurity"] == "Yes").astype(int)
                         + (d["TechSupport"] == "Yes").astype(int))
    return d


def transform_preprocessor(frame: pd.DataFrame, params: dict, label_encoders: dict,
                           feature_cols: list[str]) -> pd.DataFrame:
    """Заполнение TotalCharges, FE и LabelEncoder."""
    d = frame.copy()
    d["TotalCharges"] = pd.to_numeric(d["TotalCharges"], errors="coerce")
    d["TotalCharges"] = d["TotalCharges"].fillna(params["total_charges_median"])
    d = add_features(d, params["service_cols"])

    for column in params["cat_cols"]:
        encoder = label_encoders[column]
        classes = set(encoder.classes_)
        d[column] = d[column].astype(str).map(
            lambda value: encoder.transform([value])[0] if value in classes else -1
        ).astype(int)

    return d.reindex(columns=feature_cols, fill_value=0).astype(float)


def load_artifacts(model_name: str):
    """Загружает модель, признаки, энкодеры и prep_params."""
    feature_cols = json.loads((MODELS_DIR / "feature_cols.json").read_text(encoding="utf-8"))
    prep_params = json.loads((MODELS_DIR / "prep_params.json").read_text(encoding="utf-8"))
    label_encoders = joblib.load(MODELS_DIR / "label_encoders.pkl")
    mapping = {
        "best": "best_model.pkl",
        "lgbm": "lgbm_model.pkl",
        "xgb": "xgb_model.pkl",
        "rf": "rf_model.pkl",
        "cat": "cat_model.pkl",
        "stack": "stack_model.pkl",
    }
    model = joblib.load(MODELS_DIR / mapping[model_name])
    return model, feature_cols, label_encoders, prep_params


def predict_churn(client_data: dict, model, feature_cols, label_encoders,
                  prep_params: dict, threshold: float = 0.5):
    """Возвращает класс и вероятность оттока."""
    row = dict(prep_params["default_row"])
    for key, value in client_data.items():
        if value is not None:
            row[key] = value
    frame = pd.DataFrame([row])
    features = transform_preprocessor(frame, prep_params, label_encoders, feature_cols)
    probability = float(model.predict_proba(features)[0, 1])
    prediction = int(probability >= threshold)
    return prediction, probability


def risk_band(probability: float) -> str:
    if probability >= 0.6:
        return "High"
    if probability >= 0.3:
        return "Medium"
    return "Low"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Инференс Telco Churn по сохранённым артефактам module-3-churn."
    )
    parser.add_argument("--model", choices=["best", "lgbm", "xgb", "rf", "cat", "stack"],
                        default="best", help="best = Optuna-LightGBM")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--gender", choices=["Female", "Male"], default=None)
    parser.add_argument("--senior-citizen", type=int, choices=[0, 1], default=None)
    parser.add_argument("--partner", choices=["Yes", "No"], default=None)
    parser.add_argument("--dependents", choices=["Yes", "No"], default=None)
    parser.add_argument("--tenure", type=int, default=None)
    parser.add_argument("--phone-service", choices=["Yes", "No"], default=None)
    parser.add_argument("--multiple-lines", choices=["Yes", "No", "No phone service"], default=None)
    parser.add_argument("--internet-service", choices=["DSL", "Fiber optic", "No"], default=None)
    for name in ["online-security", "online-backup", "device-protection", "tech-support",
                 "streaming-tv", "streaming-movies"]:
        parser.add_argument(f"--{name}", choices=["Yes", "No", "No internet service"], default=None)
    parser.add_argument("--contract", choices=["Month-to-month", "One year", "Two year"], default=None)
    parser.add_argument("--paperless-billing", choices=["Yes", "No"], default=None)
    parser.add_argument("--payment-method",
                        choices=["Bank transfer (automatic)", "Credit card (automatic)",
                                 "Electronic check", "Mailed check"], default=None)
    parser.add_argument("--monthly-charges", type=float, default=None)
    parser.add_argument("--total-charges", type=float, default=None)
    parser.add_argument("--demo", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    model, feature_cols, label_encoders, prep_params = load_artifacts(args.model)

    if args.demo:
        rows = []
        for profile in DEMO_PROFILES:
            prediction, probability = predict_churn(
                profile, model, feature_cols, label_encoders, prep_params, args.threshold
            )
            rows.append({
                "profile": profile["label"],
                "prediction": prediction,
                "probability": round(probability, 6),
                "risk": risk_band(probability),
            })
        print(json.dumps({"model": args.model, "threshold": args.threshold,
                          "results": rows}, ensure_ascii=False, indent=2))
        return

    payload = {
        "gender": args.gender,
        "SeniorCitizen": args.senior_citizen,
        "Partner": args.partner,
        "Dependents": args.dependents,
        "tenure": args.tenure,
        "PhoneService": args.phone_service,
        "MultipleLines": args.multiple_lines,
        "InternetService": args.internet_service,
        "OnlineSecurity": args.online_security,
        "OnlineBackup": args.online_backup,
        "DeviceProtection": args.device_protection,
        "TechSupport": args.tech_support,
        "StreamingTV": args.streaming_tv,
        "StreamingMovies": args.streaming_movies,
        "Contract": args.contract,
        "PaperlessBilling": args.paperless_billing,
        "PaymentMethod": args.payment_method,
        "MonthlyCharges": args.monthly_charges,
        "TotalCharges": args.total_charges,
    }
    payload = {key: value for key, value in payload.items() if value is not None}
    prediction, probability = predict_churn(
        payload, model, feature_cols, label_encoders, prep_params, args.threshold
    )
    print(json.dumps({
        "model": args.model,
        "threshold": args.threshold,
        "client": payload,
        "prediction": prediction,
        "churn": bool(prediction),
        "probability": round(probability, 6),
        "risk": risk_band(probability),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
