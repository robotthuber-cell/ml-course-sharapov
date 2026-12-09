#!/usr/bin/env python3
"""CLI-инференс для module-2-house-prices.

Загружает сохранённые артефакты и повторяет подготовку признаков из
notebook.ipynb. Не требует запуска Jupyter.

Примеры
-------
python predict.py --demo
python predict.py --overall-qual 9 --gr-liv-area 2800 --year-built 2015 \
    --garage-cars 3 --full-bath 2 --neighborhood NridgHt
python predict.py --model ridge --overall-qual 6 --gr-liv-area 1500 --year-built 2000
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

NA_NONE_CAT = [
    "PoolQC", "MiscFeature", "Alley", "Fence", "FireplaceQu", "GarageType",
    "GarageFinish", "GarageQual", "GarageCond", "BsmtQual", "BsmtCond",
    "BsmtExposure", "BsmtFinType1", "BsmtFinType2", "MasVnrType",
]
NA_ZERO_NUM = [
    "GarageYrBlt", "GarageArea", "GarageCars", "BsmtFinSF1", "BsmtFinSF2",
    "BsmtUnfSF", "TotalBsmtSF", "BsmtFullBath", "BsmtHalfBath", "MasVnrArea",
]
QUAL = {"None": 0, "Po": 1, "Fa": 2, "TA": 3, "Gd": 4, "Ex": 5}
EXPOSURE = {"None": 0, "No": 1, "Mn": 2, "Av": 3, "Gd": 4}
FINISH = {"None": 0, "Unf": 1, "LwQ": 2, "Rec": 3, "BLQ": 4, "ALQ": 5, "GLQ": 6}
FUNCTIONAL = {"Sal": 0, "Sev": 1, "Maj2": 2, "Maj1": 3, "Mod": 4, "Min2": 5, "Min1": 6, "Typ": 7}
GARAGE_FINISH = {"None": 0, "Unf": 1, "RFn": 2, "Fin": 3}
PAVED = {"N": 0, "P": 1, "Y": 2}
AIR = {"N": 0, "Y": 1}
STREET = {"Grvl": 0, "Pave": 1}
ALLEY = {"None": 0, "Grvl": 1, "Pave": 2}
LOT_SHAPE = {"IR3": 0, "IR2": 1, "IR1": 2, "Reg": 3}
LAND_SLOPE = {"Sev": 0, "Mod": 1, "Gtl": 2}
ORDINAL_MAPS = {
    **{column: QUAL for column in [
        "ExterQual", "ExterCond", "BsmtQual", "BsmtCond", "HeatingQC",
        "KitchenQual", "FireplaceQu", "GarageQual", "GarageCond", "PoolQC",
    ]},
    "BsmtExposure": EXPOSURE,
    "BsmtFinType1": FINISH,
    "BsmtFinType2": FINISH,
    "Functional": FUNCTIONAL,
    "GarageFinish": GARAGE_FINISH,
    "PavedDrive": PAVED,
    "CentralAir": AIR,
    "Street": STREET,
    "Alley": ALLEY,
    "LotShape": LOT_SHAPE,
    "LandSlope": LAND_SLOPE,
}

DEMO_PROFILES = [
    {
        "label": "1. Элитный: 10 качество, 4000 sqft, 2018, бассейн",
        "OverallQual": 10, "GrLivArea": 4000, "TotalBsmtSF": 1800,
        "1stFlrSF": 2000, "2ndFlrSF": 2000, "FullBath": 3, "HalfBath": 1,
        "BsmtFullBath": 1, "YearBuilt": 2018, "YearRemodAdd": 2018,
        "GarageCars": 4, "GarageArea": 900, "Fireplaces": 2, "PoolArea": 600,
        "Neighborhood": "NoRidge", "KitchenQual": "Ex", "ExterQual": "Ex",
        "YrSold": 2018,
    },
    {
        "label": "2. Дорогой: 9 качество, 2800 sqft, 2015",
        "OverallQual": 9, "GrLivArea": 2800, "TotalBsmtSF": 1500,
        "1stFlrSF": 1500, "2ndFlrSF": 1300, "FullBath": 2, "HalfBath": 1,
        "BsmtFullBath": 1, "YearBuilt": 2015, "YearRemodAdd": 2015,
        "GarageCars": 3, "GarageArea": 700, "Fireplaces": 1, "PoolArea": 0,
        "Neighborhood": "NridgHt", "KitchenQual": "Ex", "ExterQual": "Gd",
        "YrSold": 2015,
    },
    {
        "label": "3. Средний: 6 качество, 1500 sqft, 2000",
        "OverallQual": 6, "GrLivArea": 1500, "TotalBsmtSF": 800,
        "1stFlrSF": 800, "2ndFlrSF": 700, "FullBath": 2,
        "BsmtFullBath": 1, "YearBuilt": 2000, "YearRemodAdd": 2000,
        "GarageCars": 2, "GarageArea": 480, "Fireplaces": 1, "PoolArea": 0,
        "Neighborhood": "CollgCr", "KitchenQual": "TA", "ExterQual": "TA",
        "YrSold": 2008,
    },
    {
        "label": "4. Бюджетный: 4 качество, 900 sqft, 1950",
        "OverallQual": 4, "GrLivArea": 900, "TotalBsmtSF": 500,
        "1stFlrSF": 600, "2ndFlrSF": 300, "FullBath": 1,
        "YearBuilt": 1950, "YearRemodAdd": 1950, "GarageCars": 1,
        "GarageArea": 300, "Fireplaces": 0, "PoolArea": 0,
        "Neighborhood": "OldTown", "KitchenQual": "TA", "ExterQual": "TA",
        "CentralAir": "N", "YrSold": 2008,
    },
    {
        "label": "5. Небольшой старый: 5 качество, 1200 sqft, 1985",
        "OverallQual": 5, "GrLivArea": 1200, "TotalBsmtSF": 600,
        "1stFlrSF": 700, "2ndFlrSF": 500, "FullBath": 1, "HalfBath": 1,
        "YearBuilt": 1985, "YearRemodAdd": 1985, "GarageCars": 1,
        "GarageArea": 300, "Fireplaces": 0, "PoolArea": 0,
        "Neighborhood": "Edwards", "KitchenQual": "TA", "ExterQual": "TA",
        "YrSold": 2008,
    },
]


def transform_preprocessor(df: pd.DataFrame, params: dict, feature_cols: list[str]) -> pd.DataFrame:
    """Повторяет подготовку признаков из ноутбука без использования target."""
    d = df.copy()
    cat_cols = params["cat_cols"]
    num_cols = params["num_cols"]
    nominal_cols = params["nominal_cols"]

    for column in NA_ZERO_NUM:
        if column in d:
            d[column] = pd.to_numeric(d[column], errors="coerce").fillna(0.0)
    for column in NA_NONE_CAT:
        if column in d:
            d[column] = d[column].fillna("None")

    if "LotFrontage" in d:
        d["LotFrontage"] = pd.to_numeric(d["LotFrontage"], errors="coerce")

        def lot_frontage(row):
            if pd.notna(row["LotFrontage"]):
                return row["LotFrontage"]
            return params["lot_frontage_by_nb"].get(
                str(row.get("Neighborhood")), params["lot_frontage_global"]
            )

        d["LotFrontage"] = d.apply(lot_frontage, axis=1)

    for column in num_cols:
        if column in d:
            d[column] = pd.to_numeric(d[column], errors="coerce").fillna(
                params["num_median"].get(column, 0.0)
            )
    for column in cat_cols:
        if column in d:
            d[column] = d[column].fillna(params["cat_mode"].get(column, "None"))

    for column, mapping in ORDINAL_MAPS.items():
        if column in d:
            d[column] = d[column].map(mapping).fillna(0).astype(int)

    if "MSSubClass" in d:
        d["MSSubClass"] = pd.to_numeric(d["MSSubClass"], errors="coerce").fillna(0).astype(int).astype(str)

    d["TotalSF"] = d["TotalBsmtSF"] + d["1stFlrSF"] + d["2ndFlrSF"]
    d["TotalBath"] = (
        d["FullBath"] + 0.5 * d["HalfBath"]
        + d["BsmtFullBath"] + 0.5 * d["BsmtHalfBath"]
    )
    d["TotalPorch"] = (
        d["OpenPorchSF"] + d["EnclosedPorch"] + d["3SsnPorch"]
        + d["ScreenPorch"] + d["WoodDeckSF"]
    )
    d["HouseAge"] = (d["YrSold"] - d["YearBuilt"]).clip(lower=0)
    d["RemodAge"] = (d["YrSold"] - d["YearRemodAdd"]).clip(lower=0)
    d["HasPool"] = (d["PoolArea"] > 0).astype(int)
    d["HasGarage"] = (d["GarageArea"] > 0).astype(int)
    d["Has2ndFloor"] = (d["2ndFlrSF"] > 0).astype(int)
    d["HasFireplace"] = (d["Fireplaces"] > 0).astype(int)
    d["HasBsmt"] = (d["TotalBsmtSF"] > 0).astype(int)
    d["IsRemodeled"] = (d["YearRemodAdd"] != d["YearBuilt"]).astype(int)
    d["OverallQual_TotalSF"] = d["OverallQual"] * d["TotalSF"]
    d["Qual_Age"] = d["OverallQual"] / (d["HouseAge"] + 1)
    d["OverallScore"] = (
        d["OverallQual"] * 2 + d["OverallCond"] + d["TotalBath"] * 1.5 + d["Fireplaces"]
    )

    d = pd.get_dummies(d, columns=nominal_cols, prefix=nominal_cols, dtype=float)
    for column in ("Id", "SalePrice", "SalePrice_log"):
        if column in d:
            d = d.drop(columns=[column])
    return d.reindex(columns=feature_cols, fill_value=0.0).astype(float)


def load_artifacts(model_name: str):
    """Загружает модель, scaler, признаки и prep_params."""
    feature_cols = json.loads((MODELS_DIR / "feature_cols.json").read_text(encoding="utf-8"))
    params = json.loads((MODELS_DIR / "prep_params.json").read_text(encoding="utf-8"))
    mapping = {
        "lr": ("lr_model.pkl", True),
        "ridge": ("ridge_model.pkl", True),
        "lasso": ("lasso_model.pkl", True),
        "enet": ("enet_model.pkl", True),
        "gb": ("gb_model.pkl", False),
        "rf": ("rf_model.pkl", False),
        "stack": ("stack_model.pkl", True),
        "best": ("best_model.pkl", True),
    }
    filename, use_scaling = mapping[model_name]
    model = joblib.load(MODELS_DIR / filename)
    scaler = joblib.load(MODELS_DIR / "scaler.pkl") if use_scaling else None
    return model, scaler, feature_cols, params, use_scaling


def predict_price(house_data: dict, model, scaler, feature_cols, params, use_scaling: bool) -> float:
    """Возвращает предсказанную цену в долларах."""
    row = dict(params["default_row"])
    provided = {key for key, value in house_data.items() if value is not None}
    for key, value in house_data.items():
        if value is not None:
            row[key] = value

    # Если задан только GrLivArea, раскладываем его на этажи 60/40.
    if "GrLivArea" in provided and not any(
        key in provided for key in ("1stFlrSF", "2ndFlrSF", "TotalBsmtSF")
    ):
        row["TotalBsmtSF"] = 0.0
        row["1stFlrSF"] = round(row["GrLivArea"] * 0.6)
        row["2ndFlrSF"] = round(row["GrLivArea"] * 0.4)
    if "GrLivArea" not in provided and any(
        key in provided for key in ("1stFlrSF", "2ndFlrSF")
    ):
        row["GrLivArea"] = row["1stFlrSF"] + row["2ndFlrSF"]

    frame = pd.DataFrame([row])
    features = transform_preprocessor(frame, params, feature_cols)
    X_new = scaler.transform(features) if use_scaling else features
    return float(np.expm1(model.predict(X_new)[0]))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Инференс House Prices по сохранённым артефактам module-2-house-prices."
    )
    parser.add_argument("--model", choices=["lr", "ridge", "lasso", "enet", "gb", "rf", "stack", "best"],
                        default="best", help="best = Lasso (по умолчанию)")
    parser.add_argument("--overall-qual", type=int, default=None)
    parser.add_argument("--gr-liv-area", type=float, default=None)
    parser.add_argument("--total-bsmt-sf", type=float, default=None)
    parser.add_argument("--first-flr-sf", type=float, default=None)
    parser.add_argument("--second-flr-sf", type=float, default=None)
    parser.add_argument("--full-bath", type=int, default=None)
    parser.add_argument("--half-bath", type=int, default=None)
    parser.add_argument("--bsmt-full-bath", type=int, default=None)
    parser.add_argument("--bsmt-half-bath", type=int, default=None)
    parser.add_argument("--year-built", type=int, default=None)
    parser.add_argument("--year-remod-add", type=int, default=None)
    parser.add_argument("--garage-cars", type=int, default=None)
    parser.add_argument("--garage-area", type=float, default=None)
    parser.add_argument("--fireplaces", type=int, default=None)
    parser.add_argument("--pool-area", type=float, default=None)
    parser.add_argument("--neighborhood", type=str, default=None)
    parser.add_argument("--kitchen-qual", type=str, default=None)
    parser.add_argument("--exter-qual", type=str, default=None)
    parser.add_argument("--central-air", type=str, default=None)
    parser.add_argument("--lot-area", type=float, default=None)
    parser.add_argument("--lot-frontage", type=float, default=None)
    parser.add_argument("--yr-sold", type=int, default=None)
    parser.add_argument("--demo", action="store_true", help="Прогнать пять демонстрационных профилей")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    model, scaler, feature_cols, params, use_scaling = load_artifacts(args.model)

    if args.demo:
        rows = []
        for profile in DEMO_PROFILES:
            price = predict_price(profile, model, scaler, feature_cols, params, use_scaling)
            rows.append({"profile": profile["label"], "price": round(price, 2)})
        print(json.dumps({
            "model": args.model,
            "results": rows,
        }, ensure_ascii=False, indent=2))
        return

    payload = {
        "OverallQual": args.overall_qual,
        "GrLivArea": args.gr_liv_area,
        "TotalBsmtSF": args.total_bsmt_sf,
        "1stFlrSF": args.first_flr_sf,
        "2ndFlrSF": args.second_flr_sf,
        "FullBath": args.full_bath,
        "HalfBath": args.half_bath,
        "BsmtFullBath": args.bsmt_full_bath,
        "BsmtHalfBath": args.bsmt_half_bath,
        "YearBuilt": args.year_built,
        "YearRemodAdd": args.year_remod_add,
        "GarageCars": args.garage_cars,
        "GarageArea": args.garage_area,
        "Fireplaces": args.fireplaces,
        "PoolArea": args.pool_area,
        "Neighborhood": args.neighborhood,
        "KitchenQual": args.kitchen_qual,
        "ExterQual": args.exter_qual,
        "CentralAir": args.central_air,
        "LotArea": args.lot_area,
        "LotFrontage": args.lot_frontage,
        "YrSold": args.yr_sold,
    }
    payload = {key: value for key, value in payload.items() if value is not None}
    price = predict_price(payload, model, scaler, feature_cols, params, use_scaling)
    print(json.dumps({
        "model": args.model,
        "passenger": payload,
        "price": round(price, 2),
        "price_formatted": f"${price:,.0f}",
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
