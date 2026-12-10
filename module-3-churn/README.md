# M3 · Customer Churn: ансамблевые методы

**Лабораторный протокол M3** · редакция 1.0 · 2026-12-10

| Атрибут | Значение |
|---|---|
| Студент | Шарапов Дмитрий Анатольевич |
| Группа | АСОиУБз-23-2 (ЗФО) |
| Дисциплина | Машинное обучение (продвинутый уровень) |
| Модуль | 3 — Ансамблевые методы |
| Дата сдачи | 2026-12-10 |
| Учебный год | 2026/2027 |
| Датасет | Telco Customer Churn — IBM sample (Kaggle) |
| Ноутбук | [`notebook.ipynb`](./notebook.ipynb) |
| Репозиторий | https://github.com/robotthuber-cell/ml-course-sharapov |

## Задача

Бинарная классификация: по 19 характеристикам клиента телеком-компании
предсказать отток (`1` — уйдёт, `0` — останется). В датасете 7043 клиента:
1869 ушедших (26.54%) и 5174 оставшихся (73.46%). Основная метрика —
**ROC-AUC**, дополнительно приводятся F1, Recall, Precision и Accuracy при
пороге 0.5.

## Результаты на отложенной выборке

Разбиение 80/20, `random_state=42`, `stratify=y` — **5634 train** и
**1409 holdout**. Дисбаланс компенсирован весами классов.

| Модель | Accuracy | Precision | Recall | F1 | ROC-AUC | CV ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Random Forest | **0.7658** | 0.5430 | 0.7433 | **0.6275** | 0.8386 | 0.8410 ± 0.0088 |
| XGBoost | 0.7615 | 0.5365 | 0.7460 | 0.6242 | 0.8431 | 0.8381 ± 0.0095 |
| LightGBM | 0.7608 | 0.5356 | 0.7433 | 0.6226 | 0.8349 | 0.8340 ± 0.0075 |
| CatBoost | 0.7523 | 0.5230 | 0.7594 | 0.6194 | 0.8370 | **0.8428 ± 0.0098** |
| Stacking | 0.7523 | 0.5225 | **0.7754** | 0.6243 | 0.8406 | — |
| **LightGBM Optuna** | 0.7445 | 0.5119 | **0.8021** | 0.6250 | **0.8478** | **0.8488** |

> Лучший baseline по ROC-AUC — **XGBoost** (0.8431). Лучший F1 — Random
> Forest (0.6275), лучший CV — CatBoost (0.8428). Финальная модель —
> **LightGBM Optuna**: ROC-AUC **0.8478**, Recall **0.8021**, F1 **0.6250**.
> Точные значения и матрицы ошибок — в
> [`models/metrics.json`](./models/metrics.json).

Optuna: 60 trials, TPE, 5-fold CV; лучшие параметры — `n_estimators=450`,
`num_leaves=84`, `max_depth=3`, `learning_rate=0.0142`, `subsample=0.8825`,
`colsample_bytree=0.4762`, `min_child_samples=75`, `reg_alpha=0.8387`,
`reg_lambda=10.7288`. Прирост к baseline LightGBM: **+0.0129 ROC-AUC**.

SHAP: ведущие признаки — `Contract` (mean |SHAP| 0.679), `OnlineSecurity`
(0.252), `ChargeGap` (0.228), `MonthlyCharges` (0.225), `TechSupport`
(0.195), `tenure` (0.150).

## Что внутри

```text
module-3-churn/
├── README.md
├── notebook.ipynb             # 14 разделов, все outputs выполнены
├── predict.py                 # CLI-инференс
├── requirements.txt
├── data/
│   ├── telco_churn.csv        # 7043 × 21
│   ├── churn_scores.csv       # 7043 скора + RiskBand
│   └── churn_info.md          # паспорт датасета
├── models/
│   ├── rf_model.pkl
│   ├── xgb_model.pkl
│   ├── lgbm_model.pkl
│   ├── cat_model.pkl
│   ├── best_model.pkl         # LightGBM Optuna
│   ├── stack_model.pkl        # Stacking RF+XGB+LGBM+Cat
│   ├── scaler.pkl
│   ├── label_encoders.pkl     # 15 LabelEncoder
│   ├── feature_cols.json      # 26 признаков
│   ├── prep_params.json
│   ├── metrics.json
│   ├── run_info.json
│   └── model_card.md
└── examples/
    ├── class_balance.png
    ├── eda_plots.png
    ├── correlation_heatmap.png
    ├── roc_curves.png
    ├── model_comparison.png
    ├── feature_importance.png
    ├── optuna_history.png
    ├── shap_summary.png
    ├── shap_bar.png
    ├── shap_waterfall.png
    └── shap_dependence.png
```

## Воспроизведение

```bash
cd module-3-churn
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

python -m nbconvert --to notebook --execute --inplace notebook.ipynb
```

Ноутбук использует относительные пути (`data/`, `models/`, `examples/`) и
запускается из папки модуля. `TotalCharges`-медиана и `LabelEncoder`
оцениваются только на train; holdout не участвует в подборе.

## Быстрый инференс

```bash
python predict.py --demo
python predict.py --contract Month-to-month --tenure 2 \
  --internet-service "Fiber optic" --online-security No --tech-support No \
  --payment-method "Electronic check" --monthly-charges 95 --total-charges 190
```

`predict.py` загружает `best_model.pkl`, `feature_cols.json`,
`label_encoders.pkl` и `prep_params.json`, повторяет FE и кодирование,
печатает вероятность, класс и риск-бэнд (`Low` / `Medium` / `High`).
Доступны также `--model lgbm|xgb|rf|cat|stack`.

Загрузка из GitHub без клонирования:

```python
import json
from io import BytesIO

import joblib
import requests

BASE_URL = ("https://raw.githubusercontent.com/robotthuber-cell/"
            "ml-course-sharapov/main/module-3-churn")
model = joblib.load(BytesIO(requests.get(f"{BASE_URL}/models/best_model.pkl").content))
features = requests.get(f"{BASE_URL}/models/feature_cols.json").json()
encoders = joblib.load(BytesIO(requests.get(f"{BASE_URL}/models/label_encoders.pkl").content))
prep = requests.get(f"{BASE_URL}/models/prep_params.json").json()
```

Функция `predict_churn()` — в ноутбуке, раздел 11; она же продублирована
в `predict.py`.

## Журнал решений

| Проблема | Решение | Почему |
|---|---|---|
| `TotalCharges` — строка, 11 пропусков | `to_numeric(errors='coerce')`, медиана train | все 11 — `tenure=0`; `0` исказил бы `AvgMonthlyCharge` |
| 15 категориальных признаков | `LabelEncoder`, fit на train | требование задания; деревья работают с кодами |
| Дисбаланс 73.46 / 26.54 | `class_weight`, `scale_pos_weight`, `auto_class_weights` | компенсация без синтетики |
| Первые месяцы — зона риска | `TenureYears`, `IsNewClient` | риск 52.94% в 0–6 месяцев |
| Средний чек | `AvgMonthlyCharge`, `ChargeGap` | отделяют тариф от стажа |
| Вовлечённость | `NumServices`, `HasSupport`, `SupportCount` | число услуг и поддержка |
| 26 признаков | 4 ансамбля + Stacking | сравнение bagging/boosting/композиции |
| LightGBM baseline слабый | Optuna, 60 trials | +0.0129 ROC-AUC |
| Stacking не выиграл | не выбирать финальной моделью | 0.8406 против 0.8478, 19.6 с |
| Нужна интерпретация | SHAP TreeExplainer | Contract — главный драйвер |
| Нужен бизнес-приоритет | `data/churn_scores.csv` | 7043 скора + RiskBand |

## Ограничения

- 7043 строки, 1409 holdout, 26.54% положительного класса: тонкие
  различия между моделями находятся в пределах шума.
- `TotalCharges` и `tenure` коррелируют на 0.826; SHAP-вклады условны.
- `LabelEncoder` вводит ложный порядок для номинальных `PaymentMethod`
  и `InternetService`; one-hot/target encoding — возможное улучшение.
- Данные наблюдательные: выводы описывают ассоциации, а не причинный
  эффект удержания. Для причинного эффекта нужен A/B-тест.
- Порог 0.5 не оптимизирован по стоимости ошибок; `RiskBand` — эвристика
  (0.3 / 0.6), а не доказанная бизнес-граница.
- `predict.py` не валидирует диапазоны (`tenure=-5` пройдёт молча).
- RF и Stacking — крупные артефакты (17 и 19 МБ); CatBoost/LightGBM
  компактнее.

## Инструменты

Черновик структуры отчёта и проверка синтаксиса выполнялись с помощью
AI-ассистента. Все вычислительные ячейки выполнены локально в Python 3.11;
метрики, Optuna-траектория и SHAP-графики получены запуском ноутбука, а не
вставлены вручную. Это раскрытие соответствует требованию задания о
прозрачном использовании инструментов.

## Среда

Python 3.11.9 · pandas 3.1.2 · numpy 2.4.6 · scikit-learn 1.9.1 ·
xgboost 3.2.0 · lightgbm 4.7.0 · catboost 1.2.10 · optuna 5.1.0 ·
shap 0.51.0 · matplotlib 3.11.2 · seaborn 0.13.2 · joblib 1.6.0.

**Дата обучения:** 2026-12-10. **Seed:** 42.
