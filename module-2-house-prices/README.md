# M2 · House Prices: предобработка данных и регрессия

**Лабораторный протокол M2** · редакция 1.0 · 2026-12-09

| Атрибут | Значение |
|---|---|
| Студент | Шарапов Дмитрий Анатольевич |
| Группа | АСОиУБз-23-2 (ЗФО) |
| Дисциплина | Машинное обучение (продвинутый уровень) |
| Модуль | 2 — Предобработка данных и регрессия |
| Дата сдачи | 2026-12-09 |
| Учебный год | 2026/2027 |
| Датасет | House Prices — Advanced Regression Techniques (Kaggle) |
| Ноутбук | [`notebook.ipynb`](./notebook.ipynb) |
| Репозиторий | https://github.com/robotthuber-cell/ml-course-sharapov |

## Задача

Регрессия: по 79 характеристикам дома предсказать непрерывную цену
`SalePrice` в долларах. В train 1460 строк, в test 1459. Целевая
переменная скошена вправо (skew 1.883), поэтому модели обучаются на
`log1p(SalePrice)`, а обратное преобразование — `expm1`.

Основная метрика — **R² log** (доля объяснённой дисперсии логарифма
цены), практическая — **RMSE в долларах**, для подбора alpha — **RMSE
log**. Дополнительно приводятся MAE и R² в долларовом пространстве.

## Результаты на отложенной выборке

После удаления двух доменных выбросов: **1458 строк**, разбиение 80/20,
`random_state=42` — **1166 train** и **292 holdout**. Масштабирование
обучено только на train.

| Модель | RMSE log | MAE log | R² log | RMSE $ | MAE $ | R² $ |
|---|---:|---:|---:|---:|---:|---:|
| **Lasso** — финальная | **0.1132** | **0.0800** | **0.9240** | 19 528 | 13 775 | 0.9310 |
| Stacking | 0.1129 | 0.0782 | 0.9243 | **19 027** | **13 403** | **0.9345** |
| ElasticNet | 0.1140 | 0.0809 | 0.9229 | 19 433 | 13 910 | 0.9316 |
| Gradient Boosting | 0.1176 | 0.0817 | 0.9180 | 19 517 | 14 119 | 0.9310 |
| Ridge | 0.1239 | 0.0873 | 0.9089 | 21 512 | 15 121 | 0.9162 |
| Random Forest | 0.1329 | 0.0883 | 0.8953 | 21 982 | 15 109 | 0.9125 |
| Linear Regression | 0.1332 | 0.0920 | 0.8948 | 22 515 | 15 674 | 0.9082 |

> Формально лучший holdout — **Stacking** (R² 0.9243), но прирост к
> Lasso составляет 0.0003 R² и 2.6% RMSE при 16 секундах обучения и
> потере интерпретируемости. Финальная модель — **Lasso**, `alpha=0.003`.
> Точные метрики, CV и остатки — в
> [`models/metrics.json`](./models/metrics.json).

CV-лидер — **ElasticNet** (RMSE log 0.1117); Lasso — 0.1123, Ridge —
0.1144, Gradient Boosting — 0.1177, Random Forest — 0.1280,
Linear Regression — 0.1264. Lasso обнулил **153 из 251** признака
(61.0%), оставив 98 ненулевых коэффициентов.

## Что внутри

```text
module-2-house-prices/
├── README.md                  # этот паспорт модуля
├── notebook.ipynb             # отчёт из 14 разделов, все ячейки выполнены
├── predict.py                 # CLI-инференс по сохранённым артефактам
├── requirements.txt
├── data/
│   ├── train.csv              # 1460 × 81
│   ├── test.csv               # 1459 × 80
│   ├── submission.csv         # 1459 предсказаний Lasso (clip)
│   └── house_prices_info.md   # паспорт датасета, генерируется ноутбуком
├── models/
│   ├── lr_model.pkl           # Linear Regression
│   ├── ridge_model.pkl        # Ridge, alpha=300
│   ├── lasso_model.pkl        # Lasso, alpha=0.003
│   ├── enet_model.pkl         # ElasticNet, alpha=0.01, l1=0.5
│   ├── gb_model.pkl           # Gradient Boosting
│   ├── rf_model.pkl           # Random Forest
│   ├── stack_model.pkl        # Stacking Ridge+Lasso+GB
│   ├── best_model.pkl         # копия Lasso
│   ├── scaler.pkl
│   ├── feature_cols.json      # 251 признак в порядке обучения
│   ├── prep_params.json       # заполнение, карты, default_row
│   ├── metrics.json
│   ├── run_info.json          # версии, seed, SHA-256 данных
│   └── model_card.md
└── examples/
    ├── missing_values.png
    ├── target_distribution.png
    ├── eda_plots.png
    ├── correlation_heatmap.png
    ├── outliers.png
    ├── predictions_scatter.png
    ├── residuals.png
    ├── model_comparison.png
    ├── coefficients_ridge.png
    └── lasso_path.png
```

## Воспроизведение

```bash
# из корня репозитория
cd module-2-house-prices
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

# выполнить ноутбук целиком
python -m nbconvert --to notebook --execute --inplace notebook.ipynb
```

Ноутбук использует только относительные пути (`data/`, `models/`,
`examples/`) и запускается из папки модуля. Все статистики заполнения
оцениваются на train; validation и Kaggle-test не участвуют.

## Быстрый инференс

```bash
python predict.py --demo
python predict.py --overall-qual 9 --gr-liv-area 2800 --year-built 2015 \
  --garage-cars 3 --full-bath 2 --neighborhood NridgHt
```

`predict.py` загружает `best_model.pkl` (Lasso), `scaler.pkl`,
`feature_cols.json` и `prep_params.json`, повторяет подготовку из
ноутбука и печатает JSON с ценой. Если задан только `GrLivArea`,
площадь раскладывается на этажи 60/40, чтобы `TotalSF` не остался
нулевым; для точного прогноза лучше передать `TotalBsmtSF`, `1stFlrSF`
и `2ndFlrSF`. Для Ridge:

```bash
python predict.py --model ridge --overall-qual 6 --gr-liv-area 1500 --year-built 2000
```

Загрузка из GitHub без клонирования:

```python
import json
from io import BytesIO

import joblib
import requests

BASE_URL = ("https://raw.githubusercontent.com/robotthuber-cell/"
            "ml-course-sharapov/main/module-2-house-prices")
model = joblib.load(BytesIO(requests.get(f"{BASE_URL}/models/lasso_model.pkl").content))
scaler = joblib.load(BytesIO(requests.get(f"{BASE_URL}/models/scaler.pkl").content))
features = requests.get(f"{BASE_URL}/models/feature_cols.json").json()
prep = requests.get(f"{BASE_URL}/models/prep_params.json").json()
```

Функция `predict_price()` — в ноутбуке, раздел 09; она же продублирована
в `predict.py` для командной строки.

## Журнал решений

| Проблема | Решение | Почему |
|---|---|---|
| 19 столбцов с пропусками в train, 33 в test | семантические `None`/`0`, случайные — медиана/мода | `PoolQC=NaN` означает «бассейна нет» |
| `LotFrontage` 17.74% | медиана по `Neighborhood` | длина участка зависит от района |
| Два доменных выброса | удалить `GrLivArea>4000 & SalePrice<300000` | частичные продажи, а не рыночные цены |
| IQR бракует десятки больших домов | не удалять их | это дорогие легитимные сделки |
| Целевая скошена (skew 1.883) | `log1p(SalePrice)` | skew падает до 0.122 |
| 43 категориальных столбца | порядковые — ручной mapping, номинальные — one-hot | не навязывать порядок номинальным |
| 251 признак после one-hot | Ridge/Lasso/ElasticNet, StandardScaler | OLS нестабилен при мультиколлинеарности |
| Lasso обнулил 153 признака | оставить 98 значимых | отбор признаков и интерпретируемость |
| Сложный Stacking | не выбирать финальной моделью | прирост 0.0003 R² не оправдывает сложность |
| Экстраполяция на test до $1.87M | clip в `submission.csv` до `[min(train), 1.15×max(train)]` | защита от абсурдных прогнозов, не улучшение метрики |

## Ограничения

- 1458 строк после удаления выбросов, 292 строки holdout: разница
  между Lasso и ElasticNet находится в пределах шума.
- `TotalSF`, `GrLivArea`, `TotalBsmtSF`, `GarageCars` и `GarageArea`
  коррелируют; коэффициенты условны и не являются причинными эффектами.
- Бассейн есть только у 6 домов, 4 машины в гараже — у 5; средние по
  этим группам шумные.
- One-hot коэффициенты района читаются относительно остальных признаков,
  а не как «эффект района» в вакууме.
- `predict_price()` не валидирует диапазоны (`OverallQual=99` пройдёт
  молча) и не учитывает групповые сделки.
- `submission.csv` ограничен диапазоном train; это защита от
  экстраполяции, а не улучшение Kaggle-метрики.

## Инструменты

Черновик структуры отчёта и проверка синтаксиса выполнялись с помощью
AI-ассистента. Все вычислительные ячейки выполнены локально в Python 3.11,
метрики и графики получены запуском ноутбука, а не вставлены вручную.
Это раскрытие соответствует требованию задания о прозрачном использовании
инструментов.

## Среда

Python 3.11.9 · pandas 3.1.2 · numpy 2.4.6 · scikit-learn 1.9.1 ·
matplotlib 3.11.2 · seaborn 0.13.2 · joblib 1.6.0 · requests 2.34.2.

**Дата обучения:** 2026-12-09. **Seed:** 42.
