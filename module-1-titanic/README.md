# M1 · Титаник: EDA и бинарная классификация

**Лабораторный протокол M1** · редакция 1.0 · 2026-12-08

| Атрибут | Значение |
|---|---|
| Студент | Шарапов Дмитрий Анатольевич |
| Группа | АСОиУБз-23-2 (ЗФО) |
| Дисциплина | Машинное обучение (продвинутый уровень) |
| Модуль | 1 — Введение в Data Science и EDA |
| Дата сдачи | 2026-12-08 |
| Учебный год | 2026/2027 |
| Датасет | Titanic — Machine Learning from Disaster (Kaggle) |
| Ноутбук | [`notebook.ipynb`](./notebook.ipynb) |
| Репозиторий | https://github.com/robotthuber-cell/ml-course-sharapov |

## Задача

Бинарная классификация: по данным пассажира предсказать `Survived`
(`1` — выжил, `0` — погиб). Классы несбалансированы (61.62% / 38.38%),
поэтому основная метрика — **ROC-AUC**, а Accuracy, Precision, Recall,
F1 и Brier используются как рабочий контекст.

## Результаты на отложенной выборке

Разбиение: 80/20, `random_state=42`, стратификация по `Survived` —
**712 строк обучения** и **179 строк проверки**. Порог классификации — 0.5.

| Модель | Accuracy | Precision | Recall | F1 | ROC-AUC | Brier | CV ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Logistic Regression** | **0.8380** | 0.8226 | 0.7391 | 0.7786 | **0.8715** | **0.1268** | 0.8794 ± 0.0189 |
| Decision Tree | 0.8156 | 0.7812 | 0.7246 | 0.7519 | 0.8375 | 0.1485 | 0.8704 ± 0.0162 |
| Extra Trees | 0.7933 | 0.7759 | 0.6522 | 0.7087 | 0.8588 | 0.1391 | 0.8816 ± 0.0296 |
| Gradient Boosting | 0.8101 | 0.7966 | 0.6812 | 0.7344 | 0.8482 | 0.1432 | **0.8973 ± 0.0207** |
| Soft Voting | 0.8380 | **0.8333** | 0.7246 | 0.7752 | 0.8675 | 0.1294 | 0.8897 ± 0.0204 |

> Финальная модель — **Logistic Regression** (`C=2.0`, `l2`): лучший
> holdout ROC-AUC, лучший Brier и интерпретируемые коэффициенты.
> 95% бутстрап-интервал ROC-AUC: **0.8074–0.9274**.
> Точные значения, матрицы ошибок и параметры — в
> [`models/metrics.json`](./models/metrics.json).

Порог Юдена, подобранный на out-of-fold предсказаниях train, равен
**0.4189**. При нём F1 растёт до 0.7883, Recall — до 0.7826,
Precision — 0.7941; это отдельный сценарий, а не замена порога 0.5.

## Что внутри

```text
module-1-titanic/
├── README.md                  # этот паспорт модуля
├── notebook.ipynb             # отчёт из 14 разделов, все ячейки выполнены
├── predict.py                 # CLI-инференс по сохранённым артефактам
├── requirements.txt
├── data/
│   ├── train.csv              # 891 × 12
│   ├── test.csv               # 418 × 11
│   ├── gender_submission.csv  # исходный пример Kaggle
│   ├── submission.csv         # предсказания финальной LR
│   └── titanic_info.md        # паспорт датасета, генерируется ноутбуком
├── models/
│   ├── lr_model.pkl           # финальная Logistic Regression
│   ├── dt_model.pkl           # Decision Tree
│   ├── et_model.pkl           # Extra Trees
│   ├── gb_model.pkl           # Gradient Boosting
│   ├── voting_pipeline.pkl    # scaler + soft voting
│   ├── lr_pipeline.pkl        # scaler + LR «под ключ»
│   ├── scaler.pkl
│   ├── le_sex.pkl
│   ├── feature_cols.json      # 17 признаков в порядке обучения
│   ├── prep_params.json       # медианы, мода, карта пола, биннинг
│   ├── metrics.json
│   ├── run_info.json          # версии, seed, SHA-256 данных
│   └── model_card.md
└── examples/
    ├── missing_values.png
    ├── eda_plots.png
    ├── correlation_heatmap.png
    ├── confusion_matrices.png
    ├── roc_curves.png
    ├── model_comparison.png
    ├── threshold_calibration.png
    ├── feature_effects.png
    └── feature_importance.png
```

## Воспроизведение

```bash
# из корня репозитория
cd module-1-titanic
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

# выполнить ноутбук целиком
python -m nbconvert --to notebook --execute --inplace notebook.ipynb
```

Ноутбук использует только относительные пути (`data/`, `models/`,
`examples/`), поэтому запускается из папки модуля. Все параметры
заполнения оцениваются на train; validation и Kaggle-test не участвуют
в оценке статистик.

## Быстрый инференс

```bash
python predict.py --demo
python predict.py --pclass 1 --sex female --age 25 --sibsp 1 --parch 0 \
  --fare 100 --embarked C --cabin C85 --name "Doe, Mrs. Jane"
```

`predict.py` загружает `lr_model.pkl`, `scaler.pkl`,
`feature_cols.json` и `prep_params.json`, повторяет подготовку из
ноутбука и печатает JSON с классом и вероятностью. Для DT:

```bash
python predict.py --model dt --pclass 3 --sex male --age 30 --fare 7.25 --embarked S
```

Загрузка из GitHub без клонирования:

```python
import json
from io import BytesIO

import joblib
import requests

BASE_URL = ("https://raw.githubusercontent.com/robotthuber-cell/"
            "ml-course-sharapov/refs/heads/main/module-1-titanic")
model = joblib.load(BytesIO(requests.get(f"{BASE_URL}/models/lr_model.pkl").content))
scaler = joblib.load(BytesIO(requests.get(f"{BASE_URL}/models/scaler.pkl").content))
features = requests.get(f"{BASE_URL}/models/feature_cols.json").json()
prep = requests.get(f"{BASE_URL}/models/prep_params.json").json()
```

Функция `predict_passenger()` — в ноутбуке, раздел 09; она же
продублирована в `predict.py` для командной строки.

## Журнал решений

| Проблема | Решение | Почему |
|---|---|---|
| `Cabin` заполнен на 22.90%, пропусков 77.10% | удалить сырой столбец, оставить `Has_Cabin` | заполнение 687 значений было бы выдумкой; флаг сохраняет сигнал |
| `Age` пропущен у 19.87% | медиана по `Pclass × Sex`, оценённая на train | возраст зависит от класса и пола |
| `Embarked` пропущен у 2 | мода train (`S`) | потеря информации минимальна |
| `Fare` в test пропущен у 1 | медиана train (14.454) | нельзя использовать статистику test |
| `Fare` скошен вправо | `Fare_Log = log1p(Fare)` | снимает влияние дорогих билетов |
| `Sex` — текст | явная карта `female=1`, `male=0` | коэффициент читается как вклад женского пола |
| `Embarked`, `Title` — номинальные | one-hot | не навязывает порядок |
| `Pclass` и `Sex` взаимодействуют | `Pclass_Sex` | женщины 1-го класса — 96.81%, 3-го — 50.00% |
| `Age_Group` | создан через `pd.cut`, в модель не вошёл | CV не улучшился, добавились коррелирующие столбцы |
| Дерево переобучается | `max_depth=5`, `min_samples_leaf=4` | ограничение сложности на 712 строках |

## Инструменты

Черновик структуры отчёта и проверка синтаксиса выполнялись с помощью
AI-ассистента. Все вычислительные ячейки выполнены локально в Python 3.11,
метрики и графики получены запуском ноутбука, а не вставлены вручную.
Это раскрытие соответствует требованию задания о прозрачном использовании
инструментов.

## Ограничения

- 891 строка, 179 строк holdout, 69 положительных примеров: широкий
  доверительный интервал, тонкие сравнения моделей ненадёжны.
- `Pclass`, `Has_Cabin`, `Fare_Log` и `Title_*` коррелируют; коэффициенты
  LR условны и не являются причинными эффектами.
- Данные наблюдательные, без рандомизации; выводы описывают ассоциации.
- `predict.py` не валидирует диапазоны `Age`/`Fare` и не обрабатывает
  групповые билеты (`Ticket`) — это направления развития.
- Raw-ссылка указывает на `refs/heads/main`; для продакшена лучше фиксировать SHA коммита.

## Среда

Python 3.11.9 · pandas 3.1.2 · numpy 2.4.6 · scikit-learn 1.9.1 ·
matplotlib 3.11.2 · seaborn 0.13.2 · joblib 1.6.0 · requests 2.34.2.

**Дата обучения:** 2026-12-08. **Seed:** 42.
