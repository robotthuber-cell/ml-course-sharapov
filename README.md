# ML-курс · Портфолио

**Студент:** Шарапов Дмитрий Анатольевич  
**Группа:** АСОиУБз-23-2 (ЗФО)  
**Дисциплина:** Машинное обучение (продвинутый уровень)  
**Учебный год:** 2026/2027

## Реестр модулей

| # | Папка | Тема | Статус | Дата сдачи | Основная метрика |
|---:|---|---|---|---|---|
| 1 | [`module-1-titanic`](./module-1-titanic/) | EDA + бинарная классификация | закрыт | 2026-12-08 | ROC-AUC = 0.8715 |
| 2 | [`module-2-house-prices`](./module-2-house-prices/) | предобработка + регрессия | закрыт | 2026-12-09 | R² = 0.9240 |
| 3 | `module-3-churn` | ансамблевые методы | план | — | — |

## Модуль 1 · коротко

| Параметр | Значение |
|---|---|
| Задача | предсказать `Survived` (0/1) по данным пассажира |
| Датасет | Titanic — 891 train / 418 test |
| Основная метрика | ROC-AUC (классы 61.62% / 38.38%) |
| Финальная модель | Logistic Regression, `C=2.0`, `l2` |
| ROC-AUC на holdout | **0.8715** (95% CI 0.8074–0.9274) |
| F1 / Recall / Brier | 0.7786 / 0.7391 / 0.1268 |
| Лучшая модель по CV | Gradient Boosting, 0.8973 ± 0.0207 |
| Порог Юдена | 0.4189 → F1 0.7883, Recall 0.7826 |
| Ноутбук | [`module-1-titanic/notebook.ipynb`](./module-1-titanic/notebook.ipynb) |
| Паспорт модуля | [`module-1-titanic/README.md`](./module-1-titanic/README.md) |

## Модуль 2 · коротко

| Параметр | Значение |
|---|---|
| Задача | предсказать `SalePrice` по 79 признакам дома |
| Датасет | House Prices — 1460 train / 1459 test |
| Основная метрика | R² log (целевая после `log1p`) |
| Финальная модель | Lasso, `alpha=0.003` |
| R² log на holdout | **0.9240** |
| RMSE / MAE | $19 528 / $13 775 |
| R² в долларах | 0.9310 |
| Лучшая модель по CV | ElasticNet, RMSE log 0.1117 |
| Отбор признаков | Lasso: 98 из 251 ненулевых |
| Ноутбук | [`module-2-house-prices/notebook.ipynb`](./module-2-house-prices/notebook.ipynb) |
| Паспорт модуля | [`module-2-house-prices/README.md`](./module-2-house-prices/README.md) |

Подробности, графики, матрицы ошибок, коэффициенты и разбор ошибок —
в ноутбуках и паспортах модулей. Все числа воспроизводятся при
`random_state=42` и фиксированном разбиении 80/20.

## Структура

```text
ml-course-sharapov/
├── README.md
├── .gitignore
├── module-1-titanic/
│   ├── README.md
│   ├── notebook.ipynb          # 14 разделов, все outputs выполнены
│   ├── predict.py              # CLI-инференс
│   ├── requirements.txt
│   ├── data/                   # train/test/submission + паспорт датасета
│   ├── models/                 # .pkl, feature_cols.json, metrics.json, model_card.md
│   └── examples/               # 9 графиков EDA и оценки
└── module-2-house-prices/
    ├── README.md
    ├── notebook.ipynb          # 14 разделов, все outputs выполнены
    ├── predict.py              # CLI-инференс
    ├── requirements.txt
    ├── data/                   # train/test/submission + паспорт датасета
    ├── models/                 # 4 обязательные + 3 бонусные модели, метаданные
    └── examples/               # 10 графиков EDA, остатков и интерпретации
```

## Воспроизведение

```bash
git clone https://github.com/robotthuber-cell/ml-course-sharapov.git
cd ml-course-sharapov

# Модуль 1
cd module-1-titanic
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python -m nbconvert --to notebook --execute --inplace notebook.ipynb
python predict.py --demo
cd ..

# Модуль 2
cd module-2-house-prices
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python -m nbconvert --to notebook --execute --inplace notebook.ipynb
python predict.py --demo
```
