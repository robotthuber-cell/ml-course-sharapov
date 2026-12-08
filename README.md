# ML-курс · Портфолио

**Студент:** Шарапов Дмитрий Анатольевич  
**Группа:** АСОиУБз-23-2 (ЗФО)  
**Дисциплина:** Машинное обучение (продвинутый уровень)  
**Учебный год:** 2026/2027

## Реестр модулей

| # | Папка | Тема | Статус | Дата сдачи | Основная метрика |
|---:|---|---|---|---|---|
| 1 | [`module-1-titanic`](./module-1-titanic/) | EDA + бинарная классификация | закрыт | 2026-12-08 | ROC-AUC = 0.8715 |
| 2 | `module-2-house-prices` | предобработка + регрессия | план | — | — |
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

Подробности, графики, матрицы ошибок, коэффициенты и разбор ошибок —
в ноутбуке и паспорте модуля. Все числа воспроизводятся при
`random_state=42` и фиксированном разбиении 80/20.

## Структура

```text
ml-course-sharapov/
├── README.md
├── .gitignore
└── module-1-titanic/
    ├── README.md
    ├── notebook.ipynb          # 14 разделов, все outputs выполнены
    ├── predict.py              # CLI-инференс
    ├── requirements.txt
    ├── data/                   # train/test/submission + паспорт датасета
    ├── models/                 # .pkl, feature_cols.json, metrics.json, model_card.md
    └── examples/               # 9 графиков EDA и оценки
```

## Воспроизведение

```bash
git clone https://github.com/robotthuber-cell/ml-course-sharapov.git
cd ml-course-sharapov/module-1-titanic
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python -m nbconvert --to notebook --execute --inplace notebook.ipynb
python predict.py --demo
```
