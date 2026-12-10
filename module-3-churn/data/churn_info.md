# Telco Customer Churn — паспорт датасета

**Источник:** [Kaggle · Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn), IBM sample.  
**Файл:** `WA_Fn-UseC_-Telco-Customer-Churn.csv`  
**Лицензия:** открытые данные; условия использования — Kaggle / IBM sample.

## Размеры

| Параметр | Значение |
|---|---:|
| Строк | 7043 |
| Столбцов | 21 |
| Признаков (без `customerID` и `Churn`) | 19 |
| Числовых признаков | 4 |
| Категориальных признаков | 15 |
| Уникальных `customerID` | 7043 |
| Дубликатов `customerID` | 0 |

## Целевая переменная

| Класс | Значение | Строк | Доля |
|---|---|---|---:|
| 0 | остался (No) | 5174 | 73.46% |
| 1 | ушёл (Yes) | 1869 | 26.54% |

## Пропуски

| Столбец | Пропусков | Доля |
|---|---:|---:|
| `TotalCharges` | 11 | 0.16% |

Все 11 пропусков — клиенты с `tenure=0` и `Churn=No`: у них ещё не было начислений. Для модели заполняем медианой train, как требует пайплайн; альтернатива — `0`, но она искажает `AvgMonthlyCharge`.

## Ключевые столбцы

| Столбец | Тип | Описание | Пропуски |
|---|---|---|---:|
| `customerID` | str | уникальный ID клиента | 0 |
| `gender` | категория | Female / Male | 0 |
| `SeniorCitizen` | int (0/1) | пенсионер | 0 |
| `Partner`, `Dependents` | категория | семья / дети | 0 |
| `tenure` | int | месяцев с компанией, 0–72 | 0 |
| `PhoneService`, `MultipleLines` | категория | телефонные услуги | 0 |
| `InternetService` | категория | DSL / Fiber optic / No | 0 |
| `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport` | категория | сервисные услуги | 0 |
| `StreamingTV`, `StreamingMovies` | категория | стриминг | 0 |
| `Contract` | категория | Month-to-month / One year / Two year | 0 |
| `PaperlessBilling` | категория | безбумажный счёт | 0 |
| `PaymentMethod` | категория | способ оплаты | 0 |
| `MonthlyCharges` | float | ежемесячная плата, $ | 0 |
| `TotalCharges` | float | суммарные начисления, $ | 11 |
| `Churn` | int (0/1) | целевая переменная | 0 |

## Диапазоны числовых признаков

| Признак | min | median | max |
|---|---:|---:|---:|
| `tenure` | 0 | 29.0 | 72 |
| `MonthlyCharges` | 18.25 | 70.35 | 118.75 |
| `TotalCharges` | 18.80 | 1397.47 | 8684.80 |

## Churn по ключевым категориям

| Contract | Churn rate | Клиентов |
|---|---:|---:|
| Month-to-month | 42.71% | 3875 |
| One year | 11.27% | 1473 |
| Two year | 2.83% | 1695 |

| InternetService | Churn rate | Клиентов |
|---|---:|---:|
| DSL | 18.96% | 2421 |
| Fiber optic | 41.89% | 3096 |
| No | 7.40% | 1526 |

## Замечания по качеству

- Пропуски только в `TotalCharges` (11 строк, 0.16%), все — новые клиенты с `tenure=0`.
- `customerID` уникален; дубликатов нет.
- `SeniorCitizen` уже бинарен (0/1), остальные категориальные — строки.
- Классы несбалансированы 73.46% / 26.54%; нужна компенсация весами.
- `TotalCharges` сильно коррелирует с `tenure` (r ≈ 0.83), поэтому в интерпретации это не независимый эффект.
