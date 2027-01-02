# Сравнение поведенческих моделей

- [RetryService](retryservice/README.md) — сравнение моделей и эксперимент масштабируемости.
- [RQ](rq/README.md) — влияние плотности логирования на качество моделей SimpleWorker.

`run.py` выбирает протокол и разбирает его аргументы. Протокол определяет обучающую и тестовую выборки, параметры CPG и состав отчёта. `experiment.py` запускает адаптеры из `adapters/`, `evaluation.py` оценивает модели, а `reporting.py` сохраняет результаты. Для нового сервиса реализуйте интерфейс `ServiceProtocol` и зарегистрируйте класс в `PROTOCOLS`.

| Метод | Источник модели | Область сравнения |
|---|---|---|
| `cpg_rca` | CPG исходного кода | FSM, построенная через `builder.py` |
| PRINS | обучающие логи | DFA (MINT + hybrid determinization) |
| LogSynthFSM | обучающие логи | только FSM stage (parsing + State Discovery) |
| FlexFringe | обучающие логи | DFA (ALERGIA) |
| AALpy-RPNI / AALpy-EDSM | обучающие логи | DFA (обучение по размеченным трассам) |
| AALpy-Alergia | обучающие логи | цепь Маркова с явным маркером конца трассы |

## Зависимости

Для PRINS требуется его пакет в `baselines/PRINS/` и JDK; для LogSynthFSM — пакет в `baselines/LogSynthFSM-KDD-2026/`; для FlexFringe — собранный бинарный файл в `baselines/FlexFringe/`; для AALpy — локальный клон в `baselines/AALpy/`. Если метод недоступен, причина указывается в `config.json` со статусом `blocked`.

`summary.csv` содержит метрики по группам трасс, `per_execution.csv` — решения для отдельных трасс, `cv_per_fold.csv` — результаты CV, `config.json` — параметры запуска и количество трасс, сообщений, шаблонов, компонентов и различных последовательностей.
