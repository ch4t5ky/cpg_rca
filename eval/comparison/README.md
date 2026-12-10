# Сравнение поведенческих моделей

Эксперимент сравнивает модели на одних и тех же исполнениях `RetryService`.

| Метод | Источник модели | Область сравнения |
|---|---|---|
| `cpg_rca` | CPG исходного кода | FSM, построенная через `builder.py` |
| PRINS | обучающие логи | DFA (MINT + hybrid determinization) |
| LogSynthFSM | обучающие логи | только FSM stage (parsing + State Discovery) |
| FlexFringe | обучающие логи | DFA (ALERGIA) |
| AALpy-RPNI / AALpy-EDSM | обучающие логи | DFA (обучение по размеченным трассам) |
| AALpy-Alergia | обучающие логи | цепь Маркова с явным маркером конца трассы |

## Данные и протокол

- CPG: `../../services/retryservice/export.dot`. В `data/fixture_data/` находятся 80 исполнений четырёх сценариев: `immediate_success` и `one_retry_success` — train, `two_retries_success` и `retry_exhausted` — test.
- Шесть вручную размеченных недопустимых трасс находятся в `invalid_traces.json`. `oracle.py` по умолчанию дополнительно создаёт 235 недопустимых трасс однократной перестановкой, удалением или вставкой события. Разметка основана на поведении `RetryService.execute`, а не на проверяемых моделях. `retry budget exhausted` — допустимое завершение.
- PRINS, LogSynthFSM, FlexFringe и AALpy обучаются только на train. `cpg_rca` строит модель из CPG без обучающих логов; при проверке модель сопоставляет с ними события. Test и разметка недопустимых трасс при построении моделей не используются. Для RPNI и EDSM положительны полные обучающие трассы, отрицательны их собственные строгие префиксы, если они сами не являются полной обучающей трассой. Alergia получает только положительные трассы с маркером `<END>`.
- Сообщения приводятся к общему формату. Трасса считается принятой, только если модель потребила все события и завершилась в терминальном состоянии. Для `cpg_rca` применяется нормализация runtime сообщений из `src/online/trie_matcher.py`.

Отчёт показывает recall на допустимых трассах (отдельно known и heldout), specificity на недопустимых и balanced accuracy. Specificity разделена на `invalid_known_alphabet` и `invalid_unknown_event`: отказ из-за неизвестного события сам по себе не подтверждает, что модель распознала неверный порядок событий. Также измеряются покрытие событий, размер модели, время построения и проверки, а для `cpg_rca` — точность сопоставления логов с call site.

Дополнительно `run.py` проводит 10-fold CV по валидным исполнениям: log-based методы обучаются заново на каждом фолде, `cpg_rca` использует одну модель. LogSynthFSM в CV включается только с `--cv-logsynthfsm`, поскольку каждый фолд требует запуска LLM. `scalability.py` измеряет время построения при дублировании обучающих логов; для `cpg_rca` оно измеряется один раз, поскольку логи не участвуют в построении модели.

## Запуск

```bash
python eval/comparison/run.py
python eval/comparison/scalability.py
python -m pytest tests/test_comparison_*.py -q
```

Параметры запуска: `python eval/comparison/run.py --help` и `python eval/comparison/scalability.py --help`. По умолчанию отчёты пишутся в `eval/comparison/reports/local/` и не отслеживаются Git. Исторический отчёт сохранён в `eval/comparison/reports/full/`.

Построить графики по любому каталогу отчета:

```bash
python eval/comparison/plot_results.py
python eval/comparison/plot_results.py --reports-dir eval/comparison/reports/local
```

Для PRINS требуется его пакет в `baselines/PRINS/` и JDK; для LogSynthFSM — пакет в `baselines/LogSynthFSM-KDD-2026/`; для FlexFringe — собранный бинарный файл в `baselines/FlexFringe/`; для AALpy — локальный клон в `baselines/AALpy/`. Если метод недоступен, причина указывается в `config.json` со статусом `blocked`.

`summary.csv` содержит метрики по группам трасс, `per_execution.csv` — решения для отдельных трасс, `cv_per_fold.csv` — результаты CV, `config.json` — параметры запуска и метрики входных логов (LDS, Good–Turing coverage). Для эксперимента на масштабируемость используются `scalability.csv` и отдельный `config.json`.

## Результаты

| Метод | Recall: all / known / heldout | Specificity: curated / mutant | BA | Coverage |
|---|---|---|---|---|
| `cpg_rca` | 1.00 / 1.00 / 1.00 | 0.833 / 0.940 | 0.969 | 1.00 |
| FlexFringe | 0.50 / 1.00 / 0.00 | 1.00 / 1.00 | 0.750 | 0.833 |
| PRINS | 0.75 / 1.00 / 0.50 | 1.00 / 1.00 | 0.875 | 0.833 |
| LogSynthFSM | 0.75 / 1.00 / 0.50 | 1.00 / 1.00 | 0.875 | 0.833 |
| AALpy-RPNI | 0.75 / 1.00 / 0.50 | 0.333 / 0.613 | 0.678 | 0.833 |
| AALpy-EDSM | 0.75 / 1.00 / 0.50 | 0.333 / 0.613 | 0.678 | 0.833 |
| AALpy-Alergia | 0.75 / 1.00 / 0.50 | 1.00 / 1.00 | 0.875 | 0.833 |

Интерпретация: модель из кода (`cpg_rca`) обобщает на отложенные сценарии
(heldout recall 1.00), т.к. retry-цикл извлечён из CFG целиком. PRINS,
LogSynthFSM и все три варианта AALpy имеют heldout recall 0.50: событие
`retry budget exhausted` отсутствует в train-алфавите, поэтому сценарий
`retry_exhausted` отклоняется как unknown event. FlexFringe отклоняет весь
heldout split (recall 0.00). Наиболее низкая specificity у AALpy-RPNI и
AALpy-EDSM (0.606 по всем отрицательным трассам, 0.345 среди трасс только
из известного алфавита); на curated трассах каждый принимает 4 из 6.

Про избирательность на отрицательных трассах: все 6 исходных invalid-трасс
собраны только из событий train-алфавита. Поэтому отказания по неизвестному
событию проявляются не в specificity, а в recall на `retry_exhausted`.
Единственный FP `cpg_rca` на этих шести трассах
(`invalid-finish-without-attempt`) — овер-аппроксимация CFG: нулевая итерация
цикла структурно разрешена, а её невозможность — data-flow факт (непустой
`range`), который FSM без value analysis не видит. На мутационных трассах
есть и другие FP, в том числе из-за отсутствия счётчика попыток.
Log-to-code accuracy `cpg_rca` = 1.0 (520/520 oracle-событий сопоставлены
правильному call-site).

