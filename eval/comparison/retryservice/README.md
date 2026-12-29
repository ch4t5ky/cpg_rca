# Эксперимент RetryService

## Данные и протокол

- CPG: `../../../services/retryservice/export.dot`. В `../data/fixture_data/` находятся 80 исполнений четырёх сценариев: `immediate_success` и `one_retry_success` — train, `two_retries_success` и `retry_exhausted` — test.
- Шесть вручную размеченных недопустимых трасс находятся в `invalid_traces.json`. `oracle.py` по умолчанию дополнительно создаёт 235 недопустимых трасс однократной перестановкой, удалением или вставкой события. Разметка основана на поведении `RetryService.execute`, а не на проверяемых моделях. `retry budget exhausted` — допустимое завершение.
- PRINS, LogSynthFSM, FlexFringe и AALpy обучаются только на train. `cpg_rca` строит модель из CPG без обучающих логов; при проверке модель сопоставляет с ними события. Test и разметка недопустимых трасс при построении моделей не используются. Для RPNI и EDSM положительны полные обучающие трассы, отрицательны их собственные строгие префиксы, если они сами не являются полной обучающей трассой. Alergia получает только положительные трассы с маркером `<END>`.
- Сообщения приводятся к общему формату. Трасса считается принятой, только если модель потребила все события и завершилась в терминальном состоянии. Для `cpg_rca` применяется нормализация runtime сообщений из `src/online/trie_matcher.py`.

Отчёт показывает recall на допустимых трассах (отдельно known и heldout), specificity на недопустимых и balanced accuracy. Specificity разделена на `invalid_known_alphabet` и `invalid_unknown_event`: отказ из-за неизвестного события сам по себе не подтверждает, что модель распознала неверный порядок событий. Также измеряются покрытие событий, размер модели, время построения и проверки, а для `cpg_rca` — точность сопоставления логов с call site.

Для RetryService по умолчанию проводится 10-fold CV по валидным исполнениям: log-based методы обучаются заново на каждом фолде, `cpg_rca` использует одну модель. LogSynthFSM в CV включается только с `--cv-logsynthfsm`, поскольку каждый фолд требует запуска LLM.

## Запуск

Запускайте команды из корня проекта. См. [зависимости сравнения](../README.md#зависимости).

```bash
python eval/comparison/run.py
python eval/comparison/scalability.py
python -m pytest tests/test_comparison_*.py -q
```

Параметры запуска: `python eval/comparison/run.py --help` и `python eval/comparison/scalability.py --help`. По умолчанию отчёты пишутся в `eval/comparison/reports/local/` и не отслеживаются Git.

Построить рисунки для статьи (PDF, SVG и PNG 300 dpi) и три таблицы (CSV и LaTeX). Для рисунка сравнения автоматов нужен Graphviz `dot` и каталог прогона с артефактами моделей. В сохранённом отчёте уже есть готовый рисунок. Чтобы пересобрать его, укажите такой каталог через `--reports-dir`.

```bash
python eval/comparison/plot_results.py
python eval/comparison/plot_results.py --reports-dir eval/comparison/reports/local/full
```

## Результаты

[Рисунки](../reports/retryservice/full/figures/) и [таблицы](../reports/retryservice/full/tables/) строятся из сохранённых данных. В таблице specificity группы известных и неизвестных событий определены по алфавиту каждого метода.

[Сводка по семи методам](../reports/retryservice/full/summary.csv) и [10-fold CV](../reports/retryservice/full/cv_per_fold.csv). Для воспроизведения основного прогона использованы `--retrain-prins --cv-logsynthfsm --cv-folds 10 --cv-seed 42 --max-attempts 3` и провайдер Codex для LogSynthFSM. [Конфигурация прогона](../reports/retryservice/full/config.json).

[Результаты масштабируемости](../reports/retryservice/scalability/scalability.csv) и [сырые замеры](../reports/retryservice/scalability/samples.csv) сохранены отдельно; Figure 3 показывает время построения модели при увеличении объёма обучающих логов.

