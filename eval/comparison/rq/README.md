# Как плотность логирования влияет на качество моделей RQ?

[Итоговые результаты](#результаты)

## Дизайн

Используем RQ 3.1.0, коммит `19d46f6dcbf67cd960882f2723eb8d83eacdc5db`. Точка входа — `BaseWorker.work`. Исполнения собираем на `SimpleWorker`. Joern строит CPG для `rq/worker/` и `rq/suspension.py` отдельно для каждой версии.

CPG RCA строит один автомат для `SimpleWorker`. Класс задаётся до анализа трасс. На каждой плотности оцениваются семь методов на 18 допустимых исполнениях и 18 общих отрицательных проверках.

Плотность — доля сохранённых статических вызовов логирования из каталога 54 мест. При seed 42 один раз задаём случайный порядок. Для 25%, 50% и 75% берём первые 14, 27 и 41 место. В Original остаются все 54. Реальная доля сохранённых мест записана в `actual_density`. 

Для каждой версии запускаем 33 исполнения `SimpleWorker.work(burst=True, max_jobs=3)` на отдельном Redis 7.2.7. 

## Воспроизведение

Запускайте команды из корня проекта. Для подготовки данных нужны чистая копия RQ на указанном коммите, интерпретатор Python с RQ и клиентом Redis, доступ к Unix-сокету, Redis 7.2.7, Joern 4.0.714 и Java 25. Установите [зависимости сравнения](../README.md) в каталоге `eval/comparison/baselines/`.

- В `RQ_SOURCE` укажите каталог исходного кода RQ. Через `RQ_PYTHON` можно выбрать отдельный интерпретатор. По умолчанию используется Python, которым запущен эксперимент.
- Добавьте `redis-server` и каталог с `joern-parse` и `joern-export` в `PATH`. Для Java укажите `JOERN_JAVA_HOME`. Если переменная не задана, используется `JAVA_HOME`, затем Java из `PATH`.
- Для LogSynthFSM нужен авторизованный Codex CLI. Каждый запрос запускается в новой временной сессии с `--ephemeral` и `--ignore-user-config`. В Codex передаются шаблоны и последовательности из обучающей выборки. Модель по умолчанию — `gpt-6-luna`. Чтобы сменить, задайте `LOGSYNTHFSM_CODEX_MODEL` перед этапом `evaluate`.

Для повторения используйте новый рабочий каталог. В примере пути к установленным инструментам нужно заменить своими.

```bash
export RQ_SOURCE=/path/to/rq
export RQ_PYTHON=/path/to/rq-env/bin/python
export JOERN_JAVA_HOME=/path/to/jdk-25
export PATH="/path/to/joern-cli:/path/to/redis/bin:$PATH"
export LOGSYNTHFSM_PROVIDER=codex
export LOGSYNTHFSM_CODEX_MODEL=gpt-6-luna

python=.venv/bin/python
work=eval/comparison/reports/local/rq/work/seed42
out=eval/comparison/reports/local/rq/repeat42
args=(--work "$work" --out "$out" --seed 42)
"$python" -m eval.comparison.rq.experiment prepare "${args[@]}"
"$python" -m eval.comparison.rq.experiment label "${args[@]}"
"$python" -m eval.comparison.rq.experiment evaluate "${args[@]}"
"$python" -m eval.comparison.rq.experiment aggregate "${args[@]}"
```

## Результаты

Все семь методов оценены на четырёх плотностях. На каждой плотности использованы 33 исполнения `SimpleWorker`, из которых 15 выделены для обучения и 18 для теста. Проверка также включает 18 общих отрицательных примеров. Места логирования выбраны вложенными случайными выборками с seed 42. 

### Balanced Accuracy

| Метод | 25% | 50% | 75% | 100% |
|---|---:|---:|---:|---:|
| CPG RCA | 91,67% | 97,22% | 86,11% | 86,11% |
| PRINS | 91,67% | 91,67% | 91,67% | 83,33% |
| LogSynthFSM | 50,00% | 50,00% | 50,00% | 50,00% |
| FlexFringe | 69,44% | 58,33% | 61,11% | 61,11% |
| AALpy-RPNI | 77,78% | 52,78% | 52,78% | 52,78% |
| AALpy-EDSM | 77,78% | 52,78% | 52,78% | 52,78% |
| AALpy-Alergia | 91,67% | 91,67% | 88,89% | 80,56% |

### Решения и размер CPG RCA

| Плотность | Held-out Recall | Recall | Specificity | Состояний | Переходов |
|---|---:|---:|---:|---:|---:|
| [25%](../reports/rq/full/random/25/42/summary.csv) | 9/9 | 18/18 | 15/18 | 45 | 103 |
| [50%](../reports/rq/full/random/50/42/summary.csv) | 9/9 | 18/18 | 17/18 | 110 | 333 |
| [75%](../reports/rq/full/random/75/42/summary.csv) | 6/9 | 15/18 | 16/18 | 107 | 484 |
| [100%](../reports/rq/full/original/42/summary.csv) | 6/9 | 15/18 | 16/18 | 145 | 694 |

При 50% CPG RCA показал максимальную Balanced Accuracy в этом эксперименте. При 75% и 100% автомат отклонил три повторения сценария `suspended` на событии `registering death`. В RQ этому событию предшествует передача `StopRequested` из `check_for_suspension()` в `work()`. При 25% и 50% это сообщение отсутствует в трассах, и модель принимает все три сокращённых исполнения.

LogSynthFSM отклонил все тестовые трассы на каждой плотности. Его Recall равен 0%, а Specificity равна 100%.
Результаты LogSynthFSM приведены в таблице и сводном CSV. На графиках показаны остальные шесть методов.

Загрузка DOT через pydot заняла 173–179 секунд и составила около 99% измеренного времени построения CPG RCA. Генерация DOT через Joern замерялась отдельно. Время LogSynthFSM включает обращения к Codex внутри State Discovery.

### Материалы

- [Каталог мест логирования](../reports/rq/full/aggregated/sites.json).
- [Сводка метрик](../reports/rq/full/aggregated/metrics_long.csv). Для каждой плотности рядом с `summary.csv` сохранены `per_execution.csv` и `config.json`.
- Качество по плотности в форматах [PDF](../reports/rq/full/figures/quality_by_density.pdf), [SVG](../reports/rq/full/figures/quality_by_density.svg) и [PNG](../reports/rq/full/figures/quality_by_density.png).
- Размер моделей и время построения в форматах [PDF](../reports/rq/full/figures/model_size_and_build_time.pdf), [SVG](../reports/rq/full/figures/model_size_and_build_time.svg) и [PNG](../reports/rq/full/figures/model_size_and_build_time.png).
- [Полный автомат](../reports/rq/full/figures/cpg_rca_full_fsm.png) и [подграф](../reports/rq/full/figures/cpg_rca_fsm_subgraph.pdf) для Original.
