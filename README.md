# NimbusDesk · MLOps ДЗ 3

Агент поддержки ищет ответы в базе знаний, проверяет состояние сервиса через HTTP API и запоминает сведения пользователя между диалогами. Ответ передаётся по SSE. Обращение создаётся после отдельного подтверждения.

## Запуск

Понадобятся Docker с Compose v2, Make и Python 3. Docker загружает образы и Python-зависимости. Если файла `.env` ещё нет, `make up` создаёт его с тестовыми токенами. Для прогона с реальной моделью сначала выполните `make env` и добавьте в `.env` `LLM_API_KEY` с доступом к модели и эмбеддингам. По умолчанию тем же ключом пользуется судья. Его можно настроить отдельно через `JUDGE_API_KEY`, `JUDGE_MODEL` и `JUDGE_BASE_URL`.

```bash
make up
make seed
make health
make test
```

`make test` можно выполнить отдельно. Он использует модель-заглушку, хэш-эмбеддинги и отдельную тестовую БД. Ключ Gemini для тестов не требуется. Агент доступен на `127.0.0.1:8080`, NimbusDesk на `127.0.0.1:8081`, Phoenix на `127.0.0.1:6006`. Postgres доступен контейнерам по адресу `postgres:5432`.

```bash
docker compose exec app python -m app.cli --user alice chat
```

## Оценка

Baseline использует векторный поиск. Candidate добавляет полнотекстовый поиск PostgreSQL. Параметры обеих версий находятся в `configs/`.

```bash
RUN_TAG=$(date +%Y%m%d-%H%M%S)
make eval CONFIG=baseline EVAL_ARGS="--run-id baseline-$RUN_TAG --no-judge"
make eval CONFIG=candidate EVAL_ARGS="--run-id candidate-$RUN_TAG --no-judge"
make rejudge RUN_ID=baseline-$RUN_TAG
make rejudge RUN_ID=candidate-$RUN_TAG
make load CONFIG=baseline LEVELS=1,4,8
make release-check
make release-demo
```

Оценщик сохраняет ответы и контекст для судьи в `results/eval/<run_id>/attempts.jsonl`. Можно убрать флаг `--no-judge`, чтобы оценивать ответы одновременно с прогоном. При сбое судьи попытка без обнаруженных нарушений получает статус `pending_judge`. Сводка показывает число таких попыток и покрытие судьи. `make rejudge` оценивает сохранённые ответы, не вызывая агента повторно.

Прерванный прогон можно продолжить, повторив исходную команду с тем же `--run-id` и добавив `--resume`. После изменения коммита, конфигурации или набора сценариев нужен новый идентификатор. Для отдельного короткого прогона добавьте `REPEATS=1 EVAL_ARGS="--run-id baseline-smoke --only eval-01 --no-judge"`.

`make down` останавливает сервисы, сохраняя тома. `make clean` удаляет контейнеры и тома проекта `mlops-hw3-nimbusdesk`.

## Файлы проекта

### Запуск и данные

| Файл | Назначение |
|---|---|
| `Makefile` | Команды запуска, подготовки данных, тестов и прогонов |
| `docker-compose.yml` | Контейнеры FastAPI, NimbusDesk, Postgres, Phoenix и `runner` |
| `Dockerfile`, `requirements.txt` | Сборка образа и версии Python-зависимостей |
| `.dockerignore`, `.gitignore` | Исключения для сборки и Git |
| `tools/make_env.py`, `tools/set_env.py` | Создание `.env` с тестовыми токенами и изменение одной переменной |
| `tools/validate_data.py` | Проверка структуры исходных данных и сценариев |
| `configs/baseline.yaml`, `configs/candidate.yaml` | Параметры модели, поиска и ограничений агента |
| `prompts/system_v1.md` | Системная подсказка агента |
| `data/knowledge.jsonl`, `data/service_state.json` | Версии документов и начальное состояние учебного сервиса |
| `data/cases_dev.jsonl`, `data/cases_eval.jsonl`, `evals/cases_own.jsonl` | Сценарии для разработки, оценки и собственные сценарии |

### Агент и NimbusDesk

| Файл | Назначение |
|---|---|
| `app/cli.py` | Клиент для чата, памяти и подтверждения обращения |
| `app/main.py`, `app/auth.py` | HTTP API и SSE. Пользователь, организация и роль определяются по токену |
| `app/agent.py` | Контекст, цикл модели и инструментов, повтор вызова модели и сохранение ответа |
| `app/llm.py`, `app/embeddings.py` | Клиенты модели и эмбеддингов. Здесь же тестовые замены |
| `app/rag.py` | Индексация и поиск актуальных документов с фильтрацией доступа |
| `app/memory.py` | Поиск по памяти и проверка версий фактов по `app.memory_facts` |
| `app/tools.py`, `app/actions.py` | Схемы и вызовы инструментов, подготовка и подтверждение обращений |
| `app/config.py`, `app/seed.py` | Загрузка конфигурации и начальная подготовка данных |
| `app/db.py`, `app/schema.sql` | Подключение к Postgres и схема таблиц агента |
| `app/tracing.py` | Трассы запроса в Postgres и Phoenix, маскирование токенов |
| `nimbus/main.py` | Учебный HTTP API со SQLite. Состояние хранится отдельно для каждого пространства |

Агент готовит предложение обращения. Клиент подтверждает его отдельным запросом `POST /v1/proposals/{id}/confirm` с заголовком `Idempotency-Key`. При отправке в NimbusDesk ключом служит ID предложения. Повтор после потери ответа возвращает уже созданное обращение. Если после черновика отправить новое сообщение в том же диалоге, прежний неподтверждённый черновик устареет и его нельзя будет подтвердить.

### Тесты и оценка

| Файл | Назначение |
|---|---|
| `tests/conftest.py` | Тестовые Postgres и SQLite, модель-заглушка и клиент |
| `tests/test_*.py` | Проверки RAG, памяти, стриминга, инструментов, прав доступа, обращений и оценки |
| `evals/client.py`, `evals/run_eval.py` | Отправка запросов и исполнение сценариев в отдельных пространствах |
| `evals/judge.py`, `evals/rejudge.py` | Оценка смысла ответа и повторная оценка сохранённых ответов |
| `evals/summarize.py`, `evals/judge_review.py` | Сводка метрик и выборка оценок для ручной проверки |
| `evals/load.py`, `evals/version_demo.py` | Замеры нагрузки и демонстрация переключения конфигураций |
| `evals/export_trace.py` | Выгрузка трассы запроса в `results/traces/` |

Для ручной проверки оценок можно запустить `python -m evals.judge_review results/eval/<run_id> --n 16` из контейнера `runner`. Скрипт записывает таблицу `judge_review.md` в каталог прогона. Для выгрузки трассы из `runner` используйте `python -m evals.export_trace <request_id> <name>`.
