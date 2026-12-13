# payment-api-assistant

Локальный помощник по документации вымышленного платёжного API. Отвечает на вопросы и указывает, из какого файла и раздела взял ответ.

Команда `index` разбивает документы `docs/*.md` на фрагменты, получает их эмбеддинги через LM Studio и сохраняет в PostgreSQL с pgvector. Маршрут `/ask` передаёт вопрос в граф LangGraph. Граф ищет нужные фрагменты в базе и передаёт их чат-модели. Если ответ подтвердить не удалось, приложение возвращает отказ с пустым списком источников.

## Запуск с нуля

Понадобятся Python 3.14, `uv`, Docker с Compose и LM Studio. Выполняй команды из корня проекта.

### 1. Подготовь окружение

Первая команда создаёт `.env` из шаблона, если файла ещё нет. Приложение читает его автоматически.

```bash
test -e .env || cp .env.example .env
uv sync --locked
```

### 2. Запусти модели в LM Studio

Открой вкладку **Developer** в LM Studio и запусти локальный сервер на порту `1234`. Для конфигурации из `.env.example` скачай и загрузи модель эмбеддингов `text-embedding-bge-m3` и чат-модель `google/gemma-4-e4b`. Если у твоих моделей другие идентификаторы, укажи их в `EMBEDDING_MODEL` и `CHAT_MODEL` в `.env`. [Запуск сервера LM Studio](https://lmstudio.ai/docs/developer/rest/quickstart)

```bash
curl -sS http://localhost:1234/v1/models
```

Проверь, что ответ содержит оба идентификатора из `.env`. Если включил в LM Studio аутентификацию, укажи токен в `LLM_API_KEY` и добавь к проверочному запросу заголовок `Authorization: Bearer …`. [Список моделей](https://lmstudio.ai/docs/developer/openai-compat/models)

### 3. Подними базу и загрузи документы

```bash
docker compose up -d --wait db
uv run --locked payment-api-assistant index
```

При первой загрузке индексатор обработает `api.md`, `payments.md` и `refunds.md`. Всего получится 9 фрагментов. При повторном запуске неизменившиеся файлы будут пропущены.

### 4. Запусти API

При старте API соберёт граф с поиском по готовому индексу в PostgreSQL. Оставь этот терминал открытым.

```bash
uv run --locked uvicorn payment_api_assistant.api:app --host 127.0.0.1 --port 8000
```

### 5. Отправь первый вопрос

Во втором терминале проверь, что HTTP-сервер отвечает.

```bash
curl -sS http://127.0.0.1:8000/health
```

Ожидаемый ответ — `{"status":"ok"}`.

Отправь вопрос.

```bash
curl -sS -X POST http://127.0.0.1:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"Какая комиссия за платёж картой?"}'
```

Ожидаем `has_answer: true`, ставку `2,4%` и источник `payments.md#1`. Вторым запросом проверь вопрос, ответа на который в документации нет.

```bash
curl -sS -X POST http://127.0.0.1:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"Поддерживаете ли вы криптовалюту?"}'
```

Ожидаем `has_answer: false` и `sources: []`.

Для остановки API нажми `Ctrl+C` в его терминале. Базу можно остановить командой `docker compose stop db`. Данные останутся в томе, и при следующем запуске API сможет использовать готовый индекс.

## HTTP API

`POST /ask` возвращает JSON с полями `answer`, `has_answer` и `sources`.

- В документации нет ответа → `200`, `has_answer: false` и пустой список источников.
- Вопрос пуст или состоит из пробелов → `422`.
- Модель не ответила вовремя → `503` с сообщением о таймауте.
- PostgreSQL или LM Studio недоступны → `503`. Когда сервис доступен, повтори запрос. `/health` показывает, отвечает ли сам HTTP-сервер.
- В базе ещё нет таблицы фрагментов → `503` с подсказкой запустить `index`.

Запросы также можно отправить через [интерактивную документацию](http://127.0.0.1:8000/docs).

`LLM_TIMEOUT_SECONDS` в `.env` задаёт таймаут HTTP-вызова модели эмбеддингов и чат-модели. По умолчанию это `30` секунд. Клиент отправляет каждый вызов один раз. Полное время `/ask` складывается из работы нескольких этапов и обращения к PostgreSQL. Чтобы API прочитал новое значение, перезапусти его.

После обычного запроса Uvicorn печатает время по этапам в миллисекундах. В одном из прогонов получилась такая строка.

```text
ask timing search_ms=80.0 generation_ms=3422.7
```

`search_ms` включает вычисление вектора вопроса и поиск в базе. `generation_ms` измеряет подготовку ответа. Если была переформулировка, появится `rewrite_ms`, а `search_ms` сложит время всех попыток поиска.

## Поиск по документации

Запусти локальный сервер LM Studio и загрузи модель эмбеддингов, указанную в `EMBEDDING_MODEL` в файле `.env`.

```bash
uv run payment-api-assistant search "Какая комиссия за платёж картой?" --k 1
```

Команда выведет один фрагмент из раздела «Платежи → Комиссии» файла `payments.md`.

## Хранение фрагментов в PostgreSQL

Модуль `database.py` сохраняет в PostgreSQL текст фрагмента, сведения об источнике, эмбеддинг и хэш исходного файла. Расширение pgvector ищет ближайшие фрагменты по косинусному расстоянию. `/ask` и `eval` ищут в PostgreSQL. Терминальная команда `search` использует индекс в памяти.

Если порт `5432` занят, поменяй первый порт в `docker-compose.yml`, например на `127.0.0.1:5433:5432`, и укажи тот же порт в `DATABASE_URL`. Для API порт можно поменять через `uvicorn --port`, затем используй его в запросах.

Команда синхронизирует базу с файлами `.md` в `docs/`. По хэшу она пропускает неизменившиеся файлы без пересчёта эмбеддингов. Для изменившегося файла заменяет все фрагменты в одной транзакции, а для удалённого убирает его строки. Запускай `index` после правок в `docs/`. Данные в томе `payments_data` переживают перезапуск контейнера.

Используй одну модель эмбеддингов для индексации и поиска. Для проверки другой модели создай отдельную базу и загрузи в неё документы заново.

Проверить поиск по сохранённым фрагментам можно отдельным вызовом `search_chunks()`.

```bash
uv run --locked python - <<'PY'
from os import environ

from psycopg import connect

from payment_api_assistant.config import load_settings
from payment_api_assistant.database import search_chunks
from payment_api_assistant.embeddings import create_embeddings

embeddings = create_embeddings(load_settings())
question_vector = embeddings.embed_query("Какая комиссия за платёж картой?")

with connect(environ["DATABASE_URL"]) as connection:
    for chunk in search_chunks(connection, question_vector, k=1):
        print(chunk.id, "|", " → ".join(chunk.section_path))
        print(chunk.text.splitlines()[0])
PY
```

В результате получишь `payments.md#1` из раздела «Платежи → Комиссии» со ставкой 2,4%.

## Ответ с источниками

Для генерации ответа загрузи в LM Studio чат-модель, указанную в `CHAT_MODEL` в файле `.env`.

Узел `retrieve` сохраняет найденные фрагменты в `chunks`. Если список пуст, граф переходит в `refuse` и сразу возвращает отказ без вызова чат-модели. Если фрагменты есть, граф переходит в `generate`. Этот узел формирует ответ с источниками или возвращает отказ, когда во фрагментах нет нужных сведений. `graph.invoke()` возвращает словарь с полями `question`, `chunks` и `answer`.

```bash
uv run python - <<'PY'
from pathlib import Path

from payment_api_assistant.chunking import chunk_markdown
from payment_api_assistant.config import load_settings
from payment_api_assistant.embeddings import build_vector_store, create_embeddings
from payment_api_assistant.generation import create_chat_model
from payment_api_assistant.graph import build_graph

settings = load_settings()
chunks = chunk_markdown(Path("docs/payments.md"))
store = build_vector_store(chunks, create_embeddings(settings))
model = create_chat_model(settings)
graph = build_graph(store=store, model=model, k=1)

for question in ("Какая комиссия за платёж картой?", "Поддерживаете ли вы криптовалюту?"):
    state = graph.invoke({"question": question})
    print(question)
    print(state["answer"].model_dump_json(indent=2))
PY
```

На вопрос о комиссии пример вернёт ставку 2,4% и источник `payments.md#1` из раздела «Платежи → Комиссии». На вопрос о криптовалюте вернётся отказ с `has_answer: false` и `sources: []`.

## Проверочные вопросы

Запусти обе модели в LM Studio, подними PostgreSQL и загрузи документы командой `index`, если база ещё пуста или документы изменились. Затем прогони 13 вопросов из `eval/questions.yaml`.

```bash
uv run --locked payment-api-assistant eval
```

Команда запускает тот же граф, что и `/ask`, напрямую из терминала. Отчёт отдельно считает попадания нужного раздела в первые три фрагмента, ответы с ожидаемыми фразами и источником, а также правильные отказы. `—` означает, что проверка к вопросу не применяется. При промахе команда печатает найденные фрагменты и полученный ответ, затем завершает весь отчёт с кодом `1`.

На финальном запуске с чистого клона и моделями из `.env.example` получилось `12/13`. Для расплывчатого вопроса «сколько у меня ещё есть времени, чтобы всё откатить?» поиск нашёл раздел о сроках возврата, но модель вернула отказ. Поэтому команда успешно строит отчёт и при этом возвращает код `1`.

## Автоматические тесты

```bash
uv run --locked pytest -q
```

Эти тесты работают без LM Studio и PostgreSQL. Они проверяют нарезку Markdown, переходы графа, HTTP API и подсчёт метрик `eval`. На финальном запуске прошли все 17 тестов.

## Повторный поиск с уточнённым вопросом

`ENABLE_QUERY_REWRITE=true` включает повторный поиск в `/ask` и `eval`. Если даже ближайший фрагмент дальше учебного порога `0,45`, граф просит чат-модель уточнить поисковый запрос. `MAX_REWRITE_ATTEMPTS` ограничивает число повторов, по умолчанию `1`. При включении режима для `/ask` перезапусти API, чтобы он прочитал настройки.

```bash
ENABLE_QUERY_REWRITE=false uv run --locked payment-api-assistant eval
ENABLE_QUERY_REWRITE=true MAX_REWRITE_ATTEMPTS=1 uv run --locked payment-api-assistant eval
```

На одном локальном прогоне каждого режима с моделями из `.env.example` получились такие результаты.

| Режим | Поиск (топ-3) | Ответы | Отказы | Пройдено | Среднее время |
| --- | ---: | ---: | ---: | ---: | ---: |
| Повтор выключен | 10/10 | 9/10 | 3/3 | 12/13 | 1,77 с |
| Повтор включён, до 1 попытки | 10/10 | 9/10 | 3/3 | 12/13 | 1,90 с |

По умолчанию повтор выключен. На этом наборе он увеличил время прогона без прироста качества. Оба режима нашли раздел о сроках возврата для вопроса «сколько у меня ещё есть времени, чтобы всё откатить?», и в обоих чат-модель в итоге вернула отказ.

## Сборка индекса

```bash
uv run python - <<'PY'
from pathlib import Path

from payment_api_assistant.chunking import chunk_markdown
from payment_api_assistant.config import load_settings
from payment_api_assistant.embeddings import build_vector_store, create_embeddings

chunks = chunk_markdown(Path("docs/payments.md"))
store = build_vector_store(chunks, create_embeddings(load_settings()))
print(f"Записей в индексе: {len(store.store)}")
PY
```

Для `payments.md` команда выведет `Записей в индексе: 2`.
