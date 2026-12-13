# payment-api-assistant

Проект помощника по документации вымышленного платёжного API.

Проект нарезает Markdown-документы из `docs/` по заголовкам и делит длинные разделы по абзацам. Каждый фрагмент хранит текст, имя файла, путь раздела и ID. LM Studio вычисляет эмбеддинги фрагментов, а `InMemoryVectorStore` хранит векторы вместе с текстами и метаданными источников. Поиск по вопросу выводит подходящие фрагменты, их разделы и имена файлов.

По найденным фрагментам чат-модель формулирует ответ. Приложение собирает список источников с именами файлов и путями разделов. При отказе поле `has_answer` равно `false`, а список источников пуст.

## Запуск

Из корня проекта с Python 3.14 и `uv` выполни команды ниже. Первая создаст `.env` из шаблона, если файла ещё нет. Приложение читает настройки из `.env` автоматически.

```bash
test -e .env || cp .env.example .env
uv sync --locked
uv run payment-api-assistant
uv run pytest -q
```

Тесты графа и API работают без LM Studio. Тесты API проверяют, что два запроса используют один граф, а также проверяют валидацию вопроса, сбой подключения и обычный отказ. Отдельный запуск — `uv run pytest -q tests/test_api.py`.

## HTTP API

Запусти LM Studio с моделями эмбеддингов и чата, указанными в `.env`, и [подними PostgreSQL](#хранение-фрагментов-в-postgresql). Если запускаешь базу впервые или изменил документы, выполни `uv run --locked payment-api-assistant index`.

Запусти API из корня проекта. При старте он соберёт граф с поиском в PostgreSQL. На каждый вопрос `/ask` вычислит эмбеддинг вопроса и найдёт ближайшие фрагменты в уже загруженном индексе. При обычном перезапуске API заново индексировать документы не нужно.

```bash
uv run --locked uvicorn payment_api_assistant.api:app --host 127.0.0.1 --port 8000
```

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

Сервер передаст вопрос готовому графу и вернёт JSON с полями `answer`, `has_answer` и `sources`. В этом примере ожидаем ставку `2,4%` и источник `payments.md#1`.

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

Запусти Docker и выполни команду из корня проекта.

```bash
docker compose up -d --wait db
```

Проверь, что в `.env` есть `DATABASE_URL` из `.env.example`. Запусти LM Studio с моделью из `EMBEDDING_MODEL` и загрузи документы.

```bash
uv run --locked payment-api-assistant index
```

Команда синхронизирует базу с файлами `.md` в `docs/`. По хэшу она пропускает неизменившиеся файлы без пересчёта эмбеддингов. Для изменившегося файла заменяет все фрагменты в одной транзакции, а для удалённого убирает его строки. Запускай `index` после правок в `docs/`. Данные в томе `payments_data` переживают перезапуск контейнера.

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
