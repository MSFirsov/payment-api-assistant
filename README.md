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

Запусти LM Studio с моделями эмбеддингов и чата, указанными в `.env`. Затем из корня проекта запусти API. При старте сервер построит индекс по Markdown-файлам из `docs/` и сохранит граф для следующих запросов.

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
- При сбое подключения к LM Studio → `503`. Если связи не было при запуске API, `/health` продолжит отвечать. После запуска LM Studio перезапусти API, чтобы собрать индекс.

Запросы также можно отправить через [интерактивную документацию](http://127.0.0.1:8000/docs).

## Поиск по документации

Запусти локальный сервер LM Studio и загрузи модель эмбеддингов, указанную в `EMBEDDING_MODEL` в файле `.env`.

```bash
uv run payment-api-assistant search "Какая комиссия за платёж картой?" --k 1
```

Команда выведет один фрагмент из раздела «Платежи → Комиссии» файла `payments.md`.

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

Запусти обе модели в LM Studio и прогони восемь вопросов из `eval/questions.yaml`.

```bash
uv run payment-api-assistant eval
```

Команда строит один индекс по всем Markdown-файлам из `docs/`. По каждому вопросу отчёт показывает совпадение источника, ключевых фраз и признака отказа. Для ожидаемого отказа в проверке текста стоит `—`. Итог успешного прогона — `Пройдено: 8/8`. Если есть промах, команда выводит полученный ответ и завершается с кодом `1`.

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
