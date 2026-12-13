from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from functools import partial
from os import getenv

from fastapi import FastAPI, HTTPException
from langgraph.graph.state import CompiledStateGraph
from openai import APIConnectionError
from psycopg import OperationalError
from psycopg.errors import UndefinedTable

from payment_api_assistant.config import load_settings
from payment_api_assistant.embeddings import create_embeddings
from payment_api_assistant.generation import create_chat_model
from payment_api_assistant.graph import build_graph_with_search
from payment_api_assistant.retrieval import retrieve_from_postgres
from payment_api_assistant.schemas import AnswerWithSources, AskRequest


def build_request_graph() -> CompiledStateGraph:
    """Готовит граф с поиском по уже загруженным фрагментам в PostgreSQL.

    Returns:
        Готовый к запуску граф с функцией поиска и чат-моделью.

    Raises:
        ValueError: Не задан адрес базы или не заполнены настройки модели.
    """

    settings = load_settings()
    database_url = getenv("DATABASE_URL", "").strip()
    if not database_url:
        raise ValueError("Укажи DATABASE_URL в .env.")
    find_chunks = partial(
        retrieve_from_postgres,
        database_url=database_url,
        embeddings=create_embeddings(settings),
    )
    model = create_chat_model(settings)
    return build_graph_with_search(find_chunks=find_chunks, model=model)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Подготавливает граф при запуске и освобождает его при остановке.

    Args:
        app: Приложение FastAPI.

    Yields:
        Управление FastAPI на время обработки запросов.
    """

    try:
        app.state.graph = build_request_graph()
    except APIConnectionError:
        app.state.graph = None

    try:
        yield
    finally:
        app.state.graph = None


app = FastAPI(lifespan=lifespan)


@app.get("/health")
def health() -> dict[str, str]:
    """Сообщает, что HTTP-сервер отвечает.

    Returns:
        Словарь со статусом сервера.
    """

    return {"status": "ok"}


@app.post("/ask")
def ask(request: AskRequest) -> AnswerWithSources:
    """Запускает граф поиска и генерации по вопросу из HTTP-запроса.

    Args:
        request: Запрос с вопросом пользователя.

    Returns:
        Ответ с источниками или отказ.
    """

    graph = app.state.graph
    if graph is None:
        raise HTTPException(status_code=503, detail="LM Studio недоступен.")

    try:
        state = graph.invoke({"question": request.question})
    except APIConnectionError as exc:
        raise HTTPException(status_code=503, detail="LM Studio недоступен.") from exc
    except UndefinedTable as exc:
        raise HTTPException(status_code=503, detail="Индекс не создан. Запусти команду index.") from exc
    except OperationalError as exc:
        raise HTTPException(status_code=503, detail="PostgreSQL недоступен.") from exc

    return state["answer"]
