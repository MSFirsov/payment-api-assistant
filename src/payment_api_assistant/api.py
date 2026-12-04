from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from langgraph.graph.state import CompiledStateGraph
from openai import APIConnectionError

from payment_api_assistant.chunking import chunk_markdown
from payment_api_assistant.config import load_settings
from payment_api_assistant.embeddings import build_vector_store, create_embeddings
from payment_api_assistant.generation import create_chat_model
from payment_api_assistant.graph import build_graph
from payment_api_assistant.schemas import AnswerWithSources, AskRequest


def build_request_graph() -> CompiledStateGraph:
    """Готовит индекс и граф для HTTP-запросов.

    Returns:
        Готовый к запуску граф с индексом и моделью.
    """

    settings = load_settings()
    chunks = []
    for path in sorted(Path("docs").glob("*.md")):
        chunks.extend(chunk_markdown(path))

    store = build_vector_store(chunks, create_embeddings(settings))
    model = create_chat_model(settings)
    return build_graph(store=store, model=model)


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

    return state["answer"]
