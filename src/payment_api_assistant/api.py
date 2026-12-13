from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from logging import getLogger

from fastapi import FastAPI, HTTPException
from openai import APIConnectionError, APITimeoutError
from psycopg import OperationalError
from psycopg.errors import UndefinedTable

from payment_api_assistant.graph import build_request_graph
from payment_api_assistant.schemas import AnswerWithSources, AskRequest


logger = getLogger("uvicorn.error")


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
    except APITimeoutError as exc:
        logger.warning("ask model timeout")
        raise HTTPException(status_code=503, detail="Модель не ответила вовремя.") from exc
    except APIConnectionError as exc:
        raise HTTPException(status_code=503, detail="LM Studio недоступен.") from exc
    except UndefinedTable as exc:
        raise HTTPException(status_code=503, detail="Индекс не создан. Запусти команду index.") from exc
    except OperationalError as exc:
        raise HTTPException(status_code=503, detail="PostgreSQL недоступен.") from exc

    timings = [
        f"{name}={state[name]:.1f}"
        for name in ("search_ms", "rewrite_ms", "generation_ms")
        if name in state
    ]
    if timings:
        logger.info("ask timing %s", " ".join(timings))
    return state["answer"]
