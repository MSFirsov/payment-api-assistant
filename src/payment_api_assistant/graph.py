from collections.abc import Callable
from functools import partial
from os import getenv
from time import perf_counter
from typing import Literal, TypedDict, NotRequired

from langchain_core.vectorstores import VectorStore
from langchain_openai import ChatOpenAI
from langgraph.graph import START, END, StateGraph
from langgraph.graph.state import CompiledStateGraph

from payment_api_assistant.chunking import Chunk
from payment_api_assistant.config import load_settings
from payment_api_assistant.embeddings import create_embeddings
from payment_api_assistant.generation import (
    create_chat_model,
    generate_answer_with_sources,
    make_refusal,
    rewrite_search_query,
)
from payment_api_assistant.retrieval import retrieve, retrieve_from_postgres
from payment_api_assistant.schemas import AnswerWithSources


REWRITE_MAX_DISTANCE = 0.45


class RequestState(TypedDict):
    """Общие данные одного запроса к графу.

    Attributes:
        question: Вопрос пользователя.
        search_query: Уточнённая формулировка для поиска.
        rewrite_attempts: Сколько раз уже переформулировали вопрос.
        chunks: Фрагменты, найденные узлом поиска.
        answer: Ответ с источниками или отказ.
        search_ms: Суммарное время всех попыток поиска в миллисекундах.
        rewrite_ms: Суммарное время переформулировок в миллисекундах.
        generation_ms: Время генерации итогового ответа в миллисекундах.
    """

    question: str
    search_query: NotRequired[str]
    rewrite_attempts: NotRequired[int]
    chunks: NotRequired[list[Chunk]]
    answer: NotRequired[AnswerWithSources]
    search_ms: NotRequired[float]
    rewrite_ms: NotRequired[float]
    generation_ms: NotRequired[float]


def retrieve_node(
    state: RequestState,
    *,
    find_chunks: Callable[[str], list[Chunk]],
) -> dict[str, list[Chunk] | float]:
    """Находит фрагменты по вопросу из состояния.

    Args:
        state: Текущее состояние запроса.
        find_chunks: Функция поиска по тексту вопроса.

    Returns:
        Найденные фрагменты и обновлённое время поиска.
    """

    query = state.get("search_query", state["question"])
    started = perf_counter()
    chunks = find_chunks(query)
    elapsed_ms = (perf_counter() - started) * 1000
    return {"chunks": chunks, "search_ms": state.get("search_ms", 0.0) + elapsed_ms}


def rewrite_query_node(state: RequestState, *, model: ChatOpenAI) -> dict[str, str | int | float]:
    """Готовит запрос для следующего поиска и увеличивает счётчик попыток."""
    question = state["question"]
    started = perf_counter()
    query = rewrite_search_query(question, state.get("search_query", question), model=model)
    elapsed_ms = (perf_counter() - started) * 1000
    return {
        "search_query": query,
        "rewrite_attempts": state.get("rewrite_attempts", 0) + 1,
        "rewrite_ms": state.get("rewrite_ms", 0.0) + elapsed_ms,
    }


def generate_node(
    state: RequestState,
    *,
    model: ChatOpenAI,
) -> dict[str, AnswerWithSources | float]:
    """Получает ответ по вопросу и найденным фрагментам.

    Args:
        state: Состояние после поискового узла.
        model: Клиент чат-модели.

    Returns:
        Ответ и время генерации.
    """

    started = perf_counter()
    answer = generate_answer_with_sources(state["question"], state["chunks"], model=model)
    return {"answer": answer, "generation_ms": (perf_counter() - started) * 1000}


def refuse_node(_state: RequestState) -> dict[str, AnswerWithSources]:
    """Записывает отказ в состояние при пустом поиске.

    Args:
        _state: Текущее состояние запроса.

    Returns:
        Обновление поля answer с отказом.
    """

    return {"answer": make_refusal()}


def route_after_retrieve(
    state: RequestState,
    *,
    max_rewrite_attempts: int = 0,
) -> Literal["generate", "rewrite_query", "refuse"]:
    """Выбирает следующий узел по результату поиска.

    Args:
        state: Состояние после поискового узла.
        max_rewrite_attempts: Сколько раз можно уточнить запрос.

    Returns:
        Имя узла генерации, переформулировки или отказа.
    """

    if state["chunks"]:
        return "generate"
    if state.get("rewrite_attempts", 0) < max_rewrite_attempts:
        return "rewrite_query"
    return "refuse"


def build_graph(
    *,
    store: VectorStore,
    model: ChatOpenAI,
    k: int = 3,
) -> CompiledStateGraph:
    """Собирает граф поиска и генерации для индекса в памяти.

    Args:
        store: Готовый векторный индекс.
        model: Клиент чат-модели.
        k: Максимальное число найденных фрагментов.

    Returns:
        Скомпилированный граф.
    """

    return build_graph_with_search(find_chunks=partial(retrieve, k=k, store=store), model=model)


def build_graph_with_search(
    *,
    find_chunks: Callable[[str], list[Chunk]],
    model: ChatOpenAI,
    max_rewrite_attempts: int = 0,
) -> CompiledStateGraph:
    """Собирает граф с переданной функцией поиска.

    Args:
        find_chunks: Функция, которая по вопросу возвращает найденные фрагменты.
        model: Клиент чат-модели.
        max_rewrite_attempts: Число повторных поисков, от 0 до 10.

    Returns:
        Скомпилированный граф.
    """
    if not 0 <= max_rewrite_attempts <= 10:
        raise ValueError("MAX_REWRITE_ATTEMPTS должно быть целым числом от 0 до 10.")
    builder = StateGraph(RequestState)
    builder.add_node("retrieve", partial(retrieve_node, find_chunks=find_chunks))
    builder.add_node("generate", partial(generate_node, model=model))
    builder.add_node("refuse", refuse_node)
    routes = {"generate": "generate", "refuse": "refuse"}
    if max_rewrite_attempts:
        builder.add_node("rewrite_query", partial(rewrite_query_node, model=model))
        builder.add_edge("rewrite_query", "retrieve")
        routes["rewrite_query"] = "rewrite_query"

    builder.add_edge(START, "retrieve")
    route = partial(route_after_retrieve, max_rewrite_attempts=max_rewrite_attempts)
    builder.add_conditional_edges("retrieve", route, routes)
    builder.add_edge("generate", END)
    builder.add_edge("refuse", END)
    return builder.compile()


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
    rewrite_flag = getenv("ENABLE_QUERY_REWRITE", "false").strip().casefold()
    if rewrite_flag not in {"true", "false", "1", "0"}:
        raise ValueError("ENABLE_QUERY_REWRITE должно быть true или false.")
    rewrite_enabled = rewrite_flag in {"true", "1"}
    max_rewrite_attempts = 0
    if rewrite_enabled:
        try:
            max_rewrite_attempts = int(getenv("MAX_REWRITE_ATTEMPTS", "1"))
        except ValueError as exc:
            raise ValueError("MAX_REWRITE_ATTEMPTS должно быть целым числом от 0 до 10.") from exc
    find_chunks = partial(
        retrieve_from_postgres,
        database_url=database_url,
        embeddings=create_embeddings(settings),
        max_distance=REWRITE_MAX_DISTANCE if rewrite_enabled else None,
    )
    model = create_chat_model(settings)
    return build_graph_with_search(find_chunks=find_chunks, model=model, max_rewrite_attempts=max_rewrite_attempts)
