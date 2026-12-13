from collections.abc import Callable
from functools import partial
from typing import Literal, TypedDict, NotRequired

from langchain_core.vectorstores import VectorStore
from langchain_openai import ChatOpenAI
from langgraph.graph import START, END, StateGraph
from langgraph.graph.state import CompiledStateGraph

from payment_api_assistant.chunking import Chunk
from payment_api_assistant.generation import generate_answer_with_sources, make_refusal
from payment_api_assistant.retrieval import retrieve
from payment_api_assistant.schemas import AnswerWithSources


class RequestState(TypedDict):
    """Общие данные одного запроса к графу.

    Attributes:
        question: Вопрос пользователя.
        chunks: Фрагменты, найденные узлом поиска.
        answer: Ответ с источниками или отказ.
    """

    question: str
    chunks: NotRequired[list[Chunk]]
    answer: NotRequired[AnswerWithSources]


def retrieve_node(
    state: RequestState,
    *,
    find_chunks: Callable[[str], list[Chunk]],
) -> dict[str, list[Chunk]]:
    """Находит фрагменты по вопросу из состояния.

    Args:
        state: Текущее состояние запроса.
        find_chunks: Функция поиска по тексту вопроса.

    Returns:
        Обновление поля chunks.
    """

    return {"chunks": find_chunks(state["question"])}


def generate_node(
    state: RequestState,
    *,
    model: ChatOpenAI,
) -> dict[str, AnswerWithSources]:
    """Получает ответ по вопросу и найденным фрагментам.

    Args:
        state: Состояние после поискового узла.
        model: Клиент чат-модели.

    Returns:
        Обновление поля answer.
    """

    answer = generate_answer_with_sources(state["question"], state["chunks"], model=model)
    return {"answer": answer}


def refuse_node(_state: RequestState) -> dict[str, AnswerWithSources]:
    """Записывает отказ в состояние при пустом поиске.

    Args:
        _state: Текущее состояние запроса.

    Returns:
        Обновление поля answer с отказом.
    """

    return {"answer": make_refusal()}


def route_after_retrieve(state: RequestState) -> Literal["generate", "refuse"]:
    """Выбирает следующий узел по результату поиска.

    Args:
        state: Состояние после поискового узла.

    Returns:
        Имя узла генерации или отказа.
    """

    if state["chunks"]:
        return "generate"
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
) -> CompiledStateGraph:
    """Собирает граф с переданной функцией поиска.

    Args:
        find_chunks: Функция, которая по вопросу возвращает найденные фрагменты.
        model: Клиент чат-модели.

    Returns:
        Скомпилированный граф.
    """
    builder = StateGraph(RequestState)
    builder.add_node("retrieve", partial(retrieve_node, find_chunks=find_chunks))
    builder.add_node("generate", partial(generate_node, model=model))
    builder.add_node("refuse", refuse_node)

    builder.add_edge(START, "retrieve")
    builder.add_conditional_edges("retrieve", route_after_retrieve)
    builder.add_edge("generate", END)
    builder.add_edge("refuse", END)
    return builder.compile()
