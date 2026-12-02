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
    store: VectorStore,
    k: int,
) -> dict[str, list[Chunk]]:
    """Находит фрагменты по вопросу из состояния.

    Args:
        state: Текущее состояние запроса.
        store: Готовый векторный индекс.
        k: Максимальное число найденных фрагментов.

    Returns:
        Обновление поля chunks.
    """

    return {"chunks": retrieve(state["question"], k=k, store=store)}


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
    """Собирает линейный граф поиска и генерации.

    Args:
        store: Готовый векторный индекс.
        model: Клиент чат-модели.
        k: Максимальное число найденных фрагментов.

    Returns:
        Скомпилированный граф.
    """

    builder = StateGraph(RequestState)
    builder.add_node("retrieve", partial(retrieve_node, store=store, k=k))
    builder.add_node("generate", partial(generate_node, model=model))
    builder.add_node("refuse", refuse_node)

    builder.add_edge(START, "retrieve")
    builder.add_conditional_edges("retrieve", route_after_retrieve)
    builder.add_edge("generate", END)
    builder.add_edge("refuse", END)
    return builder.compile()
