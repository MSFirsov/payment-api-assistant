from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import VectorStore
from psycopg import connect

from payment_api_assistant.chunking import Chunk
from payment_api_assistant.database import search_chunks


def retrieve(question: str, k: int = 4, *, store: VectorStore) -> list[Chunk]:
    """Находит фрагменты документации, подходящие под вопрос.

    Args:
        question: Вопрос пользователя.
        k: Максимальное число фрагментов в результате.
        store: Готовый векторный индекс с текстами и их источниками.

    Returns:
        Фрагменты по убыванию сходства с вопросом.

    Raises:
        ValueError: Вопрос пуст, k меньше единицы или у результата отсутствует ID.
    """
    question = question.strip()
    if not question:
        raise ValueError("Введите вопрос.")
    if k < 1:
        raise ValueError("k должно быть положительным.")

    documents = store.similarity_search(question, k=k)
    chunks: list[Chunk] = []
    for document in documents:
        if not document.id:
            raise ValueError("У найденного фрагмента отсутствует ID.")
        chunks.append(
            Chunk(
                id=document.id,
                text=document.page_content,
                document=document.metadata["document"],
                section_path=tuple(document.metadata["section_path"]),
            )
        )
    return chunks


def retrieve_from_postgres(
    question: str,
    *,
    database_url: str,
    embeddings: Embeddings,
    k: int = 3,
    max_distance: float | None = None,
) -> list[Chunk]:
    """Ищет фрагменты в PostgreSQL по эмбеддингу вопроса.

    Args:
        question: Вопрос пользователя.
        database_url: Адрес готового индекса в PostgreSQL.
        embeddings: Клиент модели, которой индексировали документы.
        k: Максимальное число фрагментов.
        max_distance: Порог расстояния до ближайшего фрагмента.

    Returns:
        Фрагменты в порядке увеличения расстояния до вопроса.
    """
    query_vector = embeddings.embed_query(question)
    with connect(database_url, connect_timeout=5) as connection:
        return search_chunks(connection, query_vector, k=k, max_distance=max_distance)
