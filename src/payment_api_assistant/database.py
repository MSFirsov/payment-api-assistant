from json import dumps

from psycopg import Connection, sql

from payment_api_assistant.chunking import Chunk


def create_chunks_table(connection: Connection, dimensions: int) -> None:
    """Включает pgvector и создаёт таблицу фрагментов.

    Args:
        connection: Открытое подключение к PostgreSQL.
        dimensions: Число компонентов в эмбеддинге.
    """

    connection.execute("CREATE EXTENSION IF NOT EXISTS vector")
    connection.execute(
        sql.SQL(
            """
            CREATE TABLE IF NOT EXISTS chunks (
                id text PRIMARY KEY,
                document text NOT NULL,
                section_path text[] NOT NULL,
                text text NOT NULL,
                embedding vector({dimensions}) NOT NULL,
                file_hash text NOT NULL
            )
            """
        ).format(dimensions=sql.Literal(dimensions))
    )


def save_chunk(
    connection: Connection,
    chunk: Chunk,
    embedding: list[float],
    file_hash: str,
) -> None:
    """Сохраняет новый фрагмент и его эмбеддинг.

    Args:
        connection: Открытое подключение к PostgreSQL.
        chunk: Фрагмент с данными его источника.
        embedding: Вектор текста фрагмента.
        file_hash: Хэш исходного Markdown-файла.
    """

    connection.execute(
        """
        INSERT INTO chunks (id, document, section_path, text, embedding, file_hash)
        VALUES (%s, %s, %s, %s, %s::vector, %s)
        ON CONFLICT (id) DO NOTHING
        """,
        (
            chunk.id,
            chunk.document,
            list(chunk.section_path),
            chunk.text,
            dumps(embedding),
            file_hash,
        ),
    )


def search_chunks(
    connection: Connection,
    query_embedding: list[float],
    *,
    k: int = 3,
) -> list[Chunk]:
    """Возвращает ближайшие к вектору вопроса фрагменты.

    Args:
        connection: Открытое подключение к PostgreSQL.
        query_embedding: Вектор вопроса.
        k: Максимальное число фрагментов.

    Returns:
        Фрагменты в порядке увеличения расстояния.
    """

    rows = connection.execute(
        """
        SELECT id, text, document, section_path
        FROM chunks
        ORDER BY embedding <=> %s::vector, id
        LIMIT %s
        """,
        (dumps(query_embedding), k),
    ).fetchall()
    return [
        Chunk(id=chunk_id, text=text, document=document, section_path=tuple(section_path))
        for chunk_id, text, document, section_path in rows
    ]


def read_document_hashes(connection: Connection) -> dict[str, str]:
    """Читает хэши документов, фрагменты которых сохранены в базе.

    Args:
        connection: Открытое подключение к PostgreSQL.

    Returns:
        Словарь, где ключ — имя файла, а значение — хэш его сохранённой версии.
    """
    table = connection.execute("SELECT to_regclass('chunks') IS NOT NULL").fetchone()
    if table is None or not table[0]:
        return {}
    rows = connection.execute("SELECT DISTINCT document, file_hash FROM chunks").fetchall()
    return dict(rows)


def delete_document_chunks(connection: Connection, document: str) -> None:
    """Удаляет все фрагменты указанного документа.

    Args:
        connection: Открытое подключение к PostgreSQL.
        document: Имя исходного Markdown-файла.
    """
    connection.execute("DELETE FROM chunks WHERE document = %s", (document,))
