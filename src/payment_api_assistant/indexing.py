from hashlib import sha256
from pathlib import Path

from langchain_core.embeddings import Embeddings
from psycopg import connect

from payment_api_assistant.chunking import chunk_markdown
from payment_api_assistant.database import (
    create_chunks_table,
    delete_document_chunks,
    read_document_hashes,
    save_chunk,
)


def index_documents(docs_dir: Path, *, database_url: str, embeddings: Embeddings) -> None:
    """Синхронизирует фрагменты в PostgreSQL с Markdown-файлами.

    Args:
        docs_dir: Папка с документами, которые нужно загрузить.
        database_url: Строка подключения к PostgreSQL.
        embeddings: Клиент, который вычисляет векторы для фрагментов.
    """
    paths = sorted(path for path in docs_dir.iterdir() if path.suffix == ".md" and path.is_file())
    with connect(database_url, autocommit=True) as connection:
        indexed_hashes = read_document_hashes(connection)
        for path in paths:
            file_hash = sha256(path.read_bytes()).hexdigest()
            if indexed_hashes.get(path.name) == file_hash:
                print(f"Пропущен {path.name}")
                continue

            chunks = chunk_markdown(path)
            vectors = []
            if chunks:
                vectors = embeddings.embed_documents([chunk.text for chunk in chunks])

            with connection.transaction():
                if vectors:
                    create_chunks_table(connection, dimensions=len(vectors[0]))
                if path.name in indexed_hashes:
                    delete_document_chunks(connection, path.name)
                for chunk, vector in zip(chunks, vectors, strict=True):
                    save_chunk(connection, chunk, vector, file_hash)

            print(f"Обработан {path.name} ({len(chunks)} фрагм.)")

        current_names = {path.name for path in paths}
        for document in sorted(indexed_hashes.keys() - current_names):
            delete_document_chunks(connection, document)
            print(f"Удалён {document}")
