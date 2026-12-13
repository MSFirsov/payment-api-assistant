from argparse import ArgumentParser
from os import getenv
from pathlib import Path

from payment_api_assistant.chunking import chunk_markdown
from payment_api_assistant.config import load_settings
from payment_api_assistant.embeddings import build_vector_store, create_embeddings
from payment_api_assistant.evaluation import run_evaluation
from payment_api_assistant.indexing import index_documents
from payment_api_assistant.retrieval import retrieve


def main() -> None:
    """Выводит фрагменты документа и их источники в терминал.

    Raises:
        OSError: Учебный Markdown-файл не удалось прочитать.
    """
    parser = ArgumentParser(description="Поиск по документации платёжного API")
    subparsers = parser.add_subparsers(dest="command")
    search_parser = subparsers.add_parser("search", help="Найти фрагменты по вопросу")
    search_parser.add_argument("question", help="Вопрос к документации")
    search_parser.add_argument("--k", type=int, default=4, help="Максимум фрагментов")
    subparsers.add_parser("eval", help="Проверить ответы на наборе вопросов")
    subparsers.add_parser("index", help="Загрузить документацию в PostgreSQL")
    args = parser.parse_args()

    if args.command == "search":
        if not args.question.strip():
            search_parser.error("Введите вопрос.")
        if args.k < 1:
            search_parser.error("--k должно быть положительным.")

    if args.command == "eval":
        passed = run_evaluation(Path("eval/questions.yaml"), docs_dir=Path("docs"))
        if not passed:
            raise SystemExit(1)
        return

    if args.command == "index":
        settings = load_settings()
        database_url = getenv("DATABASE_URL")
        if not database_url:
            parser.error("Укажи DATABASE_URL в .env.")
        index_documents(Path("docs/"), database_url=database_url, embeddings=create_embeddings(settings))
        return

    chunks = chunk_markdown(Path("docs/payments.md"))

    if args.command == "search":
        store = build_vector_store(chunks, create_embeddings(load_settings()))
        chunks = retrieve(args.question, k=args.k, store=store)
        if not chunks:
            print("Фрагменты не найдены.")
            return

    for chunk in chunks:
        section = " -> ".join(chunk.section_path)
        print(f"Раздел: {section}")
        print(f"Файл: {chunk.document}")
        print(chunk.text)
        print()
