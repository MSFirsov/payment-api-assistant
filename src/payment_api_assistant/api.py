from pathlib import Path

from fastapi import FastAPI

from payment_api_assistant.chunking import chunk_markdown
from payment_api_assistant.config import load_settings
from payment_api_assistant.embeddings import build_vector_store, create_embeddings
from payment_api_assistant.generation import create_chat_model
from payment_api_assistant.graph import build_graph
from payment_api_assistant.schemas import AnswerWithSources, AskRequest


app = FastAPI()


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

    settings = load_settings()
    chunks = []
    for path in sorted(Path("docs").glob("*.md")):
        chunks.extend(chunk_markdown(path))

    store = build_vector_store(chunks, create_embeddings(settings))
    model = create_chat_model(settings)
    graph = build_graph(store=store, model=model)

    state = graph.invoke({"question": request.question})
    return state["answer"]
