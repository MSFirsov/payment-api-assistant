from os import environ
from unittest.mock import Mock, patch

import pytest
from fastapi.testclient import TestClient
from httpx import Request
from openai import APIConnectionError, APITimeoutError
from psycopg import OperationalError
from psycopg.errors import UndefinedTable

from payment_api_assistant.api import app
from payment_api_assistant.chunking import Chunk
from payment_api_assistant.generation import make_refusal
from payment_api_assistant.schemas import AnswerWithSources, Source


def test_ask_reuses_graph() -> None:
    """Проверяет один запуск сборки графа на два HTTP-запроса."""

    question = "Какая комиссия за платеж картой?"
    graph = Mock()
    graph.invoke.return_value = {"answer": make_refusal()}

    with(
        patch("payment_api_assistant.api.build_request_graph", return_value=graph) as build,
        TestClient(app) as client,
    ):
        first = client.post("/ask", json={"question": question})
        second = client.post("/ask", json={"question": question})

    assert first.status_code == second.status_code == 200
    build.assert_called_once_with()
    assert graph.invoke.call_count == 2
    graph.invoke.assert_called_with({"question": question})


def test_ask_rejects_blank_question() -> None:
    """Проверяет ответ 422 до вызова графа."""

    graph = Mock()
    with(
        patch("payment_api_assistant.api.build_request_graph", return_value=graph) as build,
        TestClient(app) as client,
    ):
        for question in ("", "   "):
            response = client.post("/ask", json={"question": question})
            assert response.status_code == 422

    graph.invoke.assert_not_called()


def test_ask_returns_503_if_startup_cannot_connect() -> None:
    """Проверяет живой сервер и ответ 503 при несобранном графе."""

    error = APIConnectionError(request=Request("POST", "http://127.0.0.1:1234/v1/embeddings"))
    with (
        patch("payment_api_assistant.api.build_request_graph", side_effect=error),
        TestClient(app) as client,
    ):
        assert client.get("/health").status_code == 200
        response = client.post("/ask", json={"question": "Какая комиссия?"})

    assert response.status_code == 503


def test_ask_returns_503_if_graph_cannot_connect() -> None:
    """Проверяет ответ 503 при потере связи после запуска."""

    graph = Mock()
    graph.invoke.side_effect = APIConnectionError(
        request=Request("POST", "http://127.0.0.1:1234/v1/embeddings"),
    )
    with (
        patch("payment_api_assistant.api.build_request_graph", return_value=graph),
        TestClient(app) as client,
    ):
        response = client.post("/ask", json={"question": "Какая комиссия?"})

    assert response.status_code == 503


def test_ask_returns_503_when_model_times_out() -> None:
    graph = Mock()
    graph.invoke.side_effect = APITimeoutError(request=Request("POST", "http://127.0.0.1:1234/v1/embeddings"))
    with (
        patch("payment_api_assistant.api.build_request_graph", return_value=graph),
        TestClient(app) as client,
    ):
        response = client.post("/ask", json={"question": "Какая комиссия?"})
        assert client.get("/health").status_code == 200

    assert response.status_code == 503
    assert response.json() == {"detail": "Модель не ответила вовремя."}


def test_ask_returns_200_for_refusal() -> None:
    """Проверяет ответ 200, когда граф вернул отказ без источников."""

    graph = Mock()
    graph.invoke.return_value = {"answer": make_refusal()}
    with (
        patch("payment_api_assistant.api.build_request_graph", return_value=graph),
        TestClient(app) as client,
    ):
        response = client.post("/ask", json={"question": "Поддерживаете ли вы криптовалюту?"})

    assert response.status_code == 200
    body = response.json()
    assert body["has_answer"] is False
    assert body["sources"] == []


def test_ask_uses_ready_postgres_index(caplog: pytest.LogCaptureFixture) -> None:
    database_url = "postgresql://localhost/test"
    question = "Какая комиссия за платёж картой?"
    query_vector = [0.1, 0.2]
    chunk = Chunk("payments.md#1", "Комиссия 3,1%.", "payments.md", ("Комиссии",))
    source = Source(id=chunk.id, document=chunk.document, section_path=chunk.section_path)
    answer = AnswerWithSources(answer=chunk.text, has_answer=True, sources=[source])
    embeddings = Mock()
    embeddings.embed_query.return_value = query_vector
    model = Mock()
    caplog.set_level("INFO", logger="uvicorn.error")

    with (
        patch.dict(environ, {"DATABASE_URL": database_url, "ENABLE_QUERY_REWRITE": "false"}),
        patch("payment_api_assistant.graph.load_settings"),
        patch("payment_api_assistant.graph.create_embeddings", return_value=embeddings),
        patch("payment_api_assistant.graph.create_chat_model", return_value=model),
        patch("payment_api_assistant.retrieval.connect") as connect,
        patch("payment_api_assistant.retrieval.search_chunks", return_value=[chunk]) as search,
        patch("payment_api_assistant.graph.generate_answer_with_sources", return_value=answer) as generate,
        TestClient(app) as client,
    ):
        connect.assert_not_called()
        embeddings.embed_query.assert_not_called()
        response = client.post("/ask", json={"question": question})

    assert response.status_code == 200
    assert response.json() == answer.model_dump(mode="json")
    embeddings.embed_documents.assert_not_called()
    embeddings.embed_query.assert_called_once_with(question)
    connect.assert_called_once_with(database_url, connect_timeout=5)
    search.assert_called_once_with(connect.return_value.__enter__.return_value, query_vector, k=3, max_distance=None)
    generate.assert_called_once_with(question, [chunk], model=model)
    assert "ask timing search_ms=" in caplog.text
    assert "generation_ms=" in caplog.text
    assert "rewrite_ms=" not in caplog.text
    assert question not in caplog.text


@pytest.mark.parametrize(
    ("error", "detail"),
    [
        (OperationalError, "PostgreSQL недоступен."),
        (UndefinedTable, "Индекс не создан. Запусти команду index."),
    ],
)
def test_ask_returns_503_if_postgres_index_is_unavailable(error: type[Exception], detail: str) -> None:
    graph = Mock()
    graph.invoke.side_effect = error()
    with (
        patch("payment_api_assistant.api.build_request_graph", return_value=graph),
        TestClient(app) as client,
    ):
        response = client.post("/ask", json={"question": "Какая комиссия?"})
        assert client.get("/health").status_code == 200

    assert response.status_code == 503
    assert response.json() == {"detail": detail}
