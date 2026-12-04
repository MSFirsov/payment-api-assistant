from unittest.mock import Mock, patch

from fastapi.testclient import TestClient
from httpx import Request
from openai import APIConnectionError

from payment_api_assistant.api import app
from payment_api_assistant.generation import make_refusal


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
