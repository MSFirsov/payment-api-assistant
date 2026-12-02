import pytest
from unittest.mock import Mock, patch

from payment_api_assistant.chunking import Chunk
from payment_api_assistant.graph import build_graph
from payment_api_assistant.schemas import AnswerWithSources, Source


def test_empty_search_skips_generate() -> None:
    """Проверяет отказ без генерации при пустом поиске."""

    with (
        patch("payment_api_assistant.graph.retrieve", return_value=[]),
        patch("payment_api_assistant.graph.generate_answer_with_sources") as generate,
    ):
        graph = build_graph(store=Mock(), model=Mock())
        state = graph.invoke({"question": "Вопрос для пустого индекса"})

    generate.assert_not_called()
    assert state["chunks"] == []
    assert state["answer"].has_answer is False
    assert state["answer"].sources == []


def test_found_chunk_reaches_generate() -> None:
    """Проверяет передачу найденного фрагмента в генерацию."""

    chunk = Chunk(
        id="payments.md#1",
        text="Комиссия за платёж картой составляет 2,4%.",
        document="payments.md",
        section_path=("Платежи", "Комиссии"),
    )
    expected = AnswerWithSources(
        answer="Комиссия 2,4%.",
        has_answer=True,
        sources=[Source(id=chunk.id, document=chunk.document, section_path=chunk.section_path)],
    )
    question = "Какая комиссия за платёж картой?"
    model = Mock()

    with (
        patch("payment_api_assistant.graph.retrieve", return_value=[chunk]),
        patch(
            "payment_api_assistant.graph.generate_answer_with_sources",
            return_value=expected,
        ) as generate,
    ):
        graph = build_graph(store=Mock(), model=model)
        state = graph.invoke({"question": question})

    generate.assert_called_once_with(question, [chunk], model=model)
    assert state["answer"] == expected
