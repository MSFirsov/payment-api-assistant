from unittest.mock import Mock, call, patch

import pytest

from payment_api_assistant.chunking import Chunk
from payment_api_assistant.graph import build_graph, build_graph_with_search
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


def test_rewrite_disabled_keeps_single_search() -> None:
    find_chunks = Mock(return_value=[])
    model = Mock()
    with patch("payment_api_assistant.graph.rewrite_search_query") as rewrite:
        graph = build_graph_with_search(find_chunks=find_chunks, model=model)
        state = graph.invoke({"question": "Какие условия?"})

    find_chunks.assert_called_once_with("Какие условия?")
    rewrite.assert_not_called()
    assert state["answer"].has_answer is False


def test_rewrite_stops_at_attempt_limit() -> None:
    find_chunks = Mock(return_value=[])
    model = Mock()
    question = "Сколько у меня ещё есть времени?"
    with patch(
        "payment_api_assistant.graph.rewrite_search_query",
        side_effect=["Срок возврата", "Срок оформления возврата платежа"],
    ) as rewrite:
        graph = build_graph_with_search(find_chunks=find_chunks, model=model, max_rewrite_attempts=2)
        state = graph.invoke({"question": question})

    assert find_chunks.call_args_list == [call(question), call("Срок возврата"), call("Срок оформления возврата платежа")]
    assert rewrite.call_args_list == [call(question, question, model=model), call(question, "Срок возврата", model=model)]
    assert state["rewrite_attempts"] == 2
    assert state["answer"].has_answer is False


def test_rewrite_changes_search_query_and_keeps_original_question_for_answer() -> None:
    question = "Сколько у меня ещё есть времени, чтобы всё откатить?"
    chunk = Chunk("refunds.md#1", "Возврат можно оформить в течение 180 дней.", "refunds.md", ("Возвраты", "Сроки"))
    find_chunks = Mock(side_effect=[[], [chunk]])
    model = Mock()
    with (
        patch("payment_api_assistant.graph.rewrite_search_query", return_value="Срок возврата") as rewrite,
        patch("payment_api_assistant.graph.generate_answer_with_sources") as generate,
        patch("payment_api_assistant.graph.perf_counter", side_effect=[0, 0.01, 0.01, 0.03, 0.03, 0.07, 0.07, 0.17]),
    ):
        generate.return_value = AnswerWithSources(answer="180 дней.", has_answer=True, sources=[])
        graph = build_graph_with_search(find_chunks=find_chunks, model=model, max_rewrite_attempts=2)
        state = graph.invoke({"question": question})

    assert find_chunks.call_args_list == [call(question), call("Срок возврата")]
    rewrite.assert_called_once_with(question, question, model=model)
    generate.assert_called_once_with(question, [chunk], model=model)
    assert state["question"] == question
    assert state["rewrite_attempts"] == 1
    assert state["answer"].has_answer is True
    assert state["search_ms"] == pytest.approx(50)
    assert state["rewrite_ms"] == pytest.approx(20)
    assert state["generation_ms"] == pytest.approx(100)
