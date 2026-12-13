from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from payment_api_assistant.chunking import Chunk
from payment_api_assistant.evaluation import run_evaluation
from payment_api_assistant.generation import make_refusal
from payment_api_assistant.schemas import AnswerWithSources, Source


def test_evaluation_separates_search_answers_and_refusals(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    questions = tmp_path / "questions.yaml"
    questions.write_text(
        """
- question: Какая комиссия за платёж картой?
  expected_source: {document: payments.md, section_path: [Комиссии]}
  keywords: ["2,4%"]
  expect_refusal: false
- question: Сколько дней есть на возврат?
  expected_source: {document: refunds.md, section_path: [Сроки]}
  keywords: ["180"]
  expect_refusal: false
- question: Поддерживается ли криптовалюта?
  expected_source: null
  keywords: []
  expect_refusal: true
""",
        encoding="utf-8",
    )
    commission = Chunk("payments.md#1", "Комиссия 2,4%.", "payments.md", ("Комиссии",))
    limits = Chunk("payments.md#2", "Максимум 500 000 ₽.", "payments.md", ("Лимиты",))
    source = Source(id=commission.id, document=commission.document, section_path=commission.section_path)
    wrong_rate = AnswerWithSources(answer="Комиссия 3,1%.", has_answer=True, sources=[source])
    graph = Mock()
    graph.invoke.side_effect = [
        {"chunks": [limits, commission], "answer": wrong_rate},
        {"chunks": [limits], "answer": make_refusal()},
        {"chunks": [limits], "answer": make_refusal()},
    ]

    with patch("payment_api_assistant.evaluation.build_request_graph", return_value=graph) as build:
        assert run_evaluation(questions) is False

    report = capsys.readouterr().out
    assert "поиск (топ-3): да | ответ: нет | отказ: —" in report
    assert "поиск (топ-3): — | ответ: — | отказ: да" in report
    assert report.splitlines()[-4:] == ["Поиск (топ-3): 1/2", "Ответы: 0/2", "Отказы: 1/1", "Пройдено: 1/3"]
    build.assert_called_once_with()
    assert graph.invoke.call_count == 3
