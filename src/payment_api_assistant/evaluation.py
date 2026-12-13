import re
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import yaml
from pydantic import BaseModel, TypeAdapter

from payment_api_assistant.chunking import Chunk
from payment_api_assistant.graph import build_request_graph
from payment_api_assistant.schemas import AnswerWithSources


class ExpectedSource(BaseModel):
    """Ожидаемый раздел документации.

    Attributes:
        document: Имя файла.
        section_path: Путь от верхнего заголовка до раздела.
    """

    document: str
    section_path: tuple[str, ...]


class EvaluationCase(BaseModel):
    """Вопрос и условия, по которым проверяется результат.

    Attributes:
        question: Вопрос к документации.
        expected_source: Ожидаемый источник или None для отказа.
        keywords: Фразы, которые должны присутствовать в ответе.
        expect_refusal: Ожидается ли отказ.
    """

    question: str
    expected_source: ExpectedSource | None
    keywords: list[str]
    expect_refusal: bool


@dataclass(frozen=True)
class CaseChecks:
    """Результаты трёх проверок по одному вопросу.

    Attributes:
        retrieval_ok: Есть ли нужный раздел среди найденных фрагментов.
        answer_ok: Есть ли в ответе нужные фразы и источник.
        refusal_ok: Вернуло ли приложение отказ без источников.

    Значение None означает, что проверка не применяется к вопросу.
    """

    retrieval_ok: bool | None
    answer_ok: bool | None
    refusal_ok: bool | None


def load_cases(path: Path) -> list[EvaluationCase]:
    """Читает и проверяет список вопросов из YAML.

    Args:
        path: Путь к набору проверочных вопросов.

    Returns:
        Проверочные вопросы в порядке записи.

    Raises:
        OSError: Файл не удалось прочитать.
        ValueError: Данные не соответствуют схеме или список пуст.
    """

    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    cases = TypeAdapter(list[EvaluationCase]).validate_python(data)
    if not cases:
        raise ValueError("Набор проверочных вопросов пуст.")
    return cases


def normalize_text(text: str) -> str:
    """Приводит текст к виду для сравнения ключевых фраз.

    Args:
        text: Ответ модели или ожидаемая фраза.

    Returns:
        Строка с единым регистром, пробелами и записью чисел.
    """

    text = " ".join(text.casefold().replace("ё", "е").split())
    text = re.sub(r"(?<=\d) (?=\d{3}\b)", "", text)
    return re.sub(r"(?<=\d)\.(?=\d)", ",", text)


def check_case(case: EvaluationCase, result: AnswerWithSources, *, found: list[Chunk]) -> CaseChecks:
    """Проверяет поиск и итоговый ответ по одному вопросу.

    Args:
        case: Проверочный вопрос с ожидаемым результатом.
        result: Ответ с источниками или отказ.
        found: Фрагменты, которые поисковый узел передал дальше.

    Returns:
        Отдельные результаты проверки источника, текста и отказа.
    """

    if case.expect_refusal:
        return CaseChecks(
            retrieval_ok=None,
            answer_ok=None,
            refusal_ok=not result.has_answer and not result.sources,
        )

    expected = case.expected_source
    retrieval_ok = expected is not None and any(
        chunk.document == expected.document and chunk.section_path == expected.section_path
        for chunk in found
    )
    source_ok = expected is not None and any(
        source.document == expected.document and source.section_path == expected.section_path
        for source in result.sources
    )
    text = normalize_text(result.answer)
    answer_ok = result.has_answer and source_ok and all(
        re.search(rf"(?<!\d){re.escape(normalize_text(keyword))}(?!\d)", text) is not None
        for keyword in case.keywords
    )
    return CaseChecks(retrieval_ok=retrieval_ok, answer_ok=answer_ok, refusal_ok=None)


def run_evaluation(questions_path: Path) -> bool:
    """Прогоняет набор вопросов через граф HTTP API и печатает отчёт.

    Args:
        questions_path: Путь к YAML-файлу с вопросами.

    Returns:
        True, если каждый вопрос прошёл все применимые проверки.
    """

    cases = load_cases(questions_path)
    graph = build_request_graph()
    labels = {True: "да", False: "нет", None: "—"}
    results: list[CaseChecks] = []
    passed = 0
    total_seconds = 0.0

    for case in cases:
        started = perf_counter()
        state = graph.invoke({"question": case.question})
        elapsed = perf_counter() - started
        total_seconds += elapsed
        found, result = state["chunks"], state["answer"]
        checks = check_case(case, result, found=found)
        results.append(checks)
        print(case.question)
        print(
            f"  поиск (топ-3): {labels[checks.retrieval_ok]} | "
            f"ответ: {labels[checks.answer_ok]} | "
            f"отказ: {labels[checks.refusal_ok]}"
        )
        attempts = state.get("rewrite_attempts", 0)
        print(f"  Время: {elapsed:.2f} с | переформулировок: {attempts}")
        if attempts:
            print(f"  Последний запрос к поиску: {state['search_query']}")
        if False in (checks.retrieval_ok, checks.answer_ok, checks.refusal_ok):
            print(f"  Найдено: {', '.join(chunk.id for chunk in found) or '—'}")
            print(f"  Получено: {result.model_dump_json()}")
        else:
            passed += 1

    print(f"Среднее время на вопрос: {total_seconds / len(cases):.2f} с")
    for label, scores in (
        ("Поиск (топ-3)", [check.retrieval_ok for check in results]),
        ("Ответы", [check.answer_ok for check in results]),
        ("Отказы", [check.refusal_ok for check in results]),
    ):
        applicable = [score for score in scores if score is not None]
        summary = f"{sum(applicable)}/{len(applicable)}" if applicable else "—"
        print(f"{label}: {summary}")
    print(f"Пройдено: {passed}/{len(cases)}")
    return passed == len(cases)
