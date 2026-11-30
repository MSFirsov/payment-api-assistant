import re
from dataclasses import dataclass
from pathlib import Path

import yaml
from pydantic import BaseModel, TypeAdapter

from payment_api_assistant.chunking import chunk_markdown
from payment_api_assistant.config import load_settings
from payment_api_assistant.embeddings import build_vector_store, create_embeddings
from payment_api_assistant.generation import create_chat_model, generate_answer_with_sources
from payment_api_assistant.retrieval import retrieve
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
        source_ok: Совпал ли источник или остался ли список пустым при отказе.
        answer_ok: Найдены ли ключевые фразы. None означает пропуск проверки.
        refusal_ok: Совпал ли признак отказа с ожиданием.
    """

    source_ok: bool
    answer_ok: bool | None
    refusal_ok: bool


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

    text = " ".join(text.casefold().split())
    text = re.sub(r"(?<=\d) (?=\d{3}\b)", "", text)
    return re.sub(r"(?<=\d)\.(?=\d)", ",", text)


def check_case(case: EvaluationCase, result: AnswerWithSources) -> CaseChecks:
    """Сравнивает результат приложения с ожиданиями для вопроса.

    Args:
        case: Проверочный вопрос с ожидаемым результатом.
        result: Ответ с источниками или отказ.

    Returns:
        Отдельные результаты проверки источника, текста и отказа.
    """

    refusal_ok = (not result.has_answer) == case.expect_refusal
    if case.expect_refusal:
        return CaseChecks(source_ok=not result.sources, answer_ok=None, refusal_ok=refusal_ok)

    expected = case.expected_source
    source_ok = expected is not None and any(
        source.document == expected.document and source.section_path == expected.section_path
        for source in result.sources
    )
    text = normalize_text(result.answer)
    answer_ok = result.has_answer and all(
        re.search(rf"(?<!\d){re.escape(normalize_text(keyword))}(?!\d)", text) is not None
        for keyword in case.keywords
    )
    return CaseChecks(source_ok=source_ok, answer_ok=answer_ok, refusal_ok=refusal_ok)


def run_evaluation(questions_path: Path, *, docs_dir: Path) -> bool:
    """Прогоняет набор вопросов через поиск и чат-модель и печатает отчёт.

    Args:
        questions_path: Путь к YAML-файлу с вопросами.
        docs_dir: Каталог с Markdown-документами.

    Returns:
        True, если каждый вопрос прошёл все применимые проверки.

    Raises:
        ValueError: Нет фрагментов документации для проверки.
    """

    cases = load_cases(questions_path)
    chunks = [
        chunk
        for path in sorted(docs_dir.glob("*.md"))
        for chunk in chunk_markdown(path)
    ]
    if not chunks:
        raise ValueError("В каталоге нет фрагментов документации.")

    settings = load_settings()
    store = build_vector_store(chunks, create_embeddings(settings))
    model = create_chat_model(settings)
    labels = {True: "да", False: "нет", None: "—"}
    passed = 0

    for case in cases:
        found = retrieve(case.question, k=3, store=store)
        result = generate_answer_with_sources(case.question, found, model=model)
        checks = check_case(case, result)
        print(case.question)
        print(
            f"  источник верен: {labels[checks.source_ok]} | "
            f"ответ верен: {labels[checks.answer_ok]} | "
            f"отказ верен: {labels[checks.refusal_ok]}"
        )
        if checks.source_ok and checks.answer_ok is not False and checks.refusal_ok:
            passed += 1
        else:
            print(f"  Получено: {result.model_dump_json()}")

    print(f"Пройдено: {passed}/{len(cases)}")
    return passed == len(cases)
