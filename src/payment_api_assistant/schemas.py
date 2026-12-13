from typing import Annotated

from pydantic import BaseModel, StringConstraints


class Answer(BaseModel):
    """Структурированный ответ по документации платёжного API.

    Attributes:
        answer: Текст ответа на вопрос.
        has_answer: Найден ли ответ в переданных фрагментах.
        source_ids: Идентификаторы фрагментов, использованных в ответе.
    """

    answer: str
    has_answer: bool
    source_ids: list[str]


class Source(BaseModel):
    """Указывает, где находится фрагмент документации.

    Attributes:
        id: Идентификатор фрагмента.
        document: Имя файла с фрагментом.
        section_path: Путь от верхнего заголовка до раздела.
    """

    id: str
    document: str
    section_path: tuple[str, ...]


class AnswerWithSources(BaseModel):
    """Хранит ответ приложения вместе с подтверждёнными источниками.

    Attributes:
        answer: Текст ответа или отказа.
        has_answer: Найден ли ответ с подтверждённым источником.
        sources: Источники ответа. При отказе список пуст.
    """

    answer: str
    has_answer: bool
    sources: list[Source]


class AskRequest(BaseModel):
    """Хранит вопрос из тела HTTP-запроса.

    Attributes:
        question: Вопрос пользователя к документации.
    """

    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class RewrittenQuery(BaseModel):
    """Хранит уточнённую формулировку для повторного поиска."""

    query: str
