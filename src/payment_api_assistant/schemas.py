from pydantic import BaseModel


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
