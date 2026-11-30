from langchain_openai import ChatOpenAI

from payment_api_assistant.chunking import Chunk
from payment_api_assistant.config import Settings
from payment_api_assistant.schemas import Answer


def create_chat_model(settings: Settings) -> ChatOpenAI:
    """Создаёт клиент чат-модели для LM Studio.

    Args:
        settings: Адрес API, ключ и идентификатор чат-модели.

    Returns:
        Клиент чат-модели.

    Raises:
        ValueError: Не указана переменная CHAT_MODEL.
    """

    if settings.chat_model is None:
        raise ValueError("Заполни переменную окружения CHAT_MODEL.")

    return ChatOpenAI(
        base_url=settings.base_url,
        api_key=settings.api_key,
        model=settings.chat_model,
        temperature=0,
        use_responses_api=False,
    )


def build_prompt(question: str, chunks: list[Chunk]) -> str:
    """Собирает инструкцию, вопрос и фрагменты с их ID.

    Args:
        question: Вопрос пользователя.
        chunks: Фрагменты документации, найденные поиском.

    Returns:
        Текст запроса к чат-модели.
    """

    context = "\n\n".join(f"[{chunk.id}]\n{chunk.text}" for chunk in chunks)
    return (
        "Ответь кратко на русском языке, используя фрагменты документации.\n"
        "Если во фрагментах есть ответ, установи has_answer=true.\n"
        "В source_ids укажи ID фрагментов, на которые опирается ответ.\n\n"
        f"Вопрос: {question}\n\n"
        f"Фрагменты:\n{context}"
    )


def generate_answer(question: str, chunks: list[Chunk], *, model: ChatOpenAI) -> Answer:
    """Получает структурированный ответ чат-модели по найденным фрагментам.

    Args:
        question: Вопрос пользователя.
        chunks: Фрагменты документации, найденные поиском.
        model: Клиент чат-модели.

    Returns:
        Проверенный по схеме ответ.
    """
    prompt = build_prompt(question, chunks)
    structured_model = model.with_structured_output(Answer, method="json_schema")
    result = structured_model.invoke(prompt)
    return Answer.model_validate(result)
