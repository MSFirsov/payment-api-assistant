from langchain_openai import ChatOpenAI

from payment_api_assistant.chunking import Chunk
from payment_api_assistant.config import Settings
from payment_api_assistant.schemas import Answer, AnswerWithSources, RewrittenQuery, Source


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
        timeout=settings.llm_timeout_seconds,
        max_retries=0,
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
        "Ответь кратко на русском языке, используя только факты из фрагментов документации.\n"
        "Если во фрагментах есть ответ, установи has_answer=true и укажи ID подтверждающих фрагментов в source_ids.\n"
        "Если во фрагментах нет ответа, установи has_answer=false, source_ids=[] "
        "и напиши, что в документации нет ответа.\n\n"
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


def resolve_sources(source_ids: list[str], chunks: list[Chunk]) -> list[Source]:
    """Собирает источники из найденных фрагментов по их ID.

    Args:
        source_ids: Идентификаторы из ответа модели.
        chunks: Фрагменты документации, переданные модели.

    Returns:
        Источники без повторов в порядке первого упоминания ID.
    """

    chunks_by_id = {chunk.id: chunk for chunk in chunks}
    sources: list[Source] = []
    for source_id in dict.fromkeys(source_ids):
        chunk = chunks_by_id.get(source_id)
        if chunk is None:
            continue
        sources.append(
            Source(id=chunk.id, document=chunk.document, section_path=chunk.section_path)
        )
    return sources


def generate_answer_with_sources(
    question: str,
    chunks: list[Chunk],
    *,
    model: ChatOpenAI,
) -> AnswerWithSources:
    """Возвращает ответ с подтверждёнными источниками или отказ.

    Args:
        question: Вопрос пользователя.
        chunks: Фрагменты документации, найденные поиском.
        model: Клиент чат-модели.

    Returns:
        Ответ с источниками или обычный ответ с признаком отказа.
    """

    if chunks:
        draft = generate_answer(question, chunks, model=model)
        sources = resolve_sources(draft.source_ids, chunks) if draft.has_answer else []
        if sources:
            return AnswerWithSources(answer=draft.answer, has_answer=True, sources=sources)

    return make_refusal()


def make_refusal() -> AnswerWithSources:
    """Создаёт стандартный отказ с пустым списком источников.

    Returns:
        Ответ приложения с has_answer=False.
    """

    return AnswerWithSources(
        answer="В документации нет ответа на этот вопрос.",
        has_answer=False,
        sources=[],
    )


def rewrite_search_query(question: str, previous_query: str, *, model: ChatOpenAI) -> str:
    """Уточняет формулировку вопроса для поиска по документации.

    Args:
        question: Исходный вопрос, на который нужно ответить.
        previous_query: Формулировка, которую уже использовали для поиска.
        model: Клиент чат-модели.

    Returns:
        Короткий поисковый запрос с тем же смыслом.
    """
    prompt = (
        "Переформулируй вопрос для поиска по документации платёжного API. "
        "Сохрани смысл и используй точные термины: платёж, комиссия, возврат, лимит, вебхук, "
        "если они подходят. Не отвечай на вопрос и не добавляй новых условий. "
        "Верни один короткий поисковый запрос.\n\n"
        f"Исходный вопрос: {question}\n"
        f"Предыдущий запрос: {previous_query}"
    )
    structured_model = model.with_structured_output(RewrittenQuery, method="json_schema")
    result = RewrittenQuery.model_validate(structured_model.invoke(prompt))
    return result.query.strip() or previous_query
