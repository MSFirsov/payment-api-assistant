from dataclasses import dataclass, field
from math import isfinite
from os import getenv

from dotenv import load_dotenv


DEFAULT_LLM_TIMEOUT_SECONDS = 30.0


@dataclass(frozen=True)
class Settings:
    """Хранит настройки подключения к моделям LM Studio.

    Attributes:
        base_url: Базовый URL OpenAI-совместимого API.
        api_key: Ключ для запросов к API.
        embedding_model: Идентификатор модели эмбеддингов.
        chat_model: Идентификатор модели чата.
        llm_timeout_seconds: Таймаут HTTP-вызова модели в секундах.
    """

    base_url: str
    api_key: str = field(repr=False)
    embedding_model: str
    chat_model: str | None = None
    llm_timeout_seconds: float = DEFAULT_LLM_TIMEOUT_SECONDS


def load_settings() -> Settings:
    """Читает настройки модели из переменных окружения.

    Returns:
        Настройки подключения к LM Studio.

    Raises:
        ValueError: Не заполнена обязательная настройка или неверно задан таймаут.
    """
    load_dotenv(override=False)
    names = ("LLM_BASE_URL", "LLM_API_KEY", "EMBEDDING_MODEL")
    values = {name: getenv(name, "").strip() for name in names}
    missing = [name for name in names if not values[name]]
    if missing:
        raise ValueError(f"Заполни переменные окружения: {', '.join(missing)}")

    timeout_error = "LLM_TIMEOUT_SECONDS должно быть положительным числом секунд."
    try:
        timeout = float(getenv("LLM_TIMEOUT_SECONDS", str(DEFAULT_LLM_TIMEOUT_SECONDS)))
    except ValueError as exc:
        raise ValueError(timeout_error) from exc
    if not isfinite(timeout) or timeout <= 0:
        raise ValueError(timeout_error)

    return Settings(
        base_url=values["LLM_BASE_URL"],
        api_key=values["LLM_API_KEY"],
        embedding_model=values["EMBEDDING_MODEL"],
        chat_model=getenv("CHAT_MODEL", "").strip() or None,
        llm_timeout_seconds=timeout,
    )
