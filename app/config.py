"""Загрузка и валидация настроек приложения из файла .env.

Модуль отвечает только за чтение конфигурации и не содержит бизнес-логики.
Точка входа — функция :func:`load_settings`, возвращающая объект :class:`Settings`.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

# Корень проекта: на два уровня выше текущего файла (app/config.py -> проект).
BASE_DIR = Path(__file__).resolve().parent.parent


class ConfigError(Exception):
    """Ошибка конфигурации: отсутствует или некорректно задан параметр в .env."""


@dataclass(frozen=True)
class LLMModel:
    """Описание доступной пользователю модели LLM.

    :param model_id: Идентификатор модели для OpenAI API, например ``gpt-4o-mini``.
    :param title: Человекочитаемое название, отображаемое на кнопке в боте.
    """

    model_id: str
    title: str


@dataclass(frozen=True)
class Settings:
    """Все настройки приложения, собранные из переменных окружения.

    :param telegram_token: Токен Telegram-бота.
    :param telegram_proxy: URL прокси для Telegram API (пустая строка — без прокси).
    :param openai_api_key: Ключ доступа к OpenAI API.
    :param openai_base_url: Базовый URL API (позволяет использовать совместимые сервисы).
    :param openai_proxy: URL прокси для OpenAI API (пустая строка — без прокси).
    :param models: Список моделей, доступных пользователю для выбора.
    :param system_prompt: Системная инструкция, добавляемая в начало каждого запроса.
    :param max_user_message_length: Максимальная длина сообщения пользователя в символах.
    :param request_timeout: Таймаут ожидания ответа от внешних сервисов в секундах.
    :param log_level: Уровень логирования (DEBUG, INFO, WARNING, ERROR).
    :param pinecone_api_key: Ключ доступа к Pinecone.
    :param pinecone_index: Имя индекса Pinecone для памяти диалога.
    :param pinecone_proxy: URL прокси для Pinecone (пустая строка — без прокси).
    :param embedding_model: Модель OpenAI для построения эмбеддингов.
    :param embedding_dimensions: Ожидаемая размерность векторов эмбеддинга.
    :param user_store_path: Путь к JSON-файлу с выбранной пользователями моделью.
    :param memory_top_k: Сколько ближайших воспоминаний запрашивать из памяти диалога.
    :param memory_relevance_threshold: Порог близости, ниже которого воспоминание не
        передаётся модели как контекст.
    :param memory_dedup_threshold: Порог близости, при достижении которого новое
        сообщение считается уже известным и обновляет существующее воспоминание.
    """

    telegram_token: str
    telegram_proxy: str
    openai_api_key: str
    openai_base_url: str
    openai_proxy: str
    models: list[LLMModel] = field(default_factory=list)
    system_prompt: str = "Ты полезный ассистент. Отвечай кратко и по существу."
    max_user_message_length: int = 4000
    request_timeout: float = 60.0
    log_level: str = "INFO"
    pinecone_api_key: str = ""
    pinecone_index: str = ""
    pinecone_proxy: str = ""
    embedding_model: str = "text-embedding-3-small"
    embedding_dimensions: int = 1536
    user_store_path: Path = BASE_DIR / "data" / "users.json"
    memory_top_k: int = 5
    memory_relevance_threshold: float = 0.30
    memory_dedup_threshold: float = 0.85

    @property
    def default_model_id(self) -> str:
        """Идентификатор модели, назначаемой новому пользователю по умолчанию."""
        return self.models[0].model_id

    def find_model(self, model_id: str) -> LLMModel | None:
        """Находит модель по идентификатору.

        :param model_id: Идентификатор искомой модели.
        :return: Объект модели или ``None``, если такой модели нет в конфигурации.
        """
        return next((model for model in self.models if model.model_id == model_id), None)


def _read_required(name: str) -> str:
    """Читает обязательную переменную окружения.

    :param name: Имя переменной.
    :return: Значение переменной без пробелов по краям.
    :raises ConfigError: Если переменная не задана или пуста.
    """
    value = os.getenv(name, "").strip()
    if not value:
        raise ConfigError(
            f"В файле .env не задан обязательный параметр {name}. "
            f"Скопируйте .env.example в .env и заполните значения."
        )
    return value


def _read_int(name: str, default: int, minimum: int) -> int:
    """Читает целочисленную переменную окружения с проверкой нижней границы.

    :param name: Имя переменной.
    :param default: Значение по умолчанию, если переменная не задана.
    :param minimum: Минимально допустимое значение.
    :return: Прочитанное или значение по умолчанию.
    :raises ConfigError: Если значение не число или меньше допустимого минимума.
    """
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError as error:
        raise ConfigError(f"Параметр {name} должен быть целым числом, получено: {raw!r}") from error
    if value < minimum:
        raise ConfigError(f"Параметр {name} не может быть меньше {minimum}, получено: {value}")
    return value


def _read_float(name: str, default: float, minimum: float, maximum: float) -> float:
    """Читает вещественную переменную окружения с проверкой диапазона.

    :param name: Имя переменной.
    :param default: Значение по умолчанию, если переменная не задана.
    :param minimum: Минимально допустимое значение включительно.
    :param maximum: Максимально допустимое значение включительно.
    :return: Прочитанное или значение по умолчанию.
    :raises ConfigError: Если значение не число или выходит за пределы диапазона.
    """
    raw = os.getenv(name, "").strip().replace(",", ".")
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError as error:
        raise ConfigError(f"Параметр {name} должен быть числом, получено: {raw!r}") from error
    if not minimum <= value <= maximum:
        raise ConfigError(
            f"Параметр {name} должен быть в диапазоне от {minimum} до {maximum}, получено: {value}"
        )
    return value


def _parse_models(raw_models: str) -> list[LLMModel]:
    """Разбирает список моделей из строки конфигурации.

    Формат: ``id|Название`` через запятую. Название необязательно —
    если его нет, на кнопке будет показан идентификатор модели.
    Пример: ``gpt-4o-mini|GPT-4o mini, gpt-4o|GPT-4o``.

    :param raw_models: Исходная строка из переменной OPENAI_MODELS.
    :return: Список моделей в порядке их объявления.
    :raises ConfigError: Если список пуст или содержит дубликаты.
    """
    models: list[LLMModel] = []
    seen_ids: set[str] = set()

    for item in raw_models.split(","):
        item = item.strip()
        if not item:
            continue
        model_id, _, title = item.partition("|")
        model_id = model_id.strip()
        title = title.strip() or model_id
        if not model_id:
            continue
        if model_id in seen_ids:
            raise ConfigError(f"Модель {model_id!r} указана в OPENAI_MODELS более одного раза.")
        seen_ids.add(model_id)
        models.append(LLMModel(model_id=model_id, title=title))

    if not models:
        raise ConfigError(
            "В параметре OPENAI_MODELS не найдено ни одной модели. "
            "Укажите хотя бы одну в формате: gpt-4o-mini|GPT-4o mini"
        )
    return models


def load_settings(env_file: Path | None = None) -> Settings:
    """Загружает настройки из .env и проверяет их корректность.

    :param env_file: Путь к файлу .env. По умолчанию используется файл в корне проекта.
    :return: Заполненный объект настроек.
    :raises ConfigError: Если обязательные параметры отсутствуют или некорректны.
    """
    load_dotenv(env_file or BASE_DIR / ".env")

    user_store_path = _resolve_path(
        os.getenv("USER_STORE_PATH", ""), BASE_DIR / "data" / "users.json"
    )

    return Settings(
        telegram_token=_read_required("TELEGRAM_BOT_TOKEN"),
        telegram_proxy=os.getenv("TELEGRAM_PROXY_URL", "").strip(),
        openai_api_key=_read_required("OPENAI_API_KEY"),
        openai_base_url=os.getenv("OPENAI_BASE_URL", "").strip() or "https://api.openai.com/v1",
        openai_proxy=os.getenv("OPENAI_PROXY_URL", "").strip(),
        models=_parse_models(_read_required("OPENAI_MODELS")),
        system_prompt=os.getenv("SYSTEM_PROMPT", "").strip()
        or "Ты полезный ассистент. Отвечай кратко и по существу.",
        max_user_message_length=_read_int("MAX_USER_MESSAGE_LENGTH", default=4000, minimum=100),
        request_timeout=float(_read_int("REQUEST_TIMEOUT", default=60, minimum=5)),
        log_level=os.getenv("LOG_LEVEL", "INFO").strip().upper() or "INFO",
        pinecone_api_key=_read_required("PINECONE_API_KEY"),
        pinecone_index=_read_required("PINECONE_INDEX"),
        pinecone_proxy=os.getenv("PINECONE_PROXY_URL", "").strip(),
        embedding_model=os.getenv("EMBEDDING_MODEL", "").strip() or "text-embedding-3-small",
        embedding_dimensions=_read_int("EMBEDDING_DIMENSIONS", default=1536, minimum=1),
        user_store_path=user_store_path,
        memory_top_k=_read_int("MEMORY_TOP_K", default=5, minimum=1),
        memory_relevance_threshold=_read_float(
            "MEMORY_RELEVANCE_THRESHOLD", default=0.30, minimum=0.0, maximum=1.0
        ),
        memory_dedup_threshold=_read_float(
            "MEMORY_DEDUP_THRESHOLD", default=0.85, minimum=0.0, maximum=1.0
        ),
    )


def _resolve_path(raw_value: str, default: Path) -> Path:
    """Превращает путь из конфигурации в абсолютный относительно корня проекта.

    :param raw_value: Значение пути из переменной окружения (может быть пустым).
    :param default: Путь по умолчанию, если значение не задано.
    :return: Абсолютный путь.
    """
    path = Path(raw_value.strip()) if raw_value.strip() else default
    return path if path.is_absolute() else BASE_DIR / path
