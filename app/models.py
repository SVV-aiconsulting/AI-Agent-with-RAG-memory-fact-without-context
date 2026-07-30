"""Модели данных предметной области.

Простые структуры, которыми обмениваются слои приложения. Не зависят
ни от Telegram, ни от OpenAI, ни от способа хранения данных.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class UserProfile:
    """Настройки пользователя бота.

    :param telegram_id: Идентификатор пользователя в Telegram.
    :param model_id: Идентификатор выбранной пользователем модели LLM.
    """

    telegram_id: int
    model_id: str


@dataclass(frozen=True)
class RecalledMemory:
    """Воспоминание о прошлом обмене репликами, найденное по смысловой близости.

    Память диалога хранит пары «вопрос пользователя — ответ ассистента». Поиск
    идёт по эмбеддингу вопроса, поэтому близость относится именно к нему.

    :param user_text: Прошлое сообщение пользователя.
    :param assistant_text: Ответ ассистента на это сообщение.
    :param score: Оценка близости к текущему вопросу от 0 до 1 (больше — релевантнее).
    """

    user_text: str
    assistant_text: str
    score: float
