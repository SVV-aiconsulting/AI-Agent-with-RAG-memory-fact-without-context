"""Хранилище настроек пользователей в JSON-файле.

Хранит единственную настройку — выбранную пользователем модель LLM. Это лёгкая
замена таблице пользователей: полноценная база данных ради одного поля избыточна,
а файл переживает перезапуск бота (в отличие от памяти процесса).
"""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path

from app.models import UserProfile

logger = logging.getLogger(__name__)


class UserStore:
    """Хранит соответствие «пользователь → выбранная модель» в JSON-файле."""

    def __init__(self, path: Path) -> None:
        """
        :param path: Путь к JSON-файлу хранилища.
        """
        self._path = path
        self._models: dict[int, str] = {}
        self._lock = asyncio.Lock()

    def load(self) -> None:
        """Загружает данные из файла. Отсутствие файла — не ошибка (хранилище пусто)."""
        if not self._path.exists():
            logger.info("Файл пользователей не найден, начинаем с пустого: %s", self._path)
            return
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
            self._models = {int(key): str(value) for key, value in raw.get("models", {}).items()}
            logger.info("Настройки пользователей загружены, записей: %s", len(self._models))
        except (json.JSONDecodeError, TypeError, ValueError):
            logger.exception("Не удалось прочитать файл пользователей, начинаем с пустого")
            self._models = {}

    async def get_or_create(self, telegram_id: int, default_model_id: str) -> UserProfile:
        """Возвращает профиль пользователя, создавая его при первом обращении.

        :param telegram_id: Идентификатор пользователя в Telegram.
        :param default_model_id: Модель, назначаемая новому пользователю.
        :return: Профиль пользователя с актуальной выбранной моделью.
        """
        model_id = self._models.get(telegram_id)
        if model_id is not None:
            return UserProfile(telegram_id=telegram_id, model_id=model_id)

        await self.set_model(telegram_id, default_model_id)
        logger.info("Новый пользователь %s, модель по умолчанию: %s", telegram_id, default_model_id)
        return UserProfile(telegram_id=telegram_id, model_id=default_model_id)

    async def set_model(self, telegram_id: int, model_id: str) -> None:
        """Сохраняет выбранную пользователем модель и записывает файл.

        :param telegram_id: Идентификатор пользователя в Telegram.
        :param model_id: Идентификатор выбранной модели.
        """
        async with self._lock:
            self._models[telegram_id] = model_id
            await asyncio.to_thread(self._save)
        logger.info("Пользователь %s использует модель %s", telegram_id, model_id)

    def _save(self) -> None:
        """Записывает хранилище в файл атомарно (через временный файл)."""
        self._path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"models": {str(key): value for key, value in self._models.items()}}
        temp_path = self._path.with_suffix(self._path.suffix + ".tmp")
        temp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        temp_path.replace(self._path)
