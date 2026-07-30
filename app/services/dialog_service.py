"""Бизнес-логика диалога с пользователем.

Связывает память диалога и LLM: вспоминает релевантный контекст, отправляет вопрос
в модель и запоминает обмен репликами. Ничего не знает о Telegram.
"""

from __future__ import annotations

import logging

from app.config import LLMModel, Settings
from app.services.llm_service import LLMService
from app.services.memory_service import MemoryService
from app.storage.user_store import UserStore

logger = logging.getLogger(__name__)


class ValidationError(Exception):
    """Некорректный ввод пользователя с готовым пояснением для ответа."""


class DialogService:
    """Обрабатывает вопросы пользователя с учётом памяти диалога."""

    def __init__(
        self,
        settings: Settings,
        user_store: UserStore,
        llm_service: LLMService,
        memory_service: MemoryService,
    ) -> None:
        """
        :param settings: Настройки приложения.
        :param user_store: Хранилище выбранной пользователем модели.
        :param llm_service: Сервис обращения к LLM.
        :param memory_service: Сервис семантической памяти диалога.
        """
        self._settings = settings
        self._users = user_store
        self._llm = llm_service
        self._memory = memory_service

    async def get_current_model(self, telegram_id: int) -> LLMModel:
        """Возвращает модель, выбранную пользователем.

        Если сохранённая модель была удалена из конфигурации, пользователь
        автоматически переводится на модель по умолчанию.

        :param telegram_id: Идентификатор пользователя в Telegram.
        :return: Описание активной модели.
        """
        profile = await self._users.get_or_create(telegram_id, self._settings.default_model_id)
        model = self._settings.find_model(profile.model_id)

        if model is None:
            logger.warning(
                "Модель %s больше не указана в конфигурации, пользователь %s переведён на %s",
                profile.model_id, telegram_id, self._settings.default_model_id,
            )
            await self._users.set_model(telegram_id, self._settings.default_model_id)
            model = self._settings.find_model(self._settings.default_model_id)

        assert model is not None  # Гарантировано валидацией конфигурации при запуске.
        return model

    async def select_model(self, telegram_id: int, model_id: str) -> LLMModel:
        """Переключает пользователя на другую модель из конфигурации.

        :param telegram_id: Идентификатор пользователя в Telegram.
        :param model_id: Идентификатор выбранной модели.
        :return: Описание выбранной модели.
        :raises ValidationError: Если такой модели нет в конфигурации.
        """
        model = self._settings.find_model(model_id)
        if model is None:
            raise ValidationError("Эта модель больше недоступна. Выберите другую из списка.")

        await self._users.set_model(telegram_id, model_id)
        return model

    async def handle_question(self, telegram_id: int, question: str) -> str:
        """Отвечает на вопрос пользователя с учётом памяти диалога.

        Порядок работы: проверка ввода, вспоминание релевантного контекста, запрос к
        модели, запоминание обмена репликами.

        :param telegram_id: Идентификатор пользователя в Telegram.
        :param question: Текст вопроса пользователя.
        :return: Текст ответа модели.
        :raises ValidationError: Если вопрос пустой или слишком длинный.
        :raises LLMServiceError: Если обращение к модели завершилось ошибкой.
        """
        question = question.strip()
        if not question:
            raise ValidationError("Сообщение пустое. Напишите вопрос текстом.")
        if len(question) > self._settings.max_user_message_length:
            raise ValidationError(
                f"Сообщение слишком длинное: {len(question)} символов. "
                f"Максимум — {self._settings.max_user_message_length}."
            )

        model = await self.get_current_model(telegram_id)

        # Вспоминаем релевантный контекст; здесь же строится эмбеддинг вопроса,
        # который переиспользуется при запоминании.
        recall = await self._memory.recall(telegram_id, question)
        context = self._memory.build_context(recall.memories)
        logger.info(
            "Запрос пользователя %s к модели %s: воспоминаний в контексте %s",
            telegram_id, model.model_id, len(recall.memories),
        )

        # Ответ модели должен быть получен до запоминания: иначе в памяти останется
        # вопрос без ответа.
        answer = await self._llm.ask(model.model_id, question, context=context)

        await self._memory.remember(telegram_id, question, answer, recall)
        return answer

    async def clear_history(self, telegram_id: int) -> int:
        """Полностью очищает память диалога пользователя.

        :param telegram_id: Идентификатор пользователя в Telegram.
        :return: Количество удалённых воспоминаний.
        """
        return await self._memory.clear(telegram_id)

    async def get_history_size(self, telegram_id: int) -> int:
        """Возвращает количество воспоминаний в памяти пользователя.

        :param telegram_id: Идентификатор пользователя в Telegram.
        :return: Число сохранённых воспоминаний.
        """
        return await self._memory.count(telegram_id)

    @property
    def available_models(self) -> list[LLMModel]:
        """Список моделей, доступных для выбора пользователем."""
        return self._settings.models
