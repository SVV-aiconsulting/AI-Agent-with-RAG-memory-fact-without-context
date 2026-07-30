"""Точка входа приложения.

Собирает зависимости (конфигурация, сервисы, память, бот), проверяет
доступность внешних сервисов и запускает получение сообщений Telegram.
"""

from __future__ import annotations

import asyncio
import logging
import sys

from aiogram import Bot, Dispatcher
from aiogram.client.session.aiohttp import AiohttpSession
from aiogram.exceptions import TelegramNetworkError, TelegramUnauthorizedError
from aiogram.utils.token import TokenValidationError

from app.bot.handlers import router
from app.config import ConfigError, Settings, load_settings
from app.logger import setup_logging
from app.network import check_connectivity
from app.services.dialog_service import DialogService
from app.services.embedding_service import EmbeddingService
from app.services.llm_service import LLMService
from app.services.memory_service import MemoryService
from app.services.vector_store import VectorStore, VectorStoreError
from app.storage.user_store import UserStore

logger = logging.getLogger(__name__)


def create_bot(settings: Settings) -> Bot:
    """Создаёт объект бота, при необходимости настраивая работу через прокси.

    :param settings: Настройки приложения.
    :return: Готовый к работе объект бота.
    """
    session = AiohttpSession(proxy=settings.telegram_proxy) if settings.telegram_proxy else None
    if settings.telegram_proxy:
        logger.info("Telegram будет работать через прокси")
    else:
        logger.info("Telegram будет работать напрямую, без прокси")
    return Bot(token=settings.telegram_token, session=session)


async def run_bot(settings: Settings) -> None:
    """Запускает бота и корректно освобождает ресурсы при остановке.

    :param settings: Настройки приложения.
    """
    # Бот создаётся первым: некорректный токен обнаружится до открытия сети.
    bot = create_bot(settings)

    llm_service = LLMService(
        api_key=settings.openai_api_key,
        base_url=settings.openai_base_url,
        system_prompt=settings.system_prompt,
        timeout=settings.request_timeout,
        proxy_url=settings.openai_proxy,
    )
    embedding_service = EmbeddingService(
        api_key=settings.openai_api_key,
        base_url=settings.openai_base_url,
        model=settings.embedding_model,
        timeout=settings.request_timeout,
        proxy_url=settings.openai_proxy,
        dimensions=settings.embedding_dimensions,
    )
    vector_store = VectorStore(
        api_key=settings.pinecone_api_key,
        index_name=settings.pinecone_index,
        proxy_url=settings.pinecone_proxy,
        timeout=settings.request_timeout,
    )
    memory_service = MemoryService(
        embedding_service=embedding_service,
        vector_store=vector_store,
        top_k=settings.memory_top_k,
        relevance_threshold=settings.memory_relevance_threshold,
        dedup_threshold=settings.memory_dedup_threshold,
    )
    user_store = UserStore(settings.user_store_path)
    user_store.load()
    dialog_service = DialogService(
        settings=settings,
        user_store=user_store,
        llm_service=llm_service,
        memory_service=memory_service,
    )

    await check_connectivity(
        telegram_proxy=settings.telegram_proxy,
        openai_proxy=settings.openai_proxy,
        openai_base_url=settings.openai_base_url,
        pinecone_proxy=settings.pinecone_proxy,
    )
    # Память не критична для чата: при сбое бот продолжит работать без неё.
    try:
        await memory_service.ensure_ready(settings.embedding_dimensions)
    except VectorStoreError as error:
        logger.warning("Память диалога недоступна при старте, бот ответит без неё: %s", error)

    dispatcher = Dispatcher()
    # Сервис попадает в хендлеры как одноимённый аргумент.
    dispatcher["dialog_service"] = dialog_service
    dispatcher.include_router(router)

    try:
        bot_info = await bot.get_me()
        logger.info("Бот @%s запущен, доступные модели: %s",
                    bot_info.username, ", ".join(model.model_id for model in settings.models))
        await dispatcher.start_polling(bot)
    finally:
        await bot.session.close()
        await llm_service.close()
        await embedding_service.close()
        await vector_store.close()
        logger.info("Бот остановлен, ресурсы освобождены")


def main() -> int:
    """Загружает настройки и запускает приложение.

    :return: Код возврата процесса: 0 — штатное завершение, 1 — ошибка запуска.
    """
    try:
        settings = load_settings()
    except ConfigError as error:
        print(f"Ошибка конфигурации: {error}", file=sys.stderr)
        return 1

    setup_logging(settings.log_level)

    try:
        asyncio.run(run_bot(settings))
    except KeyboardInterrupt:
        logger.info("Получен сигнал остановки от пользователя")
    except TokenValidationError:
        logger.error(
            "Токен бота имеет неверный формат. Проверьте параметр TELEGRAM_BOT_TOKEN "
            "в файле .env — он должен выглядеть как 123456789:AA... и быть получен у @BotFather"
        )
        return 1
    except TelegramUnauthorizedError:
        logger.error(
            "Telegram отклонил токен бота. Убедитесь, что TELEGRAM_BOT_TOKEN в файле .env "
            "актуален и бот не был удалён в @BotFather"
        )
        return 1
    except TelegramNetworkError:
        logger.error(
            "Не удалось связаться с Telegram. Проверьте параметр TELEGRAM_PROXY_URL в файле .env "
            "и выполните диагностику: python scripts/check_network.py"
        )
        return 1
    except Exception:
        logger.exception("Критическая ошибка, работа бота прервана")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
