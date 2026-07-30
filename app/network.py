"""Проверка сетевой доступности внешних сервисов.

Используется при запуске бота, чтобы сразу показать понятную причину сбоя
(блокировка Telegram, неверный прокси), а не ждать таймаута в процессе работы.
"""

from __future__ import annotations

import logging

import httpx

logger = logging.getLogger(__name__)

TELEGRAM_PROBE_URL = "https://api.telegram.org"
OPENAI_PROBE_URL_TEMPLATE = "{base_url}/models"
PINECONE_PROBE_URL = "https://api.pinecone.io/indexes"


async def check_endpoint(url: str, proxy_url: str, timeout: float = 10.0) -> tuple[bool, str]:
    """Проверяет, отвечает ли сервис по указанному адресу.

    Коды 401 и 404 считаются успехом: сеть работает, сервис лишь отказал
    в доступе без ключа. Код 403 трактуется как блокировка по региону —
    формально ответ получен, но работать через такое соединение не выйдет.

    :param url: Проверяемый адрес.
    :param proxy_url: URL прокси. Пустая строка — прямое соединение.
    :param timeout: Таймаут ожидания ответа в секундах.
    :return: Пара «успех, пояснение для лога».
    """
    try:
        # trust_env=False: проверяем именно настройки из .env, а не системные
        # переменные HTTP_PROXY/HTTPS_PROXY, иначе результат вводит в заблуждение.
        async with httpx.AsyncClient(
            proxy=proxy_url or None, timeout=timeout, trust_env=False
        ) as client:
            response = await client.get(url)
    except httpx.ProxyError:
        return False, "прокси не отвечает или отклонил соединение"
    except httpx.ConnectTimeout:
        return False, "истекло время ожидания соединения"
    except httpx.HTTPError as error:
        return False, f"ошибка соединения ({type(error).__name__})"

    if response.status_code == 403:
        return False, "код 403 — доступ заблокирован по региону, нужен прокси"

    return True, f"сервис ответил, код {response.status_code}"


async def check_connectivity(
    telegram_proxy: str,
    openai_proxy: str,
    openai_base_url: str,
    pinecone_proxy: str = "",
) -> None:
    """Проверяет доступность Telegram, OpenAI и Pinecone и пишет результат в лог.

    Проверка носит информационный характер и не прерывает запуск бота.

    :param telegram_proxy: URL прокси для Telegram (пустая строка — без прокси).
    :param openai_proxy: URL прокси для OpenAI (пустая строка — без прокси).
    :param openai_base_url: Базовый URL OpenAI API.
    :param pinecone_proxy: URL прокси для Pinecone (пустая строка — без прокси).
    """
    telegram_ok, telegram_detail = await check_endpoint(TELEGRAM_PROBE_URL, telegram_proxy)
    logger.info(
        "Проверка Telegram API (прокси: %s): %s — %s",
        telegram_proxy or "не используется",
        "доступен" if telegram_ok else "НЕДОСТУПЕН",
        telegram_detail,
    )
    if not telegram_ok:
        logger.error(
            "Бот не сможет получать сообщения. Укажите рабочий прокси "
            "в параметре TELEGRAM_PROXY_URL файла .env"
        )

    openai_url = OPENAI_PROBE_URL_TEMPLATE.format(base_url=openai_base_url.rstrip("/"))
    openai_ok, openai_detail = await check_endpoint(openai_url, openai_proxy)
    logger.info(
        "Проверка OpenAI API (прокси: %s): %s — %s",
        openai_proxy or "не используется",
        "доступен" if openai_ok else "НЕДОСТУПЕН",
        openai_detail,
    )
    if not openai_ok:
        logger.error(
            "Модель не сможет отвечать. Проверьте сеть или укажите прокси "
            "в параметре OPENAI_PROXY_URL файла .env"
        )

    pinecone_ok, pinecone_detail = await check_endpoint(PINECONE_PROBE_URL, pinecone_proxy)
    logger.info(
        "Проверка Pinecone API (прокси: %s): %s — %s",
        pinecone_proxy or "не используется",
        "доступен" if pinecone_ok else "НЕДОСТУПЕН",
        pinecone_detail,
    )
    if not pinecone_ok:
        logger.error(
            "База знаний будет недоступна. Проверьте сеть или укажите прокси "
            "в параметре PINECONE_PROXY_URL файла .env"
        )
