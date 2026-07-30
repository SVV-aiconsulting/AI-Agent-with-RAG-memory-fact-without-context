"""Отдельная проверка доступности Telegram, OpenAI и Pinecone.

Запускается перед первым стартом бота, чтобы убедиться в работоспособности
сети и прокси: ``python scripts/check_network.py``
"""

from __future__ import annotations

import asyncio
import socket
import sys
from pathlib import Path

# Позволяет запускать скрипт напрямую, без установки пакета.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import ConfigError, load_settings  # noqa: E402
from app.network import (  # noqa: E402
    OPENAI_PROBE_URL_TEMPLATE,
    PINECONE_PROBE_URL,
    TELEGRAM_PROBE_URL,
    check_endpoint,
)


def check_direct_port(host: str, port: int = 443, timeout: float = 5.0) -> bool:
    """Проверяет, открыт ли TCP-порт узла при прямом соединении, без прокси.

    :param host: Доменное имя узла.
    :param port: Номер проверяемого порта.
    :param timeout: Таймаут ожидания соединения в секундах.
    :return: ``True``, если соединение установлено.
    """
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


async def main() -> int:
    """Выполняет проверки и печатает отчёт с рекомендациями.

    :return: Код возврата: 0 — оба сервиса доступны, 1 — есть проблемы.
    """
    try:
        settings = load_settings()
    except ConfigError as error:
        print(f"Ошибка конфигурации: {error}")
        return 1

    print("=== Прямой доступ (без прокси) ===")
    telegram_direct = check_direct_port("api.telegram.org")
    openai_direct = check_direct_port("api.openai.com")
    pinecone_direct = check_direct_port("api.pinecone.io")
    print(f"api.telegram.org:443 — {'открыт' if telegram_direct else 'ЗАБЛОКИРОВАН'}")
    print(f"api.openai.com:443   — {'открыт' if openai_direct else 'ЗАБЛОКИРОВАН'}")
    print(f"api.pinecone.io:443  — {'открыт' if pinecone_direct else 'ЗАБЛОКИРОВАН'}")

    print("\n=== Доступ с текущими настройками .env ===")
    telegram_ok, telegram_detail = await check_endpoint(TELEGRAM_PROBE_URL, settings.telegram_proxy)
    print(f"Telegram (прокси: {settings.telegram_proxy or 'нет'}): "
          f"{'доступен' if telegram_ok else 'НЕДОСТУПЕН'} — {telegram_detail}")

    openai_url = OPENAI_PROBE_URL_TEMPLATE.format(base_url=settings.openai_base_url.rstrip("/"))
    openai_ok, openai_detail = await check_endpoint(openai_url, settings.openai_proxy)
    print(f"OpenAI   (прокси: {settings.openai_proxy or 'нет'}): "
          f"{'доступен' if openai_ok else 'НЕДОСТУПЕН'} — {openai_detail}")

    pinecone_ok, pinecone_detail = await check_endpoint(PINECONE_PROBE_URL, settings.pinecone_proxy)
    print(f"Pinecone (прокси: {settings.pinecone_proxy or 'нет'}): "
          f"{'доступен' if pinecone_ok else 'НЕДОСТУПЕН'} — {pinecone_detail}")

    print("\n=== Рекомендации ===")
    if not telegram_ok:
        print("• Telegram недоступен. Укажите рабочий прокси в TELEGRAM_PROXY_URL файла .env")
    elif not telegram_direct and settings.telegram_proxy:
        print("• Telegram заблокирован напрямую, но прокси работает — настройки верные.")
    else:
        print("• Telegram доступен.")

    if not openai_ok:
        print("• OpenAI недоступен. Укажите прокси в OPENAI_PROXY_URL файла .env")
    else:
        print("• OpenAI доступен.")

    if not pinecone_ok:
        print("• Pinecone недоступен. Укажите прокси в PINECONE_PROXY_URL файла .env")
    else:
        print("• Pinecone доступен.")

    return 0 if telegram_ok and openai_ok and pinecone_ok else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
