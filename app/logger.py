"""Настройка логирования приложения.

Логи выводятся в консоль и дублируются в файл ``logs/bot.log``.
Секретные данные (токены, ключи) в логи не записываются.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from app.config import BASE_DIR

LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def setup_logging(level: str = "INFO") -> None:
    """Настраивает корневой логгер: вывод в консоль и в файл.

    :param level: Уровень логирования в виде строки (DEBUG, INFO, WARNING, ERROR).
    """
    logs_dir: Path = BASE_DIR / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    # Переводим консоль в UTF-8, иначе кириллица в логах Windows может искажаться.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    formatter = logging.Formatter(fmt=LOG_FORMAT, datefmt=DATE_FORMAT)

    console_handler = logging.StreamHandler(stream=sys.stdout)
    console_handler.setFormatter(formatter)

    file_handler = logging.FileHandler(logs_dir / "bot.log", encoding="utf-8")
    file_handler.setFormatter(formatter)

    logging.basicConfig(
        level=getattr(logging, level, logging.INFO),
        handlers=[console_handler, file_handler],
        force=True,
    )

    # Библиотеки многословны на уровне INFO, оставляем только предупреждения.
    logging.getLogger("aiogram.event").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("openai").setLevel(logging.WARNING)
