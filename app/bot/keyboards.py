"""Клавиатуры Telegram-бота.

Отвечает только за внешний вид кнопок и формат данных обратного вызова.
"""

from __future__ import annotations

from aiogram.types import (
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    KeyboardButton,
    ReplyKeyboardMarkup,
)

from app.config import LLMModel

# Префиксы callback_data позволяют различать нажатия разных inline-кнопок.
MODEL_CALLBACK_PREFIX = "model:"
CLEAR_CONFIRM = "clear:yes"
CLEAR_CANCEL = "clear:no"

# Подписи кнопок постоянного меню — используются и при их обработке.
BUTTON_SELECT_MODEL = "🤖 Выбрать модель"
BUTTON_CLEAR_DIALOG = "🧹 Очистить память"
BUTTON_STATUS = "ℹ️ Статус"


def main_menu_keyboard() -> ReplyKeyboardMarkup:
    """Создаёт постоянное меню бота под полем ввода.

    :return: Клавиатура с кнопками выбора модели, очистки памяти и статуса.
    """
    return ReplyKeyboardMarkup(
        keyboard=[
            [KeyboardButton(text=BUTTON_SELECT_MODEL), KeyboardButton(text=BUTTON_CLEAR_DIALOG)],
            [KeyboardButton(text=BUTTON_STATUS)],
        ],
        resize_keyboard=True,
        input_field_placeholder="Напишите вопрос…",
    )


def models_keyboard(models: list[LLMModel], current_model_id: str) -> InlineKeyboardMarkup:
    """Создаёт список моделей для выбора, отмечая текущую галочкой.

    :param models: Доступные модели из конфигурации.
    :param current_model_id: Идентификатор выбранной сейчас модели.
    :return: Inline-клавиатура, по кнопке на модель.
    """
    rows = [
        [
            InlineKeyboardButton(
                text=f"{'✅ ' if model.model_id == current_model_id else ''}{model.title}",
                callback_data=f"{MODEL_CALLBACK_PREFIX}{model.model_id}",
            )
        ]
        for model in models
    ]
    return InlineKeyboardMarkup(inline_keyboard=rows)


def clear_confirmation_keyboard() -> InlineKeyboardMarkup:
    """Создаёт клавиатуру подтверждения очистки памяти диалога.

    :return: Inline-клавиатура с кнопками подтверждения и отмены.
    """
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(text="🗑 Да, очистить", callback_data=CLEAR_CONFIRM),
                InlineKeyboardButton(text="Отмена", callback_data=CLEAR_CANCEL),
            ]
        ]
    )
