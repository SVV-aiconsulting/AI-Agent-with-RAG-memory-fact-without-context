"""Обработчики сообщений и нажатий кнопок Telegram-бота.

Слой представления: разбирает события Telegram, вызывает
:class:`~app.services.dialog_service.DialogService` и форматирует ответ.
Бизнес-логики здесь нет.

Важно: в память диалога попадает только переписка через :func:`handle_question`.
Служебные ответы (приветствие, справка, выбор модели, очистка, статус) обрабатываются
отдельными хендлерами и не сохраняются. Нажатия кнопок меню — это тексты вида
«🤖 Выбрать модель», поэтому их хендлеры зарегистрированы раньше общего обработчика
текста, чтобы такие сообщения не попали в память как вопросы.
"""

from __future__ import annotations

import logging

from aiogram import F, Router
from aiogram.enums import ChatAction
from aiogram.filters import Command, CommandStart
from aiogram.types import CallbackQuery, Message

from app.bot import keyboards
from app.services.dialog_service import DialogService, ValidationError
from app.services.llm_service import LLMServiceError

logger = logging.getLogger(__name__)

router = Router(name="dialog")

# Telegram не принимает сообщения длиннее 4096 символов, оставляем запас.
TELEGRAM_MESSAGE_LIMIT = 4000

WELCOME_TEXT = (
    "👋 Привет! Я бот с памятью: запоминаю, о чём мы говорили, и учитываю это в ответах.\n\n"
    "Просто напишите вопрос текстом.\n\n"
    "<b>Кнопки под полем ввода:</b>\n"
    "🤖 <b>Выбрать модель</b> — переключить модель LLM\n"
    "🧹 <b>Очистить память</b> — стереть всё, что бот о вас запомнил\n"
    "ℹ️ <b>Статус</b> — текущая модель и объём памяти"
)


async def _send_long_answer(message: Message, text: str) -> None:
    """Отправляет текст пользователю, разбивая его на части при превышении лимита Telegram.

    :param message: Сообщение, в ответ на которое отправляется текст.
    :param text: Текст ответа любой длины.
    """
    for start in range(0, len(text), TELEGRAM_MESSAGE_LIMIT):
        await message.answer(text[start : start + TELEGRAM_MESSAGE_LIMIT])


@router.message(CommandStart())
async def handle_start(message: Message, dialog_service: DialogService) -> None:
    """Приветствует пользователя, регистрирует его и показывает главное меню.

    :param message: Входящее сообщение с командой /start.
    :param dialog_service: Сервис работы с диалогом.
    """
    await dialog_service.get_current_model(message.from_user.id)
    await message.answer(
        WELCOME_TEXT, parse_mode="HTML", reply_markup=keyboards.main_menu_keyboard()
    )


@router.message(Command("help"))
async def handle_help(message: Message) -> None:
    """Показывает справку по возможностям бота.

    :param message: Входящее сообщение с командой /help.
    """
    await message.answer(WELCOME_TEXT, parse_mode="HTML", reply_markup=keyboards.main_menu_keyboard())


@router.message(Command("model"))
@router.message(F.text == keyboards.BUTTON_SELECT_MODEL)
async def handle_select_model(message: Message, dialog_service: DialogService) -> None:
    """Показывает список доступных моделей с отметкой текущей.

    :param message: Входящее сообщение (команда /model или нажатие кнопки меню).
    :param dialog_service: Сервис работы с диалогом.
    """
    current_model = await dialog_service.get_current_model(message.from_user.id)
    await message.answer(
        f"Текущая модель: <b>{current_model.title}</b>\n\nВыберите модель:",
        parse_mode="HTML",
        reply_markup=keyboards.models_keyboard(
            dialog_service.available_models, current_model.model_id
        ),
    )


@router.message(Command("clear"))
@router.message(F.text == keyboards.BUTTON_CLEAR_DIALOG)
async def handle_clear_request(message: Message, dialog_service: DialogService) -> None:
    """Запрашивает подтверждение перед очисткой памяти диалога.

    :param message: Входящее сообщение (команда /clear или нажатие кнопки меню).
    :param dialog_service: Сервис работы с диалогом.
    """
    memory_size = await dialog_service.get_history_size(message.from_user.id)
    if memory_size == 0:
        await message.answer("Память уже пуста — очищать нечего.")
        return

    await message.answer(
        f"Очистить всю память о нашем диалоге? Сохранено воспоминаний: <b>{memory_size}</b>.\n"
        f"Действие необратимо.",
        parse_mode="HTML",
        reply_markup=keyboards.clear_confirmation_keyboard(),
    )


@router.message(Command("status"))
@router.message(F.text == keyboards.BUTTON_STATUS)
async def handle_status(message: Message, dialog_service: DialogService) -> None:
    """Показывает выбранную модель и объём памяти диалога.

    :param message: Входящее сообщение (команда /status или нажатие кнопки меню).
    :param dialog_service: Сервис работы с диалогом.
    """
    current_model = await dialog_service.get_current_model(message.from_user.id)
    memory_size = await dialog_service.get_history_size(message.from_user.id)
    await message.answer(
        f"🤖 Модель: <b>{current_model.title}</b>\n"
        f"🧠 Воспоминаний в памяти: <b>{memory_size}</b>",
        parse_mode="HTML",
    )


@router.callback_query(F.data.startswith(keyboards.MODEL_CALLBACK_PREFIX))
async def handle_model_chosen(callback: CallbackQuery, dialog_service: DialogService) -> None:
    """Переключает пользователя на выбранную в списке модель.

    :param callback: Нажатие inline-кнопки с идентификатором модели.
    :param dialog_service: Сервис работы с диалогом.
    """
    model_id = callback.data.removeprefix(keyboards.MODEL_CALLBACK_PREFIX)

    try:
        model = await dialog_service.select_model(callback.from_user.id, model_id)
    except ValidationError as error:
        await callback.answer(str(error), show_alert=True)
        return

    await callback.message.edit_text(
        f"✅ Выбрана модель: <b>{model.title}</b>\n\nПамять диалога сохранена.",
        parse_mode="HTML",
    )
    await callback.answer()


@router.callback_query(F.data == keyboards.CLEAR_CONFIRM)
async def handle_clear_confirmed(callback: CallbackQuery, dialog_service: DialogService) -> None:
    """Очищает память диалога после подтверждения пользователем.

    :param callback: Нажатие кнопки подтверждения.
    :param dialog_service: Сервис работы с диалогом.
    """
    deleted = await dialog_service.clear_history(callback.from_user.id)
    await callback.message.edit_text(
        f"🧹 Память очищена, удалено воспоминаний: <b>{deleted}</b>.\n"
        f"Начинаем диалог с чистого листа.",
        parse_mode="HTML",
    )
    await callback.answer()


@router.callback_query(F.data == keyboards.CLEAR_CANCEL)
async def handle_clear_cancelled(callback: CallbackQuery) -> None:
    """Отменяет очистку памяти диалога.

    :param callback: Нажатие кнопки отмены.
    """
    await callback.message.edit_text("Отменено, память сохранена.")
    await callback.answer()


@router.message(F.text)
async def handle_question(message: Message, dialog_service: DialogService) -> None:
    """Отвечает на текстовый вопрос пользователя с учётом памяти диалога.

    Единственный хендлер, сохраняющий переписку в память: сюда попадают только
    обычные текстовые сообщения, не совпавшие с командами и кнопками меню.

    :param message: Входящее текстовое сообщение.
    :param dialog_service: Сервис работы с диалогом.
    """
    await message.bot.send_chat_action(chat_id=message.chat.id, action=ChatAction.TYPING)

    try:
        answer = await dialog_service.handle_question(message.from_user.id, message.text)
    except ValidationError as error:
        await message.answer(f"⚠️ {error}")
        return
    except LLMServiceError as error:
        await message.answer(f"❌ {error}")
        return
    except Exception:
        logger.exception("Непредвиденная ошибка при обработке сообщения пользователя %s",
                         message.from_user.id)
        await message.answer("❌ Произошла внутренняя ошибка. Попробуйте повторить запрос позже.")
        return

    await _send_long_answer(message, answer)


@router.message()
async def handle_unsupported(message: Message) -> None:
    """Сообщает, что бот работает только с текстовыми сообщениями.

    :param message: Входящее сообщение неподдерживаемого типа (фото, стикер, документ и т. п.).
    """
    await message.answer("Я понимаю только текстовые сообщения. Напишите вопрос текстом.")
