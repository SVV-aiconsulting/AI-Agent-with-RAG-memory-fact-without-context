"""Взаимодействие с OpenAI API.

Единственный модуль, который знает о деталях работы с LLM. Наружу отдаёт
готовый текст ответа либо понятную ошибку :class:`LLMServiceError`.
"""

from __future__ import annotations

import logging

import httpx
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    AuthenticationError,
    RateLimitError,
)

logger = logging.getLogger(__name__)


class LLMServiceError(Exception):
    """Ошибка обращения к LLM с текстом, пригодным для показа пользователю."""


class LLMService:
    """Отправляет диалог в OpenAI и возвращает ответ модели."""

    def __init__(
        self,
        api_key: str,
        base_url: str,
        system_prompt: str,
        timeout: float,
        proxy_url: str = "",
    ) -> None:
        """
        :param api_key: Ключ доступа к OpenAI API.
        :param base_url: Базовый URL API.
        :param system_prompt: Системная инструкция, добавляемая в начало каждого запроса.
        :param timeout: Таймаут ожидания ответа в секундах.
        :param proxy_url: URL прокси. Пустая строка — прямое соединение.
        """
        self._system_prompt = system_prompt
        # Отдельный HTTP-клиент нужен, чтобы задать прокси независимо от Telegram.
        # trust_env=False: соединение определяется только файлом .env, иначе
        # системные переменные HTTP_PROXY/HTTPS_PROXY незаметно меняют поведение.
        self._http_client = httpx.AsyncClient(
            proxy=proxy_url or None,
            timeout=timeout,
            trust_env=False,
        )
        self._client = AsyncOpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout,
            max_retries=2,
            http_client=self._http_client,
        )
        logger.info(
            "Клиент OpenAI создан. Адрес API: %s. Прокси: %s",
            base_url,
            proxy_url or "не используется",
        )

    async def ask(
        self,
        model_id: str,
        question: str,
        context: str | None = None,
    ) -> str:
        """Отправляет вопрос пользователя в модель и возвращает её ответ.

        :param model_id: Идентификатор модели, выбранной пользователем.
        :param question: Текст вопроса пользователя.
        :param context: Воспоминания из памяти диалога. Если заданы, добавляются
            отдельным системным сообщением, чтобы модель учитывала их при ответе.
        :return: Текст ответа модели.
        :raises LLMServiceError: Если запрос не удался или модель вернула пустой ответ.
        """
        messages: list[dict[str, str]] = [{"role": "system", "content": self._system_prompt}]
        if context:
            messages.append({
                "role": "system",
                "content": (
                    "Ниже приведены фрагменты прошлых диалогов с этим пользователем. "
                    "Если они относятся к вопросу, учитывай их и сохраняй связность беседы. "
                    "Если они не относятся к вопросу, игнорируй их и не выдумывай факты.\n\n"
                    f"{context}"
                ),
            })
        messages.append({"role": "user", "content": question})

        try:
            response = await self._client.chat.completions.create(
                model=model_id,
                messages=messages,
            )
        except AuthenticationError:
            logger.error("OpenAI отклонил запрос: неверный ключ доступа")
            raise LLMServiceError(
                "Сервис не принял ключ доступа. Проверьте OPENAI_API_KEY в файле .env."
            ) from None
        except RateLimitError:
            logger.warning("Превышен лимит запросов к OpenAI для модели %s", model_id)
            raise LLMServiceError(
                "Превышен лимит запросов к сервису. Попробуйте повторить через минуту."
            ) from None
        except APITimeoutError:
            logger.warning("Модель %s не ответила за отведённое время", model_id)
            raise LLMServiceError(
                "Модель слишком долго не отвечает. Попробуйте ещё раз или выберите другую модель."
            ) from None
        except APIConnectionError:
            logger.error("Не удалось соединиться с OpenAI. Проверьте сеть или настройки прокси")
            raise LLMServiceError(
                "Не удалось связаться с сервисом. Проверьте интернет-соединение и настройки прокси."
            ) from None
        except APIStatusError as error:
            logger.error("OpenAI вернул ошибку со статусом %s для модели %s",
                         error.status_code, model_id)
            raise LLMServiceError(
                f"Сервис вернул ошибку (код {error.status_code}). "
                f"Возможно, выбранная модель недоступна для вашего ключа."
            ) from None

        answer = (response.choices[0].message.content or "").strip()
        if not answer:
            logger.warning("Модель %s вернула пустой ответ", model_id)
            raise LLMServiceError("Модель вернула пустой ответ. Попробуйте переформулировать вопрос.")

        logger.info("Получен ответ модели %s, длина ответа: %s символов", model_id, len(answer))
        return answer

    async def close(self) -> None:
        """Закрывает HTTP-клиент и освобождает сетевые ресурсы."""
        await self._http_client.aclose()
        logger.info("HTTP-клиент OpenAI закрыт")
