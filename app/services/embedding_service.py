"""Построение векторных представлений (эмбеддингов) текста через OpenAI.

Единственный модуль, знающий о деталях embeddings-эндпоинта OpenAI. Наружу
отдаёт списки чисел либо понятную ошибку :class:`EmbeddingError`.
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

# OpenAI ограничивает число текстов в одном запросе; крупные партии дробим.
_MAX_BATCH_SIZE = 100


class EmbeddingError(Exception):
    """Ошибка построения эмбеддингов с текстом, пригодным для показа пользователю."""


class EmbeddingService:
    """Превращает текст в векторы с помощью модели эмбеддингов OpenAI."""

    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: str,
        timeout: float,
        proxy_url: str = "",
        dimensions: int | None = None,
    ) -> None:
        """
        :param api_key: Ключ доступа к OpenAI API.
        :param base_url: Базовый URL API.
        :param model: Идентификатор модели эмбеддингов, например ``text-embedding-3-small``.
        :param timeout: Таймаут ожидания ответа в секундах.
        :param proxy_url: URL прокси. Пустая строка — прямое соединение.
        :param dimensions: Требуемая размерность вектора. Модели ``text-embedding-3-*``
            умеют укорачивать вывод под размерность индекса. ``None`` — размерность
            модели по умолчанию.
        """
        self._model = model
        self._dimensions = dimensions
        # trust_env=False: соединение определяется только файлом .env, а не
        # системными переменными HTTP_PROXY/HTTPS_PROXY.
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
            "Сервис эмбеддингов создан. Модель: %s. Размерность: %s. Прокси: %s",
            model,
            dimensions or "по умолчанию",
            proxy_url or "не используется",
        )

    async def embed_text(self, text: str) -> list[float]:
        """Строит эмбеддинг для одного текста.

        :param text: Текст запроса или фрагмента.
        :return: Вектор эмбеддинга.
        :raises EmbeddingError: Если запрос к OpenAI завершился ошибкой.
        """
        vectors = await self.embed_texts([text])
        return vectors[0]

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Строит эмбеддинги для списка текстов, автоматически разбивая на партии.

        :param texts: Список текстов.
        :return: Список векторов в том же порядке, что и входные тексты.
        :raises EmbeddingError: Если запрос к OpenAI завершился ошибкой.
        """
        if not texts:
            return []

        vectors: list[list[float]] = []
        for start in range(0, len(texts), _MAX_BATCH_SIZE):
            batch = texts[start : start + _MAX_BATCH_SIZE]
            vectors.extend(await self._embed_batch(batch))
        return vectors

    async def _embed_batch(self, batch: list[str]) -> list[list[float]]:
        """Отправляет одну партию текстов в OpenAI и возвращает их эмбеддинги.

        :param batch: Партия текстов размером не более :data:`_MAX_BATCH_SIZE`.
        :return: Список векторов.
        :raises EmbeddingError: Если запрос к OpenAI завершился ошибкой.
        """
        try:
            extra = {"dimensions": self._dimensions} if self._dimensions else {}
            response = await self._client.embeddings.create(
                model=self._model, input=batch, **extra
            )
        except AuthenticationError:
            logger.error("OpenAI отклонил запрос эмбеддингов: неверный ключ доступа")
            raise EmbeddingError(
                "Сервис эмбеддингов не принял ключ доступа. Проверьте OPENAI_API_KEY."
            ) from None
        except RateLimitError:
            logger.warning("Превышен лимит запросов эмбеддингов к OpenAI")
            raise EmbeddingError("Превышен лимит запросов к сервису эмбеддингов.") from None
        except APITimeoutError:
            logger.warning("Сервис эмбеддингов не ответил за отведённое время")
            raise EmbeddingError("Сервис эмбеддингов слишком долго не отвечает.") from None
        except APIConnectionError:
            logger.error("Не удалось соединиться с сервисом эмбеддингов OpenAI")
            raise EmbeddingError(
                "Не удалось связаться с сервисом эмбеддингов. Проверьте сеть и прокси."
            ) from None
        except APIStatusError as error:
            logger.error("OpenAI вернул ошибку эмбеддингов со статусом %s", error.status_code)
            raise EmbeddingError(
                f"Сервис эмбеддингов вернул ошибку (код {error.status_code})."
            ) from None

        logger.info("Построено эмбеддингов: %s", len(response.data))
        return [item.embedding for item in response.data]

    async def close(self) -> None:
        """Закрывает HTTP-клиент и освобождает сетевые ресурсы."""
        await self._http_client.aclose()
        logger.info("HTTP-клиент сервиса эмбеддингов закрыт")
