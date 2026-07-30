"""Работа с векторным хранилищем Pinecone.

Все обращения к Pinecone идут по REST через httpx — как и остальной HTTP в проекте.
Это единообразно и надёжно работает через прокси (официальный синхронный клиент
Pinecone на крупных запросах через прокси-туннель зависает).

- Control plane (``api.pinecone.io``): определение хоста и размерности индекса.
- Data plane (хост индекса): поиск, загрузка, подсчёт и очистка векторов.

Хранилище не привязано к одному пространству имён: каждый метод принимает
``namespace`` явно. Память диалога разложена по пространствам имён вида
``user-<telegram_id>`` — это изолирует пользователей друг от друга.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import httpx

logger = logging.getLogger(__name__)

# Адрес control plane и версия REST API Pinecone.
_CONTROL_PLANE_URL = "https://api.pinecone.io"
_API_VERSION = "2025-01"
# Предел одной операции загрузки, чтобы не отправлять слишком крупное тело запроса.
_UPSERT_BATCH_SIZE = 100


class VectorStoreError(Exception):
    """Ошибка обращения к векторному хранилищу."""


@dataclass(frozen=True)
class VectorRecord:
    """Запись для загрузки в Pinecone.

    :param id: Уникальный идентификатор вектора (только ASCII-символы).
    :param embedding: Вектор эмбеддинга.
    :param metadata: Произвольные метаданные, сохраняемые вместе с вектором.
    """

    id: str
    embedding: list[float]
    metadata: dict


@dataclass(frozen=True)
class VectorMatch:
    """Найденный при поиске вектор.

    :param id: Идентификатор вектора.
    :param score: Оценка близости к запросу от 0 до 1 (больше — ближе по смыслу).
    :param metadata: Метаданные, сохранённые при загрузке вектора.
    """

    id: str
    score: float
    metadata: dict


class VectorStore:
    """Хранит и ищет векторы в индексе Pinecone."""

    def __init__(
        self,
        api_key: str,
        index_name: str,
        proxy_url: str = "",
        timeout: float = 60.0,
    ) -> None:
        """
        :param api_key: Ключ доступа к Pinecone.
        :param index_name: Имя индекса.
        :param proxy_url: URL прокси. Пустая строка — прямое соединение.
        :param timeout: Таймаут ожидания ответа в секундах.
        """
        self._index_name = index_name
        # Единый httpx-клиент и для control plane, и для операций с данными.
        self._http = httpx.AsyncClient(
            proxy=proxy_url or None,
            trust_env=False,
            timeout=timeout,
            headers={
                "Api-Key": api_key,
                "Content-Type": "application/json",
                "X-Pinecone-API-Version": _API_VERSION,
            },
        )
        self._host: str | None = None
        logger.info(
            "Клиент Pinecone создан. Индекс: %s. Прокси: %s",
            index_name,
            proxy_url or "не используется",
        )

    async def ensure_ready(self, expected_dimension: int) -> None:
        """Проверяет, что индекс существует и его размерность совпадает с моделью.

        :param expected_dimension: Ожидаемая размерность векторов эмбеддинга.
        :raises VectorStoreError: Если индекс не найден или размерность не совпадает.
        """
        dimension = await self._describe_index()
        if dimension and dimension != expected_dimension:
            raise VectorStoreError(
                f"Размерность индекса Pinecone ({dimension}) не совпадает с моделью "
                f"эмбеддингов ({expected_dimension}). Приведите EMBEDDING_DIMENSIONS к "
                f"размерности индекса или используйте индекс нужной размерности."
            )

        stats = await self._post("/describe_index_stats", {})
        total = stats.get("totalVectorCount", stats.get("total_vector_count", 0))
        logger.info("Индекс Pinecone готов. Векторов в индексе: %s", total)

    async def query(
        self, embedding: list[float], top_k: int, namespace: str
    ) -> list[VectorMatch]:
        """Ищет ближайшие по смыслу векторы в указанном пространстве имён.

        :param embedding: Вектор запроса.
        :param top_k: Сколько ближайших векторов вернуть.
        :param namespace: Пространство имён, в котором вести поиск.
        :return: Список совпадений, отсортированных по убыванию близости.
        :raises VectorStoreError: Если запрос к Pinecone завершился ошибкой.
        """
        payload = {
            "vector": embedding,
            "topK": top_k,
            "includeMetadata": True,
            "namespace": namespace,
        }
        response = await self._post("/query", payload)

        matches: list[VectorMatch] = []
        for match in response.get("matches", []):
            matches.append(
                VectorMatch(
                    id=str(match.get("id", "")),
                    score=float(match.get("score", 0.0)),
                    metadata=match.get("metadata") or {},
                )
            )
        return matches

    async def upsert(self, records: list[VectorRecord], namespace: str) -> None:
        """Загружает или обновляет векторы в пространстве имён, разбивая на партии.

        Вектор с уже существующим ``id`` перезаписывается — так работает обновление
        воспоминания при повторе близкого вопроса.

        :param records: Записи для загрузки.
        :param namespace: Пространство имён, куда записывать векторы.
        :raises VectorStoreError: Если загрузка в Pinecone завершилась ошибкой.
        """
        if not records:
            return

        for start in range(0, len(records), _UPSERT_BATCH_SIZE):
            batch = records[start : start + _UPSERT_BATCH_SIZE]
            payload = {
                "namespace": namespace,
                "vectors": [
                    {
                        "id": record.id,
                        "values": record.embedding,
                        "metadata": record.metadata,
                    }
                    for record in batch
                ],
            }
            await self._post("/vectors/upsert", payload)
            logger.info("Загружено векторов в Pinecone: %s", len(batch))

    async def count(self, namespace: str) -> int:
        """Возвращает количество векторов в пространстве имён.

        :param namespace: Пространство имён.
        :return: Число векторов (0, если пространство имён пустое или отсутствует).
        :raises VectorStoreError: Если запрос к Pinecone завершился ошибкой.
        """
        stats = await self._post("/describe_index_stats", {})
        namespaces = stats.get("namespaces") or {}
        entry = namespaces.get(namespace) or {}
        return int(entry.get("vectorCount", entry.get("vector_count", 0)))

    async def clear_namespace(self, namespace: str) -> int:
        """Удаляет все векторы пространства имён.

        :param namespace: Пространство имён.
        :return: Количество удалённых векторов.
        :raises VectorStoreError: Если удаление в Pinecone завершилось ошибкой.
        """
        total = await self.count(namespace)
        if total == 0:
            return 0
        await self._post("/vectors/delete", {"deleteAll": True, "namespace": namespace})
        logger.info("Очищено пространство имён %s, удалено векторов: %s", namespace, total)
        return total

    async def close(self) -> None:
        """Закрывает HTTP-клиент и освобождает сетевые ресурсы."""
        await self._http.aclose()
        logger.info("HTTP-клиент Pinecone закрыт")

    async def _describe_index(self) -> int | None:
        """Определяет хост и размерность индекса через control plane Pinecone.

        :return: Размерность индекса или ``None``, если сервис её не сообщил.
        :raises VectorStoreError: Если индекс не найден или сервис недоступен.
        """
        url = f"{_CONTROL_PLANE_URL}/indexes/{self._index_name}"
        try:
            response = await self._http.get(url)
            response.raise_for_status()
        except httpx.HTTPStatusError as error:
            code = error.response.status_code
            if code == 404:
                raise VectorStoreError(
                    f"Индекс Pinecone {self._index_name!r} не найден. Проверьте имя в "
                    f"PINECONE_INDEX или создайте индекс в консоли Pinecone."
                ) from error
            if code in (401, 403):
                raise VectorStoreError(
                    "Pinecone отклонил ключ доступа. Проверьте PINECONE_API_KEY."
                ) from error
            raise VectorStoreError(f"Pinecone вернул ошибку (код {code}).") from error
        except httpx.HTTPError as error:
            logger.error("Не удалось подключиться к Pinecone: %s", type(error).__name__)
            raise VectorStoreError(
                "Не удалось подключиться к Pinecone. Проверьте PINECONE_API_KEY и сеть/прокси."
            ) from error

        description = response.json()
        # Pinecone может вернуть хост как с явной схемой, так и без неё.
        host = str(description["host"])
        self._host = host if host.startswith("http") else f"https://{host}"
        return description.get("dimension")

    async def _post(self, path: str, payload: dict) -> dict:
        """Выполняет POST-запрос к data plane индекса.

        :param path: Путь эндпоинта, например ``/query``.
        :param payload: Тело запроса.
        :return: Ответ Pinecone, разобранный из JSON.
        :raises VectorStoreError: Если запрос завершился сетевой ошибкой или кодом ошибки.
        """
        if self._host is None:
            await self._describe_index()

        try:
            response = await self._http.post(f"{self._host}{path}", json=payload)
            response.raise_for_status()
        except httpx.HTTPStatusError as error:
            code = error.response.status_code
            logger.error("Pinecone вернул ошибку со статусом %s на %s", code, path)
            if code in (401, 403):
                raise VectorStoreError(
                    "Pinecone отклонил ключ доступа. Проверьте PINECONE_API_KEY."
                ) from error
            raise VectorStoreError(f"Pinecone вернул ошибку (код {code}).") from error
        except httpx.HTTPError as error:
            logger.error("Ошибка соединения с Pinecone на %s: %s", path, type(error).__name__)
            raise VectorStoreError(
                "Не удалось связаться с памятью диалога. Проверьте сеть и PINECONE_PROXY_URL."
            ) from error

        return response.json()
