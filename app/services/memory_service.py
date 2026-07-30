"""Семантическая память диалога (RAG на Pinecone).

Заменяет прежнюю историю в SQLite: вместо последовательного списка сообщений бот
хранит смысловые «воспоминания» — пары «вопрос пользователя — ответ ассистента» —
в векторной базе, по одному пространству имён на пользователя.

Логика памяти на каждое сообщение:

- **Вспоминание** (``recall``): по эмбеддингу вопроса ищем ближайшие прошлые
  воспоминания; достаточно близкие передаём в LLM как контекст.
- **Запоминание** (``remember``): сравниваем вопрос с самым похожим прошлым
  воспоминанием. Низкая близость — сохраняем как новое воспоминание; высокая —
  считаем информацию уже известной и обновляем существующий вектор.

Сервис ничего не знает о Telegram и оперирует только идентификатором пользователя.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from uuid import uuid4

from app.models import RecalledMemory
from app.services.embedding_service import EmbeddingError, EmbeddingService
from app.services.vector_store import (
    VectorMatch,
    VectorRecord,
    VectorStore,
    VectorStoreError,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RecallResult:
    """Итог обращения к памяти перед ответом модели.

    :param memories: Релевантные вопросу воспоминания для передачи в LLM.
    :param embedding: Эмбеддинг вопроса — переиспользуется при запоминании, чтобы не
        строить его повторно. ``None``, если память была недоступна.
    :param top_match: Самое близкое прошлое воспоминание — основа решения о том,
        сохранять новое воспоминание или обновить существующее. ``None``, если память
        пуста или недоступна.
    """

    memories: list[RecalledMemory]
    embedding: list[float] | None
    top_match: VectorMatch | None


class MemoryService:
    """Хранит и вспоминает контекст диалога через векторную базу."""

    def __init__(
        self,
        embedding_service: EmbeddingService,
        vector_store: VectorStore,
        top_k: int,
        relevance_threshold: float,
        dedup_threshold: float,
    ) -> None:
        """
        :param embedding_service: Сервис построения эмбеддингов.
        :param vector_store: Векторное хранилище Pinecone.
        :param top_k: Сколько ближайших воспоминаний запрашивать.
        :param relevance_threshold: Порог близости, ниже которого воспоминание не
            попадает в контекст модели.
        :param dedup_threshold: Порог близости, при достижении которого новое сообщение
            считается уже известным и обновляет существующее воспоминание.
        """
        self._embeddings = embedding_service
        self._vector_store = vector_store
        self._top_k = top_k
        self._relevance_threshold = relevance_threshold
        self._dedup_threshold = dedup_threshold

    async def ensure_ready(self, expected_dimension: int) -> None:
        """Проверяет готовность векторной базы к работе.

        :param expected_dimension: Ожидаемая размерность векторов эмбеддинга.
        :raises VectorStoreError: Если хранилище недоступно или настроено неверно.
        """
        await self._vector_store.ensure_ready(expected_dimension)

    async def recall(self, telegram_id: int, query: str) -> RecallResult:
        """Находит воспоминания, близкие к вопросу пользователя.

        Ошибки памяти не пробрасываются наружу: если база недоступна, бот ответит без
        контекста — метод вернёт пустой результат.

        :param telegram_id: Идентификатор пользователя в Telegram.
        :param query: Текст вопроса пользователя.
        :return: Результат с релевантными воспоминаниями и данными для запоминания.
        """
        try:
            embedding = await self._embeddings.embed_text(query)
            matches = await self._vector_store.query(
                embedding, self._top_k, self._namespace(telegram_id)
            )
        except (EmbeddingError, VectorStoreError) as error:
            logger.warning("Память диалога недоступна, отвечаем без неё: %s", error)
            return RecallResult(memories=[], embedding=None, top_match=None)

        relevant = [
            memory
            for match in matches
            if match.score >= self._relevance_threshold
            and (memory := self._to_memory(match)).user_text
        ]
        top_match = matches[0] if matches else None
        logger.info(
            "Память диалога: найдено %s, релевантных %s (порог %.2f, лучшая близость %.3f)",
            len(matches), len(relevant), self._relevance_threshold,
            top_match.score if top_match else 0.0,
        )
        return RecallResult(memories=relevant, embedding=embedding, top_match=top_match)

    async def remember(
        self, telegram_id: int, user_text: str, assistant_text: str, recall: RecallResult
    ) -> None:
        """Сохраняет обмен репликами в память, дедуплицируя близкие воспоминания.

        Ошибки записи не мешают ответу пользователю (ответ уже сформирован) —
        они лишь логируются.

        :param telegram_id: Идентификатор пользователя в Telegram.
        :param user_text: Сообщение пользователя.
        :param assistant_text: Ответ ассистента на это сообщение.
        :param recall: Результат предшествующего :meth:`recall` (эмбеддинг и ближайшее
            воспоминание для решения о дедупликации).
        """
        if recall.embedding is None:
            return  # Эмбеддинг вопроса построить не удалось — сохранять нечего.

        metadata = {
            "user_text": user_text,
            "assistant_text": assistant_text,
            "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        # Высокая близость к прошлому воспоминанию — информация уже известна: обновляем
        # тот же вектор. Иначе сохраняем новое воспоминание под новым идентификатором.
        if recall.top_match is not None and recall.top_match.score >= self._dedup_threshold:
            vector_id = recall.top_match.id
            action = "обновлено существующее"
        else:
            vector_id = uuid4().hex
            action = "сохранено новое"

        record = VectorRecord(id=vector_id, embedding=recall.embedding, metadata=metadata)
        try:
            await self._vector_store.upsert([record], self._namespace(telegram_id))
        except VectorStoreError as error:
            logger.warning("Не удалось сохранить воспоминание пользователя %s: %s", telegram_id, error)
            return
        logger.info("Память пользователя %s: %s воспоминание", telegram_id, action)

    async def count(self, telegram_id: int) -> int:
        """Возвращает количество воспоминаний пользователя.

        :param telegram_id: Идентификатор пользователя в Telegram.
        :return: Число сохранённых воспоминаний.
        """
        return await self._vector_store.count(self._namespace(telegram_id))

    async def clear(self, telegram_id: int) -> int:
        """Полностью очищает память диалога пользователя.

        :param telegram_id: Идентификатор пользователя в Telegram.
        :return: Количество удалённых воспоминаний.
        """
        return await self._vector_store.clear_namespace(self._namespace(telegram_id))

    @staticmethod
    def build_context(memories: list[RecalledMemory]) -> str | None:
        """Собирает воспоминания в текст контекста для системного сообщения LLM.

        :param memories: Релевантные воспоминания.
        :return: Готовый текст или ``None``, если воспоминаний нет.
        """
        if not memories:
            return None
        blocks = [
            f"Пользователь: {memory.user_text}\nАссистент: {memory.assistant_text}"
            for memory in memories
        ]
        return "\n\n".join(blocks)

    @staticmethod
    def _to_memory(match: VectorMatch) -> RecalledMemory:
        """Преобразует найденный вектор в доменное воспоминание.

        :param match: Совпадение из векторной базы.
        :return: Воспоминание с текстами реплик и оценкой близости.
        """
        return RecalledMemory(
            user_text=str(match.metadata.get("user_text", "")),
            assistant_text=str(match.metadata.get("assistant_text", "")),
            score=match.score,
        )

    @staticmethod
    def _namespace(telegram_id: int) -> str:
        """Возвращает пространство имён Pinecone для пользователя.

        :param telegram_id: Идентификатор пользователя в Telegram.
        :return: Имя пространства имён вида ``user-<telegram_id>``.
        """
        return f"user-{telegram_id}"
