"""A model gateway for tests: scripted chat replies and embeddings made from word counts."""

import re
import zlib
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from support_agent_evals.gateway import ChatReply, Message


@dataclass(frozen=True)
class Chat:
    model: str
    messages: list[Message]
    tools: list[dict[str, Any]]


class FakeGateway:
    def __init__(self, *replies: ChatReply | Exception) -> None:
        self._replies = list(replies)
        self.chats: list[Chat] = []
        self.embedding_error: Exception | None = None

    def chat(
        self, model: str, messages: Sequence[Message], tools: Sequence[dict[str, Any]]
    ) -> ChatReply:
        self.chats.append(Chat(model, list(messages), list(tools)))
        reply = self._replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    def embed_query(self, text: str) -> list[float]:
        if self.embedding_error:
            raise self.embedding_error
        return _count_words(text)

    def embed_passages(self, passages: Sequence[tuple[str, str]]) -> list[list[float]]:
        return [_count_words(f"{title} {text}") for title, text in passages]


def _count_words(text: str) -> list[float]:
    """Texts that share words are close. The constant avoids an all-zero vector."""
    vector = [0.01] * 256
    for word in re.findall(r"[a-z0-9]+", text.lower()):
        vector[zlib.crc32(word.encode()) % 256] += 1
    return vector
