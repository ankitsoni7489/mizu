from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.core.config import settings
from app.db.mongodb import mongodb
from app.repositories.voice_session_repository import (
    VoiceSessionRepository,
)


class FakeMongoCollection:
    def __init__(self):
        self.insert_one = AsyncMock(
            return_value=SimpleNamespace(inserted_id="ticket-id")
        )
        self.find_one_and_update = AsyncMock()


class FakeMongoDatabase:
    def __init__(self, collection):
        self.collection = collection

    def __getitem__(self, name):
        assert name == "voice_session_tickets"
        return self.collection


@pytest.mark.anyio
async def test_mongodb_ticket_creation_stores_the_hashed_ticket(monkeypatch):
    collection = FakeMongoCollection()
    monkeypatch.setattr(settings, "database_provider", "mongodb")
    monkeypatch.setattr(
        mongodb,
        "get_database",
        lambda: FakeMongoDatabase(collection),
    )
    expires_at = datetime.now(timezone.utc) + timedelta(seconds=60)

    ticket = await VoiceSessionRepository().create_ticket(
        token_hash="a" * 64,
        user_id="user-id",
        conversation_id="conversation-id",
        expires_at=expires_at,
    )

    collection.insert_one.assert_awaited_once_with(
        {
            "token_hash": "a" * 64,
            "user_id": "user-id",
            "conversation_id": "conversation-id",
            "expires_at": expires_at,
        }
    )
    assert ticket["_id"] == "ticket-id"


@pytest.mark.anyio
async def test_mongodb_ticket_consumption_is_atomic_and_rejects_reuse(monkeypatch):
    collection = FakeMongoCollection()
    collection.find_one_and_update.return_value = {
        "user_id": "user-id",
        "conversation_id": "conversation-id",
    }
    monkeypatch.setattr(settings, "database_provider", "mongodb")
    monkeypatch.setattr(
        mongodb,
        "get_database",
        lambda: FakeMongoDatabase(collection),
    )

    result = await VoiceSessionRepository().consume_ticket("b" * 64)

    assert result == {
        "user_id": "user-id",
        "conversation_id": "conversation-id",
    }
    query = collection.find_one_and_update.await_args.args[0]
    update = collection.find_one_and_update.await_args.args[1]
    assert query["token_hash"] == "b" * 64
    assert query["consumed_at"] is None
    assert query["expires_at"]["$gt"].tzinfo == timezone.utc
    assert update == {"$set": {"consumed_at": query["expires_at"]["$gt"]}}

    collection.find_one_and_update.return_value = None
    assert await VoiceSessionRepository().consume_ticket("b" * 64) is None
