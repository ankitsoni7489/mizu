import hashlib
import hmac
from datetime import datetime, timezone
from uuid import UUID

import pytest
from fastapi import HTTPException

from app.api.v1 import auth
from app.core.security import verify_password
from app.schemas.auth import BridgeAccountSyncRequest


BRIDGE_SECRET = "test-bridge-secret-for-auth-recovery"
PROFILE_ID = UUID("b1a00df0-8125-4e42-9c2c-2b39f2d71708")
EMAIL = f"saara_{PROFILE_ID.hex}@eternia.internal"


def build_payload(signature: str) -> BridgeAccountSyncRequest:
    return BridgeAccountSyncRequest(
        profile_id=PROFILE_ID,
        signature=signature,
    )


def build_signature() -> str:
    return hmac.new(
        BRIDGE_SECRET.encode(),
        str(PROFILE_ID).encode(),
        hashlib.sha256,
    ).hexdigest()


@pytest.mark.anyio
async def test_bridge_sync_resets_existing_account_password_only(monkeypatch):
    existing_user = {
        "_id": "existing-user-id",
        "email": EMAIL,
        "display_name": "Eternia User",
        "is_active": True,
        "created_at": datetime.now(timezone.utc),
        "password_hash": "old-password-hash",
    }
    updated = {}

    async def get_by_email(email):
        assert email == EMAIL
        return existing_user

    async def update_password_hash(email, password_hash):
        updated["email"] = email
        updated["password_hash"] = password_hash
        return {**existing_user, "password_hash": password_hash}

    async def update_last_login(user_id):
        updated["user_id"] = user_id

    monkeypatch.setattr(
        auth.settings,
        "eternia_bridge_secret",
        BRIDGE_SECRET,
    )
    monkeypatch.setattr(auth.user_repository, "get_by_email", get_by_email)
    monkeypatch.setattr(
        auth.user_repository,
        "update_password_hash",
        update_password_hash,
    )
    monkeypatch.setattr(
        auth.user_repository,
        "update_last_login",
        update_last_login,
    )

    response = await auth.sync_bridge_account(
        build_payload(build_signature())
    )

    assert response.user.id == "existing-user-id"
    assert updated["email"] == EMAIL
    assert updated["user_id"] == "existing-user-id"
    assert verify_password(build_signature(), updated["password_hash"])


@pytest.mark.anyio
async def test_bridge_sync_rejects_invalid_signature_before_lookup(monkeypatch):
    monkeypatch.setattr(
        auth.settings,
        "eternia_bridge_secret",
        BRIDGE_SECRET,
    )

    async def unexpected_lookup(_email):
        raise AssertionError("Invalid signatures must not query user data.")

    monkeypatch.setattr(
        auth.user_repository,
        "get_by_email",
        unexpected_lookup,
    )

    with pytest.raises(HTTPException) as exc_info:
        await auth.sync_bridge_account(build_payload("0" * 64))

    assert exc_info.value.status_code == 401


@pytest.mark.anyio
async def test_bridge_sync_is_disabled_without_shared_secret(monkeypatch):
    monkeypatch.setattr(auth.settings, "eternia_bridge_secret", None)

    with pytest.raises(HTTPException) as exc_info:
        await auth.sync_bridge_account(build_payload(build_signature()))

    assert exc_info.value.status_code == 503
