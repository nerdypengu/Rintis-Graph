"""Chat session management and continuous multi-turn chat backed by Postgres + Redis."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy import desc, select
from sqlalchemy.ext.asyncio import AsyncSession

from auth import get_current_user
from config import HISTORY_WINDOW
from db import AsyncSessionLocal, get_db
from models import ChatMessage, ChatSession, User
from orchestrator import orchestrator
from redis_store import (
    append_cached_turns,
    check_and_increment_chat_rate_limit,
    clear_cached_history,
    get_cached_history,
    set_cached_history,
)

router = APIRouter(prefix="/chats", tags=["Chats"])


class CreateSessionRequest(BaseModel):
    title: str | None = Field(default=None, max_length=255)
    lab_filter: str | None = Field(default=None, max_length=120)


class UpdateSessionRequest(BaseModel):
    title: str | None = Field(default=None, min_length=1, max_length=255)
    lab_filter: str | None = Field(default=None, max_length=120)


class SendMessageRequest(BaseModel):
    message: str = Field(
        ...,
        min_length=1,
        examples=["Saya tertarik dengan lab IKTI, siapa dosen yang cocok untuk topik keamanan IoT?"],
    )
    lab_filter: str | None = Field(
        default=None,
        description="Optional manual override; leave null to auto-detect lab from the user's prompt.",
    )
    include_thinking: bool | None = Field(
        default=None,
        description="null = auto, true = force thinking on, false = force off.",
    )


class MessageOut(BaseModel):
    id: str
    role: str
    content: str
    tools_used: list[dict[str, Any]] | None = None
    thinking_used: bool = False
    thinking_reason: str | None = None
    created_at: datetime


class SessionOut(BaseModel):
    id: str
    title: str
    lab_filter: str | None = None
    created_at: datetime
    updated_at: datetime


class SessionDetailOut(SessionOut):
    messages: list[MessageOut]


class ChatTurnResponse(BaseModel):
    session: SessionOut
    user_message: MessageOut
    assistant_message: MessageOut


def _session_out(s: ChatSession) -> SessionOut:
    return SessionOut(
        id=str(s.id),
        title=s.title,
        lab_filter=s.lab_filter,
        created_at=s.created_at,
        updated_at=s.updated_at,
    )


def _msg_out(m: ChatMessage) -> MessageOut:
    return MessageOut(
        id=str(m.id),
        role=m.role,
        content=m.content,
        tools_used=m.tools_used,
        thinking_used=m.thinking_used,
        thinking_reason=m.thinking_reason,
        created_at=m.created_at,
    )


async def _get_owned_session(
    session_id: str,
    user: User,
    db: AsyncSession,
) -> ChatSession:
    try:
        sid = uuid.UUID(session_id)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Chat session not found") from exc

    session = (
        await db.execute(
            select(ChatSession).where(ChatSession.id == sid, ChatSession.user_id == user.id)
        )
    ).scalar_one_or_none()
    if session is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Chat session not found")
    return session


async def _load_recent_history(session_id: str, db: AsyncSession) -> list[dict[str, str]]:
    """Read hot sliding window from Redis; on cache miss, reload from Postgres and warm Redis."""
    cached = await get_cached_history(session_id)
    if cached is not None:
        return cached

    sid = uuid.UUID(session_id)
    rows = (
        await db.execute(
            select(ChatMessage)
            .where(ChatMessage.session_id == sid)
            .order_by(desc(ChatMessage.created_at))
            .limit(HISTORY_WINDOW)
        )
    ).scalars().all()

    turns = [{"role": m.role, "content": m.content} for m in reversed(rows)]
    if turns:
        await set_cached_history(session_id, turns)
    return turns


def _auto_title(message: str) -> str:
    clean = " ".join(message.strip().split())
    return clean if len(clean) <= 60 else clean[:57] + "..."


@router.post("", response_model=SessionOut, status_code=status.HTTP_201_CREATED)
async def create_session(
    body: CreateSessionRequest,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> SessionOut:
    """Create a new persistent chat session for the logged-in user."""
    session = ChatSession(
        user_id=user.id,
        title=(body.title.strip() if body.title else "New Chat"),
        lab_filter=body.lab_filter,
    )
    db.add(session)
    await db.commit()
    await db.refresh(session)
    return _session_out(session)


@router.get("", response_model=list[SessionOut])
async def list_sessions(
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> list[SessionOut]:
    """List all chat sessions belonging to the logged-in user (newest updated first)."""
    rows = (
        await db.execute(
            select(ChatSession)
            .where(ChatSession.user_id == user.id)
            .order_by(desc(ChatSession.updated_at))
        )
    ).scalars().all()
    return [_session_out(s) for s in rows]


@router.get("/{session_id}", response_model=SessionDetailOut)
async def get_session(
    session_id: str,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> SessionDetailOut:
    """Fetch a chat session and its full message history from Postgres."""
    session = await _get_owned_session(session_id, user, db)
    msgs = (
        await db.execute(
            select(ChatMessage)
            .where(ChatMessage.session_id == session.id)
            .order_by(ChatMessage.created_at)
        )
    ).scalars().all()
    return SessionDetailOut(
        **_session_out(session).model_dump(),
        messages=[_msg_out(m) for m in msgs],
    )


@router.patch("/{session_id}", response_model=SessionOut)
async def update_session(
    session_id: str,
    body: UpdateSessionRequest,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> SessionOut:
    """Rename a chat session or change its default lab filter."""
    session = await _get_owned_session(session_id, user, db)
    if body.title is not None:
        session.title = body.title.strip()
    if body.lab_filter is not None:
        session.lab_filter = body.lab_filter or None
    session.updated_at = datetime.now(timezone.utc)
    await db.commit()
    await db.refresh(session)
    return _session_out(session)


@router.delete("/{session_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_session(
    session_id: str,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> None:
    """Delete a chat session from Postgres and clear its Redis history cache."""
    session = await _get_owned_session(session_id, user, db)
    await db.delete(session)
    await db.commit()
    await clear_cached_history(session_id)


async def _enforce_chat_rate_limit(user: User) -> None:
    allowed, retry_after = await check_and_increment_chat_rate_limit(str(user.id))
    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=f"Rate limit exceeded. Please wait {retry_after} seconds before sending another message.",
            headers={"Retry-After": str(retry_after)},
        )


@router.post("/{session_id}/messages", response_model=ChatTurnResponse)
async def send_message(
    session_id: str,
    body: SendMessageRequest,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> ChatTurnResponse:
    """Send a continuous chat message: loads Redis/Postgres history, calls agent, persists both turns."""
    session = await _get_owned_session(session_id, user, db)
    await _enforce_chat_rate_limit(user)
    history = await _load_recent_history(session_id, db)
    effective_lab = body.lab_filter if body.lab_filter is not None else session.lab_filter

    try:
        agent_data = await orchestrator.chat(
            message=body.message,
            lab_filter=effective_lab,
            history=history,
            include_thinking=body.include_thinking,
        )
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Orchestrator error: {exc}",
        ) from exc

    now = datetime.now(timezone.utc)
    user_msg = ChatMessage(
        session_id=session.id,
        role="user",
        content=body.message,
        created_at=now,
    )
    assistant_msg = ChatMessage(
        session_id=session.id,
        role="assistant",
        content=agent_data["reply"],
        tools_used=agent_data.get("tools_used", []),
        thinking_used=bool(agent_data.get("thinking_used", False)),
        thinking_reason=agent_data.get("thinking_reason"),
        created_at=datetime.now(timezone.utc),
    )

    if session.title == "New Chat":
        session.title = _auto_title(body.message)
    session.updated_at = assistant_msg.created_at

    db.add_all([user_msg, assistant_msg])
    await db.commit()
    await db.refresh(user_msg)
    await db.refresh(assistant_msg)
    await db.refresh(session)

    await append_cached_turns(
        session_id,
        [
            {"role": "user", "content": user_msg.content},
            {"role": "assistant", "content": assistant_msg.content},
        ],
    )

    return ChatTurnResponse(
        session=_session_out(session),
        user_message=_msg_out(user_msg),
        assistant_message=_msg_out(assistant_msg),
    )


@router.post("/{session_id}/messages/stream")
async def send_message_stream(
    session_id: str,
    body: SendMessageRequest,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> StreamingResponse:
    """Stream continuous chat events (SSE) and persist turns on completion."""
    session = await _get_owned_session(session_id, user, db)
    await _enforce_chat_rate_limit(user)
    history = await _load_recent_history(session_id, db)
    effective_lab = body.lab_filter if body.lab_filter is not None else session.lab_filter

    async def sse_proxy():
        done_payload: dict[str, Any] | None = None
        try:
            async for ev in orchestrator.stream_chat(
                message=body.message,
                lab_filter=effective_lab,
                history=history,
                include_thinking=body.include_thinking,
            ):
                if ev["event"] == "done":
                    done_payload = ev["data"]
                yield f"event: {ev['event']}\ndata: {json.dumps(ev['data'], ensure_ascii=False)}\n\n"
        except Exception as exc:
            yield f"event: error\ndata: {json.dumps({'detail': str(exc)})}\n\n"
            return

        if done_payload and done_payload.get("reply") is not None:
            async with AsyncSessionLocal() as save_db:
                saved_session = (
                    await save_db.execute(select(ChatSession).where(ChatSession.id == session.id))
                ).scalar_one_or_none()
                if saved_session is not None:
                    now = datetime.now(timezone.utc)
                    u_msg = ChatMessage(
                        session_id=saved_session.id,
                        role="user",
                        content=body.message,
                        created_at=now,
                    )
                    a_msg = ChatMessage(
                        session_id=saved_session.id,
                        role="assistant",
                        content=done_payload["reply"],
                        tools_used=done_payload.get("tools_used", []),
                        thinking_used=bool(done_payload.get("thinking_used", False)),
                        thinking_reason=done_payload.get("thinking_reason"),
                        created_at=datetime.now(timezone.utc),
                    )
                    if saved_session.title == "New Chat":
                        saved_session.title = _auto_title(body.message)
                    saved_session.updated_at = a_msg.created_at
                    save_db.add_all([u_msg, a_msg])
                    await save_db.commit()

                    await append_cached_turns(
                        session_id,
                        [
                            {"role": "user", "content": u_msg.content},
                            {"role": "assistant", "content": a_msg.content},
                        ],
                    )

    return StreamingResponse(sse_proxy(), media_type="text/event-stream")
