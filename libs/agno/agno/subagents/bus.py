"""Session-scoped event bus & inbox abstraction for `agno.subagents`."""

from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass, field
from typing import Protocol

from agno.subagents.config import SubagentMessage, SubagentRecord


@dataclass
class SessionState:
    """Isolates subagent registries, inboxes, and condition variables per Main Agent session."""

    subagents: dict[str, SubagentRecord] = field(default_factory=dict)
    main_inbox: deque[SubagentMessage] = field(default_factory=deque)
    unread_by_subagent: dict[str, int] = field(default_factory=dict)
    bus_condition: asyncio.Condition = field(default_factory=asyncio.Condition)
    bus_seq: int = 0


class SubagentBus(Protocol):
    """Protocol allowing drop-in replacement with Redis/Postgres buses for durable multi-replica AgentOS."""

    def get_session(self, session_id: str) -> SessionState: ...
    def peek_session(self, session_id: str) -> SessionState | None: ...
    async def notify(self, session_id: str) -> None: ...


class InMemorySubagentBus:
    """Default single-process async event bus backed by `asyncio.Condition`."""

    def __init__(self) -> None:
        self._sessions: dict[str, SessionState] = {}

    def get_session(self, session_id: str) -> SessionState:
        if session_id not in self._sessions:
            self._sessions[session_id] = SessionState()
        return self._sessions[session_id]

    def peek_session(self, session_id: str) -> SessionState | None:
        """Read-only lookup: returns None instead of creating state for unknown sessions."""
        return self._sessions.get(session_id)

    async def notify(self, session_id: str) -> None:
        state = self.get_session(session_id)
        async with state.bus_condition:
            state.bus_seq += 1
            state.bus_condition.notify_all()
