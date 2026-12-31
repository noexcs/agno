"""Core configuration, schemas, and runtime state dataclasses for `agno.subagents`."""

from __future__ import annotations

import asyncio
import time
from collections import deque
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Literal, Sequence

from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from agno.agent import Agent
    from agno.models.base import Model
    from agno.tools.function import Function
    from agno.tools.toolkit import Toolkit

MessageMode = Literal["steer", "followup"]
AgentStatus = Literal["running", "stopped", "failed"]
TrajectoryEventType = Literal[
    "thought",
    "tool_call",
    "tool_result",
    "message_in",
    "message_out",
    "lifecycle",
    "output",
]

# Cap per-subagent trajectory retention for long-lived AgentOS processes (oldest steps dropped).
MAX_TRAJECTORY_EVENTS = 1000


@dataclass
class SubagentConfig:
    """
    Declarative configuration for `Agent(..., subagents=...)`.
    Mirrors `Team(members=[...])` ergonomics while enabling async dynamic spawning.
    """

    members: Sequence["Agent"] = ()
    allow_adhoc: bool = True
    default_model: "Model | str | None" = None
    default_tools: Sequence["Toolkit | Callable[..., Any] | Function | dict[str, Any]"] = ()
    default_instructions: str | list[str] | None = None
    max_concurrent: int = 8
    default_wait_timeout: float | None = 120.0
    cascade_stop_on_cancel: bool = True

    def member_map(self) -> dict[str, "Agent"]:
        mapping: dict[str, "Agent"] = {}
        for agent in self.members:
            key = agent.name or agent.id
            if not key:
                raise ValueError("Every predefined member Agent in `members` must define `name` or `id`.")
            if key in mapping:
                raise ValueError(f"Duplicate predefined member `{key}` in `SubagentConfig.members`.")
            mapping[key] = agent
        return mapping


class SubagentTaskSpec(BaseModel):
    """Tool-call schema for each item in `spawn_subagents(tasks=[...])`."""

    name: str = Field(
        ...,
        description="Unique subagent instance identifier within the current session, e.g. 'researcher_pg'.",
    )
    member: str | None = Field(
        default=None,
        description=(
            "Optional predefined member template name (e.g. 'researcher'). "
            "Inherits that member's model, tools, knowledge, and instructions; omit for an ad-hoc subagent."
        ),
    )
    task_instruction: str = Field(..., description="Dedicated task instruction for this subagent instance.")
    disallowed_tools: list[str] | None = Field(
        default=None,
        description="Optional tool name blacklist applied on top of the member's (or default) toolset.",
    )


@dataclass
class SubagentMessage:
    name: str
    mode: MessageMode
    message: str
    expect_reply: bool = False
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "mode": self.mode,
            "message": self.message,
            "expect_reply": self.expect_reply,
        }


@dataclass
class TrajectoryEvent:
    step: int
    timestamp: float
    type: TrajectoryEventType
    content: Any

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "timestamp": self.timestamp,
            "type": self.type,
            "content": self.content,
        }


@dataclass
class SubagentRecord:
    """Deterministic runtime handle for a spawned subagent instance."""

    name: str
    member: str | None
    agent: Any
    session_id: str
    status: AgentStatus = "running"
    current_step: int = 0
    last_event: str = "spawned"
    final_output: str | None = None
    error: str | None = None
    current_run_id: str | None = None
    in_tool_call: bool = False

    steer_queue: deque[str] = field(default_factory=deque)
    followup_queue: deque[str] = field(default_factory=deque)
    trajectory: list[TrajectoryEvent] = field(default_factory=list)
    task: asyncio.Task[None] | None = None

    def append_event(
        self,
        event_type: TrajectoryEventType,
        content: Any,
        last_event_label: str | None = None,
    ) -> None:
        self.current_step += 1
        self.trajectory.append(
            TrajectoryEvent(
                step=self.current_step,
                timestamp=time.time(),
                type=event_type,
                content=content,
            )
        )
        if last_event_label:
            self.last_event = last_event_label
        if len(self.trajectory) > MAX_TRAJECTORY_EVENTS:
            del self.trajectory[: len(self.trajectory) - MAX_TRAJECTORY_EVENTS]
