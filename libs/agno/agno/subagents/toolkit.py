"""Agno Toolkits exposing the 6 Main Agent tools and 1 Subagent communication tool."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from agno.run import RunContext
from agno.subagents.config import AgentStatus, MessageMode, SubagentTaskSpec
from agno.tools.toolkit import Toolkit

if TYPE_CHECKING:
    from agno.subagents.manager import SubagentManager


class MainSubagentToolkit(Toolkit):
    """6 orchestration tools attached to the Main Agent."""

    def __init__(self, manager: "SubagentManager") -> None:
        self._mgr = manager
        super().__init__(
            name="main_subagent_tools",
            tools=[
                self.spawn_subagents,
                self.list_subagents,
                self.stop_subagent,
                self.send_to_subagent,
                self.get_subagent_trajectory,
                self.wait_for_subagents,
            ],
        )

    async def spawn_subagents(
        self,
        tasks: list[SubagentTaskSpec],
        inherit_context: bool = False,
        shared_context: str | None = None,
        run_context: RunContext | None = None,
    ) -> str:
        """
        Batch-create and asynchronously launch one or more subagents (from predefined members or ad-hoc).

        Args:
            tasks: List of subagent task specs (`name` must be unique in the session; set `member` to use a predefined specialist).
            inherit_context: If True, forks the Main Agent's conversation context into each subagent.
            shared_context: Optional shared background, constraints, or summary injected to all subagents in this batch.
        """
        parsed_tasks = [t if isinstance(t, SubagentTaskSpec) else SubagentTaskSpec.model_validate(t) for t in tasks]
        summaries = await self._mgr.spawn_subagents(
            tasks=parsed_tasks,
            inherit_context=inherit_context,
            shared_context=shared_context,
            run_context=run_context,
        )
        return json.dumps(summaries, ensure_ascii=False)

    def list_subagents(
        self,
        statuses: list[AgentStatus] | None = None,
        run_context: RunContext | None = None,
    ) -> str:
        """Non-blocking overview of all (or status-filtered) subagents in the current session."""
        sid = getattr(run_context, "session_id", None)
        return json.dumps(self._mgr.list_subagents(statuses=statuses, session_id=sid), ensure_ascii=False)

    async def stop_subagent(
        self,
        name: str,
        reason: str | None = None,
        run_context: RunContext | None = None,
    ) -> str:
        """Force-stop a running subagent, preserving its session snapshot and setting status to 'stopped'."""
        sid = getattr(run_context, "session_id", None)
        result = await self._mgr.stop_subagent(name=name, reason=reason, session_id=sid)
        return json.dumps(result, ensure_ascii=False)

    async def send_to_subagent(
        self,
        name: str,
        message: str,
        mode: MessageMode = "followup",
        run_context: RunContext | None = None,
    ) -> str:
        """Send a message, append instructions, or wake a stopped/failed subagent."""
        sid = getattr(run_context, "session_id", None)
        uid = getattr(run_context, "user_id", None)
        result = await self._mgr.send_to_subagent(name=name, message=message, mode=mode, session_id=sid, user_id=uid)
        return json.dumps(result, ensure_ascii=False)

    def get_subagent_trajectory(
        self,
        name: str,
        include_thoughts: bool = False,
        from_step: int = 0,
        limit: int | None = None,
        run_context: RunContext | None = None,
    ) -> str:
        """Read full or incremental execution trajectory for a subagent."""
        sid = getattr(run_context, "session_id", None)
        result = self._mgr.get_subagent_trajectory(
            name=name,
            include_thoughts=include_thoughts,
            from_step=from_step,
            limit=limit,
            session_id=sid,
        )
        return json.dumps(result, ensure_ascii=False)

    async def wait_for_subagents(
        self,
        names: list[str],
        min_completed: int = 1,
        timeout_seconds: float | None = None,
        run_context: RunContext | None = None,
    ) -> str:
        """
        Block until at least `min_completed` subagents in `names` reach 'stopped'/'failed',
        OR any subagent (even outside `names`) sends a 'steer'/'followup' message,
        OR timeout elapses.
        """
        sid = getattr(run_context, "session_id", None)
        result = await self._mgr.wait_for_subagents(
            names=names,
            min_completed=min_completed,
            timeout_seconds=timeout_seconds,
            session_id=sid,
        )
        return json.dumps(result, ensure_ascii=False)


class SubagentCommsToolkit(Toolkit):
    """Single `send_to_main` communication tool attached to each Subagent."""

    def __init__(self, manager: "SubagentManager", parent_session_id: str, subagent_name: str) -> None:
        self._mgr = manager
        self._parent_session_id = parent_session_id
        self._subagent_name = subagent_name
        super().__init__(name="subagent_comms_tools", tools=[self.send_to_main])

    async def send_to_main(
        self,
        message: str,
        mode: MessageMode = "followup",
        expect_reply: bool = False,
    ) -> str:
        """Send a progress report, result, or clarification request to the Main Agent."""
        result = await self._mgr.send_to_main(
            parent_session_id=self._parent_session_id,
            subagent_name=self._subagent_name,
            message=message,
            mode=mode,
            expect_reply=expect_reply,
        )
        return json.dumps(result, ensure_ascii=False)
