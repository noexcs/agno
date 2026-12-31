"""Core session-scoped `SubagentManager` runtime for Agno v3.3.x."""

from __future__ import annotations

import asyncio
import copy
import inspect
import time
import weakref
from typing import TYPE_CHECKING, Any, Callable, Literal, Sequence

from agno.db.base import AsyncBaseDb, BaseDb
from agno.db.in_memory import InMemoryDb
from agno.run import RunContext
from agno.run.agent import (
    RunCancelledEvent,
    RunCompletedEvent,
    RunContentEvent,
    RunErrorEvent,
    RunOutput,
    RunPausedEvent,
    RunStartedEvent,
    ToolCallCompletedEvent,
    ToolCallStartedEvent,
)
from agno.run.concurrency import background_run_slot
from agno.subagents.bus import InMemorySubagentBus, SessionState, SubagentBus
from agno.subagents.config import (
    AgentStatus,
    MessageMode,
    SubagentConfig,
    SubagentMessage,
    SubagentRecord,
    SubagentTaskSpec,
)
from agno.subagents.events import (
    SubagentMessageEvent,
    SubagentSpawnedEvent,
    SubagentStoppedEvent,
)
from agno.subagents.toolkit import SubagentCommsToolkit
from agno.tools.function import Function
from agno.tools.toolkit import Toolkit

if TYPE_CHECKING:
    from agno.agent import Agent

_LIVE_MANAGERS: "weakref.WeakSet[SubagentManager]" = weakref.WeakSet()


def _describe_tool_names(tools: Sequence[Any] | None) -> list[str]:
    if not tools:
        return []
    names: list[str] = []
    for item in tools:
        if isinstance(item, Toolkit):
            fn_names = list(getattr(item, "functions", {}).keys()) + list(getattr(item, "async_functions", {}).keys())
            names.extend(fn_names or [item.name])
        elif isinstance(item, Function):
            names.append(item.name)
        elif isinstance(item, dict):
            n = item.get("name") or item.get("function", {}).get("name")
            if n:
                names.append(str(n))
        elif callable(item):
            names.append(getattr(item, "__name__", "callable"))
    return sorted(set(names))


def filter_agno_tools(
    base_tools: Sequence[Toolkit | Callable[..., Any] | Function | dict[str, Any]],
    disallowed_tools: Sequence[str] | None,
) -> list[Toolkit | Callable[..., Any] | Function | dict[str, Any]]:
    """Applies a tool-name blacklist across Agno Toolkit, Function, Callable, and raw dict specs."""
    if not disallowed_tools:
        return list(base_tools)

    blocked = set(disallowed_tools)
    filtered: list[Any] = []

    for item in base_tools:
        if isinstance(item, Toolkit):
            if item.name in blocked:
                continue
            tk_copy = copy.copy(item)
            if hasattr(tk_copy, "functions") and isinstance(tk_copy.functions, dict):
                tk_copy.functions = {k: v for k, v in tk_copy.functions.items() if k not in blocked}
            if hasattr(tk_copy, "async_functions") and isinstance(tk_copy.async_functions, dict):
                tk_copy.async_functions = {k: v for k, v in tk_copy.async_functions.items() if k not in blocked}
            filtered.append(tk_copy)
        elif isinstance(item, Function):
            if item.name not in blocked:
                filtered.append(item)
        elif isinstance(item, dict):
            name = item.get("name") or item.get("function", {}).get("name")
            if name not in blocked:
                filtered.append(item)
        elif callable(item):
            if getattr(item, "__name__", None) not in blocked:
                filtered.append(item)
        else:
            filtered.append(item)

    return filtered


def _inherited_context_text(messages: Sequence[Any] | None) -> str:
    """Render the parent run's user/assistant messages once, excluding system/developer prompts."""
    if not messages:
        return ""
    lines: list[str] = []
    for msg in messages:
        role = getattr(msg, "role", None)
        if role not in ("user", "assistant"):
            continue
        content = getattr(msg, "content", None)
        if content is None:
            continue
        text = content if isinstance(content, str) else str(content)
        if text.strip():
            lines.append(f"{role}: {text}")
    return "\n".join(lines)


def _clone_agent_from_template(
    *,
    template: "Agent | None",
    instance_name: str,
    fallback_model: Any,
    fallback_tools: Sequence[Any],
    fallback_instructions: str | list[str] | None,
    comms_toolkit: Toolkit,
    disallowed_tools: Sequence[str] | None,
    shared_context: str | None,
    db: BaseDb | AsyncBaseDb,
    session_id: str,
    user_id: str | None,
    parent_session_id: str,
) -> "Agent":
    """Clones a predefined Agno `Agent` member template or constructs an ad-hoc worker Agent."""
    from agno.agent import Agent

    system_preamble: list[str] = [
        f"You are subagent `{instance_name}` working under the Main Agent.",
        "Use `send_to_main` to report progress, escalate blockers, or ask for clarification.",
        "If you need a reply before proceeding, call `send_to_main(..., expect_reply=True)` "
        "and finish your turn; the Main Agent will wake you with `send_to_subagent`.",
    ]

    if template is not None:
        model = template.model or fallback_model
        raw_tools = template.tools if isinstance(template.tools, list) else list(fallback_tools)
        base_instr = template.instructions
        role = template.role
        description = template.description
        knowledge = template.knowledge
        skills = getattr(template, "skills", None)
        reasoning_model = template.reasoning_model
        markdown = template.markdown
        add_datetime = template.add_datetime_to_context
        existing_hooks = list(template.tool_hooks or [])
    else:
        model = fallback_model
        raw_tools = list(fallback_tools)
        base_instr = fallback_instructions
        role = None
        description = None
        knowledge = None
        skills = None
        reasoning_model = None
        markdown = False
        add_datetime = False
        existing_hooks = []

    merged_instructions: list[str] = list(system_preamble)
    if isinstance(base_instr, str) and base_instr:
        merged_instructions.append(base_instr)
    elif isinstance(base_instr, list):
        merged_instructions.extend(base_instr)

    if shared_context:
        merged_instructions.append(f"Shared context from Main Agent:\n{shared_context}")

    filtered_tools = filter_agno_tools(raw_tools, disallowed_tools)

    return Agent(
        name=instance_name,
        role=role,
        description=description,
        model=model,
        reasoning_model=reasoning_model,
        db=db,
        session_id=session_id,
        user_id=user_id,
        add_history_to_context=True,
        instructions=merged_instructions,
        tools=[comms_toolkit, *filtered_tools],
        tool_hooks=existing_hooks,
        knowledge=knowledge,  # type: ignore[arg-type]
        skills=skills,
        markdown=markdown,
        add_datetime_to_context=add_datetime,
        metadata={
            "parent_session_id": parent_session_id,
            "subagent_name": instance_name,
            "member_template": (template.name or template.id) if template is not None else None,
        },
    )


class SubagentManager:
    """Session-scoped orchestrator attached to an Agno `Agent` when `subagents` is enabled."""

    def __init__(
        self,
        *,
        config: SubagentConfig,
        default_model: Any,
        db: BaseDb | AsyncBaseDb | None = None,
        bus: SubagentBus | None = None,
        semaphore: asyncio.Semaphore | None = None,
        event_callback: Callable[[Any], Any] | None = None,
        default_session_id: str = "main-session",
        default_user_id: str | None = None,
    ) -> None:
        self.config = config
        self.default_model = config.default_model or default_model
        self.db: BaseDb | AsyncBaseDb = db or InMemoryDb()
        self.bus: SubagentBus = bus or InMemorySubagentBus()
        # Created lazily inside the running loop (avoids a 3.9 loop-binding issue at import time).
        self._semaphore = semaphore
        self._max_concurrent = max(1, config.max_concurrent)
        self._event_callback = event_callback
        self.default_session_id = default_session_id
        self.default_user_id = default_user_id

        self._members: dict[str, Agent] = config.member_map()
        self._main_agent: "Agent | None" = None
        # Sessions this manager has touched (for cancel cascade and event routing).
        self._sessions_touched: set[str] = set()
        # Main-agent run ids that spawned subagents (for cancel cascade).
        self._main_run_ids: set[str] = set()
        # Main run id -> sessions that spawned subagents under it (scopes cancellation).
        self._run_sessions: dict[str, set[str]] = {}
        # Weak refs to the latest run context per main session (for event attachment).
        self._run_contexts: dict[str, Any] = {}
        _LIVE_MANAGERS.add(self)

    def _get_semaphore(self) -> asyncio.Semaphore:
        if self._semaphore is None:
            self._semaphore = asyncio.Semaphore(self._max_concurrent)
        return self._semaphore

    def bind_main_agent(self, agent: "Agent") -> None:
        self._main_agent = agent

    def __deepcopy__(self, memo: dict[int, Any]) -> "SubagentManager":
        """AgentOS deep-copies an Agent per request; the runtime (bus, state, tasks) must stay shared."""
        return self

    def _resolve_session(self, session_id: str | None) -> tuple[str, SessionState]:
        sid = session_id or (self._main_agent.session_id if self._main_agent else None) or self.default_session_id
        self._sessions_touched.add(sid)
        return sid, self.bus.get_session(sid)

    def _peek_session(self, session_id: str | None) -> tuple[str, SessionState | None]:
        """Read-only session lookup: never creates or stores a SessionState for unknown sessions."""
        sid = session_id or (self._main_agent.session_id if self._main_agent else None) or self.default_session_id
        peek = getattr(self.bus, "peek_session", None)
        if peek is not None:
            return sid, peek(sid)
        if sid in self._sessions_touched:
            return sid, self.bus.get_session(sid)
        return sid, None

    async def _emit(self, event: Any) -> None:
        if self._event_callback is not None:
            res = self._event_callback(event)
            if asyncio.iscoroutine(res):
                await res
            return
        # Attach the event to the live main-run output when one is available.
        sid = getattr(event, "parent_session_id", None)
        rc_ref = self._run_contexts.get(sid) if sid else None
        rc = rc_ref() if callable(rc_ref) and rc_ref.__class__.__name__ == "ReferenceType" else None
        if rc is not None:
            try:
                output = rc._reference_output()
                events = getattr(output, "events", None)
                if isinstance(events, list):
                    events.append(event)
            except Exception:
                pass

    def _release_run_links(self, sid: str) -> None:
        for run_id in list(self._run_sessions.keys()):
            sessions = self._run_sessions[run_id]
            sessions.discard(sid)
            if not sessions:
                self._run_sessions.pop(run_id, None)
                self._main_run_ids.discard(run_id)

    def build_member_directory_prompt(self) -> str:
        if not self._members:
            return (
                "No predefined subagent members are registered; spawn ad-hoc subagents by omitting `member` "
                "and providing a unique `name` and clear `task_instruction`."
            )

        lines = ["Available predefined subagent members (pass via `tasks[].member`):"]
        for key, tmpl in self._members.items():
            role_desc = tmpl.role or tmpl.description or "General specialist"
            tool_names = _describe_tool_names(tmpl.tools if isinstance(tmpl.tools, list) else None)
            tools_hint = f" | tools: {', '.join(tool_names)}" if tool_names else ""
            lines.append(f"- `{key}`: {role_desc}{tools_hint}")

        if self.config.allow_adhoc:
            lines.append("You may also omit `member` to spawn a generic ad-hoc subagent.")
        else:
            lines.append("Ad-hoc subagents are disabled; every spawned task MUST specify a valid `member` above.")
        return "\n".join(lines)

    # -----------------------------------------------------------------------
    # Inbox & Tool Hooks
    # -----------------------------------------------------------------------

    def _drain_main_inbox(self, state: SessionState) -> list[SubagentMessage]:
        msgs: list[SubagentMessage] = []
        while state.main_inbox:
            msg = state.main_inbox.popleft()
            msgs.append(msg)
            state.unread_by_subagent[msg.name] = max(0, state.unread_by_subagent.get(msg.name, 1) - 1)
        return msgs

    def drain_main_inbox_as_text(self, session_id: str | None = None) -> str:
        _, state = self._resolve_session(session_id)
        msgs = self._drain_main_inbox(state)
        if not msgs:
            return ""
        lines = ["[AUTO-DRAINED SUBAGENT MESSAGES]"]
        for m in msgs:
            reply_hint = " (expect_reply=True)" if m.expect_reply else ""
            lines.append(f"- [{m.mode.upper()}] from `{m.name}`{reply_hint}: {m.message}")
        return "\n".join(lines)

    def _after_main_tool(self, function_name: str | None, result: Any, run_context: RunContext | None) -> Any:
        if function_name == "wait_for_subagents":
            return result

        sid = getattr(run_context, "session_id", None)
        inbox_block = self.drain_main_inbox_as_text(session_id=sid)
        if not inbox_block:
            return result

        if isinstance(result, str):
            return f"{result}\n\n{inbox_block}"
        return {"tool_result": result, "inbox_messages": inbox_block}

    def main_tool_hook(
        self,
        function_name: str | None = None,
        function_call: Callable[..., Any] | None = None,
        arguments: dict[str, Any] | None = None,
        run_context: RunContext | None = None,
    ) -> Any:
        """Post-tool hook on the Main Agent: drain unread subagent messages into the tool result.

        Works for both sync and async tool chains: a sync hook returns a coroutine when the
        wrapped tool is async, and Agno's async hook wrapper awaits it.
        """
        assert function_call is not None
        result = function_call(**(arguments or {}))
        if inspect.isawaitable(result):

            async def _finish() -> Any:
                value = await result
                return self._after_main_tool(function_name, value, run_context)

            return _finish()
        return self._after_main_tool(function_name, result, run_context)

    def _apply_steer_to_result(self, rec: SubagentRecord, result: Any) -> Any:
        if not rec.steer_queue:
            return result
        steers: list[str] = []
        while rec.steer_queue:
            steers.append(rec.steer_queue.popleft())
        steer_text = "\n".join(f"[STEER FROM MAIN]: {s}" for s in steers)
        rec.append_event("message_in", {"mode": "steer", "injected_at": "tool_safe_point", "messages": steers})
        if isinstance(result, str):
            return f"{result}\n\n{steer_text}"
        return {"tool_result": result, "steer_from_main": steers}

    def _make_subagent_tool_hook(self, rec: SubagentRecord) -> Callable[..., Any]:
        """Subagent tool hook: inject queued steers at the next tool safe point."""

        def _subagent_tool_hook(
            function_name: str | None = None,
            function_call: Callable[..., Any] | None = None,
            arguments: dict[str, Any] | None = None,
        ) -> Any:
            assert function_call is not None
            rec.in_tool_call = True
            try:
                result = function_call(**(arguments or {}))
            except BaseException:
                rec.in_tool_call = False
                raise

            if inspect.isawaitable(result):

                async def _finish_async() -> Any:
                    try:
                        value = await result
                    finally:
                        rec.in_tool_call = False
                    return self._apply_steer_to_result(rec, value)

                return _finish_async()

            rec.in_tool_call = False
            return self._apply_steer_to_result(rec, result)

        return _subagent_tool_hook

    # -----------------------------------------------------------------------
    # Public Orchestration Operations
    # -----------------------------------------------------------------------

    def _summarize(self, state: SessionState, rec: SubagentRecord) -> dict[str, Any]:
        return {
            "name": rec.name,
            "member": rec.member,
            "status": rec.status,
            "current_step": rec.current_step,
            "last_event": rec.last_event,
            "unread_messages": state.unread_by_subagent.get(rec.name, 0),
        }

    async def spawn_subagents(
        self,
        tasks: list[SubagentTaskSpec],
        inherit_context: bool = False,
        shared_context: str | None = None,
        run_context: RunContext | None = None,
        session_id: str | None = None,
    ) -> list[dict[str, Any]]:
        sid, state = self._resolve_session(session_id or getattr(run_context, "session_id", None))
        user_id = getattr(run_context, "user_id", None) or self.default_user_id
        if run_context is not None:
            try:
                self._run_contexts[sid] = weakref.ref(run_context)
            except TypeError:
                pass
            run_id = getattr(run_context, "run_id", None)
            if run_id:
                self._main_run_ids.add(run_id)
                self._run_sessions.setdefault(run_id, set()).add(sid)

        incoming_names = [t.name for t in tasks]
        if len(incoming_names) != len(set(incoming_names)):
            raise ValueError("Duplicate subagent `name` found in `tasks` batch. Every name must be unique.")

        conflicts = [name for name in incoming_names if name in state.subagents]
        if conflicts:
            raise ValueError(
                f"Subagent name(s) already exist in session `{sid}`: {conflicts}. "
                "Choose a new name or call `send_to_subagent` to wake/message the existing subagent."
            )

        for spec in tasks:
            if spec.member is not None:
                if spec.member not in self._members:
                    raise ValueError(
                        f"Unknown predefined member `{spec.member}`. Available: {list(self._members.keys())}"
                    )
            elif not self.config.allow_adhoc:
                raise ValueError(
                    f"Ad-hoc subagent `{spec.name}` rejected (`allow_adhoc=False`). "
                    f"Choose a predefined member: {list(self._members.keys())}"
                )

        inherit_text = ""
        if inherit_context and run_context is not None:
            inherit_text = _inherited_context_text(getattr(run_context, "messages", None))

        created_summaries: list[dict[str, Any]] = []

        for spec in tasks:
            template = self._members.get(spec.member) if spec.member else None
            sub_session_id = f"{sid}::sub::{spec.name}"

            if inherit_context and self._main_agent is not None:
                try:
                    if isinstance(self.db, AsyncBaseDb):
                        sub_session_id = await self._main_agent.afork_session(
                            source_session_id=sid,
                            user_id=user_id,
                        )
                    else:
                        sub_session_id = self._main_agent.fork_session(
                            source_session_id=sid,
                            user_id=user_id,
                        )
                except Exception:
                    pass

            comms_toolkit = SubagentCommsToolkit(self, parent_session_id=sid, subagent_name=spec.name)
            sub_agent = _clone_agent_from_template(
                template=template,
                instance_name=spec.name,
                fallback_model=self.default_model,
                fallback_tools=self.config.default_tools,
                fallback_instructions=self.config.default_instructions,
                comms_toolkit=comms_toolkit,
                disallowed_tools=spec.disallowed_tools,
                shared_context=shared_context,
                db=self.db,
                session_id=sub_session_id,
                user_id=user_id,
                parent_session_id=sid,
            )

            rec = SubagentRecord(
                name=spec.name,
                member=spec.member,
                agent=sub_agent,
                session_id=sub_session_id,
                status="running",
                last_event="spawned",
            )
            sub_agent.tool_hooks = [*(sub_agent.tool_hooks or []), self._make_subagent_tool_hook(rec)]
            rec.append_event(
                "lifecycle",
                {
                    "event": "spawned",
                    "member": spec.member,
                    "inherit_context": inherit_context,
                    "disallowed_tools": spec.disallowed_tools,
                },
                last_event_label="spawned",
            )
            first_prompt = spec.task_instruction
            if inherit_text:
                first_prompt = (
                    "[INHERITED CONTEXT FROM MAIN AGENT]\n"
                    f"{inherit_text}\n"
                    "[/INHERITED CONTEXT]\n\n"
                    f"{spec.task_instruction}"
                )
            rec.followup_queue.append(first_prompt)

            state.subagents[spec.name] = rec
            state.unread_by_subagent.setdefault(spec.name, 0)
            rec.task = asyncio.create_task(
                self._run_subagent_loop(sid, state, rec, user_id=user_id),
                name=f"subagent:{sid}:{spec.name}",
            )
            await self._emit(
                SubagentSpawnedEvent(
                    name=rec.name,
                    member=rec.member,
                    sub_session_id=sub_session_id,
                    parent_session_id=sid,
                )
            )
            created_summaries.append(self._summarize(state, rec))

        await self.bus.notify(sid)
        return created_summaries

    def list_subagents(
        self,
        statuses: list[AgentStatus] | None = None,
        session_id: str | None = None,
    ) -> list[dict[str, Any]]:
        _, state = self._peek_session(session_id)
        if state is None:
            return []
        allowed = set(statuses) if statuses else None
        return [
            self._summarize(state, rec) for rec in state.subagents.values() if allowed is None or rec.status in allowed
        ]

    async def stop_subagent(
        self,
        name: str,
        reason: str | None = None,
        session_id: str | None = None,
    ) -> dict[str, str]:
        sid, state = self._resolve_session(session_id)
        rec = self._require_subagent(state, name)

        if rec.status != "running":
            return {"name": name, "status": rec.status, "detail": "already_not_running"}

        if rec.current_run_id:
            try:
                rec.agent.cancel_run(rec.current_run_id)
            except Exception:
                pass

        if rec.task and not rec.task.done() and rec.task is not asyncio.current_task():
            rec.task.cancel()
            try:
                await rec.task
            except asyncio.CancelledError:
                pass

        rec.status = "stopped"
        rec.current_run_id = None
        rec.in_tool_call = False
        rec.append_event("lifecycle", {"event": "stopped_by_main", "reason": reason}, last_event_label="stopped")
        await self._emit(
            SubagentStoppedEvent(
                name=rec.name,
                member=rec.member,
                status="stopped",
                final_output=rec.final_output,
                parent_session_id=sid,
            )
        )
        await self.bus.notify(sid)
        return {"name": name, "status": "stopped"}

    async def stop_all_subagents(self, session_id: str | None = None, reason: str = "parent_cancelled") -> None:
        sid, state = self._resolve_session(session_id)
        for name in [n for n, r in state.subagents.items() if r.status == "running"]:
            await self.stop_subagent(name=name, reason=reason, session_id=sid)

    async def send_to_subagent(
        self,
        name: str,
        message: str,
        mode: MessageMode = "followup",
        session_id: str | None = None,
        user_id: str | None = None,
    ) -> dict[str, str]:
        sid, state = self._resolve_session(session_id)
        rec = self._require_subagent(state, name)

        if rec.status in ("stopped", "failed"):
            rec.status = "running"
            rec.error = None
            rec.followup_queue.append(message)
            rec.append_event(
                "message_in",
                {"mode": mode, "action": "woken_up", "message": message},
                last_event_label="woken_up",
            )
            rec.task = asyncio.create_task(
                self._run_subagent_loop(sid, state, rec, user_id=user_id or self.default_user_id),
                name=f"subagent:{sid}:{rec.name}",
            )
            await self._emit(
                SubagentMessageEvent(
                    name=name,
                    direction="main_to_sub",
                    mode=mode,
                    message=message,
                    parent_session_id=sid,
                )
            )
            await self.bus.notify(sid)
            return {"name": name, "delivery_status": "woken_up"}

        if mode == "steer":
            rec.steer_queue.append(message)
            if not rec.in_tool_call and rec.current_run_id:
                try:
                    rec.agent.cancel_run(rec.current_run_id)
                except Exception:
                    pass
                rec.append_event(
                    "message_in",
                    {"mode": "steer", "injected_at": "stream_safe_point", "message": message},
                    last_event_label="message_in: steer",
                )
            await self._emit(
                SubagentMessageEvent(
                    name=name,
                    direction="main_to_sub",
                    mode="steer",
                    message=message,
                    parent_session_id=sid,
                )
            )
            return {"name": name, "delivery_status": "injected"}

        rec.followup_queue.append(message)
        rec.append_event(
            "message_in", {"mode": "followup", "message": message}, last_event_label="message_in: followup"
        )
        await self._emit(
            SubagentMessageEvent(
                name=name,
                direction="main_to_sub",
                mode="followup",
                message=message,
                parent_session_id=sid,
            )
        )
        return {"name": name, "delivery_status": "queued"}

    def get_subagent_trajectory(
        self,
        name: str,
        include_thoughts: bool = False,
        from_step: int = 0,
        limit: int | None = None,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        _, state = self._peek_session(session_id)
        rec = self._require_subagent(state or SessionState(), name)
        events = [
            ev.to_dict() for ev in rec.trajectory if ev.step >= from_step and (include_thoughts or ev.type != "thought")
        ]
        if limit is not None:
            events = events[:limit]
        return {
            "name": rec.name,
            "member": rec.member,
            "status": rec.status,
            "total_steps": rec.current_step,
            "returned_count": len(events),
            "events": events,
        }

    async def wait_for_subagents(
        self,
        names: list[str],
        min_completed: int = 1,
        timeout_seconds: float | None = None,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        _, state = self._peek_session(session_id)
        state = state or SessionState()
        for name in names:
            self._require_subagent(state, name)

        effective_timeout = self.config.default_wait_timeout if timeout_seconds is None else timeout_seconds
        target_min = max(1, min(min_completed, len(names)))
        deadline = (time.monotonic() + effective_timeout) if effective_timeout is not None else None
        wake_reason: Literal["min_completed_reached", "message_received", "timed_out"] = "timed_out"

        async with state.bus_condition:
            while True:
                if state.main_inbox:
                    wake_reason = "message_received"
                    break

                done_count = sum(1 for n in names if state.subagents[n].status in ("stopped", "failed"))
                if done_count >= target_min:
                    wake_reason = "min_completed_reached"
                    break

                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        wake_reason = "timed_out"
                        break
                    try:
                        await asyncio.wait_for(state.bus_condition.wait(), timeout=remaining)
                    except asyncio.TimeoutError:
                        wake_reason = "timed_out"
                        break
                else:
                    await state.bus_condition.wait()

        stopped_list: list[dict[str, Any]] = []
        pending_list: list[str] = []
        for n in names:
            rec = state.subagents[n]
            if rec.status in ("stopped", "failed"):
                entry: dict[str, Any] = {"name": rec.name, "member": rec.member, "status": rec.status}
                if rec.status == "failed":
                    entry["error"] = rec.error
                else:
                    entry["final_output"] = rec.final_output
                stopped_list.append(entry)
            else:
                pending_list.append(rec.name)

        messages = [m.to_dict() for m in self._drain_main_inbox(state)]
        return {
            "wake_reason": wake_reason,
            "stopped": stopped_list,
            "pending": pending_list,
            "messages": messages,
        }

    async def send_to_main(
        self,
        parent_session_id: str,
        subagent_name: str,
        message: str,
        mode: MessageMode = "followup",
        expect_reply: bool = False,
    ) -> dict[str, str]:
        sid, state = self._resolve_session(parent_session_id)
        rec = self._require_subagent(state, subagent_name)
        msg = SubagentMessage(
            name=subagent_name,
            mode=mode,
            message=message,
            expect_reply=expect_reply,
        )
        state.main_inbox.append(msg)
        state.unread_by_subagent[subagent_name] = state.unread_by_subagent.get(subagent_name, 0) + 1
        rec.append_event(
            "message_out",
            {"mode": mode, "expect_reply": expect_reply, "message": message},
            last_event_label=f"message_out: {mode}",
        )
        await self._emit(
            SubagentMessageEvent(
                name=subagent_name,
                direction="sub_to_main",
                mode=mode,
                message=message,
                expect_reply=expect_reply,
                parent_session_id=sid,
            )
        )
        await self.bus.notify(sid)
        return {"delivery_status": "injected" if mode == "steer" else "queued"}

    # -----------------------------------------------------------------------
    # Parent-run cancellation cascade
    # -----------------------------------------------------------------------

    def _stop_sessions_sync(self, sids: Sequence[str], reason: str = "parent_cancelled") -> list[str]:
        stopped_sids: list[str] = []
        for sid in list(sids):
            state = self.bus.get_session(sid)
            changed = False
            for rec in state.subagents.values():
                if rec.status != "running":
                    continue
                changed = True
                if rec.current_run_id:
                    try:
                        rec.agent.cancel_run(rec.current_run_id)
                    except Exception:
                        pass
                if rec.task and not rec.task.done():
                    rec.task.cancel()
                rec.status = "stopped"
                rec.current_run_id = None
                rec.in_tool_call = False
                rec.append_event(
                    "lifecycle", {"event": "stopped_by_parent_cancel", "reason": reason}, last_event_label="stopped"
                )
            if changed:
                stopped_sids.append(sid)
        return stopped_sids

    async def _notify_sessions(self, sids: Sequence[str]) -> None:
        for sid in sids:
            await self.bus.notify(sid)

    # -----------------------------------------------------------------------
    # Worker Loop
    # -----------------------------------------------------------------------

    async def _run_subagent_loop(
        self,
        sid: str,
        state: SessionState,
        rec: SubagentRecord,
        *,
        user_id: str | None,
    ) -> None:
        try:
            async with self._get_semaphore():
                # Share AgentOS's global run concurrency cap when one is configured.
                async with background_run_slot():
                    await self._run_subagent_loop_inner(sid, state, rec, user_id=user_id)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            rec.status = "failed"
            rec.error = f"{type(exc).__name__}: {exc}"
            rec.current_run_id = None
            rec.append_event("lifecycle", {"event": "failed", "error": rec.error}, last_event_label="failed")
            await self._emit(
                SubagentStoppedEvent(
                    name=rec.name,
                    member=rec.member,
                    status="failed",
                    error=rec.error,
                    parent_session_id=sid,
                )
            )
            await self.bus.notify(sid)
        finally:
            if not any(r.status == "running" for r in state.subagents.values()):
                self._release_run_links(sid)

    async def _run_subagent_loop_inner(
        self,
        sid: str,
        state: SessionState,
        rec: SubagentRecord,
        *,
        user_id: str | None,
    ) -> None:
        while True:
            if rec.steer_queue:
                steers: list[str] = []
                while rec.steer_queue:
                    steers.append(rec.steer_queue.popleft())
                prompt = "\n".join(f"[STEER FROM MAIN]: {s}" for s in steers)
            elif rec.followup_queue:
                prompt = rec.followup_queue.popleft()
            else:
                rec.status = "stopped"
                rec.current_run_id = None
                rec.append_event("lifecycle", {"event": "stopped"}, last_event_label="stopped")
                await self._emit(
                    SubagentStoppedEvent(
                        name=rec.name,
                        member=rec.member,
                        status="stopped",
                        final_output=rec.final_output,
                        parent_session_id=sid,
                    )
                )
                await self.bus.notify(sid)
                return

            rec.last_event = "thinking"
            content_chunks: list[str] = []
            was_cancelled_for_steer = False

            stream = rec.agent.arun(
                prompt,
                session_id=rec.session_id,
                user_id=user_id,
                stream=True,
                stream_events=True,
                yield_run_output=True,
            )

            if inspect.isawaitable(stream) and not hasattr(stream, "__aiter__"):
                stream = await stream

            async for event in stream:
                if isinstance(event, RunStartedEvent):
                    rec.current_run_id = getattr(event, "run_id", None)
                    rec.last_event = "thinking"

                elif isinstance(event, ToolCallStartedEvent):
                    tool_exec = getattr(event, "tool", None)
                    tool_name = tool_exec.tool_name if tool_exec is not None else "unknown"
                    tool_args = tool_exec.tool_args if tool_exec is not None else None
                    rec.append_event(
                        "tool_call",
                        {"tool_name": tool_name, "tool_args": tool_args},
                        last_event_label=f"tool_call: {tool_name}",
                    )

                elif isinstance(event, ToolCallCompletedEvent):
                    tool_exec = getattr(event, "tool", None)
                    tool_name = tool_exec.tool_name if tool_exec is not None else "unknown"
                    tool_res = tool_exec.result if tool_exec is not None else None
                    rec.append_event(
                        "tool_result",
                        {"tool_name": tool_name, "result": tool_res},
                        last_event_label="thinking",
                    )

                elif isinstance(event, RunContentEvent):
                    if getattr(event, "reasoning_content", None):
                        rec.append_event("thought", event.reasoning_content, last_event_label="thinking")
                    if event.content:
                        content_chunks.append(str(event.content))

                elif isinstance(event, RunCancelledEvent):
                    if rec.steer_queue:
                        was_cancelled_for_steer = True
                        rec.append_event(
                            "lifecycle",
                            {"event": "interrupted_for_steer", "partial_output": "".join(content_chunks)},
                            last_event_label="interrupted",
                        )
                        break
                    rec.status = "stopped"
                    rec.current_run_id = None
                    rec.append_event("lifecycle", {"event": "cancelled"}, last_event_label="stopped")
                    await self._emit(
                        SubagentStoppedEvent(
                            name=rec.name,
                            member=rec.member,
                            status="stopped",
                            final_output=rec.final_output,
                            parent_session_id=sid,
                        )
                    )
                    await self.bus.notify(sid)
                    return

                elif isinstance(event, RunPausedEvent):
                    err_msg = "subagent run paused for user input; HITL is not supported in subagents"
                    rec.status = "failed"
                    rec.error = err_msg
                    rec.current_run_id = None
                    rec.append_event("lifecycle", {"event": "failed", "error": err_msg}, last_event_label="failed")
                    await self._emit(
                        SubagentStoppedEvent(
                            name=rec.name,
                            member=rec.member,
                            status="failed",
                            error=err_msg,
                            parent_session_id=sid,
                        )
                    )
                    await self.bus.notify(sid)
                    aclose = getattr(stream, "aclose", None)
                    if aclose is not None:
                        try:
                            await aclose()
                        except Exception:
                            pass
                    return

                elif isinstance(event, RunErrorEvent):
                    err_msg = str(
                        getattr(event, "content", None) or getattr(event, "error", None) or "Unknown run error"
                    )
                    rec.status = "failed"
                    rec.error = err_msg
                    rec.current_run_id = None
                    rec.append_event("lifecycle", {"event": "failed", "error": err_msg}, last_event_label="failed")
                    await self._emit(
                        SubagentStoppedEvent(
                            name=rec.name,
                            member=rec.member,
                            status="failed",
                            error=err_msg,
                            parent_session_id=sid,
                        )
                    )
                    await self.bus.notify(sid)
                    return

                elif isinstance(event, (RunCompletedEvent, RunOutput)):
                    final_text = getattr(event, "content", None)
                    if final_text is not None:
                        rec.final_output = str(final_text)
                    elif content_chunks:
                        rec.final_output = "".join(content_chunks)

            if was_cancelled_for_steer:
                aclose = getattr(stream, "aclose", None)
                if aclose is not None:
                    try:
                        await aclose()
                    except Exception:
                        pass
                rec.current_run_id = None
                continue

            rec.current_run_id = None
            if rec.final_output is not None:
                rec.append_event("output", rec.final_output, last_event_label="turn_completed")

    @staticmethod
    def _require_subagent(state: SessionState, name: str) -> SubagentRecord:
        if name not in state.subagents:
            raise ValueError(f"Subagent `{name}` not found. Active subagents: {list(state.subagents.keys())}")
        return state.subagents[name]


def cascade_stop_for_run(run_id: str) -> None:
    """Synchronously stop every subagent spawned by the main run `run_id` (sync cancel path)."""
    for mgr in list(_LIVE_MANAGERS):
        if run_id not in mgr._main_run_ids or not mgr.config.cascade_stop_on_cancel:
            continue
        sids = mgr._stop_sessions_sync(list(mgr._run_sessions.get(run_id, ())))
        mgr._run_sessions.pop(run_id, None)
        mgr._main_run_ids.discard(run_id)
        if sids:
            try:
                loop = asyncio.get_running_loop()
                loop.create_task(mgr._notify_sessions(sids))
            except RuntimeError:
                pass


async def acascade_stop_for_run(run_id: str) -> None:
    """Stop every subagent spawned by the main run `run_id` (async cancel path)."""
    for mgr in list(_LIVE_MANAGERS):
        if run_id not in mgr._main_run_ids or not mgr.config.cascade_stop_on_cancel:
            continue
        for sid in list(mgr._run_sessions.get(run_id, ())):
            state = mgr.bus.get_session(sid)
            running = [n for n, r in state.subagents.items() if r.status == "running"]
            if running:
                await mgr.stop_all_subagents(session_id=sid, reason="parent_cancelled")
        mgr._run_sessions.pop(run_id, None)
        mgr._main_run_ids.discard(run_id)
