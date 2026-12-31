"""Wire `agno.subagents` into an `Agent` instance (tools, instructions, hooks, context)."""

from __future__ import annotations

import inspect
from typing import TYPE_CHECKING, Any, Sequence

from agno.subagents.config import SubagentConfig

if TYPE_CHECKING:
    from agno.agent import Agent


class _SubagentInstructions:
    """Appends the member-directory prompt to a callable `instructions` factory."""

    def __init__(self, base: Any, prompt: str) -> None:
        self._base = base
        self._prompt = prompt

    def _merge(self, value: Any) -> list[str]:
        if value is None:
            return [self._prompt]
        if isinstance(value, str):
            return [value, self._prompt] if value else [self._prompt]
        if isinstance(value, list):
            return [*value, self._prompt]
        return [str(value), self._prompt]

    def __call__(
        self,
        agent: Any = None,
        team: Any = None,
        session_state: dict[str, Any] | None = None,
        run_context: Any = None,
    ) -> list[str]:
        from agno.utils.agent import execute_instructions

        return self._merge(
            execute_instructions(
                self._base, agent=agent, team=team, session_state=session_state, run_context=run_context
            )
        )

    async def __acall__(
        self,
        agent: Any = None,
        team: Any = None,
        session_state: dict[str, Any] | None = None,
        run_context: Any = None,
    ) -> list[str]:
        from agno.utils.agent import aexecute_instructions

        return self._merge(
            await aexecute_instructions(
                self._base, agent=agent, team=team, session_state=session_state, run_context=run_context
            )
        )


class _SubagentContext:
    """Per-turn context callable: resolves the app's context and drains the subagent inbox."""

    def __init__(self, manager: Any, base: Any) -> None:
        self._manager = manager
        self._base = base

    def _merge(self, value: Any, drain: str) -> str | None:
        parts: list[str] = []
        if value is not None and str(value).strip():
            parts.append(value if isinstance(value, str) else str(value))
        if drain:
            parts.append(drain)
        return "\n\n".join(parts) if parts else None

    def _drain(self, run_context: Any) -> str:
        return self._manager.drain_main_inbox_as_text(session_id=getattr(run_context, "session_id", None))

    @staticmethod
    def _base_extra(run_input: Any, session: Any) -> dict[str, Any]:
        extra: dict[str, Any] = {}
        if run_input is not None:
            extra["run_input"] = run_input
        if session is not None:
            extra["session"] = session
        return extra

    def __call__(
        self,
        agent: Any = None,
        team: Any = None,
        run_context: Any = None,
        run_input: Any = None,
        session: Any = None,
        session_state: Any = None,
    ) -> str | None:
        value = self._base
        if callable(self._base):
            from agno.utils.callables import invoke_callable_factory

            entity = agent if agent is not None else team
            value = invoke_callable_factory(self._base, entity, run_context, **self._base_extra(run_input, session))
        return self._merge(value, self._drain(run_context))

    async def __acall__(
        self,
        agent: Any = None,
        team: Any = None,
        run_context: Any = None,
        run_input: Any = None,
        session: Any = None,
        session_state: Any = None,
    ) -> str | None:
        value = self._base
        if callable(self._base):
            from agno.utils.callables import ainvoke_callable_factory

            lookup = getattr(self._base, "__acall__", self._base)
            entity = agent if agent is not None else team
            value = await ainvoke_callable_factory(lookup, entity, run_context, **self._base_extra(run_input, session))
        return self._merge(value, self._drain(run_context))


class _SubagentToolsFactory:
    """Appends the subagent toolkit to a callable `tools` factory's result."""

    def __init__(self, base: Any, toolkit: Any) -> None:
        self._base = base
        self._toolkit = toolkit

    def __call__(
        self,
        agent: Any = None,
        team: Any = None,
        run_context: Any = None,
        session_state: dict[str, Any] | None = None,
    ) -> Any:
        entity = agent if agent is not None else team
        sig = inspect.signature(self._base)
        kwargs: dict[str, Any] = {}
        if "agent" in sig.parameters:
            kwargs["agent"] = entity
        if "team" in sig.parameters:
            kwargs["team"] = entity
        if "run_context" in sig.parameters:
            kwargs["run_context"] = run_context
        if "session_state" in sig.parameters:
            state = getattr(run_context, "session_state", None)
            kwargs["session_state"] = state if state is not None else (session_state or {})
        result = self._base(**kwargs)
        toolkit = self._toolkit
        if inspect.isawaitable(result):

            async def _finish() -> list[Any]:
                value = await result
                base_list = list(value) if value is not None else []
                return [*base_list, toolkit]

            return _finish()
        base_list = list(result) if result is not None else []
        return [*base_list, toolkit]


def _normalize_config(subagents: Any) -> SubagentConfig:
    if isinstance(subagents, SubagentConfig):
        return subagents
    if subagents is True:
        return SubagentConfig()
    if isinstance(subagents, (list, tuple)):
        return SubagentConfig(members=list(subagents))
    raise TypeError(
        "`subagents` must be True, a sequence of Agent member templates, or a SubagentConfig; "
        f"got {type(subagents).__name__}."
    )


def attach_subagents(agent: "Agent", subagents: Any) -> None:
    """Attach a SubagentManager and its tools/hooks/context to `agent`."""
    from agno.subagents.manager import SubagentManager
    from agno.subagents.toolkit import MainSubagentToolkit

    if isinstance(subagents, SubagentConfig):
        cfg: SubagentConfig = subagents
    else:
        cfg = _normalize_config(subagents)

    # Deep copies (AgentOS per-request copy) keep the same wiring identity and reuse the
    # shared runtime; a second independently-built Agent gets its own manager.
    wiring_key = (
        id(agent.db),
        id(agent.model),
        getattr(agent, "name", None),
        getattr(agent, "id", None),
        getattr(agent, "session_id", None),
        getattr(agent, "user_id", None),
    )
    managers = getattr(cfg, "_managers", None)
    if managers is None:
        managers = {}
        cfg._managers = managers  # type: ignore[attr-defined]
    existing_manager = managers.get(wiring_key)
    if existing_manager is not None:
        agent.subagents = cfg
        agent.subagent_manager = existing_manager
        if getattr(existing_manager, "_main_agent", None) is None:
            existing_manager.bind_main_agent(agent)
        return

    manager = SubagentManager(
        config=cfg,
        default_model=agent.model,
        db=agent.db,
        default_session_id=agent.session_id or "main-session",
        default_user_id=agent.user_id,
    )
    manager.bind_main_agent(agent)
    agent.subagents = cfg
    agent.subagent_manager = manager
    managers[wiring_key] = manager

    toolkit = MainSubagentToolkit(manager)
    tools = agent.tools
    if callable(tools) and not isinstance(tools, (list, tuple)):
        agent.tools = _SubagentToolsFactory(tools, toolkit)
    else:
        agent.tools = [*(tools or []), toolkit]  # type: ignore[list-item]

    prompt = manager.build_member_directory_prompt()
    instructions = agent.instructions
    if callable(instructions):
        agent.instructions = _SubagentInstructions(instructions, prompt)
    elif isinstance(instructions, list):
        agent.instructions = [*instructions, prompt]
    elif isinstance(instructions, str) and instructions:
        agent.instructions = [instructions, prompt]
    else:
        agent.instructions = [prompt]

    agent.tool_hooks = [*(agent.tool_hooks or []), manager.main_tool_hook]
    agent.context = _SubagentContext(manager, agent.context)


__all__: Sequence[str] = ["attach_subagents"]
