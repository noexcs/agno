"""Focused runtime-gap tests for `agno.subagents`.

Covers steer mid-run re-entry, tool-safe-point steer injection, real Agent end-to-end
(non-streaming), sync cancel cascade, wait timeout/partial completion, session peek and
trajectory retention, event serialization round-trip, semaphore concurrency, and the
AgentOS router auth/scoping surface.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any, AsyncIterator, Iterator

import pytest

from agno.agent import Agent
from agno.db.in_memory import InMemoryDb
from agno.models.base import Model
from agno.models.response import ModelResponse, ModelResponseEvent
from agno.run import RunContext
from agno.run.agent import (
    RUN_EVENT_TYPE_REGISTRY,
    RunCancelledEvent,
    RunCompletedEvent,
    RunContentEvent,
    RunStartedEvent,
    SubagentMessageEvent,
    SubagentSpawnedEvent,
    SubagentStoppedEvent,
    run_output_event_from_dict,
)
from agno.subagents import SubagentConfig, SubagentManager, SubagentRecord, SubagentTaskSpec
from agno.subagents.manager import cascade_stop_for_run


class _FakeSubAgent:
    """Drop-in async stub simulating Agno `Agent.arun(stream=True, stream_events=True)`."""

    def __init__(self, *, name: str, delay: float = 0.05, reply_prefix: str = "done") -> None:
        self.name = name
        self.delay = delay
        self.reply_prefix = reply_prefix
        self.tool_hooks: list[Any] = []
        self.cancel_calls: list[str] = []
        self.received_prompts: list[str] = []

    def cancel_run(self, run_id: str) -> bool:
        self.cancel_calls.append(run_id)
        return True

    async def arun(self, prompt: str, **kwargs: Any) -> AsyncIterator[Any]:
        self.received_prompts.append(prompt)
        yield RunStartedEvent(run_id=f"run-{self.name}-{len(self.received_prompts)}")
        await asyncio.sleep(self.delay)
        text = f"{self.reply_prefix}:{self.name}:{prompt}"
        yield RunContentEvent(content=text)
        yield RunCompletedEvent(content=text)


class _SteerableFakeSubAgent:
    """Fake whose first turn blocks until `cancel_run` or timeout, then emits RunCancelledEvent."""

    def __init__(self, *, name: str, delay: float = 5.0) -> None:
        self.name = name
        self.delay = delay
        self.tool_hooks: list[Any] = []
        self.received_prompts: list[str] = []
        self.cancelled_run_ids: list[str] = []
        self._cancel_event = asyncio.Event()

    def cancel_run(self, run_id: str) -> bool:
        self.cancelled_run_ids.append(run_id)
        self._cancel_event.set()
        return True

    async def arun(self, prompt: str, **kwargs: Any) -> AsyncIterator[Any]:
        self.received_prompts.append(prompt)
        run_id = f"run-{self.name}-{len(self.received_prompts)}"
        yield RunStartedEvent(run_id=run_id)
        if "[STEER FROM MAIN]" not in prompt:
            try:
                await asyncio.wait_for(self._cancel_event.wait(), timeout=self.delay)
            except asyncio.TimeoutError:
                pass
            if self._cancel_event.is_set():
                yield RunCancelledEvent(run_id=run_id)
                return
        text = f"done:{self.name}:{prompt}"
        yield RunContentEvent(content=text)
        yield RunCompletedEvent(content=text)


class _CountingFakeSubAgent:
    """Fake that tracks concurrent `arun` invocations to exercise the manager semaphore."""

    def __init__(self, *, name: str, tracker: dict[str, int], delay: float = 0.05) -> None:
        self.name = name
        self.tracker = tracker
        self.delay = delay
        self.tool_hooks: list[Any] = []
        self.received_prompts: list[str] = []

    def cancel_run(self, run_id: str) -> bool:
        return True

    async def arun(self, prompt: str, **kwargs: Any) -> AsyncIterator[Any]:
        self.received_prompts.append(prompt)
        self.tracker["active"] += 1
        self.tracker["max"] = max(self.tracker["max"], self.tracker["active"])
        try:
            yield RunStartedEvent(run_id=f"run-{self.name}-{len(self.received_prompts)}")
            await asyncio.sleep(self.delay)
            text = f"done:{self.name}:{prompt}"
            yield RunContentEvent(content=text)
            yield RunCompletedEvent(content=text)
        finally:
            self.tracker["active"] -= 1


class _RecordingCancelAgent:
    def __init__(self) -> None:
        self.cancelled_run_ids: list[str] = []
        self.tool_hooks: list[Any] = []

    def cancel_run(self, run_id: str) -> bool:
        self.cancelled_run_ids.append(run_id)
        return True


class _SubagentScriptedModel(Model):
    """Scripted lead/subagent model for real-Agent end-to-end runs."""

    def __init__(self) -> None:
        super().__init__(id="scripted", name="scripted", provider="test")

    @staticmethod
    def _content_text(content: Any) -> str:
        if content is None:
            return ""
        return content if isinstance(content, str) else str(content)

    @classmethod
    def _is_worker(cls, messages: Any) -> bool:
        for msg in messages or []:
            if getattr(msg, "role", None) == "system":
                if "You are subagent `worker`" in cls._content_text(getattr(msg, "content", None)):
                    return True
        return False

    @staticmethod
    def _has_spawn_tool(tools: Any) -> bool:
        for tool in tools or []:
            if isinstance(tool, dict):
                name = tool.get("name")
                if not name:
                    fn = tool.get("function")
                    if isinstance(fn, dict):
                        name = fn.get("name")
                if name == "spawn_subagents":
                    return True
            elif getattr(tool, "name", None) == "spawn_subagents":
                return True
        return False

    def _next(self, messages: Any = None, tools: Any = None) -> ModelResponse:
        messages = messages or []
        if self._is_worker(messages):
            return ModelResponse(
                role="assistant", content="worker done", event=ModelResponseEvent.assistant_response.value
            )
        if not self._has_spawn_tool(tools):
            return ModelResponse(
                role="assistant", content="plain done", event=ModelResponseEvent.assistant_response.value
            )
        if any(getattr(msg, "role", None) == "tool" for msg in messages):
            return ModelResponse(
                role="assistant", content="lead done", event=ModelResponseEvent.assistant_response.value
            )
        function = {
            "name": "spawn_subagents",
            "arguments": json.dumps({"tasks": [{"name": "worker", "task_instruction": "do the work"}]}),
        }
        return ModelResponse(role="assistant", tool_calls=[{"id": "call_1", "type": "function", "function": function}])

    def invoke(self, messages=None, *args, **kwargs) -> ModelResponse:
        return self._next(messages, kwargs.get("tools"))

    async def ainvoke(self, messages=None, *args, **kwargs) -> ModelResponse:
        return self._next(messages, kwargs.get("tools"))

    def invoke_stream(self, messages=None, *args, **kwargs) -> Iterator[ModelResponse]:
        yield self._next(messages, kwargs.get("tools"))

    async def ainvoke_stream(self, messages=None, *args, **kwargs) -> AsyncIterator[ModelResponse]:
        yield self._next(messages, kwargs.get("tools"))

    def _parse_provider_response(self, response: Any, **kwargs) -> ModelResponse:
        return response

    def _parse_provider_response_delta(self, response: Any) -> ModelResponse:
        return response


async def _drain_cancelled(task: asyncio.Task[None] | None) -> None:
    if task is None:
        return
    try:
        await task
    except asyncio.CancelledError:
        pass


@pytest.mark.asyncio
async def test_steer_mid_run_cancels_then_re_enters_with_steer_prompt() -> None:
    mgr = SubagentManager(
        config=SubagentConfig(allow_adhoc=True),
        default_model="openai:gpt-4.1-mini",
        db=InMemoryDb(),
    )
    fake = _SteerableFakeSubAgent(name="worker", delay=5.0)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("agno.subagents.manager._clone_agent_from_template", lambda **kw: fake)
        await mgr.spawn_subagents(
            [SubagentTaskSpec(name="worker", task_instruction="initial task")],
            session_id="s-steer",
        )
        state = mgr.bus.get_session("s-steer")
        rec = state.subagents["worker"]
        for _ in range(200):
            if rec.current_run_id:
                break
            await asyncio.sleep(0.001)
        assert rec.current_run_id == "run-worker-1"

        injected = await mgr.send_to_subagent("worker", "please change direction", mode="steer", session_id="s-steer")
        assert injected == {"name": "worker", "delivery_status": "injected"}
        assert fake.cancelled_run_ids == ["run-worker-1"]

        done = await mgr.wait_for_subagents(["worker"], min_completed=1, timeout_seconds=5.0, session_id="s-steer")

    assert fake.received_prompts == ["initial task", "[STEER FROM MAIN]: please change direction"]
    assert rec.status == "stopped"
    assert rec.final_output == "done:worker:[STEER FROM MAIN]: please change direction"
    assert done["wake_reason"] == "min_completed_reached"
    assert done["stopped"][0]["final_output"] == rec.final_output
    assert any(
        ev.type == "lifecycle" and isinstance(ev.content, dict) and ev.content.get("event") == "interrupted_for_steer"
        for ev in rec.trajectory
    )


@pytest.mark.asyncio
async def test_tool_safe_point_steer_defers_cancel_and_injects_into_tool_result() -> None:
    mgr = SubagentManager(
        config=SubagentConfig(allow_adhoc=True),
        default_model="openai:gpt-4.1-mini",
        db=InMemoryDb(),
    )
    agent = _RecordingCancelAgent()
    state = mgr.bus.get_session("s-tool-safe")
    rec = SubagentRecord(
        name="worker",
        member=None,
        agent=agent,
        session_id="s-tool-safe::sub::worker",
        status="running",
        current_run_id="run-tool-1",
        in_tool_call=True,
    )
    state.subagents["worker"] = rec
    state.unread_by_subagent["worker"] = 0

    injected = await mgr.send_to_subagent("worker", "change course", mode="steer", session_id="s-tool-safe")
    assert injected == {"name": "worker", "delivery_status": "injected"}
    assert agent.cancelled_run_ids == []
    assert list(rec.steer_queue) == ["change course"]
    assert rec.in_tool_call is True

    hook = mgr._make_subagent_tool_hook(rec)

    def sync_tool() -> str:
        return "sync-ok"

    sync_result = hook(function_name="sync_tool", function_call=sync_tool, arguments={})
    assert isinstance(sync_result, str)
    assert "sync-ok" in sync_result
    assert "[STEER FROM MAIN]: change course" in sync_result
    assert rec.in_tool_call is False
    assert len(rec.steer_queue) == 0
    assert agent.cancelled_run_ids == []

    rec.current_run_id = "run-tool-2"
    rec.in_tool_call = True
    injected2 = await mgr.send_to_subagent("worker", "second steer", mode="steer", session_id="s-tool-safe")
    assert injected2["delivery_status"] == "injected"
    assert agent.cancelled_run_ids == []
    assert list(rec.steer_queue) == ["second steer"]

    async def async_tool() -> str:
        return "async-ok"

    pending = hook(function_name="async_tool", function_call=async_tool, arguments={})
    assert asyncio.iscoroutine(pending)
    async_result = await pending
    assert "async-ok" in async_result
    assert "[STEER FROM MAIN]: second steer" in async_result
    assert rec.in_tool_call is False
    assert len(rec.steer_queue) == 0


@pytest.mark.asyncio
async def test_real_agent_end_to_end_spawns_subagent_and_plain_agent_unaffected() -> None:
    scripted = _SubagentScriptedModel()
    lead = Agent(
        name="Lead",
        model=scripted,
        db=InMemoryDb(),
        session_id="lead-e2e",
        subagents=True,
        telemetry=False,
    )
    mgr = lead.subagent_manager
    assert mgr is not None

    lead_output = await lead.arun("go", session_id="lead-e2e")
    assert lead_output.content == "lead done"

    done = await mgr.wait_for_subagents(["worker"], min_completed=1, timeout_seconds=5.0, session_id="lead-e2e")
    assert done["wake_reason"] == "min_completed_reached"
    assert done["stopped"][0]["name"] == "worker"
    assert done["stopped"][0]["status"] == "stopped"
    assert done["stopped"][0]["final_output"] == "worker done"
    listed = mgr.list_subagents(session_id="lead-e2e")
    assert listed[0]["status"] == "stopped"

    plain = Agent(name="Plain", model=scripted, db=InMemoryDb(), telemetry=False)
    assert plain.subagent_manager is None
    plain_output = await plain.arun("go", session_id="plain-e2e")
    assert plain_output.content == "plain done"


@pytest.mark.asyncio
async def test_sync_cascade_stops_only_matching_run_and_respects_toggle() -> None:
    mgr = SubagentManager(
        config=SubagentConfig(allow_adhoc=True, cascade_stop_on_cancel=True),
        default_model="openai:gpt-4.1-mini",
        db=InMemoryDb(),
    )
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(
            "agno.subagents.manager._clone_agent_from_template",
            lambda **kw: _FakeSubAgent(name=kw["instance_name"], delay=5.0),
        )
        await mgr.spawn_subagents(
            [SubagentTaskSpec(name="worker", task_instruction="wait")],
            run_context=RunContext(run_id="main-sync-1", session_id="s-sync-a"),
        )
        await mgr.spawn_subagents(
            [SubagentTaskSpec(name="worker", task_instruction="wait")],
            run_context=RunContext(run_id="main-sync-2", session_id="s-sync-b"),
        )
    cascade_stop_for_run("main-sync-1")
    rec_a = mgr.bus.get_session("s-sync-a").subagents["worker"]
    rec_b = mgr.bus.get_session("s-sync-b").subagents["worker"]
    assert rec_a.status == "stopped"
    assert rec_b.status == "running"
    await _drain_cancelled(rec_a.task)
    await mgr.stop_all_subagents(session_id="s-sync-b")

    disabled_mgr = SubagentManager(
        config=SubagentConfig(allow_adhoc=True, cascade_stop_on_cancel=False),
        default_model="openai:gpt-4.1-mini",
        db=InMemoryDb(),
    )
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(
            "agno.subagents.manager._clone_agent_from_template",
            lambda **kw: _FakeSubAgent(name=kw["instance_name"], delay=5.0),
        )
        await disabled_mgr.spawn_subagents(
            [SubagentTaskSpec(name="worker", task_instruction="wait")],
            run_context=RunContext(run_id="main-sync-off", session_id="s-sync-off"),
        )
    cascade_stop_for_run("main-sync-off")
    rec_off = disabled_mgr.bus.get_session("s-sync-off").subagents["worker"]
    assert rec_off.status == "running"
    await disabled_mgr.stop_all_subagents(session_id="s-sync-off")


@pytest.mark.asyncio
async def test_wait_timeout_and_partial_min_completed() -> None:
    mgr = SubagentManager(
        config=SubagentConfig(allow_adhoc=True),
        default_model="openai:gpt-4.1-mini",
        db=InMemoryDb(),
    )
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(
            "agno.subagents.manager._clone_agent_from_template",
            lambda **kw: _FakeSubAgent(name=kw["instance_name"], delay=5.0),
        )
        await mgr.spawn_subagents(
            [SubagentTaskSpec(name="slow_only", task_instruction="wait")],
            session_id="s-wait-timeout",
        )
    timed_out = await mgr.wait_for_subagents(
        ["slow_only"], min_completed=1, timeout_seconds=0.05, session_id="s-wait-timeout"
    )
    assert timed_out["wake_reason"] == "timed_out"
    assert timed_out["pending"] == ["slow_only"]
    assert timed_out["stopped"] == []
    await mgr.stop_all_subagents(session_id="s-wait-timeout")

    partial_mgr = SubagentManager(
        config=SubagentConfig(allow_adhoc=True),
        default_model="openai:gpt-4.1-mini",
        db=InMemoryDb(),
    )
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(
            "agno.subagents.manager._clone_agent_from_template",
            lambda **kw: _FakeSubAgent(name=kw["instance_name"], delay=0.01 if kw["instance_name"] == "fast" else 5.0),
        )
        await partial_mgr.spawn_subagents(
            [
                SubagentTaskSpec(name="fast", task_instruction="quick"),
                SubagentTaskSpec(name="slow", task_instruction="wait"),
            ],
            session_id="s-wait-partial",
        )
    partial = await partial_mgr.wait_for_subagents(
        ["fast", "slow"], min_completed=1, timeout_seconds=5.0, session_id="s-wait-partial"
    )
    assert partial["wake_reason"] == "min_completed_reached"
    assert [s["name"] for s in partial["stopped"]] == ["fast"]
    assert partial["stopped"][0]["final_output"] == "done:fast:quick"
    assert partial["pending"] == ["slow"]
    await partial_mgr.stop_all_subagents(session_id="s-wait-partial")


def test_peek_unknown_session_and_trajectory_cap() -> None:
    mgr = SubagentManager(
        config=SubagentConfig(allow_adhoc=True),
        default_model="openai:gpt-4.1-mini",
        db=InMemoryDb(),
    )
    with pytest.raises(ValueError, match="not found"):
        mgr.get_subagent_trajectory("ghost", session_id="never-trajectory")
    assert mgr.bus.peek_session("never-trajectory") is None
    assert "never-trajectory" not in mgr.bus._sessions

    rec = SubagentRecord(
        name="worker",
        member=None,
        agent=_FakeSubAgent(name="worker", delay=0.0),
        session_id="s::sub::worker",
    )
    for step in range(1, 1006):
        rec.append_event("output", step)
    assert len(rec.trajectory) == 1000
    assert rec.trajectory[0].step == 6
    assert rec.trajectory[-1].step == 1005


def test_list_subagents_unknown_session_does_not_create_state() -> None:
    mgr = SubagentManager(
        config=SubagentConfig(allow_adhoc=True),
        default_model="openai:gpt-4.1-mini",
        db=InMemoryDb(),
    )
    assert mgr.list_subagents(session_id="never") == []
    assert "never" not in mgr.bus._sessions


def test_subagent_event_registry_and_round_trip() -> None:
    assert RUN_EVENT_TYPE_REGISTRY["SubagentSpawned"] is SubagentSpawnedEvent
    assert RUN_EVENT_TYPE_REGISTRY["SubagentMessage"] is SubagentMessageEvent
    assert RUN_EVENT_TYPE_REGISTRY["SubagentStopped"] is SubagentStoppedEvent

    spawned = SubagentSpawnedEvent(
        name="worker",
        member="researcher",
        sub_session_id="s::sub::worker",
        parent_session_id="s",
        run_id="r1",
        agent_name="Lead",
    )
    restored_spawned = run_output_event_from_dict(json.loads(json.dumps(spawned.to_dict())))
    assert isinstance(restored_spawned, SubagentSpawnedEvent)
    assert restored_spawned.name == "worker"
    assert restored_spawned.member == "researcher"
    assert restored_spawned.sub_session_id == "s::sub::worker"
    assert restored_spawned.parent_session_id == "s"
    assert restored_spawned.run_id == "r1"
    assert restored_spawned.agent_name == "Lead"

    message = SubagentMessageEvent(
        name="worker",
        direction="main_to_sub",
        mode="steer",
        message="please change direction",
        expect_reply=True,
        parent_session_id="s",
    )
    restored_message = run_output_event_from_dict(json.loads(json.dumps(message.to_dict())))
    assert isinstance(restored_message, SubagentMessageEvent)
    assert restored_message.name == "worker"
    assert restored_message.direction == "main_to_sub"
    assert restored_message.mode == "steer"
    assert restored_message.message == "please change direction"
    assert restored_message.expect_reply is True
    assert restored_message.parent_session_id == "s"

    stopped = SubagentStoppedEvent(
        name="worker",
        member="researcher",
        status="stopped",
        final_output="worker done",
        parent_session_id="s",
    )
    restored_stopped = run_output_event_from_dict(json.loads(json.dumps(stopped.to_dict())))
    assert isinstance(restored_stopped, SubagentStoppedEvent)
    assert restored_stopped.name == "worker"
    assert restored_stopped.member == "researcher"
    assert restored_stopped.status == "stopped"
    assert restored_stopped.final_output == "worker done"
    assert restored_stopped.parent_session_id == "s"


@pytest.mark.asyncio
async def test_semaphore_caps_concurrent_subagent_runs() -> None:
    mgr = SubagentManager(
        config=SubagentConfig(allow_adhoc=True, max_concurrent=1),
        default_model="openai:gpt-4.1-mini",
        db=InMemoryDb(),
    )
    tracker = {"active": 0, "max": 0}
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(
            "agno.subagents.manager._clone_agent_from_template",
            lambda **kw: _CountingFakeSubAgent(name=kw["instance_name"], tracker=tracker, delay=0.05),
        )
        await mgr.spawn_subagents(
            [
                SubagentTaskSpec(name="w1", task_instruction="one"),
                SubagentTaskSpec(name="w2", task_instruction="two"),
            ],
            session_id="s-sem",
        )
    done = await mgr.wait_for_subagents(["w1", "w2"], min_completed=2, timeout_seconds=5.0, session_id="s-sem")
    assert done["wake_reason"] == "min_completed_reached"
    assert len(done["stopped"]) == 2
    assert tracker["max"] == 1
    assert tracker["active"] == 0


def test_agentos_subagents_router_auth_and_scoped_user_404() -> None:
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from agno.os import AgentOS
    from agno.os.routers.subagents import get_subagents_router

    lead = Agent(
        id="lead",
        name="Lead",
        model="openai:gpt-4.1-mini",
        db=InMemoryDb(),
        subagents=True,
    )
    os_app = AgentOS(agents=[lead])
    router = get_subagents_router(os_app)

    assert router.dependencies
    assert router.dependencies[0].dependency.__name__ == "auth_dependency"
    for route in router.routes:
        assert getattr(route, "dependencies", []), f"route {getattr(route, 'path', route)} missing access dependency"

    app = FastAPI()

    @app.middleware("http")
    async def _scope(request: Any, call_next: Any) -> Any:
        user_id = request.headers.get("x-test-user")
        if user_id:
            request.state.user_id = user_id
            request.state.user_isolation_enabled = True
            request.state.authorization_enabled = False
            request.state.authenticated = True
            request.state.scopes = []
        return await call_next(request)

    app.include_router(router)
    client = TestClient(app)

    mgr = lead.subagent_manager
    assert mgr is not None
    state = mgr.bus.get_session("sess-scoped")
    state.subagents["worker"] = SubagentRecord(
        name="worker",
        member=None,
        agent=_FakeSubAgent(name="worker", delay=0.0),
        session_id="sess-scoped::sub::worker",
        status="stopped",
        final_output="all done",
    )

    unscoped = client.get("/agents/lead/sessions/sess-scoped/subagents")
    assert unscoped.status_code == 200, unscoped.text
    assert unscoped.json()[0]["name"] == "worker"

    scoped = client.get("/agents/lead/sessions/sess-scoped/subagents", headers={"X-Test-User": "intruder"})
    assert scoped.status_code == 404, scoped.text
    assert "not found" in scoped.text.lower()
