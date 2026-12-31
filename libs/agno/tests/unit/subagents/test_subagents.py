"""
Async unit tests for `agno.subagents`.

Covers:
1. Predefined member cloning & multi-instance spawning (`member` + unique `name`)
2. `allow_adhoc=False` validation & duplicate `name` rejection
3. `disallowed_tools` blacklist filtering across Toolkit / callable
4. 3-state machine (`running` -> `stopped` -> `send_to_subagent` wake-up -> `stopped`)
5. Global event-bus wake-up in `wait_for_subagents` (including off-list subagent C sending `followup`)
6. Auto-Drain Inbox via `drain_main_inbox_as_text` & `main_tool_hook`
7. Session isolation across concurrent `session_id`s
8. `stop_subagent` & `stop_all_subagents` cascade cleanup
9. Agent integration: `Agent(subagents=...)` wiring, zero-change when disabled, deep copy shares runtime
10. AgentOS control-plane router (list / trajectory / stop / message)
"""

from __future__ import annotations

import asyncio
from typing import Any, AsyncIterator
from unittest.mock import patch

import pytest

from agno.agent import Agent
from agno.db.in_memory import InMemoryDb
from agno.run.agent import RunCompletedEvent, RunContentEvent, RunPausedEvent, RunStartedEvent
from agno.subagents import (
    SubagentConfig,
    SubagentManager,
    SubagentRecord,
    SubagentTaskSpec,
    filter_agno_tools,
)
from agno.tools.toolkit import Toolkit


class _DummyToolkit(Toolkit):
    def __init__(self) -> None:
        super().__init__(name="dummy_tk", tools=[self.tool_a, self.tool_b])

    def tool_a(self) -> str:
        return "a"

    def tool_b(self) -> str:
        return "b"


class _FakeSubAgent:
    """Drop-in async stub simulating Agno `Agent.arun(stream=True, stream_events=True)`."""

    def __init__(
        self,
        *,
        name: str,
        delay: float = 0.05,
        reply_prefix: str = "done",
        yield_paused: bool = False,
        **kwargs: Any,
    ) -> None:
        self.name = name
        self.delay = delay
        self.reply_prefix = reply_prefix
        self.yield_paused = yield_paused
        self.tool_hooks: list[Any] = []
        self.cancelled = False
        self.received_prompts: list[str] = []

    def cancel_run(self, run_id: str) -> bool:
        self.cancelled = True
        return True

    async def arun(self, prompt: str, **kwargs: Any) -> AsyncIterator[Any]:
        self.received_prompts.append(prompt)
        yield RunStartedEvent(run_id=f"run-{self.name}-{len(self.received_prompts)}")
        await asyncio.sleep(self.delay)
        if self.yield_paused:
            yield RunPausedEvent()
            return
        text = f"{self.reply_prefix}:{self.name}:{prompt}"
        yield RunContentEvent(content=text)
        yield RunCompletedEvent(content=text)


def test_filter_agno_tools_blacklist() -> None:
    def helper_x() -> str:
        return "x"

    def helper_y() -> str:
        return "y"

    tk = _DummyToolkit()
    filtered = filter_agno_tools([tk, helper_x, helper_y], disallowed_tools=["tool_b", "helper_y"])
    assert len(filtered) == 2
    assert "tool_a" in filtered[0].functions
    assert "tool_b" not in filtered[0].functions
    assert filtered[1].__name__ == "helper_x"


@pytest.mark.asyncio
async def test_predefined_member_multi_instance_and_wait() -> None:
    researcher = Agent(name="researcher", role="Research specialist", model="openai:gpt-4.1-mini")
    mgr = SubagentManager(
        config=SubagentConfig(members=[researcher], allow_adhoc=False),
        default_model="openai:gpt-4.1-mini",
        db=InMemoryDb(),
    )

    with patch(
        "agno.subagents.manager._clone_agent_from_template",
        side_effect=lambda **kw: _FakeSubAgent(name=kw["instance_name"], delay=0.03),
    ):
        # Reject ad-hoc when allow_adhoc=False
        with pytest.raises(ValueError, match="allow_adhoc=False"):
            await mgr.spawn_subagents([SubagentTaskSpec(name="free_1", task_instruction="hi")], session_id="s1")

        # Spawn 2 parallel instances from the same predefined member
        summaries = await mgr.spawn_subagents(
            [
                SubagentTaskSpec(name="res_pg", member="researcher", task_instruction="check pg"),
                SubagentTaskSpec(name="res_redis", member="researcher", task_instruction="check redis"),
            ],
            session_id="s1",
        )
        assert [s["name"] for s in summaries] == ["res_pg", "res_redis"]
        assert all(s["member"] == "researcher" for s in summaries)

        # Duplicate name in same session rejected
        with pytest.raises(ValueError, match="already exist"):
            await mgr.spawn_subagents(
                [SubagentTaskSpec(name="res_pg", member="researcher", task_instruction="dup")],
                session_id="s1",
            )

        res = await mgr.wait_for_subagents(
            ["res_pg", "res_redis"], min_completed=2, timeout_seconds=5.0, session_id="s1"
        )
        assert res["wake_reason"] == "min_completed_reached"
        assert len(res["stopped"]) == 2
        assert res["pending"] == []


@pytest.mark.asyncio
async def test_wait_wakes_on_off_list_subagent_followup() -> None:
    mgr = SubagentManager(
        config=SubagentConfig(allow_adhoc=True),
        default_model="openai:gpt-4.1-mini",
        db=InMemoryDb(),
    )

    with patch(
        "agno.subagents.manager._clone_agent_from_template",
        side_effect=lambda **kw: _FakeSubAgent(name=kw["instance_name"], delay=1.0),
    ):
        await mgr.spawn_subagents(
            [
                SubagentTaskSpec(name="sub_a", task_instruction="slow task"),
                SubagentTaskSpec(name="sub_c", task_instruction="background task"),
            ],
            session_id="s2",
        )

        async def _send_from_c() -> None:
            await asyncio.sleep(0.05)
            await mgr.send_to_main("s2", "sub_c", "urgent update from C", mode="followup", expect_reply=True)

        sender = asyncio.create_task(_send_from_c())
        res = await mgr.wait_for_subagents(["sub_a"], min_completed=1, timeout_seconds=5.0, session_id="s2")
        await sender

        assert res["wake_reason"] == "message_received"
        assert res["pending"] == ["sub_a"]
        assert len(res["messages"]) == 1
        assert res["messages"][0]["name"] == "sub_c"
        assert res["messages"][0]["expect_reply"] is True

        await mgr.stop_all_subagents(session_id="s2")


@pytest.mark.asyncio
async def test_stop_wake_and_session_isolation() -> None:
    mgr = SubagentManager(
        config=SubagentConfig(allow_adhoc=True),
        default_model="openai:gpt-4.1-mini",
        db=InMemoryDb(),
    )

    with patch(
        "agno.subagents.manager._clone_agent_from_template",
        side_effect=lambda **kw: _FakeSubAgent(name=kw["instance_name"], delay=0.05),
    ):
        await mgr.spawn_subagents([SubagentTaskSpec(name="worker", task_instruction="turn 1")], session_id="sess_A")
        await mgr.spawn_subagents([SubagentTaskSpec(name="worker", task_instruction="other")], session_id="sess_B")

        stop_res = await mgr.stop_subagent("worker", reason="manual pause", session_id="sess_A")
        assert stop_res["status"] == "stopped"

        # Wake stopped subagent in sess_A
        wake_res = await mgr.send_to_subagent("worker", "turn 2", mode="followup", session_id="sess_A")
        assert wake_res["delivery_status"] == "woken_up"

        done = await mgr.wait_for_subagents(["worker"], min_completed=1, timeout_seconds=5.0, session_id="sess_A")
        assert done["stopped"][0]["final_output"] == "done:worker:turn 2"

        # sess_B remains completely isolated
        b_done = await mgr.wait_for_subagents(["worker"], min_completed=1, timeout_seconds=5.0, session_id="sess_B")
        assert b_done["stopped"][0]["final_output"] == "done:worker:other"


@pytest.mark.asyncio
async def test_auto_drain_inbox_and_main_tool_hook() -> None:
    mgr = SubagentManager(
        config=SubagentConfig(allow_adhoc=True),
        default_model="openai:gpt-4.1-mini",
        db=InMemoryDb(),
    )

    with patch(
        "agno.subagents.manager._clone_agent_from_template",
        side_effect=lambda **kw: _FakeSubAgent(name=kw["instance_name"], delay=0.01),
    ):
        await mgr.spawn_subagents([SubagentTaskSpec(name="w", task_instruction="go")], session_id="s3")
        await mgr.wait_for_subagents(["w"], min_completed=1, timeout_seconds=5.0, session_id="s3")
        await mgr.send_to_main("s3", "w", "progress 50%", mode="followup")

    assert mgr.list_subagents(session_id="s3")[0]["unread_messages"] == 1

    def _tool(**kwargs: Any) -> str:
        return "tool-ok"

    class _Rc:
        session_id = "s3"

    result = mgr.main_tool_hook(function_name="other_tool", function_call=_tool, arguments={}, run_context=_Rc())
    assert isinstance(result, str)
    assert "tool-ok" in result
    assert "[AUTO-DRAINED SUBAGENT MESSAGES]" in result
    assert "progress 50%" in result
    assert mgr.list_subagents(session_id="s3")[0]["unread_messages"] == 0

    # wait_for_subagents is excluded from the drain hook
    await mgr.send_to_main("s3", "w", "later", mode="followup")
    skipped = mgr.main_tool_hook(
        function_name="wait_for_subagents", function_call=_tool, arguments={}, run_context=_Rc()
    )
    assert skipped == "tool-ok"
    assert mgr.list_subagents(session_id="s3")[0]["unread_messages"] == 1


def test_agent_integration_wiring_and_disabled_noop() -> None:
    researcher = Agent(name="researcher", role="Research specialist", model="openai:gpt-4.1-mini")
    lead = Agent(
        name="Lead",
        model="openai:gpt-4.1-mini",
        instructions="Be helpful.",
        subagents=[researcher],
    )
    assert lead.subagent_manager is not None
    assert isinstance(lead.subagents, SubagentConfig)
    tool_names = [t for t in lead.tools if isinstance(t, Toolkit)]
    assert any(t.name == "main_subagent_tools" for t in tool_names)
    assert "researcher" in " ".join(lead.instructions)
    assert lead.tool_hooks and lead.context is not None

    # Deep copy reuses the shared runtime instead of creating a second manager.
    copy = lead.deep_copy()
    assert copy.subagent_manager is lead.subagent_manager

    # Disabled: zero behavior change.
    plain = Agent(name="Plain", model="openai:gpt-4.1-mini", instructions="Be helpful.")
    assert plain.subagent_manager is None
    assert plain.tools == []
    assert plain.instructions == "Be helpful."
    assert plain.tool_hooks is None
    assert plain.context is None


@pytest.mark.asyncio
async def test_cancel_cascade_stops_running_subagents() -> None:
    from agno.run import RunContext
    from agno.subagents.manager import acascade_stop_for_run

    mgr = SubagentManager(
        config=SubagentConfig(allow_adhoc=True, cascade_stop_on_cancel=True),
        default_model="openai:gpt-4.1-mini",
        db=InMemoryDb(),
    )
    with patch(
        "agno.subagents.manager._clone_agent_from_template",
        side_effect=lambda **kw: _FakeSubAgent(name=kw["instance_name"], delay=1.0),
    ):
        rc = RunContext(run_id="main-run-1", session_id="s-cascade")
        await mgr.spawn_subagents(
            [SubagentTaskSpec(name="worker", task_instruction="wait")],
            run_context=rc,
        )
    assert mgr.list_subagents(session_id="s-cascade")[0]["status"] == "running"

    await acascade_stop_for_run("main-run-1")
    assert mgr.list_subagents(session_id="s-cascade")[0]["status"] == "stopped"


@pytest.mark.asyncio
async def test_run_paused_marks_subagent_failed() -> None:
    mgr = SubagentManager(
        config=SubagentConfig(allow_adhoc=True),
        default_model="openai:gpt-4.1-mini",
        db=InMemoryDb(),
    )
    with patch(
        "agno.subagents.manager._clone_agent_from_template",
        side_effect=lambda **kw: _FakeSubAgent(name=kw["instance_name"], delay=0.01, yield_paused=True),
    ):
        await mgr.spawn_subagents([SubagentTaskSpec(name="w", task_instruction="need approval")], session_id="s-pause")
        res = await mgr.wait_for_subagents(["w"], min_completed=1, timeout_seconds=5.0, session_id="s-pause")
    assert res["stopped"][0]["status"] == "failed"
    assert "HITL" in res["stopped"][0]["error"]


@pytest.mark.asyncio
async def test_cancel_cascade_scoped_to_run_session() -> None:
    from agno.run import RunContext
    from agno.subagents.manager import acascade_stop_for_run

    mgr = SubagentManager(
        config=SubagentConfig(allow_adhoc=True, cascade_stop_on_cancel=True),
        default_model="openai:gpt-4.1-mini",
        db=InMemoryDb(),
    )
    with patch(
        "agno.subagents.manager._clone_agent_from_template",
        side_effect=lambda **kw: _FakeSubAgent(name=kw["instance_name"], delay=1.0),
    ):
        await mgr.spawn_subagents(
            [SubagentTaskSpec(name="worker", task_instruction="a")],
            run_context=RunContext(run_id="run-a", session_id="sess-A"),
        )
        await mgr.spawn_subagents(
            [SubagentTaskSpec(name="worker", task_instruction="b")],
            run_context=RunContext(run_id="run-b", session_id="sess-B"),
        )

    await acascade_stop_for_run("run-a")
    assert mgr.list_subagents(session_id="sess-A")[0]["status"] == "stopped"
    assert mgr.list_subagents(session_id="sess-B")[0]["status"] == "running"
    await mgr.stop_all_subagents(session_id="sess-B")


@pytest.mark.asyncio
async def test_inherited_context_excludes_system_and_injected_once() -> None:
    from types import SimpleNamespace

    from agno.run import RunContext

    mgr = SubagentManager(
        config=SubagentConfig(allow_adhoc=True),
        default_model="openai:gpt-4.1-mini",
        db=InMemoryDb(),
    )
    fake = _FakeSubAgent(name="worker", delay=0.01)
    with patch("agno.subagents.manager._clone_agent_from_template", return_value=fake):
        rc = RunContext(
            run_id="run-ctx",
            session_id="s-ctx",
            messages=[
                SimpleNamespace(role="system", content="SECRET SYSTEM PROMPT"),
                SimpleNamespace(role="user", content="earlier question"),
                SimpleNamespace(role="assistant", content="earlier answer"),
            ],
        )
        await mgr.spawn_subagents(
            [SubagentTaskSpec(name="worker", task_instruction="do it")],
            inherit_context=True,
            run_context=rc,
        )
        await mgr.wait_for_subagents(["worker"], min_completed=1, timeout_seconds=5.0, session_id="s-ctx")

    prompt = fake.received_prompts[0]
    assert "earlier question" in prompt
    assert "earlier answer" in prompt
    assert "SECRET SYSTEM PROMPT" not in prompt
    assert prompt.count("[INHERITED CONTEXT FROM MAIN AGENT]") == 1


def test_config_reuse_gives_separate_managers_unless_deepcopy() -> None:
    member = Agent(name="researcher", role="Research specialist", model="openai:gpt-4.1-mini")
    cfg = SubagentConfig(members=[member])
    a1 = Agent(name="A1", model="openai:gpt-4.1-mini", subagents=cfg)
    a2 = Agent(name="A2", model="openai:gpt-4.1-mini", subagents=cfg)
    assert a1.subagent_manager is not None
    assert a2.subagent_manager is not None
    assert a1.subagent_manager is not a2.subagent_manager
    assert a1.deep_copy().subagent_manager is a1.subagent_manager
    assert a2.deep_copy().subagent_manager is a2.subagent_manager


def test_async_main_tool_hook_branch() -> None:
    import inspect as _inspect

    mgr = SubagentManager(
        config=SubagentConfig(allow_adhoc=True),
        default_model="openai:gpt-4.1-mini",
        db=InMemoryDb(),
    )

    async def _atool(**kwargs: Any) -> str:
        return "async-ok"

    class _Rc:
        session_id = "s-async"

    coro = mgr.main_tool_hook(function_name="other", function_call=_atool, arguments={}, run_context=_Rc())
    assert _inspect.isawaitable(coro)
    assert asyncio.run(coro) == "async-ok"


def test_callable_instructions_context_and_tools_factory() -> None:
    member = Agent(name="member", role="Helper", model="openai:gpt-4.1-mini")

    def ctx() -> str:
        return "base-context"

    def instr() -> str:
        return "base-instructions"

    def tools() -> list[Any]:
        return []

    lead = Agent(
        name="Lead",
        model="openai:gpt-4.1-mini",
        instructions=instr,
        context=ctx,
        tools=tools,
        subagents=[member],
    )
    assert callable(lead.instructions)
    assert callable(lead.context)
    assert callable(lead.tools)

    class _Rc:
        session_id = "callable-session"
        session_state = None

    merged_instr = lead.instructions(agent=lead, run_context=_Rc())
    assert "base-instructions" in merged_instr
    assert any("member" in part for part in merged_instr)

    assert lead.context(agent=lead, run_context=_Rc()) == "base-context"
    resolved_tools = lead.tools(agent=lead, run_context=_Rc())
    assert any(getattr(t, "name", None) == "main_subagent_tools" for t in resolved_tools)


def test_agentos_subagents_router() -> None:
    from fastapi.testclient import TestClient

    from agno.os import AgentOS

    lead = Agent(id="lead", name="Lead", model="openai:gpt-4.1-mini", subagents=True)
    os_app = AgentOS(agents=[lead])
    client = TestClient(os_app.get_app())

    mgr = lead.subagent_manager
    assert mgr is not None
    state = mgr.bus.get_session("sess-1")
    rec = SubagentRecord(
        name="worker",
        member=None,
        agent=_FakeSubAgent(name="worker", delay=0.0),
        session_id="sess-1::sub::worker",
        status="stopped",
        final_output="all done",
    )
    state.subagents["worker"] = rec

    resp = client.get("/agents/lead/sessions/sess-1/subagents")
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data[0]["name"] == "worker"
    assert data[0]["status"] == "stopped"

    resp = client.get("/agents/lead/sessions/sess-1/subagents/worker/trajectory")
    assert resp.status_code == 200, resp.text
    assert resp.json()["name"] == "worker"

    resp = client.get("/agents/lead/sessions/sess-1/subagents/missing/trajectory")
    assert resp.status_code == 404

    resp = client.post("/agents/lead/sessions/sess-1/subagents/worker/message", json={"message": "next"})
    assert resp.status_code == 200, resp.text
    assert resp.json()["delivery_status"] == "woken_up"

    resp = client.post("/agents/lead/sessions/sess-1/subagents/worker/stop")
    assert resp.status_code == 200, resp.text
    assert resp.json()["status"] in ("stopped",)

    resp = client.get("/agents/unknown/sessions/sess-1/subagents")
    assert resp.status_code == 404

    # Agent without subagents enabled answers 400.
    other = Agent(id="other", name="Other", model="openai:gpt-4.1-mini")
    os2 = AgentOS(agents=[other])
    client2 = TestClient(os2.get_app())
    resp = client2.get("/agents/other/sessions/sess-1/subagents")
    assert resp.status_code == 400
