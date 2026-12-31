"""AgentOS FastAPI Router for the Subagent Control Plane.

Endpoints:
    GET  /agents/{agent_id}/sessions/{session_id}/subagents
    GET  /agents/{agent_id}/sessions/{session_id}/subagents/{name}/trajectory
    POST /agents/{agent_id}/sessions/{session_id}/subagents/{name}/stop
    POST /agents/{agent_id}/sessions/{session_id}/subagents/{name}/message
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel

from agno.os.auth import (
    get_authentication_dependency,
    require_resource_access,
)
from agno.os.middleware.user_scope import get_scoped_user_id
from agno.os.settings import AgnoAPISettings
from agno.os.utils import get_agent_by_id
from agno.subagents.config import AgentStatus, MessageMode

if TYPE_CHECKING:
    from agno.os.app import AgentOS


class StopSubagentRequest(BaseModel):
    reason: Optional[str] = None


class MessageSubagentRequest(BaseModel):
    message: str
    mode: MessageMode = "followup"


def get_subagents_router(
    os: "AgentOS",
    settings: AgnoAPISettings = AgnoAPISettings(),
) -> APIRouter:
    """Build the AgentOS subagents control-plane router."""
    router = APIRouter(
        tags=["Subagents"],
        dependencies=[Depends(get_authentication_dependency(settings))],
    )

    def _require_manager(agent_id: str, request: Request) -> Any:
        try:
            agent = get_agent_by_id(
                agent_id=agent_id,
                agents=os.agents,
                db=os.db,
                registry=os.registry,
                create_fresh=False,
                user_id=get_scoped_user_id(request),
                strict=False,
                published_only=False,
            )
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Error resolving agent `{agent_id}`: {exc}") from exc
        if agent is None:
            raise HTTPException(status_code=404, detail=f"Agent `{agent_id}` not found.")
        mgr = getattr(agent, "subagent_manager", None)
        if mgr is None:
            raise HTTPException(status_code=400, detail=f"Agent `{agent_id}` does not have subagents enabled.")
        return mgr

    async def _verify_session_owner(agent_id: str, session_id: str, request: Request) -> None:
        user_id = get_scoped_user_id(request)
        if user_id is None:
            return
        try:
            agent = get_agent_by_id(
                agent_id=agent_id,
                agents=os.agents,
                db=os.db,
                registry=os.registry,
                create_fresh=False,
                user_id=user_id,
                strict=False,
                published_only=False,
            )
        except Exception:
            agent = None
        if agent is None or not hasattr(agent, "aget_session"):
            return
        session = await agent.aget_session(session_id=session_id, user_id=user_id)  # type: ignore[union-attr]
        if session is None:
            raise HTTPException(status_code=404, detail="Session not found")

    @router.get(
        "/agents/{agent_id}/sessions/{session_id}/subagents",
        operation_id="list_session_subagents",
        summary="List Session Subagents",
        dependencies=[Depends(require_resource_access("agents", "read", "agent_id"))],
    )
    async def list_session_subagents(
        agent_id: str,
        session_id: str,
        request: Request,
        status: Optional[List[AgentStatus]] = Query(default=None),
    ) -> List[Dict[str, Any]]:
        await _verify_session_owner(agent_id, session_id, request)
        mgr = _require_manager(agent_id, request)
        return mgr.list_subagents(statuses=status, session_id=session_id)

    @router.get(
        "/agents/{agent_id}/sessions/{session_id}/subagents/{name}/trajectory",
        operation_id="get_subagent_trajectory",
        summary="Get Subagent Trajectory",
        dependencies=[Depends(require_resource_access("agents", "read", "agent_id"))],
    )
    async def get_subagent_trajectory(
        agent_id: str,
        session_id: str,
        name: str,
        request: Request,
        include_thoughts: bool = False,
        from_step: int = 0,
        limit: Optional[int] = None,
    ) -> Dict[str, Any]:
        await _verify_session_owner(agent_id, session_id, request)
        mgr = _require_manager(agent_id, request)
        try:
            return mgr.get_subagent_trajectory(
                name=name,
                include_thoughts=include_thoughts,
                from_step=from_step,
                limit=limit,
                session_id=session_id,
            )
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @router.post(
        "/agents/{agent_id}/sessions/{session_id}/subagents/{name}/stop",
        operation_id="stop_subagent",
        summary="Stop Subagent",
        dependencies=[Depends(require_resource_access("agents", "run", "agent_id"))],
    )
    async def stop_session_subagent(
        agent_id: str,
        session_id: str,
        name: str,
        request: Request,
        body: Optional[StopSubagentRequest] = None,
    ) -> Dict[str, str]:
        await _verify_session_owner(agent_id, session_id, request)
        mgr = _require_manager(agent_id, request)
        try:
            return await mgr.stop_subagent(
                name=name,
                reason=body.reason if body else None,
                session_id=session_id,
            )
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @router.post(
        "/agents/{agent_id}/sessions/{session_id}/subagents/{name}/message",
        operation_id="message_subagent",
        summary="Message Subagent",
        dependencies=[Depends(require_resource_access("agents", "run", "agent_id"))],
    )
    async def message_session_subagent(
        agent_id: str,
        session_id: str,
        name: str,
        body: MessageSubagentRequest,
        request: Request,
    ) -> Dict[str, str]:
        await _verify_session_owner(agent_id, session_id, request)
        mgr = _require_manager(agent_id, request)
        try:
            return await mgr.send_to_subagent(
                name=name,
                message=body.message,
                mode=body.mode,
                session_id=session_id,
            )
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    return router
