"""Planner verification must request a fresh JSON verdict without planner tools."""

import json
import sys
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import Request


@pytest.mark.asyncio
@pytest.mark.parametrize("with_tools", [False, True])
async def test_verification_request(with_tools, monkeypatch):
    modules = (
        "constants",
        "env",
        "models.chats",
        "models.config",
        "models.models",
        "models.skills",
        "models.users",
        "routers.files",
        "utils.access_control",
        "utils.chat",
        "utils.headers",
        "utils.mcp.client",
        "utils.middleware",
        "utils.misc",
        "utils.tools",
    )
    with patch.dict(sys.modules, {f"open_webui.{m}": MagicMock() for m in modules}):
        from functions import planner_v3 as planner

    verdict = {
        "updates": [{"task_id": "mean", "status": "completed", "description": "3"}],
        "follow_up_prompt": "",
    }
    complete = AsyncMock(
        return_value={"choices": [{"message": {"content": json.dumps(verdict)}}]}
    )
    monkeypatch.setattr(planner, "generate_raw_chat_completion", complete)
    context = MagicMock(
        request=Request({"type": "http", "headers": []}),
        metadata={},
        valves=planner.Pipe.Valves(),
    )
    ui = MagicMock(emit_status=AsyncMock(), emitter=AsyncMock())
    state = planner.PlannerState()
    state.update_task("mean", "pending", "Find the mean")
    engine = planner.PlannerEngine(context, ui, state, None, None)
    history = [{"role": "user", "content": "What is the mean of 2 and 4?"}]
    body = {}
    if with_tools:
        body = {
            "tools": [{"type": "function", "function": {"name": "update_state"}}],
            "tool_choice": "auto",
        }

    await engine._phase_verification(
        history,
        "The mean is 3.",
        "",
        0,
        context.valves,
        planner.Pipe.UserValves(),
        None,
        body,
    )

    complete.assert_awaited_once()
    request = complete.await_args.args[1]
    assert request["response_format"]["json_schema"]["name"] == "judge_verdict"
    assert request.get("tools") is None
    assert request.get("tool_choice") is None
    assert request["messages"][-1]["role"] == "user"
    assert request["messages"][-2] == {"role": "assistant", "content": "The mean is 3."}
    assert state.tasks["mean"].status == "completed"
    assert len(history) == 1
    if with_tools:
        assert body["tools"] and body["tool_choice"] == "auto"
