"""Planner helper requests should return a single completion without starting a plan."""

import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import Request


@pytest.fixture
def planner(monkeypatch):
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
    stubs = {f"open_webui.{name}": MagicMock() for name in modules}
    stubs["open_webui.constants"].TASKS = SimpleNamespace(
        TITLE_GENERATION="title_generation",
        TAGS_GENERATION="tags_generation",
        FOLLOW_UP_GENERATION="follow_up_generation",
    )
    with patch.dict(sys.modules, stubs):
        from functions import planner_v3

    async def run(*args):
        yield "planned reply"

    monkeypatch.setattr(planner_v3.PlannerEngine, "run", run)
    monkeypatch.setattr(planner_v3, "_get_user_skills", AsyncMock(return_value=[]))
    monkeypatch.setattr(
        planner_v3.Users, "get_user_by_id", AsyncMock(return_value={"id": "u1"})
    )
    completion = AsyncMock(
        return_value={"choices": [{"message": {"content": "helper reply"}}]}
    )
    monkeypatch.setattr(planner_v3, "generate_raw_chat_completion", completion)
    pipe = planner_v3.Pipe()
    pipe.valves.PLANNER_MODEL = "base-model"
    request = Request(
        {"type": "http", "headers": [], "app": SimpleNamespace(state=SimpleNamespace())}
    )
    return pipe, request, completion


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "kwargs",
    [
        {"__task__": "title_generation"},
        {"__metadata__": {"task": "tags_generation"}},
        {"__task__": "follow_up_generation"},
    ],
)
async def test_helper_request_bypasses_planning(planner, kwargs):
    pipe, request, completion = planner
    body = {
        "model": "planner",
        "messages": [{"role": "user", "content": "prompt"}],
        "stream": True,
    }

    output = [part async for part in pipe.pipe(body, {"id": "u1"}, request, **kwargs)]

    assert output == ["helper reply"]
    completion.assert_awaited_once_with(
        request, {**body, "model": "base-model", "stream": False}, user={"id": "u1"}
    )
    assert body["model"] == "planner"
    assert body["stream"] is True


@pytest.mark.asyncio
async def test_empty_helper_response_does_not_start_a_plan(planner):
    pipe, request, completion = planner
    completion.return_value = {"choices": []}
    body = {"metadata": {"task": "title_generation"}}

    with pytest.raises(ValueError, match="no completion"):
        await anext(pipe.pipe(body, {"id": "u1"}, request))
    completion.assert_awaited_once()


@pytest.mark.asyncio
async def test_normal_request_still_uses_planner(planner):
    pipe, request, completion = planner
    output = [part async for part in pipe.pipe({}, {"id": "u1"}, request)]

    assert output == ["planned reply"]
    completion.assert_not_awaited()
