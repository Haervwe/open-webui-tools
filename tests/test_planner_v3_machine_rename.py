"""Tests for functions/planner_v3.py with the Open WebUI 0.13.5 terminal rename.

Open WebUI 0.13.5 renamed terminals to machines: ``get_terminal_tools`` became
``get_machine_tools`` and the chat metadata key ``terminal_id`` became
``machine_id``. The planner must load and use terminals on both sides of it.
"""

import asyncio
import importlib.util
import os
import sys
import types
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# Import the real third-party deps before patching sys.modules, so patch.dict's
# restore does not unload half-initialised modules.
import fastapi  # noqa: F401
import pydantic  # noqa: F401
import starlette.datastructures  # noqa: F401

PLANNER_PATH = os.path.join(
    os.path.dirname(__file__), "..", "functions", "planner_v3.py"
)

# (name of the resolver in open_webui.utils.tools, metadata key of the chat)
RELEASES = [
    pytest.param("get_terminal_tools", "terminal_id", id="owui-0.13.4"),
    pytest.param("get_machine_tools", "machine_id", id="owui-0.13.5"),
]


def _load_planner(resolver_name, resolver):
    def module(name, **attrs):
        mod = types.ModuleType(name)
        mod.__dict__.update(attrs)
        return mod

    def anything(name, *attrs):
        return module(name, **{attr: MagicMock() for attr in attrs})

    stubs = [
        module("open_webui"),
        module("open_webui.utils"),
        module("open_webui.utils.mcp"),
        module("open_webui.models"),
        module("open_webui.routers"),
        anything("open_webui.utils.chat", "generate_chat_completion"),
        module(
            "open_webui.utils.tools",
            get_tools=AsyncMock(return_value={}),
            get_builtin_tools=AsyncMock(return_value={}),
            **{resolver_name: resolver},
        ),
        anything(
            "open_webui.utils.middleware",
            "process_tool_result",
            "add_file_context",
            "chat_completion_files_handler",
            "get_system_oauth_token",
        ),
        anything("open_webui.utils.mcp.client", "MCPClient"),
        anything("open_webui.utils.access_control", "has_connection_access"),
        anything("open_webui.utils.misc", "is_string_allowed"),
        anything("open_webui.utils.headers", "include_user_info_headers"),
        anything(
            "open_webui.env",
            "ENABLE_FORWARD_USER_INFO_HEADERS",
            "FORWARD_SESSION_INFO_HEADER_CHAT_ID",
            "FORWARD_SESSION_INFO_HEADER_MESSAGE_ID",
        ),
        anything("open_webui.models.models", "Models"),
        anything("open_webui.models.chats", "Chats"),
        anything("open_webui.models.users", "Users"),
        anything("open_webui.models.skills", "Skills"),
        anything("open_webui.models.config", "Config"),
        anything("open_webui.routers.files", "upload_file_handler", "Files"),
    ]
    with patch.dict(sys.modules, {mod.__name__: mod for mod in stubs}):
        spec = importlib.util.spec_from_file_location("planner_v3_test", PLANNER_PATH)
        planner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(planner)
    return planner


@pytest.mark.parametrize("resolver_name,metadata_key", RELEASES)
def test_planner_gets_the_chat_terminal(resolver_name, metadata_key):
    terminal_tool = {"spec": {"name": "run_command"}}
    resolver = AsyncMock(return_value=({"run_command": terminal_tool}, "prompt"))
    planner = _load_planner(resolver_name, resolver)

    valves = planner.Pipe.Valves()
    context = MagicMock()
    context.valves = valves
    context.user_valves.ENABLE_PLANNER_TERMINAL_ACCESS = True
    context.metadata = {"__metadata__": {metadata_key: "term-1"}}
    context.body = {}
    context.planner_info = {}

    registry = planner.ToolRegistry(context)
    registry.engine = MagicMock()
    registry.get_filtered_builtin_tools = AsyncMock(return_value={})

    assert "terminal_agent" in registry._get_subagents_list()

    tools = asyncio.run(registry.get_planner_tools_dict())

    assert tools["run_command"] is terminal_tool
    assert resolver.await_args.args[1] == "term-1"
