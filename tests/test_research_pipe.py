"""Offline tests for web search provider selection in the arXiv Research MCTS Pipe."""

import asyncio
import importlib.util
import logging
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

MODULE_PATH = Path(__file__).parents[1] / "functions" / "research_pipe.py"

STUBS = {
    name: MagicMock()
    for name in (
        "open_webui",
        "open_webui.constants",
        "open_webui.main",
        "open_webui.models",
        "open_webui.models.users",
    )
}
SPEC = importlib.util.spec_from_file_location("research_pipe_under_test", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
with patch.dict(sys.modules, STUBS):
    SPEC.loader.exec_module(MODULE)


class ResearchPipeSearchTests(unittest.TestCase):
    def setUp(self):
        self.pipe = MODULE.Pipe()
        logger_patch = patch.object(MODULE.logger, "level", logging.ERROR)
        logger_patch.start()
        self.addCleanup(logger_patch.stop)
        self.calls = []
        self.sessions = []
        self.status = 200
        self.payload = {
            "results": [
                {"title": "First paper", "url": "https://example.com/one", "snippet": "First snippet"},
                {"title": "Second paper", "url": "https://example.com/two", "snippet": "Second snippet"},
            ]
        }
        self.error = None
        test = self

        class Context:
            def __init__(self, value):
                self.value = value

            async def __aenter__(self):
                return self.value

            async def __aexit__(self, *args):
                return False

        class Response:
            @property
            def status(self):
                return test.status

            async def json(self):
                if test.error:
                    raise test.error
                return test.payload

        class Session:
            def __init__(self, *args, **kwargs):
                test.sessions.append(kwargs)

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

            def post(self, url, **kwargs):
                test.calls.append((url, kwargs))
                return Context(Response())

        patcher = patch.object(MODULE.aiohttp, "ClientSession", Session)
        patcher.start()
        self.addCleanup(patcher.stop)

    def search(self, valves=None, env=None):
        self.calls.clear()
        self.sessions.clear()
        self.pipe.valves = MODULE.Pipe.Valves(**(valves or {}))
        with patch.dict(os.environ, env or {}, clear=True):
            return asyncio.run(self.pipe.search_web("diffusion models"))

    def test_selection(self):
        cases = [
            ({"KEENABLE_API_KEY": "k"}, {}, "keenable"),
            ({"KEENABLE_API_KEY": "k", "TAVILY_API_KEY": "t"}, {}, "keenable"),
            ({"TAVILY_API_KEY": "t"}, {}, "tavily"),
            ({"TAVILY_API_KEY": "t"}, {"KEENABLE_API_KEY": "env"}, "tavily"),
            ({}, {"KEENABLE_API_KEY": "env"}, "keenable"),
            ({"KEENABLE_API_KEY": "k", "TAVILY_API_KEY": "t", "WEB_SEARCH_PROVIDER": "tavily"}, {}, "tavily"),
            ({"TAVILY_API_KEY": "t", "WEB_SEARCH_PROVIDER": "keenable"}, {"KEENABLE_API_KEY": "env"}, "keenable"),
            ({"TAVILY_API_KEY": "t", "WEB_SEARCH_PROVIDER": "keenable"}, {}, None),
            ({"KEENABLE_API_KEY": "k", "WEB_SEARCH_PROVIDER": "tavily"}, {}, None),
            ({}, {}, None),
        ]
        for valves, env, expected in cases:
            with self.subTest(valves=valves, env=env):
                if expected == "tavily":
                    self.payload = {"results": [{"title": "T", "url": "https://t.example", "content": "C", "score": 0.5}]}
                else:
                    self.payload = {"results": []}
                result = self.search(valves, env)
                if expected is None:
                    self.assertEqual(self.calls, [])
                    self.assertEqual(result, [])
                elif expected == "keenable":
                    self.assertEqual(len(self.calls), 1)
                    self.assertEqual(self.calls[0][0], "https://api.keenable.ai/v1/search")
                    expected_key = valves.get("KEENABLE_API_KEY") or env.get("KEENABLE_API_KEY")
                    self.assertEqual(self.calls[0][1]["headers"]["X-API-Key"], expected_key)
                else:
                    self.assertEqual(len(self.calls), 1)
                    self.assertEqual(
                        self.calls[0][0], "https://api.tavily.com/search"
                    )
                    self.assertEqual(
                        self.calls[0][1]["json"],
                        {"api_key": "t", "query": "diffusion models", "max_results": 3, "search_depth": "advanced"},
                    )
                    self.assertEqual(
                        result,
                        [{"title": "T", "url": "https://t.example", "content": "C", "score": 0.5}],
                    )

    def test_keenable_request_and_synthesis(self):
        result = self.search({"KEENABLE_API_KEY": "k"})
        self.assertEqual(
            self.calls[0][1]["json"],
            {"query": "diffusion models", "max_results": 3, "mode": "realtime", "snippet_max_length": 2000, "disable_cards": True},
        )
        self.assertEqual(self.sessions[0]["timeout"].total, 30)
        self.assertFalse(self.calls[0][1]["allow_redirects"])
        self.assertEqual(
            result,
            [
                {"title": "First paper", "url": "https://example.com/one", "content": "First snippet"},
                {"title": "Second paper", "url": "https://example.com/two", "content": "Second snippet"},
            ],
        )
        prompts = []

        async def completion(messages, temperature):
            prompts.append(messages[0]["content"])
            yield "summary"

        self.pipe.get_streaming_completion = completion
        self.pipe.emit_message = AsyncMock()
        asyncio.run(self.pipe.synthesize_research(result, "diffusion", 0.5))
        for item in self.payload["results"]:
            self.assertIn(item["title"], prompts[0])
            self.assertIn(item["url"], prompts[0])
            self.assertIn(item["snippet"], prompts[0])

    def test_errors(self):
        for status, payload in [
            (401, {}),
            (302, {}),
            (200, {}),
            (200, {"results": None}),
            (200, []),
        ]:
            with self.subTest(status=status, payload=payload):
                self.status, self.payload = status, payload
                with self.assertLogs(MODULE.logger, level="ERROR"):
                    result = self.search({"KEENABLE_API_KEY": "k"})
                self.assertEqual(result, [])

    def test_timeout_and_invalid_json(self):
        for error in (asyncio.TimeoutError(), ValueError("invalid JSON")):
            with self.subTest(error=type(error).__name__):
                self.error = error
                with self.assertLogs(MODULE.logger, level="ERROR"):
                    self.assertEqual(self.search({"KEENABLE_API_KEY": "k"}), [])

    def test_skips_malformed_items(self):
        self.payload = {
            "results": [
                None,
                {"title": "No URL"},
                {"url": "https://example.com/ok", "title": None, "snippet": None},
            ]
        }
        self.assertEqual(
            self.search({"KEENABLE_API_KEY": "k"}),
            [{"title": "https://example.com/ok", "url": "https://example.com/ok", "content": ""}],
        )


if __name__ == "__main__":
    unittest.main()
