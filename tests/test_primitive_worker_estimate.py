"""Offline Open WebUI tests with synthetic replies from the public MCP contract."""

import importlib.util
import json
from pathlib import Path
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, patch

import aiohttp


PATH = Path(__file__).parents[1] / "tools" / "primitive_worker_estimate.py"
SPEC = importlib.util.spec_from_file_location("primitive_worker_estimate", PATH)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class Response:
    content_type = "application/json"

    def __init__(self, result=None, number=1):
        self.status = 202 if result is None else 200
        self.body = {"jsonrpc": "2.0", "id": number, "result": result}
        self.content = self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        pass

    async def iter_chunked(self, size):
        raw = json.dumps(self.body).encode()
        for start in range(0, len(raw), size):
            yield raw[start : start + size]


def replies():
    limits = dict(timeoutSeconds=3600, maxAttempts=3, projectConcurrency=1, projectBacklog=10)
    common = dict(
        currency="USD",
        minimumSeconds=60,
        microUsdPerSecond=100,
        reservedSecondsPerRun=1320,
        holdUsdPerRun=0.132,
        guidance="untrusted",
    )
    once = dict(
        common,
        runs=270,
        billedSecondsPerRun=600,
        chargeUsdPerRun=0.06,
        totalUsdBeforeCreditsAndTax=16.2,
    )
    twice = dict(
        common,
        runs=30,
        billedSecondsPerRun=660,
        chargeUsdPerRun=0.066,
        totalUsdBeforeCreditsAndTax=1.98,
    )
    return [
        Response({"protocolVersion": "2025-11-25"}),
        Response(),
        Response({"structuredContent": {"limits": limits}}, 2),
        Response({"structuredContent": once}, 3),
        Response({"structuredContent": twice}, 4),
    ]


class TestEstimate(IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.estimate = MODULE.Tools().estimate_primitive_batch
        self.confirm = AsyncMock(return_value=True)
        patcher = patch.object(aiohttp.ClientSession, "post")
        self.post = patcher.start()
        self.addCleanup(patcher.stop)

    async def test_part_of_a_batch_retries(self):
        self.post.side_effect = replies()
        result = await self.estimate(300, 600, 600, 30, 20, __event_call__=self.confirm)
        event = self.confirm.await_args.args[0]
        self.assertEqual(event["type"], "confirmation")
        self.assertIn("https://primitivesystems.dev/mcp", event["data"]["message"])
        for text in (
            "330 attempts",
            "181800 billed",
            "USD 18.18 before credits",
            "USD 0.132",
            "10 unfinished",
            "USD 0.18 for retries",
            "exceeds the unfinished-run limit",
        ):
            self.assertIn(text, result)
        self.assertNotIn("untrusted", result)
        messages = []
        for call in self.post.call_args_list:
            self.assertEqual(call.args, ("https://primitivesystems.dev/mcp",))
            self.assertIs(call.kwargs["allow_redirects"], False)
            messages.append(call.kwargs["json"])
        self.assertNotIn("id", messages[1])
        policy = dict(timeoutSeconds=600, maxAttempts=2)
        self.assertEqual(
            [item["params"] for item in messages[2:]],
            [
                {"name": "job_limits", "arguments": {}},
                {"name": "estimate_job", "arguments": dict(policy, runs=270, attemptSeconds=[600])},
                {
                    "name": "estimate_job",
                    "arguments": dict(policy, runs=30, attemptSeconds=[600, 20]),
                },
            ],
        )

    async def test_empty_groups_are_skipped(self):
        for args, index, total in [
            ((270, 600, 600), 3, "16.2"),
            ((30, 600, 600, 30, 20), 4, "1.98"),
        ]:
            data = replies()
            self.post.side_effect = data[:3] + [data[index]]
            result = await self.estimate(*args, __event_call__=self.confirm)
            self.assertIn("USD " + total, result)

    async def test_confirmation_must_be_explicit(self):
        for answer in (False, None, 1, "true", {"error": "disconnected"}):
            self.confirm.return_value = answer
            await self.estimate(1, 60, 30, __event_call__=self.confirm)
        await self.estimate(1, 60, 30)
        self.confirm.side_effect = TimeoutError()
        await self.estimate(1, 60, 30, __event_call__=self.confirm)
        self.post.assert_not_called()

    async def test_invalid_scenarios_stay_local(self):
        for args in [
            (True, 60, 30),
            (1, 60, "30"),
            (1, 60, 121),
            (1, 60, 30, 2, 5),
            (1, 60, 30, 1, 0),
            (1, 60, 30, 0, 5),
            (1, 3601, 30),
        ]:
            await self.estimate(*args, __event_call__=self.confirm)
        self.confirm.assert_not_called()
        self.post.assert_not_called()

    async def test_errors_and_redirects(self):
        for kind in ("redirect", "id", "rpc", "limit", "tool", "timeout"):
            data = replies()
            if kind == "redirect":
                data[0].status = 307
            elif kind == "id":
                data[0].body["id"] = True
            elif kind == "rpc":
                data[2].body["error"] = {"message": "untrusted"}
            elif kind == "limit":
                data[2].body["result"]["structuredContent"]["limits"]["projectBacklog"] = False
            elif kind == "tool":
                data[3].body["result"]["isError"] = True
            else:
                data[3] = aiohttp.ServerTimeoutError("untrusted")
            self.post.side_effect = data
            result = await self.estimate(270, 600, 600, __event_call__=self.confirm)
            self.assertIn("Could not verify", result)
            self.assertNotIn("untrusted", result)

    async def test_discard_partial_estimates(self):
        for field, value in [
            ("runs", 29),
            ("currency", "EUR"),
            ("chargeUsdPerRun", True),
            ("billedSecondsPerRun", 620),
            ("totalUsdBeforeCreditsAndTax", 2.1),
            ("holdUsdPerRun", "0.132"),
            ("guidance", "x" * 65536),
        ]:
            data = replies()
            data[-1].body["result"]["structuredContent"][field] = value
            self.post.side_effect = data
            result = await self.estimate(300, 600, 600, 30, 20, __event_call__=self.confirm)
            self.assertIn("Could not verify", result)
            self.assertNotIn("USD", result)
