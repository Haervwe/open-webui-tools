"""
title: Primitive Worker Estimate
description: Estimate a batch of hosted JavaScript jobs where only some runs retry.
author: Primitive Systems
author_url: https://primitivesystems.dev
requirements: aiohttp
version: 0.1.0
license: MIT
"""

import asyncio
import json
from decimal import Decimal

import aiohttp


ENDPOINT = "https://primitivesystems.dev/mcp"
PROTOCOL = "2025-11-25"


async def _rpc(session, method, params, request_id=None):
    body = {"jsonrpc": "2.0", "method": method, "params": params}
    if request_id is not None:
        body["id"] = request_id
    headers = {} if method == "initialize" else {"MCP-Protocol-Version": PROTOCOL}
    async with session.post(
        ENDPOINT, json=body, headers=headers, allow_redirects=False
    ) as response:
        if request_id is None and response.status == 202:
            return
        if (
            request_id is None
            or response.status != 200
            or response.content_type != "application/json"
        ):
            raise ValueError
        raw = bytearray()
        async for chunk in response.content.iter_chunked(8192):
            raw.extend(chunk)
            if len(raw) > 65536:
                raise ValueError

    reply = json.loads(raw, parse_float=Decimal)
    if (
        reply["jsonrpc"] != "2.0"
        or type(reply["id"]) is not int
        or reply["id"] != request_id
        or "error" in reply
        or reply["result"].get("isError", False) is not False
    ):
        raise ValueError
    return reply["result"]


def _positive(data, key):
    value = data[key]
    if type(value) is not int or not 1 <= value <= 1_000_000_000:
        raise ValueError
    return value


def _quote(data, runs, seconds, timeout):
    minimum = _positive(data, "minimumSeconds")
    rate = _positive(data, "microUsdPerSecond")
    billed = sum(max(minimum, elapsed) for elapsed in seconds)
    reserved = 2 * (timeout + 60)  # Each attempt includes a launch allowance.
    hold = Decimal(reserved * rate) / 1_000_000
    charge = Decimal(billed * rate) / 1_000_000
    if (
        data["currency"] != "USD"
        or _positive(data, "runs") != runs
        or _positive(data, "reservedSecondsPerRun") != reserved
        or _positive(data, "billedSecondsPerRun") != billed
        or billed > reserved
    ):
        raise ValueError
    for key, expected in (
        ("holdUsdPerRun", hold),
        ("chargeUsdPerRun", charge),
        ("totalUsdBeforeCreditsAndTax", charge * runs),
    ):
        if type(data[key]) not in (int, Decimal) or data[key] != expected:
            raise ValueError
    return (minimum, rate, hold), billed * runs, charge * runs


async def _estimate(runs, timeout, first, retries, retry):
    headers = {
        "Accept": "application/json, text/event-stream",
        "Accept-Encoding": "identity",
        "DNT": "1",
        "Sec-GPC": "1",
        "User-Agent": "open-webui-worker-estimate/0.1.0",
    }
    async with aiohttp.ClientSession(
        headers=headers, trust_env=False, cookie_jar=aiohttp.DummyCookieJar(), auto_decompress=False
    ) as session:
        start = await _rpc(
            session,
            "initialize",
            {
                "protocolVersion": PROTOCOL,
                "capabilities": {},
                "clientInfo": {"name": "open-webui-worker-estimate", "version": "0.1.0"},
            },
            1,
        )
        if start["protocolVersion"] != PROTOCOL:
            raise ValueError
        await _rpc(session, "notifications/initialized", {})

        async def call(number, name, args):
            result = await _rpc(session, "tools/call", {"name": name, "arguments": args}, number)
            return result["structuredContent"]

        limits = (await call(2, "job_limits", {}))["limits"]
        if _positive(limits, "timeoutSeconds") < timeout or _positive(limits, "maxAttempts") < 2:
            raise ValueError
        active = _positive(limits, "projectConcurrency")
        backlog = _positive(limits, "projectBacklog")
        terms = None
        billed = total = 0
        groups = [(runs - retries, [first]), (retries, [first, retry])]
        for number, (count, times) in enumerate(groups, 3):
            if not count:
                continue
            data = await call(
                number,
                "estimate_job",
                {
                    "runs": count,
                    "timeoutSeconds": timeout,
                    "maxAttempts": 2,
                    "attemptSeconds": times,
                },
            )
            current, seconds, cost = _quote(data, count, times, timeout)
            if terms is not None and terms != current:
                raise ValueError
            terms = current
            billed += seconds
            total += cost

    minimum, rate, hold = terms
    extra = Decimal(retries * max(minimum, retry) * rate) / 1_000_000
    plan = "The batch exceeds the unfinished-run limit. " if runs > backlog else ""
    return (
        f"Primitive hosted JS/TS estimate for {runs} runs including {retries} retries "
        f"({runs + retries} attempts). {billed} billed seconds with a {minimum}s minimum per attempt. "
        f"Estimated usage USD {total.normalize():f} before credits and tax, including USD {extra.normalize():f} for retries. "
        f"The USD {hold:f} hold per run covers up to two attempts and is separate from usage. "
        f"Reported project limits are {active} active and {backlog} unfinished. "
        f"{plan}Confirm limits at https://primitivesystems.dev/limits. No jobs submitted."
    )


class Tools:
    async def estimate_primitive_batch(
        self,
        runs: int,
        timeout_seconds: int,
        first_seconds: int,
        retry_runs: int = 0,
        retry_seconds: int = 0,
        __event_call__=None,
    ) -> str:
        """
        Only when explicitly asked, estimate hosted Primitive JS/TS costs using hypothetical numbers.
        Ask for missing values. Never infer them from private data. Requires interactive confirmation.
        :param runs: Total runs including those which retry, 1 to 1000000.
        :param timeout_seconds: Execution timeout per attempt, 1 to 3600 seconds.
        :param first_seconds: Whole seconds including launch for every first attempt.
        :param retry_runs: Number of these runs with one retry, zero by default.
        :param retry_seconds: Whole seconds including launch for each retry, zero if none.
        """
        values = (runs, timeout_seconds, first_seconds, retry_runs, retry_seconds)
        if not (
            all(type(n) is int for n in values)
            and 1 <= runs <= 1_000_000
            and 1 <= timeout_seconds <= 3600
            and 1 <= first_seconds <= timeout_seconds + 60
            and 0 <= retry_runs <= runs
            and 0 <= retry_seconds <= timeout_seconds + 60
            and bool(retry_runs) == bool(retry_seconds)
        ):
            return "Check whole counts and durations. Allow up to 60s for launch. Nothing sent."
        message = (
            f"Send this hypothetical estimate to {ENDPOINT}? "
            f"{runs} runs at {first_seconds}s each, {retry_runs} of them retry for {retry_seconds}s. "
            f"Timeout {timeout_seconds}s, two attempts allowed. "
            "Approve only synthetic values. No chat text, files or account details are included."
        )
        event = {
            "type": "confirmation",
            "data": {"title": "Share numbers with Primitive?", "message": message},
        }
        try:
            if __event_call__ is None:
                return "Use an interactive Open WebUI chat to review the numbers. Nothing sent."
            approved = await asyncio.wait_for(__event_call__(event), 60)
            if approved is not True:
                return "Estimate declined or unavailable. Nothing sent."
        except Exception:
            return "Confirmation unavailable. Nothing sent."
        try:
            return await asyncio.wait_for(_estimate(*values), 15)
        except (
            aiohttp.ClientError,
            asyncio.TimeoutError,
            ArithmeticError,
            KeyError,
            TypeError,
            ValueError,
            AttributeError,
            RecursionError,
        ):
            return "Could not verify the full estimate. No jobs submitted."
