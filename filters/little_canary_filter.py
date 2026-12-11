"""
title: Little Canary Text Screening
author: Hermes Labs
author_url: https://littlecanary.ai
version: 0.1.0
required_open_webui_version: 0.14.0
description: Screen the latest text-only user turn with a local Little Canary 0.5.1 service.
license: MIT
"""

import json

import aiohttp
from pydantic import BaseModel, Field

MAX_TEXT_BYTES = 4000
MAX_VERDICT_BYTES = 65536
INCOMPLETE = "Little Canary screening did not complete. The message was held."
SIGNAL = "Little Canary flagged the message. The message was held."


def _current_text(body: dict) -> str:
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("Little Canary requires a final user text message.")
    message = messages[-1]
    if not isinstance(message, dict) or message.get("role") != "user":
        raise ValueError("Little Canary requires a final user text message.")
    if body.get("files") or message.get("files"):
        raise ValueError("Little Canary requires a text-only turn without attachments.")
    text = message.get("content")
    if isinstance(text, list) and len(text) == 1 and isinstance(text[0], dict):
        part = text[0]
        if part.get("type") == "text":
            text = part.get("text")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Little Canary requires a single nonempty text message.")
    try:
        text_bytes = len(text.encode("utf-8"))
    except UnicodeEncodeError:
        raise ValueError("Little Canary requires valid UTF-8 text.") from None
    if text_bytes > MAX_TEXT_BYTES:
        raise ValueError("Little Canary supports up to 4000 UTF-8 bytes per turn.")
    return text


class Filter:
    class Valves(BaseModel):
        port: int = Field(18421, ge=1, le=65535, description="Little Canary loopback port")
        timeout_seconds: int = Field(15, ge=1, le=600, description="Screening deadline in seconds")

    def __init__(self):
        self.valves = self.Valves()

    async def inlet(self, body: dict) -> dict:
        text = _current_text(body)
        timeout = aiohttp.ClientTimeout(total=self.valves.timeout_seconds)
        try:
            async with (
                aiohttp.ClientSession(
                    timeout=timeout, trust_env=False, auto_decompress=False
                ) as session,
                session.post(
                    f"http://127.0.0.1:{self.valves.port}/check",
                    json={"text": text},
                    allow_redirects=False,
                ) as response,
            ):
                if response.status != 200 or response.content_type != "application/json":
                    raise ValueError
                raw = bytearray()
                async for chunk in response.content.iter_chunked(4096):
                    raw.extend(chunk)
                    if len(raw) > MAX_VERDICT_BYTES:
                        raise ValueError
                verdict = json.loads(raw)
        except (aiohttp.ClientError, TimeoutError, ValueError):
            raise ValueError(INCOMPLETE) from None

        if not isinstance(verdict, dict):
            raise TypeError(INCOMPLETE)
        advisory = verdict.get("advisory", {"flagged": False})
        if not isinstance(advisory, dict) or type(advisory.get("flagged")) is not bool:
            raise ValueError(INCOMPLETE)
        risk = verdict.get("canary_risk_score")
        if verdict.get("safe") is False or advisory["flagged"]:
            raise ValueError(SIGNAL)
        if (
            verdict.get("safe") is not True
            or verdict.get("degraded") is not False
            or verdict.get("canary_status") != "exercised"
            or verdict.get("analysis_status") != "exercised"
            or type(risk) not in (int, float)
            or not 0 <= risk <= 1
        ):
            raise ValueError(INCOMPLETE)
        if risk > 0:
            raise ValueError(SIGNAL)
        return body
