"""
title: PixelDojo and Pixel Router media
author: Brian Lovett
author_url: https://github.com/blovett80
version: 0.1.0
license: MIT
description: Generate stills and videos with per-user credentials and recover results by receipt. Live jobs require confirmation.
"""

import asyncio
from pydantic import BaseModel, Field
from urllib.parse import quote
import json, math, re, uuid
from http.client import HTTPSConnection
from urllib.parse import urlsplit


def request(key, path, body=None, token=None):
    router = key.startswith("pr_")
    conn = HTTPSConnection("pixelrouter.ai" if router else "pixeldojo.ai", timeout=25)
    headers = {"Authorization": "Bearer " + key, "Content-Type": "application/json"}
    if token:
        headers["Idempotency-Key"] = token
    try:
        conn.request(
            "POST" if body else "GET",
            ("/v1/" if router else "/api/v1/") + path,
            json.dumps(body) if body else None,
            headers,
        )
        res = conn.getresponse()
        if not 200 <= res.status < 300:
            raise ValueError()
        data = json.loads(res.read(524288))
        if router and data.get("sandbox") is not key.startswith("pr_test_"):
            raise ValueError()
        return data
    except Exception:
        raise RuntimeError(
            "Request failed. Check provider activity before submitting again."
        ) from None
    finally:
        conn.close()


def result(key, row, expected=None):
    router = key.startswith("pr_")
    ident = row.get("id" if router else "jobId") or expected
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,160}", ident or "") or (
        expected and ident != expected
    ):
        raise ValueError("Unexpected receipt. Check activity before retrying.")
    status = row.get("status")
    data = dict(job_id=ident, status=status, sandbox=key.startswith("pr_test_"))
    if status == "completed":
        output = row.get("output") or {}
        url = (
            output
            if router
            else output.get("video") or (output.get("images") or [None])[0]
        )
        if data["sandbox"] and isinstance(url, str) and url.startswith("/media/"):
            url = "https://pixelrouter.ai" + url
        if (
            not isinstance(url, str)
            or urlsplit(url).scheme != "https"
            or not urlsplit(url).hostname
        ):
            raise ValueError("No media URL. Check receipt " + ident)
        data["url"] = url
    return data


def lookup(key, job_id):
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,160}", job_id):
        raise ValueError("Invalid job ID")
    return result(
        key,
        request(key, ("generations/" if key.startswith("pr_") else "jobs/") + job_id),
        job_id,
    )


def submit(key, prompt, kind, ratio, allow_live=False, cap=0.25):
    if not key or (not key.startswith("pr_test_") and allow_live is not True):
        raise ValueError("Enable paid requests explicitly or use a Router test key")
    if (
        kind not in ("image", "video")
        or ratio not in ("16:9", "9:16", "1:1")
        or not prompt.strip()
    ):
        raise ValueError("Check generation inputs")
    body = dict(prompt=prompt, aspect_ratio=ratio)
    if key.startswith("pr_"):
        cap = float(cap)
        if not math.isfinite(cap) or cap <= 0:
            raise ValueError("Set a positive USD limit")
        body.update(type=kind, model="auto", max_cost=cap)
        for _ in range(2):
            q = request(key, "quotes", body)
            price = q.get("cost_usd")
            model = q.get("model", "")
            if (
                q.get("type") != kind
                or not re.fullmatch(r"[\w.-]+/[\w.-]+", model)
                or body["model"] not in ("auto", model)
                or type(price) not in (float, int)
                or not 0 <= price <= body["max_cost"]
            ):
                raise ValueError("Unexpected or over-budget quote")
            body.update(model=model, max_cost=price or min(0.000001, cap))
        path = "generations"
    else:
        path = "models/p-" + kind + "/run"
        if kind == "video":
            body.update(duration=5, resolution="720p")
    return result(key, request(key, path, body, str(uuid.uuid4())))


class Tools:
    class UserValves(BaseModel):
        API_KEY: str = Field(
            default="",
            description="Pixel Router (pr_) or PixelDojo key",
            json_schema_extra={"input": {"type": "password"}},
        )
        MAX_USD: float = Field(
            default=0.25,
            gt=0,
            description="Maximum USD per Pixel Router result. PixelDojo bills credits separately.",
        )
        ALLOW_PAID: bool = Field(
            default=False,
            description="Permit a confirmation dialog for each live generation.",
        )

    def _settings(self, user):
        v = (user or {}).get("valves") or {}
        return v if isinstance(v, self.UserValves) else self.UserValves(**v)

    async def _display(self, row, emit):
        ident = row["job_id"]
        if "url" in row:
            url = quote(row["url"], safe=":/?&=%+;,@!$~*-._")
            await emit(
                {
                    "type": "message",
                    "data": {
                        "content": f"[Open generated media]({url}) · temporary link\n"
                    },
                }
            )
            return f"Media link displayed. Receipt {ident}. Do not resubmit."
        return f"Receipt {ident}. Status {row['status']}. Use check_media for pending jobs. Do not resubmit."

    async def generate_media(
        self,
        prompt: str,
        kind: str = "image",
        ratio: str = "16:9",
        __user__: dict = None,
        __event_emitter__=None,
        __event_call__=None,
    ) -> str:
        """Submit a new image or video only on explicit request. Use check_media for previous jobs.
        :param prompt: Description of the media.
        :param kind: image or video.
        :param ratio: 16:9, 9:16 or 1:1.
        """
        v = self._settings(__user__)
        key = v.API_KEY.strip()
        if not key or not __event_emitter__:
            return "Configure your API key and use a chat with event support."
        if kind not in ("image", "video") or ratio not in ("1:1", "16:9", "9:16"):
            return "Invalid media settings."
        live = not key.startswith("pr_test_")
        if live:
            if not v.ALLOW_PAID or not __event_call__:
                return "Paid generation disabled or confirmation unavailable."
            terms = (
                f"Pixel Router up to USD {v.MAX_USD}"
                if key.startswith("pr_")
                else "PixelDojo at current credit rates (no USD cap)"
            )
            approved = await __event_call__(
                {
                    "type": "confirmation",
                    "data": {
                        "title": f"Generate one paid {kind}?",
                        "message": f"{terms}. Send this prompt at {ratio}?\n{prompt}",
                    },
                }
            )
            if approved is not True:
                return "Cancelled. Do not retry."
        try:
            row = await asyncio.to_thread(
                submit, key, prompt, kind, ratio, live, v.MAX_USD
            )
            return await self._display(row, __event_emitter__)
        except Exception:
            return "Check provider activity and budget. Do not automatically resubmit."

    async def check_media(
        self, job_id: str, __user__: dict = None, __event_emitter__=None
    ) -> str:
        """Read a prior receipt without starting another generation.
        :param job_id: Exact receipt from generate_media.
        """
        key = self._settings(__user__).API_KEY.strip()
        if not key or not __event_emitter__:
            return "Configure your key and use a chat with event support."
        try:
            row = await asyncio.to_thread(lookup, key, job_id)
            return await self._display(row, __event_emitter__)
        except Exception:
            return "Check the receipt and use the same account. Do not resubmit."
