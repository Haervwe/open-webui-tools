"""
title: Floo Sandbox Tool
description: Run agent-supplied Python code or shell commands in an isolated Floo sandbox and return stdout, stderr and the exit code. Sandboxes are micro-VMs that attach only while a command runs, so nothing is left running between calls.
author: Floo
author_url: https://getfloo.com
funding_url: https://github.com/Haervwe/open-webui-tools
version: 1.0.0
license: MIT
requirements: floo-sandbox
"""

import asyncio
import logging
import os
from typing import Any, Optional, Callable, Awaitable

from pydantic import BaseModel, Field

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


async def emit_status(
    event_emitter: Optional[Callable[[Any], Awaitable[None]]],
    description: str,
    done: bool = False,
) -> None:
    """Helper to emit status events."""
    if event_emitter:
        await event_emitter(
            {"type": "status", "data": {"description": description, "done": done}}
        )


class Tools:
    class Valves(BaseModel):
        FLOO_KEY: str = Field(
            default="",
            description="Floo API key. Create one in your Floo account at https://getfloo.com (the floo-sandbox SDK reads it as FLOO_API_KEY, which this tool sets from this valve)",
            json_schema_extra={"input": {"type": "password"}},
        )
        FLOO_ORG_ID: str = Field(
            default="",
            description="Optional Floo org ID. Only needed when the API key belongs to a person rather than to one org",
        )
        APP_NAME: str = Field(
            default="open-webui-floo-sandbox",
            description="Name of the Floo app the sandboxes are created under",
        )
        TIMEOUT_SECONDS: int = Field(
            default=300,
            description="Sandbox lifetime and per-command timeout in seconds (30-3600)",
            ge=30,
            le=3600,
        )

    def __init__(self):
        self.valves = self.Valves()
        self.citation = False

    def _run_in_sandbox(self, argv: list, code: Optional[str] = None) -> str:
        """Create a Floo sandbox, run one command in it, and format the result.

        Blocking SDK calls only: this runs in a worker thread (see the async
        wrappers below) so it never blocks Open WebUI's event loop.
        """
        try:
            import floo_sandbox as floo
        except ImportError:
            return (
                "The floo-sandbox package is not installed in the Open WebUI "
                "environment. It is declared in this tool's requirements header; "
                "if it was skipped, run: pip install floo-sandbox"
            )

        # The SDK reads its key from FLOO_API_KEY (and the org from
        # FLOO_ORG_ID); the valves are the Open WebUI-native place for them.
        os.environ["FLOO_API_KEY"] = self.valves.FLOO_KEY
        if self.valves.FLOO_ORG_ID:
            os.environ["FLOO_ORG_ID"] = self.valves.FLOO_ORG_ID

        sandbox = None
        try:
            app = floo.App.lookup(self.valves.APP_NAME, create_if_missing=True)
            sandbox = floo.Sandbox.create(
                app=app,
                image=floo.Image.debian_slim(),
                timeout=self.valves.TIMEOUT_SECONDS,
            )
            if code is not None:
                sandbox.filesystem.write_text(code, "/tmp/main.py")
            process = sandbox.exec(*argv, timeout=self.valves.TIMEOUT_SECONDS)
            stdout = process.stdout.read() or ""
            stderr = process.stderr.read() or ""
            returncode = process.wait()
        finally:
            if sandbox is not None:
                sandbox.terminate()

        parts = [f"Exit code: {returncode}"]
        parts.append(f"## stdout\n\n```\n{stdout}\n```" if stdout else "## stdout\n\n(no output)")
        if stderr:
            parts.append(f"## stderr\n\n```\n{stderr}\n```")
        return "\n\n".join(parts)

    async def run_python_code(
        self,
        code: str,
        __user__: Optional[dict] = None,
        __event_emitter__: Optional[Callable[[Any], Awaitable[None]]] = None,
    ) -> str:
        """
        Run Python code in an isolated Floo sandbox and return its output.

        Use this to execute, test or debug Python code, do calculations, or
        process data in a clean environment with no access to the host.

        Args:
            code: The complete Python program to run (it is written to /tmp/main.py in the sandbox and run with python3)

        Returns:
            The exit code plus stdout (and stderr, when the program wrote to it)
        """
        if not self.valves.FLOO_KEY:
            await emit_status(
                __event_emitter__,
                "Floo API key not set - add FLOO_KEY in the tool valves",
                done=True,
            )
            return (
                "Floo API key is not set. Add your key in the tool's valves "
                "(FLOO_KEY). You can create one in your Floo account at "
                "https://getfloo.com."
            )

        await emit_status(__event_emitter__, "Starting a Floo sandbox")
        try:
            result = await asyncio.to_thread(
                self._run_in_sandbox, ["python3", "/tmp/main.py"], code
            )
        except Exception as e:
            error_msg = f"Error running code in the Floo sandbox: {str(e)}"
            logger.error(error_msg)
            await emit_status(__event_emitter__, error_msg, done=True)
            return error_msg

        await emit_status(__event_emitter__, "Floo sandbox run finished", done=True)
        return result

    async def run_shell_command(
        self,
        command: str,
        __user__: Optional[dict] = None,
        __event_emitter__: Optional[Callable[[Any], Awaitable[None]]] = None,
    ) -> str:
        """
        Run a shell command in an isolated Floo sandbox and return its output.

        Use this for one-off commands (inspecting the environment, quick data
        checks, installing nothing persistent) in a clean Debian environment
        with no access to the host.

        Args:
            command: The shell command to run, e.g. "python3 --version && ls /tmp"

        Returns:
            The exit code plus stdout (and stderr, when the command wrote to it)
        """
        if not self.valves.FLOO_KEY:
            await emit_status(
                __event_emitter__,
                "Floo API key not set - add FLOO_KEY in the tool valves",
                done=True,
            )
            return (
                "Floo API key is not set. Add your key in the tool's valves "
                "(FLOO_KEY). You can create one in your Floo account at "
                "https://getfloo.com."
            )

        await emit_status(__event_emitter__, "Starting a Floo sandbox")
        try:
            result = await asyncio.to_thread(
                self._run_in_sandbox, ["sh", "-c", command]
            )
        except Exception as e:
            error_msg = f"Error running command in the Floo sandbox: {str(e)}"
            logger.error(error_msg)
            await emit_status(__event_emitter__, error_msg, done=True)
            return error_msg

        await emit_status(__event_emitter__, "Floo sandbox run finished", done=True)
        return result
