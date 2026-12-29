"""Offline tests for functions/veo3_pipe.py.

The real google-genai SDK runs here, against a stand-in for Google on 127.0.0.1.
It was an SDK release that stopped the pipe (3.0.0 refuses generate_videos with a
Gemini API key), and a mocked client would not have noticed.
"""

import asyncio
import importlib.util
import json
import os
import socket
import sys
import threading
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import fastapi  # noqa: F401  (loaded before sys.modules is patched)
import pytest

pytest.importorskip("google.genai.types")

PIPE_PATH = os.path.join(os.path.dirname(__file__), "..", "functions", "veo3_pipe.py")
CLIP = b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 200
CLIP_URI = "https://generativelanguage.googleapis.com/v1beta/files/abc123:download?alt=media"
DROP = "drop the connection"


def answer(*content, status="completed", **fields):
    steps = [{"type": "model_output", "content": list(content)}]
    return 200, {"id": "v1_1", "object": "interaction", "status": status, "steps": steps, **fields}


def error(code, message):
    return code, {"error": {"code": code, "status": "ERROR", "message": message}}


def file_in(state):
    return 200, {"name": "files/abc123", "state": state, "mimeType": "video/mp4"}


class GoogleHandler(BaseHTTPRequestHandler):
    """Plays the queued answers per call; without a queue the video simply works."""

    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def play(self, call, default):
        queue = self.server.answers.get(call)
        reply = queue.pop(0) if queue else default
        self.server.calls.append(call)
        if reply == DROP:
            self.close_connection = True
            self.connection.shutdown(socket.SHUT_RDWR)
            return
        code, body = reply
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "video/mp4" if isinstance(body, bytes) else "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.creates.append(body)
        self.play("create", answer({"type": "video", "mime_type": "video/mp4", "uri": CLIP_URI}))

    def do_GET(self):
        if ":download" in self.path:
            self.play("download", (200, CLIP))
        else:
            self.play("file", file_in("ACTIVE"))


@pytest.fixture
def google(monkeypatch):
    server = ThreadingHTTPServer(("127.0.0.1", 0), GoogleHandler)
    server.answers, server.calls, server.creates = {}, [], []
    threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
    monkeypatch.setenv("GOOGLE_GEMINI_BASE_URL", f"http://127.0.0.1:{server.server_port}")
    yield server
    server.shutdown()
    server.server_close()


def load_pipe(stored):
    async def upload_file_handler(request, file, metadata, process, user):
        stored.append(file.file.read())
        return {"id": "file-1"}

    stubs = {
        "open_webui": {},
        "open_webui.models": {},
        "open_webui.models.chats": {"Chats": SimpleNamespace(insert_chat_files=AsyncMock())},
        "open_webui.models.users": {
            "User": SimpleNamespace,
            "UserModel": SimpleNamespace,
            "Users": SimpleNamespace(
                get_user_by_id=AsyncMock(return_value=SimpleNamespace(id="user-1"))
            ),
        },
        "open_webui.routers": {},
        "open_webui.routers.files": {"upload_file_handler": upload_file_handler},
        "open_webui.utils": {},
        "open_webui.utils.chat": {"generate_chat_completion": AsyncMock()},
    }
    modules = {}
    for name, attrs in stubs.items():
        modules[name] = types.ModuleType(name)
        vars(modules[name]).update(attrs)
    with patch.dict(sys.modules, modules):
        spec = importlib.util.spec_from_file_location("veo3_pipe_under_test", PIPE_PATH)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module


def run_pipe(monkeypatch, content, **valves):
    """Send one chat message through the pipe; returns (reply, stored files, events)."""
    stored, events = [], []
    module = load_pipe(stored)
    monkeypatch.setattr(module.asyncio, "sleep", AsyncMock())  # no waiting between reads
    pipe = module.Pipe()
    pipe.valves = pipe.Valves(GOOGLE_API_KEY="test-key", **valves)

    async def emitter(event):
        events.append(event)

    reply = asyncio.run(
        pipe.pipe(
            body={"messages": [{"role": "user", "content": content}]},
            __user__={"id": "user-1"},
            __event_emitter__=emitter,
            __request__=object(),
        )
    )
    return reply, stored, events


def test_text_to_video(google, monkeypatch):
    reply, stored, events = run_pipe(monkeypatch, "A red ball rolls over a table")

    assert "[Download video](/api/v1/files/file-1/content)" in reply
    assert stored == [CLIP]
    assert [e["type"] for e in events][-2:] == ["status", "embeds"]
    (create,) = google.creates
    assert create["model"] == "gemini-omni-1.2-flash"
    assert create["input"][0]["content"] == [
        {"type": "text", "text": "A red ball rolls over a table"}
    ]


def test_attached_image_is_the_starting_frame(google, monkeypatch):
    content = [
        {"type": "text", "text": "Make it move"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,aW1hZ2U="}},
    ]
    _, stored, _ = run_pipe(monkeypatch, content)

    assert stored == [CLIP]
    image, text = google.creates[0]["input"][0]["content"]
    assert image == {"type": "image", "data": "aW1hZ2U=", "mime_type": "image/png"}
    assert text["text"] == "Make it move\nUse this image as the starting frame."


@pytest.mark.parametrize("failure", [error(503, "The model is overloaded."), DROP])
def test_a_failed_create_is_not_sent_again(google, monkeypatch, failure):
    google.answers["create"] = [failure]
    reply, stored, _ = run_pipe(monkeypatch, "A red ball")

    assert "❌ Video generation failed" in reply
    assert google.calls == ["create"]
    assert stored == []


def test_a_failed_read_does_not_lose_the_finished_video(google, monkeypatch):
    google.answers["file"] = [error(503, "Try again."), DROP, file_in("PROCESSING")]
    google.answers["download"] = [error(500, "Try again.")]
    _, stored, _ = run_pipe(monkeypatch, "A red ball")

    assert stored == [CLIP]
    assert google.calls.count("create") == 1


def test_reading_gives_up_after_five_failures(google, monkeypatch):
    google.answers["file"] = [error(403, "No access to this file.")] * 9
    reply, stored, _ = run_pipe(monkeypatch, "A red ball")

    assert "No access to this file." in reply
    assert google.calls == ["create"] + ["file"] * 5
    assert stored == []


@pytest.mark.parametrize(
    "refusal",
    [
        answer({"type": "text", "text": "I cannot make this video."}),
        answer(status="failed", errors=[{"code": 8, "message": "I cannot make this video."}]),
    ],
)
def test_the_reply_says_why_there_is_no_video(google, monkeypatch, refusal):
    google.answers["create"] = [refusal]
    reply, _, _ = run_pipe(monkeypatch, "A red ball")

    assert "Gemini returned no video" in reply
    assert "I cannot make this video." in reply


def test_a_saved_veo_model_is_explained_before_anything_is_sent(google, monkeypatch):
    reply, _, _ = run_pipe(monkeypatch, "A red ball", MODEL="veo-3.1-generate-preview")

    assert "gemini-omni-1.2-flash" in reply
    assert google.calls == []


def test_max_wait_time_ends_the_wait(google, monkeypatch):
    google.answers["file"] = [file_in("PROCESSING")] * 100000
    reply, stored, _ = run_pipe(monkeypatch, "A red ball", MAX_WAIT_TIME=1)

    assert "timed out after 1 seconds" in reply
    assert stored == []
