"""Offline tests for the loopling video tool.

Open WebUI internals (file storage, users, chats) and loopling's API are replaced
with stand-ins, so these tests need no Open WebUI install, no network and no key.
"""

import asyncio
import base64
import os
import sys
import types
from types import SimpleNamespace
from unittest.mock import AsyncMock

import aiohttp
import pytest


def _install_open_webui_stubs() -> None:
    """Stand-ins for the Open WebUI modules the tool imports (setdefault per
    module so it coexists with stubs installed by other test modules)."""
    defaults = {
        "open_webui": {},
        "open_webui.models": {},
        "open_webui.models.chats": {"Chats": SimpleNamespace(insert_chat_files=AsyncMock())},
        "open_webui.models.files": {"Files": SimpleNamespace(get_file_by_id=AsyncMock(return_value=None))},
        "open_webui.models.users": {
            "Users": SimpleNamespace(get_user_by_id=AsyncMock(return_value=None)),
            "UserModel": type("UserModel", (), {}),
        },
        "open_webui.routers": {},
        "open_webui.routers.files": {"upload_file_handler": AsyncMock()},
        "open_webui.storage": {},
        "open_webui.storage.provider": {"Storage": SimpleNamespace(get_file=lambda path: path)},
    }
    for name, attrs in defaults.items():
        module = sys.modules.setdefault(name, types.ModuleType(name))
        for attr, value in attrs.items():
            if isinstance(module, types.ModuleType) and not hasattr(module, attr):
                setattr(module, attr, value)


_install_open_webui_stubs()
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))

import loopling_media_tool  # noqa: E402
from loopling_media_tool import DEFAULT_API_BASE_URL, USAGE_URL, Tools  # noqa: E402

PNG_BYTES = b"\x89PNG\r\n\x1a\n" + b"\x00" * 200
MP4_BYTES = b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 200
SIGNED_URL = "https://files.example.test/clip.mp4?signature=secret"
FILE_ID = "dc969e69-506e-4257-88d8-12387068fc29"
JOB = {
    "id": "vgen_1",
    "status": "queued",
    "created_at": "2026-12-25T10:00:00.000Z",
    "deadline_at": "2026-12-25T11:00:00.000Z",
    "request": {"prompt": "a <b>lighthouse</b>"},
}
RUNNING = {**JOB, "status": "running", "progress": 40}
DONE = {
    **JOB,
    "status": "succeeded",
    "video": {"url": SIGNED_URL, "content_type": "video/mp4"},
    "usd_payg_charged": 0.39,
}


class Answer:
    def __init__(self, payload=None, status=200, body=b""):
        self.payload, self.status, self.body = payload, status, body
        self.headers = {"Content-Type": "video/mp4"}
        self.content_length = len(body)
        self.content = self

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, traceback):
        return False

    async def json(self, content_type="application/json"):
        if self.payload is None:
            raise ValueError("not JSON")
        return self.payload

    async def iter_chunked(self, size):
        yield self.body


def refusal(status, message, **extra):
    return Answer({"error": {"type": "some_error", "message": message, **extra}}, status)


GATEWAY_PAGE = Answer(None, 502)
CLIP = Answer(body=MP4_BYTES)


class FakeForm(dict):
    def add_field(self, name, value, filename, content_type):
        self[name] = (value, filename, content_type)


@pytest.fixture
def owui(monkeypatch):
    """A tool with a key, whose clock moves only when it sleeps."""
    user = SimpleNamespace(id="user-1", role="user")
    env = SimpleNamespace(tool=Tools(), uploads=[], statuses=[], requests=[], answers=[], now=0.0)
    env.tool.valves.LOOPLING_API_KEY = "lpl_test"

    async def save(request, file, metadata, process, user):
        env.uploads.append((file.filename, file.content_type, file.file.read(), metadata))
        return SimpleNamespace(id=f"file-{len(env.uploads)}", meta={})

    async def sleep(seconds):
        env.now += seconds

    async def emit(event):
        env.statuses.append(event["data"]["description"])

    class Session:
        def __init__(self, timeout=None, headers=None):
            self.headers = headers or {}

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, traceback):
            return False

        async def close(self):
            pass

        def request(self, method, url, headers=None, json=None, data=None, **kwargs):
            sent = {**self.headers, **(headers or {})}
            url = url.removeprefix(DEFAULT_API_BASE_URL)
            env.requests.append(SimpleNamespace(call=f"{method} {url}", headers=sent, json=json, data=data))
            answer = env.answers.pop(0)
            if isinstance(answer, Exception):
                raise answer
            return answer

        def get(self, url, **kwargs):
            return self.request("GET", url, **kwargs)

    class FakeUploadFile:  # other test modules replace fastapi with a MagicMock
        def __init__(self, file, filename, headers):
            self.file, self.filename, self.content_type = file, filename, headers["content-type"]

    monkeypatch.setattr(loopling_media_tool, "Headers", dict)
    monkeypatch.setattr(loopling_media_tool, "UploadFile", FakeUploadFile)
    monkeypatch.setattr(loopling_media_tool, "upload_file_handler", save)
    monkeypatch.setattr(
        loopling_media_tool, "Users", SimpleNamespace(get_user_by_id=AsyncMock(return_value=user))
    )
    env.link = AsyncMock()
    monkeypatch.setattr(loopling_media_tool, "Chats", SimpleNamespace(insert_chat_files=env.link))
    monkeypatch.setattr(loopling_media_tool, "time", SimpleNamespace(monotonic=lambda: env.now))
    monkeypatch.setattr(loopling_media_tool.asyncio, "sleep", sleep)
    monkeypatch.setattr(loopling_media_tool.aiohttp, "ClientSession", Session)
    monkeypatch.setattr(loopling_media_tool.aiohttp, "FormData", FakeForm)

    def run(method, *args, answers=(), **kwargs):
        env.requests, env.answers = [], list(answers)
        return asyncio.run(
            getattr(env.tool, method)(
                *args,
                __event_emitter__=emit,
                __user__={"id": "user-1", **kwargs.pop("user", {})},
                __request__=object(),
                __metadata__={"chat_id": "chat-1", "message_id": "msg-1"},
                **kwargs,
            )
        )

    env.run = run
    return env


def orders(env):
    return [request for request in env.requests if request.call == "POST /video/generations"]


def test_video_is_ordered_followed_stored_and_shown(owui):
    answers = [Answer(JOB, 202), Answer(RUNNING), Answer(DONE), CLIP]
    result = owui.run("generate_video", "a <b>lighthouse</b>", duration=5, answers=answers)

    page, context = result
    html = page.body.decode()
    assert "/api/v1/files/file-1/content" in html
    assert "a &lt;b&gt;lighthouse&lt;/b&gt;" in html
    assert context["files"] == ["/api/v1/files/file-1/content"]
    assert context["video_id"] == "vgen_1"

    order, first_check, second_check, download = owui.requests
    assert order.json == {
        "model": "happywan",
        "prompt": "a <b>lighthouse</b>",
        "duration": 5,
        "aspect_ratio": "16:9",
        "resolution": "720p",
        "metadata": {"client": "open-webui-tools"},
    }
    assert first_check.call == second_check.call == "GET /video/generations/vgen_1"
    assert order.headers["Authorization"] == first_check.headers["Authorization"] == "Bearer lpl_test"
    # The signed link gets no key, and neither reaches the chat.
    assert download.call == f"GET {SIGNED_URL}" and "Authorization" not in download.headers
    for text in (html, str(context), *owui.statuses):
        assert "lpl_test" not in text and "example.test" not in text

    assert owui.uploads == [
        ("loopling_vgen_1.mp4", "video/mp4", MP4_BYTES, {"chat_id": "chat-1", "message_id": "msg-1"})
    ]
    owui.link.assert_awaited_once_with(
        chat_id="chat-1", message_id="msg-1", file_ids=["file-1"], user_id="user-1"
    )
    assert "loopling video vgen_1: running, 40%" in owui.statuses
    assert owui.statuses[-1] == "loopling video ready ($0.39 in total)"


def test_plain_link_without_the_player(owui):
    owui.tool.valves.RETURN_HTML_EMBED = False
    result = owui.run("generate_video", "a lighthouse", answers=[Answer(DONE, 202), CLIP])
    assert "(/api/v1/files/file-1/content)" in result


def test_attached_image_is_uploaded_as_the_first_frame(owui):
    data_uri = "data:image/png;base64," + base64.b64encode(PNG_BYTES).decode()
    messages = [
        {"role": "user", "content": "![old](https://example.test/old.png)"},
        {
            "role": "user",
            "content": [{"type": "text", "text": "animate"}, {"type": "image_url", "image_url": {"url": data_uri}}],
        },
        {"role": "assistant", "content": ""},
    ]
    result = owui.run(
        "generate_video_from_image",
        "slow pan",
        __messages__=messages,
        answers=[Answer({"id": "file_7"}, 201), Answer(DONE, 202), CLIP],
    )

    assert isinstance(result, tuple), result
    upload, order, _ = owui.requests
    raw, filename, content_type = upload.data["file"]
    assert upload.call == "POST /files"
    assert (raw, content_type) == (PNG_BYTES, "image/png") and filename.endswith(".png")
    assert order.json["first_frame_url"] == "file_7"
    # Left out, so that the video takes the shape of the image.
    assert "aspect_ratio" not in order.json


def test_public_image_url_is_passed_on(owui):
    url = "https://images.example.test/a.png"
    owui.run("generate_video_from_image", "slow pan", image_url=url, answers=[Answer(DONE, 202), CLIP])
    assert owui.requests[0].json["first_frame_url"] == url


@pytest.mark.parametrize("image_url", [f"/api/v1/files/{FILE_ID}/content", FILE_ID])
@pytest.mark.parametrize("owner, uploaded", [("user-1", True), ("someone-else", False)])
def test_open_webui_file_is_read_only_with_access(monkeypatch, owui, tmp_path, owner, uploaded, image_url):
    (tmp_path / "input.png").write_bytes(PNG_BYTES)
    item = SimpleNamespace(
        user_id=owner, filename="input.png", path=str(tmp_path / "input.png"), meta={"content_type": "image/png"}
    )
    find = AsyncMock(return_value=item)
    monkeypatch.setattr(loopling_media_tool, "Files", SimpleNamespace(get_file_by_id=find))
    monkeypatch.setattr(loopling_media_tool, "Storage", SimpleNamespace(get_file=lambda path: path))
    access = types.ModuleType("open_webui.utils.access_control.files")
    access.has_access_to_file = AsyncMock(return_value=False)
    monkeypatch.setitem(sys.modules, "open_webui.utils.access_control.files", access)

    result = owui.run(
        "generate_video_from_image",
        "slow pan",
        image_url=image_url,
        answers=[Answer({"id": "file_7"}, 201), Answer(DONE, 202), CLIP],
    )

    find.assert_awaited_once_with(FILE_ID)
    if uploaded:
        assert owui.requests[0].data["file"][0] == PNG_BYTES
    else:
        assert "do not have access" in result
        assert owui.requests == []


def test_nothing_is_ordered_without_an_image(owui):
    assert "Attach an image" in owui.run("generate_video_from_image", "slow pan", __messages__=[])
    assert "Leave it empty" in owui.run("generate_video_from_image", "slow pan", image_url="photo.png")
    assert owui.requests == []


@pytest.mark.parametrize(
    "first_answer",
    [
        aiohttp.ServerDisconnectedError(),
        asyncio.TimeoutError(),
        GATEWAY_PAGE,
        refusal(500, "Something failed on our side"),
        refusal(409, "This key is still being read"),
    ],
)
def test_order_with_an_unknown_outcome_is_repeated_under_the_same_key(owui, first_answer):
    result = owui.run("generate_video", "a lighthouse", answers=[first_answer, Answer(DONE, 202), CLIP])

    assert isinstance(result, tuple), result
    first, second = orders(owui)
    assert first.headers["Idempotency-Key"] == second.headers["Idempotency-Key"]
    assert first.json == second.json

    owui.run("generate_video", "a lighthouse", answers=[Answer(DONE, 202), CLIP])
    assert orders(owui)[0].headers["Idempotency-Key"] != first.headers["Idempotency-Key"]


@pytest.mark.parametrize("second_answer", [GATEWAY_PAGE, refusal(429, "Slow down")])
def test_order_that_stays_unknown_is_not_sent_a_third_time(owui, second_answer):
    result = owui.run("generate_video", "a lighthouse", answers=[GATEWAY_PAGE, second_answer])
    assert len(owui.requests) == 2
    assert "may have been ordered" in result and USAGE_URL in result


def test_refused_order_is_final(owui):
    answer = refusal(402, "This needs $0.39, you have $0.10.", top_up_url="https://loopling.ai/top-up")
    result = owui.run("generate_video", "a lighthouse", answers=[answer])
    assert len(owui.requests) == 1
    assert "This needs $0.39, you have $0.10. https://loopling.ai/top-up" in result
    assert owui.statuses[-1] == result


def test_failed_status_checks_do_not_lose_the_video(owui):
    failures = [aiohttp.ServerDisconnectedError(), GATEWAY_PAGE, refusal(429, "Slow down"), refusal(503, "Busy")] * 3
    result = owui.run("generate_video", "a lighthouse", answers=[Answer(JOB, 202), *failures, Answer(DONE), CLIP])
    assert isinstance(result, tuple), result
    assert len(orders(owui)) == 1


def test_waits_until_loopling_ends_the_video(owui):
    slow = {**RUNNING, "estimated_seconds": 600}
    result = owui.run(
        "generate_video", "a lighthouse", answers=[Answer(slow, 202), *[Answer(slow)] * 50, Answer(DONE), CLIP]
    )
    assert isinstance(result, tuple), result
    assert owui.now == 51 * 60  # one check a minute: a tenth of the estimate

    # deadline_at is an hour after created_at. A minute later the tool stops asking.
    owui.now = 0.0
    result = owui.run("generate_video", "a lighthouse", answers=[Answer(slow, 202), *[GATEWAY_PAGE] * 100])
    assert 61 * 60 <= owui.now <= 63 * 60
    assert "vgen_1" in result and "collect_video" in result


def test_video_that_could_not_be_saved_is_collected_without_a_new_order(monkeypatch, owui):
    save = loopling_media_tool.upload_file_handler
    monkeypatch.setattr(loopling_media_tool, "upload_file_handler", AsyncMock(side_effect=OSError("disk full")))
    result = owui.run("generate_video", "a lighthouse", answers=[Answer(DONE, 202), CLIP])
    assert "vgen_1" in result and "collect_video" in result
    assert "example.test" not in result

    monkeypatch.setattr(loopling_media_tool, "upload_file_handler", save)
    result = owui.run("collect_video", "vgen_1", answers=[Answer(DONE), CLIP])
    assert result[1]["files"] == ["/api/v1/files/file-1/content"]
    assert [request.call for request in owui.requests] == [
        "GET /video/generations/vgen_1", f"GET {SIGNED_URL}"
    ]


def test_failed_video_says_why(owui):
    failed = {**JOB, "status": "failed", "error": {"message": "The render did not finish. Nothing was charged."}}
    result = owui.run("generate_video", "a lighthouse", answers=[Answer(JOB, 202), Answer(failed)])
    assert "Nothing was charged" in result and "collect_video" not in result
    assert owui.uploads == []


def test_user_valves_override_key_model_and_resolution(owui):
    own = owui.tool.UserValves(LOOPLING_API_KEY="lpl_own", VIDEO_MODEL="seedance-2.5", RESOLUTION="1080p")
    owui.run("generate_video", "a lighthouse", user={"valves": own}, answers=[Answer(DONE, 202), CLIP])
    order = owui.requests[0]
    assert order.headers["Authorization"] == "Bearer lpl_own"
    assert (order.json["model"], order.json["resolution"]) == ("seedance-2.5", "1080p")


def test_missing_key_is_reported_without_a_request(owui):
    owui.tool.valves.LOOPLING_API_KEY = ""
    assert "LOOPLING_API_KEY" in owui.run("generate_video", "a lighthouse")
    assert owui.requests == []
