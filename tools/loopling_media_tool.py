"""
title: loopling Video Generator
description: Generate videos from text or from an image through the loopling API. Videos are stored in Open WebUI file storage and shown in an inline player.
author: samuelxiong630
author_url: https://github.com/samuelxiong630
version: 1.0.0
license: MIT
required_open_webui_version: 0.9.1
"""

import asyncio
import base64
import binascii
import html
import io
import json
import logging
import mimetypes
import os
import re
import time
import uuid
from collections.abc import Awaitable, Callable
from datetime import datetime
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union
from urllib.parse import quote

import aiohttp
from fastapi import HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
from starlette.datastructures import Headers

from open_webui.models.chats import Chats
from open_webui.models.files import Files
from open_webui.models.users import UserModel, Users
from open_webui.routers.files import upload_file_handler
from open_webui.storage.provider import Storage

log = logging.getLogger(__name__)

DEFAULT_API_BASE_URL = "https://loopling.ai/v1"
DEFAULT_VIDEO_MODEL = "happywan"
USAGE_URL = "https://loopling.ai/developers/usage"
# Sent with every order, so that loopling can tell which program it came from.
ORDER_METADATA = {"client": "open-webui-tools"}

FINAL_STATUSES = frozenset({"succeeded", "failed", "cancelled"})
POLL_SECONDS = 5.0
RESEND_DELAY_SECONDS = 5.0
REQUEST_TIMEOUT_SECONDS = 120.0

MAX_ERROR_DETAIL_CHARS = 400
# loopling's upload endpoint accepts images up to 30 MB.
MAX_INPUT_IMAGE_BYTES = 30 * 1024 * 1024
# An Open WebUI file: /api/v1/files/{id}[/content], or the bare ID, which is what Open WebUI
# shows a chat model as the "url" of an attached file.
OWUI_FILE_RE = re.compile(
    r"^(?:(?:https?://[^/\s]+)?/api/v1/files/)?([0-9a-f]{8}-[0-9a-f-]{27})(?:/content)?/?(?:[?#]\S*)?$", re.I
)
DATA_IMAGE_RE = re.compile(r"^data:(image/[a-z0-9.+-]+)(?:;[^,;]*)*;base64,(.*)$", re.I | re.S)
MARKDOWN_IMAGE_RE = re.compile(r"!\[[^\]]*\]\(((?:https?://|data:image/|/api/v1/files/)[^\s\)]+)\)")

EventEmitter = Optional[Callable[[Dict[str, Any]], Awaitable[None]]]


class LooplingError(RuntimeError):
    """loopling refused a request or did not finish it. ``str(exc)`` is safe to show.

    ``status`` is the HTTP status of loopling's own error answer. It is 0 when no
    readable answer came back, so nobody knows whether the request was accepted.
    """

    def __init__(self, message: str, status: int = 0):
        super().__init__(message)
        self.status = status


def _short(value: Any, limit: int = MAX_ERROR_DETAIL_CHARS) -> str:
    text = " ".join(str(value).split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


# ---------------------------------------------------------------------------
# Open WebUI media storage helpers (canonical, v0.12.5)
# ---------------------------------------------------------------------------

# Mirrors open_webui.utils.chat_id (v0.12.5). Kept local so the tool also
# imports on older servers that do not ship that module.
TEMPORARY_CHAT_ID_PREFIXES = ("temporary:", "local:")
CHANNEL_CHAT_ID_PREFIX = "channel:"
NON_SAVED_CHAT_ID_PREFIXES = (*TEMPORARY_CHAT_ID_PREFIXES, CHANNEL_CHAT_ID_PREFIX)

# Preferred extensions (mimetypes.guess_extension gives odd ones, e.g. .mpga).
MEDIA_EXTENSIONS = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/jpg": ".jpg",
    "image/webp": ".webp",
    "image/gif": ".gif",
    "audio/mpeg": ".mp3",
    "audio/mp3": ".mp3",
    "audio/wav": ".wav",
    "audio/x-wav": ".wav",
    "audio/wave": ".wav",
    "audio/flac": ".flac",
    "audio/x-flac": ".flac",
    "audio/ogg": ".ogg",
    "audio/opus": ".opus",
    "audio/aac": ".aac",
    "audio/mp4": ".m4a",
    "video/mp4": ".mp4",
    "video/webm": ".webm",
    "video/quicktime": ".mov",
    "image/svg+xml": ".svg",
    "model/gltf-binary": ".glb",
}

TRANSIENT_HTTP_STATUSES = frozenset({429, 502, 503, 504})


class MediaStorageError(Exception):
    """Saving/downloading media failed. ``str(exc)`` is safe to show the user
    and the LLM: it never contains provider URLs, keys or response bodies."""

    def __init__(self, message: str, status_code: Optional[int] = None):
        super().__init__(message)
        self.status_code = status_code


def is_saved_chat_id(chat_id: Any) -> bool:
    """True for a persisted chat (not temporary/local/channel)."""
    return isinstance(chat_id, str) and bool(chat_id) and not chat_id.startswith(
        NON_SAVED_CHAT_ID_PREFIXES
    )


def normalize_content_type(content_type: Optional[str], default: str = "application/octet-stream") -> str:
    """'Audio/MPEG; charset=x' -> 'audio/mpeg'."""
    value = (content_type or "").split(";", 1)[0].strip().lower()
    return value if re.fullmatch(r"[a-z0-9.+-]+/[a-z0-9.+-]+", value or "") else default


def extension_for(content_type: str) -> str:
    ct = normalize_content_type(content_type)
    return MEDIA_EXTENSIONS.get(ct) or mimetypes.guess_extension(ct) or ".bin"


def safe_filename(name: Optional[str], content_type: str, prefix: str = "media") -> str:
    """Basename only, conservative charset, extension that matches the type."""
    ext = extension_for(content_type)
    base = os.path.basename(str(name or "")).strip()
    stem, given_ext = os.path.splitext(base)
    stem = re.sub(r"[^\w.-]+", "_", stem, flags=re.UNICODE).strip("._")[:80]
    if not stem:
        clean_prefix = re.sub(r"[^\w-]+", "_", str(prefix or "")).strip("_") or "media"
        stem = f"{clean_prefix}_{uuid.uuid4().hex[:8]}"
    given_ext = given_ext.lower()
    if given_ext and re.fullmatch(r"\.[a-z0-9]{1,5}", given_ext) and (
        mimetypes.guess_type(f"x{given_ext}")[0] == normalize_content_type(content_type)
    ):
        ext = given_ext
    return f"{stem}{ext}"


async def resolve_user(user: Any) -> Optional[UserModel]:
    """Accept the ``__user__`` dict (or a UserModel) and return a UserModel."""
    if isinstance(user, UserModel):
        return user
    user_id = user.get("id") if isinstance(user, dict) else getattr(user, "id", None)
    if not user_id:
        return None
    try:
        return await Users.get_user_by_id(user_id)
    except Exception as exc:  # DB hiccup -> treated as "no user"
        log.warning("Could not resolve Open WebUI user (%s)", type(exc).__name__)
        return None


def chat_context(
    metadata: Optional[dict],
    chat_id: Optional[str] = None,
    message_id: Optional[str] = None,
) -> Tuple[Optional[str], Optional[str]]:
    """(chat_id, message_id) from ``__metadata__`` or ``__chat_id__``/``__message_id__``."""
    meta = metadata if isinstance(metadata, dict) else {}
    cid = chat_id or meta.get("chat_id")
    mid = message_id or meta.get("message_id")
    return (cid if isinstance(cid, str) and cid else None, mid if isinstance(mid, str) and mid else None)


def _upload_metadata(chat_id: Optional[str], message_id: Optional[str], extra: Optional[dict]) -> dict:
    meta: Dict[str, Any] = {}
    if isinstance(extra, dict):
        # Never let callers smuggle routing keys; we set them below.
        meta.update({k: v for k, v in extra.items() if k not in ("chat_id", "message_id", "channel_id", "file_hash")})
    if chat_id and chat_id.startswith(CHANNEL_CHAT_ID_PREFIX):
        channel_id = chat_id[len(CHANNEL_CHAT_ID_PREFIX):]
        if channel_id:
            meta["channel_id"] = channel_id  # upload_file_handler adds file to channel
    elif chat_id:
        meta["chat_id"] = chat_id
    if message_id:
        meta["message_id"] = message_id
    return meta


def _file_id(file_item: Any) -> Optional[str]:
    if isinstance(file_item, dict):  # process=True returns {'status': True, **model_dump()}
        value = file_item.get("id")
    else:
        value = getattr(file_item, "id", None)
    return value if isinstance(value, str) and value else None


async def save_media_bytes(
    data: bytes,
    *,
    request: Any,
    user: Any,
    content_type: str,
    filename: Optional[str] = None,
    metadata: Optional[dict] = None,
    chat_id: Optional[str] = None,
    message_id: Optional[str] = None,
    extra_metadata: Optional[dict] = None,
    prefix: str = "media",
    allow_fallback: bool = False,
    fallback_url: Optional[str] = None,
) -> Dict[str, Any]:
    """Store ``data`` in Open WebUI and link it to the chat message.

    :param request: the tool's ``__request__`` (required).
    :param user: ``__user__`` dict or a UserModel (required).
    :param content_type: real MIME type of ``data`` (e.g. "audio/mpeg").
    :param metadata: the tool's ``__metadata__`` (chat_id/message_id read from it).
    :param allow_fallback/fallback_url: explicit opt-in only. When both are set
        and saving fails, the provider URL is returned instead of raising.
    :returns: {"id", "url" ("/api/v1/files/{id}/content"), "name",
        "content_type", "size", "linked", "fallback"}
    :raises MediaStorageError: on any failure (unless the opt-in fallback applies).
    """
    try:
        return await _save_media_bytes(
            data,
            request=request,
            user=user,
            content_type=content_type,
            filename=filename,
            metadata=metadata,
            chat_id=chat_id,
            message_id=message_id,
            extra_metadata=extra_metadata,
            prefix=prefix,
        )
    except MediaStorageError as exc:
        if allow_fallback and is_http_url(fallback_url):
            log.warning("Media storage failed, using opt-in provider URL fallback: %s", exc)
            return {
                "id": None,
                "url": fallback_url,
                "name": None,
                "content_type": normalize_content_type(content_type),
                "size": len(data) if isinstance(data, (bytes, bytearray)) else 0,
                "linked": False,
                "fallback": True,
                "error": str(exc),
            }
        raise


async def _save_media_bytes(
    data: bytes,
    *,
    request: Any,
    user: Any,
    content_type: str,
    filename: Optional[str],
    metadata: Optional[dict],
    chat_id: Optional[str],
    message_id: Optional[str],
    extra_metadata: Optional[dict],
    prefix: str,
) -> Dict[str, Any]:
    if not isinstance(data, (bytes, bytearray)) or not data:
        raise MediaStorageError("The generated file is empty.")
    if request is None:
        raise MediaStorageError("Open WebUI request context is unavailable.")
    user_model = await resolve_user(user)
    if user_model is None:
        raise MediaStorageError("The requesting Open WebUI user could not be resolved.")

    ct = normalize_content_type(content_type)
    name = safe_filename(filename, ct, prefix)
    cid, mid = chat_context(metadata, chat_id, message_id)
    upload = UploadFile(
        file=io.BytesIO(bytes(data)),
        filename=name,
        headers=Headers({"content-type": ct}),
    )
    try:
        file_item = await upload_file_handler(
            request,
            file=upload,
            metadata=_upload_metadata(cid, mid, extra_metadata),
            process=False,
            user=user_model,
        )
    except HTTPException as exc:
        if exc.status_code == 413:
            detail = exc.detail if isinstance(exc.detail, str) else ""
            limit = re.search(r"less than ([0-9.]+ ?MB)", detail or "")
            raise MediaStorageError(
                "The generated file ({:.1f} MB) exceeds Open WebUI's upload size limit{}. "
                "Ask an admin to raise Admin Settings > Documents > Max Upload Size.".format(
                    len(data) / (1024 * 1024), f" ({limit.group(1)})" if limit else ""
                ),
                status_code=413,
            ) from None
        raise MediaStorageError(
            f"Open WebUI rejected the file (HTTP {exc.status_code}).", status_code=exc.status_code
        ) from None
    except Exception as exc:  # storage backend / DB error: deterministic here, no retry
        log.exception("upload_file_handler failed")
        raise MediaStorageError(f"Saving the file to Open WebUI failed ({type(exc).__name__}).") from None

    file_id = _file_id(file_item)
    if not file_id:
        raise MediaStorageError("Open WebUI did not return a file ID.")

    linked = False
    if is_saved_chat_id(cid) and mid:
        # Same as upload_image: makes the file part of the chat (shared-chat access).
        try:
            linked = bool(
                await Chats.insert_chat_files(
                    chat_id=cid, message_id=mid, file_ids=[file_id], user_id=user_model.id
                )
            )
        except Exception as exc:  # not fatal: the owner can still read the file
            log.warning("Could not link file to chat (%s)", type(exc).__name__)

    meta = (file_item.get("meta") if isinstance(file_item, dict) else getattr(file_item, "meta", None)) or {}
    return {
        "id": file_id,
        "url": f"/api/v1/files/{file_id}/content",
        "name": meta.get("name") or name,
        "content_type": meta.get("content_type") or ct,
        "size": meta.get("size") or len(data),
        "linked": linked,
        "fallback": False,
    }


def is_http_url(url: Any) -> bool:
    return isinstance(url, str) and re.match(r"^https?://[^\s/]+", url, re.I) is not None


async def fetch_media_bytes(
    url: str,
    *,
    headers: Optional[Dict[str, str]] = None,
    session: Optional[aiohttp.ClientSession] = None,
    timeout: float = 120.0,
    max_bytes: Optional[int] = 512 * 1024 * 1024,
    retries: int = 2,
    retry_delay: float = 2.0,
    min_bytes: int = 1,
    ssl: Any = None,
    allow_redirects: bool = True,
) -> Tuple[bytes, str]:
    """GET a provider/backend output. Returns (bytes, normalized content_type).

    Retries ONLY transient network failures (connection errors, timeouts,
    HTTP 429/502/503/504) up to ``retries`` extra attempts. Other HTTP errors
    (404, 401, ...) and oversize bodies fail immediately. Error messages never
    contain the URL (signed URLs / keys) or the response body.

    aiohttp drops Authorization/Cookie on cross-origin redirects but NOT custom
    key headers (e.g. "x-api-key"): pass allow_redirects=False when ``headers``
    carry such a key and the output URL may redirect to another host.
    """
    if not is_http_url(url):
        raise MediaStorageError("The provider returned an invalid output URL.")
    attempts = max(0, int(retries)) + 1
    last_error = "unknown error"
    for attempt in range(1, attempts + 1):
        transient = False
        try:
            own = session is None
            sess = session or aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=timeout))
            try:
                async with sess.get(url, headers=headers, ssl=ssl, allow_redirects=allow_redirects) as resp:
                    if resp.status != 200:
                        transient = resp.status in TRANSIENT_HTTP_STATUSES
                        last_error = f"HTTP {resp.status}"
                        if not transient:
                            raise MediaStorageError(
                                f"Downloading the generated file failed ({last_error}).", status_code=resp.status
                            )
                    else:
                        if max_bytes and resp.content_length and resp.content_length > max_bytes:
                            raise MediaStorageError("The generated file is too large to download.")
                        buf = bytearray()
                        async for chunk in resp.content.iter_chunked(1 << 16):
                            buf.extend(chunk)
                            if max_bytes and len(buf) > max_bytes:
                                raise MediaStorageError("The generated file is too large to download.")
                        if len(buf) < max(1, min_bytes):
                            # Output not ready yet (some backends 200 with an empty body).
                            transient = True
                            last_error = "empty response"
                        else:
                            return bytes(buf), normalize_content_type(resp.headers.get("Content-Type"))
            finally:
                if own:
                    await sess.close()
        except MediaStorageError:
            raise
        except (aiohttp.ClientConnectionError, aiohttp.ClientPayloadError, asyncio.TimeoutError) as exc:
            transient = True
            last_error = type(exc).__name__
        except aiohttp.ClientError as exc:  # e.g. InvalidURL, TooManyRedirects
            raise MediaStorageError(f"Downloading the generated file failed ({type(exc).__name__}).") from None
        if transient and attempt < attempts:
            log.info("Transient download failure (%s), retry %d/%d", last_error, attempt, attempts - 1)
            await asyncio.sleep(retry_delay * attempt)
            continue
        break
    raise MediaStorageError(f"Downloading the generated file failed ({last_error}).")

# ---------------------------------------------------------------------------
# Inline embed builders (canonical, v0.12.5)
# ---------------------------------------------------------------------------


def esc(value: Any) -> str:
    """HTML-escape any text for element content or a quoted attribute."""
    return html.escape("" if value is None else str(value), quote=True)


def script_json(value: Any) -> str:
    """JSON for inclusion inside <script>: '<', '>', '&' and U+2028/9 escaped,
    so '</script>' or '<!--' in data can never terminate the block."""
    return (
        json.dumps(value, ensure_ascii=True)
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )


def _clean_urls(urls: Union[str, Iterable[str], None]) -> List[str]:
    if isinstance(urls, str):
        urls = [urls]
    return [u for u in (urls or []) if isinstance(u, str) and u.strip()]


# --------------------------------------------------------------------------
# Shared runtime (plain string: no f-string brace escaping, data via JSON)
# --------------------------------------------------------------------------

_RUNTIME_JS = r"""
(function () {
  var M = window.OWUIMedia = {};
  // Same-origin relative Open WebUI API path ("/api/..."), never "//host" or "/\host".
  M.isLocalApi = function (u) {
    return typeof u === 'string' && /^\/api\/[A-Za-z0-9]/.test(u) && u.indexOf('\\') === -1;
  };
  M.isHttp = function (u) { return typeof u === 'string' && /^https?:\/\/[^\s\/]+/i.test(u); };
  M.isSafe = function (u) { return M.isLocalApi(u) || M.isHttp(u); };
  // Document origin. NOT location.origin: for about:srcdoc that is always "null".
  M.origin = (function () {
    try { return typeof self.origin === 'string' ? self.origin : 'null'; } catch (e) { return 'null'; }
  })();
  // allow-same-origin on? (srcdoc then shares the chat page origin; parent is readable)
  M.sameOrigin = (function () {
    try {
      return M.origin !== 'null' && window.parent !== window && window.parent.origin === M.origin &&
        !!window.parent.document;
    } catch (e) { return false; }
  })();
  function resolvesHere(u) {
    try { return new URL(u, document.baseURI).origin === M.origin; } catch (e) { return false; }
  }
  function token() {
    if (!M.sameOrigin) return null;
    try { return window.localStorage.getItem('token') || null; } catch (e) { return null; }
  }
  // Bearer fetch -> blob: URL. Only for same-origin relative /api/ paths.
  M.blobUrl = function (u) {
    if (!M.sameOrigin || !M.isLocalApi(u) || !resolvesHere(u)) {
      return Promise.reject(new Error('not authorized for this URL'));
    }
    var t = token(), opts = { credentials: 'same-origin' };
    if (t) opts.headers = { 'Authorization': 'Bearer ' + t };
    return fetch(u, opts).then(function (r) {
      if (!r.ok) throw new Error('HTTP ' + r.status);
      return r.blob();
    }).then(function (b) { return URL.createObjectURL(b); });
  };

  var pending = false;
  M.postHeight = function () {
    if (pending) return;
    pending = true;
    (window.requestAnimationFrame || setTimeout)(function () {
      pending = false;
      var root = document.getElementById('owui-root') || document.body;
      var h = Math.ceil(root.getBoundingClientRect().height +
        (parseFloat(getComputedStyle(document.body).paddingTop) || 0) +
        (parseFloat(getComputedStyle(document.body).paddingBottom) || 0));
      try { window.parent.postMessage({ type: 'iframe:height', height: h }, '*'); } catch (e) {}
    });
  };
  window.addEventListener('load', M.postHeight);
  window.addEventListener('resize', M.postHeight);
  if (window.ResizeObserver) {
    try { new ResizeObserver(M.postHeight).observe(document.getElementById('owui-root') || document.body); } catch (e) {}
  }

  M.fallback = function (box, u, what) {
    if (!box) return;
    box.innerHTML = '';
    box.className += ' owui-fallback';
    var p = document.createElement('div');
    p.className = 'owui-fallback-text';
    p.textContent = 'The ' + (what || 'media') + ' could not be loaded inside this embed.';
    box.appendChild(p);
    if (M.isSafe(u)) {
      var a = document.createElement('a');
      a.href = u; a.target = '_blank'; a.rel = 'noopener noreferrer';
      a.className = 'owui-btn';
      a.textContent = 'Open / download ' + (what || 'file');
      box.appendChild(a);
    }
    if (M.isLocalApi(u) && !M.sameOrigin) {
      var h = document.createElement('div');
      h.className = 'owui-fallback-hint';
      h.textContent = 'To view it inline, enable Settings > Interface > "iframe Sandbox Allow Same Origin".';
      box.appendChild(h);
    }
    M.postHeight();
  };

  // Load url into an <img>/<audio>/<video>. onFail() after every strategy failed.
  M.load = function (el, u, onFail) {
    var tried = false;
    function fail() { if (onFail) onFail(); }
    if (!M.isSafe(u)) { fail(); return; }
    el.addEventListener('error', function () {
      if (tried || !M.isLocalApi(u) || !M.sameOrigin) { fail(); return; }
      tried = true;  // direct src failed (e.g. no cookie) -> Bearer blob
      M.blobUrl(u).then(function (b) { el.dataset.blob = b; el.src = b; }).catch(fail);
    });
    el.addEventListener('load', M.postHeight);
    el.addEventListener('loadedmetadata', M.postHeight);
    el.src = u;  // direct first: streams/range requests, uses the cookie when it is sent
  };

  // Download: same-origin -> blob with Bearer; otherwise a top-level tab (cookie is sent).
  M.download = function (u, name, el) {
    if (!M.isSafe(u)) return;
    function save(href) {
      var a = document.createElement('a');
      a.href = href; a.download = name || ''; a.rel = 'noopener';
      document.body.appendChild(a); a.click(); document.body.removeChild(a);
    }
    function openTab() {
      var a = document.createElement('a');
      a.href = u; a.target = '_blank'; a.rel = 'noopener noreferrer';
      document.body.appendChild(a); a.click(); document.body.removeChild(a);
    }
    if (el && el.dataset && el.dataset.blob) { save(el.dataset.blob); return; }
    if (M.isLocalApi(u) && M.sameOrigin) {
      M.blobUrl(u).then(function (b) { save(b); setTimeout(function () { URL.revokeObjectURL(b); }, 30000); })
        .catch(openTab);
      return;
    }
    openTab();
  };
})();
"""

_BASE_CSS = """
* { margin: 0; padding: 0; box-sizing: border-box; }
html, body { background: transparent; overflow: hidden; }
body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif; }
.owui-btn {
  display: inline-block; padding: 8px 14px; margin-top: 8px; border-radius: 8px;
  font-size: 12px; font-weight: 600; text-decoration: none; cursor: pointer;
  color: #333; background: rgba(0,0,0,0.06); border: 1px solid rgba(0,0,0,0.12);
}
.owui-btn:hover { background: rgba(0,0,0,0.1); }
.owui-fallback { padding: 14px 16px; border-radius: 12px; line-height: 1.5;
  background: rgba(0,0,0,0.05); border: 1px dashed rgba(0,0,0,0.2); color: #444; font-size: 13px; }
.owui-fallback-hint { margin-top: 8px; font-size: 11px; color: #777; }
.prompt-bubble {
  background: rgba(0,0,0,0.05); border: 1px solid rgba(0,0,0,0.1); border-radius: 12px;
  padding: 12px 16px; margin: 8px 0 0 0; font-size: 13px; line-height: 1.5; color: #333;
  word-wrap: break-word; white-space: pre-wrap;
}
.prompt-label { font-weight: 600; color: #666; margin-bottom: 4px; font-size: 11px;
  text-transform: uppercase; letter-spacing: 0.5px; white-space: normal; }
.prompt-text { color: #444; }
@media (prefers-color-scheme: dark) {
  .owui-btn { color: #e0e0e0; background: rgba(255,255,255,0.08); border-color: rgba(255,255,255,0.12); }
  .owui-btn:hover { background: rgba(255,255,255,0.15); }
  .owui-fallback { background: rgba(255,255,255,0.05); border-color: rgba(255,255,255,0.2); color: #ccc; }
  .owui-fallback-hint { color: #999; }
  .prompt-bubble { background: rgba(255,255,255,0.05); border-color: rgba(255,255,255,0.1); color: #ddd; }
  .prompt-label { color: #aaa; }
  .prompt-text { color: #ccc; }
}
"""


def _page(title: str, css: str, body: str, data: Any, script: str) -> str:
    return (
        "<!DOCTYPE html>\n<html>\n<head>\n<meta charset=\"UTF-8\">\n"
        "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1.0\">\n"
        f"<title>{esc(title)}</title>\n<style>{_BASE_CSS}{css}</style>\n</head>\n<body>\n"
        f"<div id=\"owui-root\">{body}</div>\n"
        f"<script>{_RUNTIME_JS}</script>\n"
        f"<script>(function (DATA) {{{script}}})({script_json(data)});</script>\n"
        "</body>\n</html>"
    )


def _prompt_bubble(label: str, text: Optional[str]) -> str:
    if not text:
        return ""
    return (
        '<div class="prompt-bubble"><div class="prompt-label">'
        f"{esc(label)}</div><div class=\"prompt-text\">{esc(text)}</div></div>"
    )


# --------------------------------------------------------------------------
# Video player (text_to_video_comfyui / muapi look)
# --------------------------------------------------------------------------

_VIDEO_CSS = """
.media-wrapper { margin: 0 0 8px 0; border-radius: 12px; overflow: hidden; line-height: 0; background: #000; }
.media-wrapper video { width: 100%; max-width: 100%; height: auto; display: block; border: none; background: #000; }
.media-wrapper.owui-fallback { background: transparent; line-height: 1.5; }
.video-actions { display: flex; gap: 8px; flex-wrap: wrap; margin: -2px 0 8px 0; }
.video-actions .owui-btn { margin-top: 0; }
"""

_VIDEO_JS = r"""
var M = window.OWUIMedia, list = document.getElementById('videos');
DATA.items.forEach(function (it, i) {
  var w = document.createElement('div'); w.className = 'media-wrapper';
  var v = document.createElement('video');
  v.controls = true; v.playsInline = true; v.preload = 'metadata';
  if (DATA.loop) v.loop = true;
  if (DATA.muted) v.muted = true;
  w.appendChild(v); list.appendChild(w);
  var acts = document.createElement('div'); acts.className = 'video-actions';
  var b = document.createElement('a'); b.href = '#'; b.className = 'owui-btn';
  b.textContent = DATA.items.length > 1 ? ('Download video ' + (i + 1)) : 'Download video';
  b.addEventListener('click', function (e) { e.preventDefault(); M.download(it.url, it.name, v); });
  acts.appendChild(b); list.appendChild(acts);
  M.load(v, it.url, function () { acts.style.display = 'none'; M.fallback(w, it.url, 'video'); });
});
"""


def video_player_embed(
    urls: Union[str, Sequence[str]],
    *,
    prompt: str = "",
    prompt_label: str = "Prompt",
    title: str = "Generated Video",
    download_names: Optional[Sequence[str]] = None,
    loop: bool = False,
    muted: bool = False,
) -> str:
    """One or more <video controls> players with a download button and prompt bubble."""
    clean = _clean_urls(urls)
    items = []
    for i, u in enumerate(clean):
        name = (download_names[i] if download_names and i < len(download_names) else None) or f"video-{i + 1}.mp4"
        items.append({"url": u, "name": name})
    body = '<div id="videos"></div>' + _prompt_bubble(prompt_label, prompt)
    return _page(title, _VIDEO_CSS, body, {"items": items, "loop": bool(loop), "muted": bool(muted)}, _VIDEO_JS)


# --------------------------------------------------------------------------
# Return helper
# --------------------------------------------------------------------------


def embed_result(html_content: str, context: Union[str, dict]):
    """Return value for a tool method: (HTMLResponse inline embed, LLM context).

    Open WebUI (utils/middleware.py process_tool_result) renders the HTML as an
    embed and gives ``context`` (str/dict/list) to the model instead of the HTML.
    """
    from fastapi.responses import HTMLResponse

    return (
        HTMLResponse(content=html_content, headers={"Content-Disposition": "inline"}),
        context,
    )



# ---------------------------------------------------------------------------
# Tool
# ---------------------------------------------------------------------------


class Tools:
    class UserValves(BaseModel):
        LOOPLING_API_KEY: Optional[str] = Field(
            default=None,
            description="Override the loopling API key for this user.",
            json_schema_extra={"input": {"type": "password"}},
        )
        VIDEO_MODEL: Optional[str] = Field(
            default=None,
            description="Override the video model ID.",
        )
        RESOLUTION: Optional[str] = Field(
            default=None,
            description="Override the resolution.",
        )

    class Valves(BaseModel):
        LOOPLING_API_KEY: str = Field(
            default="",
            description="loopling API key, from https://loopling.ai/developers/keys",
            json_schema_extra={"input": {"type": "password"}},
        )
        API_BASE_URL: str = Field(
            default=DEFAULT_API_BASE_URL,
            description="loopling API base URL.",
        )
        VIDEO_MODEL: str = Field(
            default=DEFAULT_VIDEO_MODEL,
            description="Video model ID. All models: https://loopling.ai/developers/docs/models",
        )
        RESOLUTION: str = Field(
            default="720p",
            description="480p, 720p, 1080p, 2k or 4k, as far as the model has it.",
        )
        RETURN_HTML_EMBED: bool = Field(
            default=True,
            description="Return an inline HTML video player upon completion.",
        )

    def __init__(self) -> None:
        self.valves = self.Valves()

    def _resolve_config(self, __user__: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """The admin valves, with whatever this user has set in their own valves."""
        own = (__user__ or {}).get("valves")
        if isinstance(own, dict):
            own = self.UserValves(**own)

        def pick(name: str) -> str:
            value = getattr(own, name, None)
            return (value if isinstance(value, str) and value.strip() else getattr(self.valves, name)).strip()

        return {
            "api_key": pick("LOOPLING_API_KEY"),
            "base_url": self.valves.API_BASE_URL.strip().rstrip("/"),
            "model": pick("VIDEO_MODEL"),
            "resolution": pick("RESOLUTION"),
            "return_html_embed": self.valves.RETURN_HTML_EMBED,
        }

    async def _emit_status(self, emitter: EventEmitter, description: str, *, done: bool) -> None:
        if emitter:
            await emitter({"type": "status", "data": {"description": description, "done": done}})

    # ------------------------------------------------------------------
    # loopling API
    # ------------------------------------------------------------------

    @staticmethod
    async def _call(session: aiohttp.ClientSession, method: str, url: str, **kwargs: Any) -> Dict[str, Any]:
        """One API request. Returns the object it answers with, else raises LooplingError."""
        status = 0
        try:
            async with session.request(method, url, allow_redirects=False, **kwargs) as response:
                status = response.status
                payload = await response.json(content_type=None)
        except (aiohttp.ClientError, asyncio.TimeoutError, ValueError) as exc:
            reason = f"HTTP {status}" if status else type(exc).__name__
            raise LooplingError(f"loopling gave no readable answer ({reason}).") from None

        if not isinstance(payload, dict):
            payload = {}
        if status < 300 and payload.get("id"):
            return payload
        error = payload.get("error")
        if not isinstance(error, dict) or not error.get("message"):
            raise LooplingError(f"loopling gave no readable answer (HTTP {status}).")
        detail = _short(error["message"])
        if error.get("top_up_url"):
            detail += f" {error['top_up_url']}"
        raise LooplingError(f"loopling refused the request (HTTP {status}): {detail}", status)

    async def _submit(self, session: aiohttp.ClientSession, base_url: str, body: Dict[str, Any]) -> Dict[str, Any]:
        """Order one video. If the outcome is unknown, the same order is sent once more:
        its Idempotency-Key makes loopling return the first video, not make a second."""
        url = f"{base_url}/video/generations"
        headers = {"Idempotency-Key": uuid.uuid4().hex}
        try:
            return await self._call(session, "POST", url, json=body, headers=headers)
        except LooplingError as exc:
            # Any other refusal is final. 409: the order is still being read. 500: it may have been accepted.
            if exc.status not in (0, 409, 500):
                raise
            log.warning("loopling order without a clear answer, sending it again: %s", exc)
        await asyncio.sleep(RESEND_DELAY_SECONDS)
        try:
            return await self._call(session, "POST", url, json=body, headers=headers)
        except LooplingError as exc:
            raise LooplingError(
                f"{exc} The video may have been ordered: look at {USAGE_URL} before ordering it again."
            ) from None

    @staticmethod
    def _seconds_allowed(job: Dict[str, Any]) -> float:
        """loopling ends every video itself by ``deadline_at``: the time from its creation
        to that moment, both on loopling's clock, and a minute more."""
        try:
            created, deadline = (datetime.fromisoformat(job[key]) for key in ("created_at", "deadline_at"))
            return (deadline - created).total_seconds() + 60
        except (KeyError, TypeError, ValueError):
            return 3660.0

    async def _follow(
        self, session: aiohttp.ClientSession, base_url: str, job: Dict[str, Any], emitter: EventEmitter
    ) -> Dict[str, Any]:
        """Wait until loopling says that the video ended. A failed status check says
        nothing about the video, so the next one asks again."""
        url = f"{base_url}/video/generations/{quote(job['id'], safe='')}"
        started = time.monotonic()
        said = None
        while job.get("status") not in FINAL_STATUSES:
            text = f"loopling video {job['id']}: {job.get('status')}"
            if job.get("progress"):
                text += f", {job['progress']}%"
            if text != said:
                said = text
                await self._emit_status(emitter, text, done=False)
            if time.monotonic() - started > self._seconds_allowed(job):
                raise LooplingError("loopling did not report how it ended.")
            await asyncio.sleep(max(POLL_SECONDS, (job.get("estimated_seconds") or 0) / 10))
            try:
                job = await self._call(session, "GET", url)
            except LooplingError as exc:
                if exc.status not in (0, 429) and exc.status < 500:
                    raise
                log.info("loopling status check failed, asking again: %s", exc)
        return job

    # ------------------------------------------------------------------
    # First frame
    # ------------------------------------------------------------------

    @staticmethod
    def _image_from_messages(messages: Optional[List[Dict[str, Any]]]) -> Optional[str]:
        """The newest image in the chat. Open WebUI hands attached images to tools as
        ``image_url`` parts; an image made by another tool can be markdown."""
        for message in reversed(messages or []):
            content = message.get("content") if isinstance(message, dict) else None
            if isinstance(content, str):
                match = MARKDOWN_IMAGE_RE.search(content)
                if match:
                    return match.group(1)
            for part in content if isinstance(content, list) else []:
                if isinstance(part, dict) and part.get("type") == "image_url":
                    value = part.get("image_url")
                    url = value.get("url") if isinstance(value, dict) else value
                    if isinstance(url, str) and url.strip():
                        return url
        return None

    @staticmethod
    async def _read_owui_file(file_id: str, user_obj: Optional[UserModel]) -> Tuple[bytes, str]:
        """Read an Open WebUI file the user may access (owner, admin or has_access_to_file)."""
        if user_obj is None:
            raise LooplingError("Cannot read the attached Open WebUI file without a user context.")
        file_item = await Files.get_file_by_id(file_id)
        if not file_item or not file_item.path:
            raise LooplingError("The attached Open WebUI file was not found.")

        allowed = file_item.user_id == user_obj.id or user_obj.role == "admin"
        if not allowed:
            try:
                from open_webui.utils.access_control.files import has_access_to_file

                allowed = await has_access_to_file(file_id, "read", user_obj)
            except Exception as exc:
                log.warning("File access check failed (%s)", type(exc).__name__)
        if not allowed:
            raise LooplingError("You do not have access to the attached Open WebUI file.")

        def _read() -> bytes:
            with open(Storage.get_file(file_item.path), "rb") as handle:
                return handle.read(MAX_INPUT_IMAGE_BYTES + 1)

        try:
            raw = await asyncio.to_thread(_read)
        except Exception as exc:
            log.warning("Reading Open WebUI file failed (%s)", type(exc).__name__)
            raise LooplingError("The attached Open WebUI file could not be read.") from None
        meta = file_item.meta or {}
        return raw, normalize_content_type(
            meta.get("content_type") or mimetypes.guess_type(file_item.filename or "")[0], ""
        )

    async def _first_frame(self, session: aiohttp.ClientSession, base_url: str, image: str, user: Any) -> str:
        """What the API takes as a first frame: a public URL as it is, or the ID that an
        attached image gets when it is uploaded to loopling."""
        image = image.strip()
        data_uri = DATA_IMAGE_RE.match(image)
        owui_file = OWUI_FILE_RE.match(image)
        if data_uri:
            content_type = data_uri.group(1).lower()
            try:
                raw = base64.b64decode(data_uri.group(2))
            except (binascii.Error, ValueError):
                raise LooplingError("The attached image could not be decoded.") from None
        elif owui_file:
            raw, content_type = await self._read_owui_file(owui_file.group(1), await resolve_user(user))
        elif is_http_url(image):
            return image
        else:
            raise LooplingError(
                "image_url must be an http(s) URL or an Open WebUI file. Leave it empty to use the attached image."
            )

        if not raw or not content_type.startswith("image/"):
            raise LooplingError("The attached file is not an image.")
        if len(raw) > MAX_INPUT_IMAGE_BYTES:
            raise LooplingError("The attached image is larger than loopling's 30 MB upload limit.")
        form = aiohttp.FormData()
        form.add_field(
            "file", raw, filename=safe_filename(None, content_type, "first_frame"), content_type=content_type
        )
        return (await self._call(session, "POST", f"{base_url}/files", data=form))["id"]

    # ------------------------------------------------------------------
    # From the order to the player
    # ------------------------------------------------------------------

    async def _deliver(
        self,
        job: Dict[str, Any],
        config: Dict[str, Any],
        emitter: EventEmitter,
        user: Any,
        request: Any,
        metadata: Optional[dict],
    ) -> Union[str, Tuple[HTMLResponse, Any]]:
        """Store a finished video in Open WebUI and show it."""
        await self._emit_status(emitter, "Saving the video to Open WebUI", done=False)
        # The link is signed: it is fetched without the API key.
        data, content_type = await fetch_media_bytes(job["video"]["url"], timeout=300.0)
        saved = await save_media_bytes(
            data,
            request=request,
            user=user,
            content_type=job["video"].get("content_type") or content_type,
            filename=f"loopling_{job['id']}",
            metadata=metadata,
        )
        charged = job.get("usd_payg_charged")
        await self._emit_status(
            emitter, "loopling video ready" + (f" (${charged:.2f} in total)" if charged else ""), done=True
        )
        if not config["return_html_embed"]:
            return f"Video generated and saved to Open WebUI:\n- [Download generated video]({saved['url']})"
        prompt = (job.get("request") or {}).get("prompt") or ""
        return embed_result(
            video_player_embed(saved["url"], prompt=prompt, download_names=[saved["name"]]),
            {
                "message": (
                    "Video generated and shown to the user in the embedded player above. "
                    "Do not repeat it as markdown or links."
                ),
                "video_id": job["id"],
                "files": [saved["url"]],
            },
        )

    async def _run(
        self,
        emitter: EventEmitter,
        user: Optional[Dict[str, Any]],
        request: Any,
        metadata: Optional[dict],
        *,
        order: Optional[Dict[str, Any]] = None,
        image: Optional[str] = None,
        video_id: str = "",
    ) -> Union[str, Tuple[HTMLResponse, Any]]:
        """Order a video (or look up ``video_id``), follow it to its end and show it."""
        config = self._resolve_config(user)
        base_url = config["base_url"]
        job: Dict[str, Any] = {}
        try:
            if not config["api_key"]:
                raise LooplingError("Set LOOPLING_API_KEY in the tool Valves or User Valves first.")
            async with aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=REQUEST_TIMEOUT_SECONDS),
                headers={"Authorization": f"Bearer {config['api_key']}"},
            ) as session:
                if order is None:
                    url = f"{base_url}/video/generations/{quote(video_id.strip(), safe='')}"
                    job = await self._call(session, "GET", url)
                else:
                    if image:
                        await self._emit_status(emitter, "Preparing the first frame", done=False)
                        order["first_frame_url"] = await self._first_frame(session, base_url, image, user)
                    order.update(model=config["model"], resolution=config["resolution"], metadata=ORDER_METADATA)
                    await self._emit_status(emitter, "Ordering the video from loopling", done=False)
                    job = await self._submit(session, base_url, order)
                job = await self._follow(session, base_url, job, emitter)

            if (job.get("video") or {}).get("url"):
                return await self._deliver(job, config, emitter, user, request, metadata)
            reason = (job.get("error") or {}).get("message") or (
                "its file was deleted" if job["status"] == "succeeded" else job["status"]
            )
            text = f"loopling has no video for {job['id']}: {_short(reason)}"
        except (LooplingError, MediaStorageError) as exc:
            text = str(exc)
            if job:
                text = (
                    f"loopling video {job['id']} could not be shown: {text} It is not lost: call collect_video "
                    f"with this ID instead of ordering it again. Collecting it costs nothing more."
                )
        await self._emit_status(emitter, text, done=True)
        return text

    # ------------------------------------------------------------------
    # Tool methods
    # ------------------------------------------------------------------

    async def generate_video(
        self,
        prompt: str,
        duration: int = 5,
        aspect_ratio: str = "16:9",
        __event_emitter__: EventEmitter = None,
        __user__: Optional[Dict[str, Any]] = None,
        __request__: Any = None,
        __metadata__: Optional[Dict[str, Any]] = None,
    ) -> Union[str, Tuple[HTMLResponse, Any]]:
        """
        Generate a video from a text prompt with loopling. The video is shown to the user automatically. Every call orders and charges a new video: call it once per video the user asked for.

        :param prompt: Description of the scene, motion, style and sound of the video.
        :param duration: Length in whole seconds. The price grows with it, so keep 5 unless the user asks for another length.
        :param aspect_ratio: "16:9", "9:16", "1:1", "4:3", "3:4" or "21:9".
        """
        order = {"prompt": prompt, "duration": duration, "aspect_ratio": aspect_ratio}
        return await self._run(__event_emitter__, __user__, __request__, __metadata__, order=order)

    async def generate_video_from_image(
        self,
        prompt: str,
        image_url: Optional[str] = None,
        duration: int = 5,
        __event_emitter__: EventEmitter = None,
        __user__: Optional[Dict[str, Any]] = None,
        __messages__: Optional[List[Dict[str, Any]]] = None,
        __request__: Any = None,
        __metadata__: Optional[Dict[str, Any]] = None,
    ) -> Union[str, Tuple[HTMLResponse, Any]]:
        """
        Animate an image into a video with loopling. The image is the first frame and gives the video its shape. The video is shown to the user automatically. Every call orders and charges a new video: call it once per video the user asked for.

        :param prompt: Description of what happens after the first frame: motion, camera and sound.
        :param image_url: Optional http(s) image URL, or the link or ID of an Open WebUI file. Leave empty to use the image attached in the chat.
        :param duration: Length in whole seconds. The price grows with it, so keep 5 unless the user asks for another length.
        """
        image = image_url or self._image_from_messages(__messages__)
        if not image:
            text = "No image found. Attach an image to the chat or pass image_url."
            await self._emit_status(__event_emitter__, text, done=True)
            return text
        order = {"prompt": prompt, "duration": duration}
        return await self._run(__event_emitter__, __user__, __request__, __metadata__, order=order, image=image)

    async def collect_video(
        self,
        video_id: str,
        __event_emitter__: EventEmitter = None,
        __user__: Optional[Dict[str, Any]] = None,
        __request__: Any = None,
        __metadata__: Optional[Dict[str, Any]] = None,
    ) -> Union[str, Tuple[HTMLResponse, Any]]:
        """
        Show a video that was already ordered from loopling, waiting for it while it is still being made. Orders and charges nothing. Use it when the chat was stopped or a finished video could not be saved.

        :param video_id: The ID of the video, which starts with "vgen_".
        """
        return await self._run(__event_emitter__, __user__, __request__, __metadata__, video_id=video_id)
