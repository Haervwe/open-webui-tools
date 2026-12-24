"""Offline tests for SerpBase organic results."""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from tools.serpbase_search_tool import Tools, _format_organic


@pytest.mark.parametrize("title", [None, "", "   "])
def test_untitled_result_shows_its_url_once(title):
    result = {"title": title, "url": "https://example.org", "snippet": "Summary"}
    assert _format_organic([result]) == "1. https://example.org\n   Summary"


def test_titled_result_keeps_its_link():
    result = {"title": "Example", "link": "https://example.org"}
    assert _format_organic([result]) == "1. **Example**\n   https://example.org"


def test_null_title_in_citation():
    tool = Tools()
    tool.valves.SERPBASE_API_KEY = "unused"
    emit = AsyncMock()
    with patch("aiohttp.ClientSession") as session:
        session.return_value.__aenter__.return_value = MagicMock()
        request = session.return_value.__aenter__.return_value.post
        response = request.return_value.__aenter__.return_value
        response.status = 200
        response.json = AsyncMock(return_value={
            "status": 0,
            "organic": [{"title": None, "link": "https://example.org"}],
        })
        result = asyncio.run(tool.google_search("example", __event_emitter__=emit))
    assert result.count("https://example.org") == 1
    events = [call.args[0] for call in emit.await_args_list]
    citation = next(event for event in events if event["type"] == "citation")
    assert citation["data"]["document"] == ["https://example.org"]
