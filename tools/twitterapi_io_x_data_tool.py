"""
title: TwitterAPI.io X Data Tool
description: Read-only X (Twitter) data for Open WebUI models: search tweets, look up tweets by ID, find users, read a user's latest tweets, and get trends via the TwitterAPI.io REST API
author: TwitterAPI.io
author_url: https://github.com/twitterapi-io/twitterapi-io
funding_url: https://twitterapi.io
requirements: aiohttp
version: 0.1.0
license: MIT
"""

import json
from typing import Any, Awaitable, Callable, Dict, List, Optional

import aiohttp
from pydantic import BaseModel, Field


async def emit_status(
    event_emitter: Optional[Callable[[Any], Awaitable[None]]],
    description: str,
    done: bool = False,
) -> None:
    """Send an Open WebUI status event when an emitter is available."""
    if event_emitter:
        await event_emitter(
            {"type": "status", "data": {"description": description, "done": done}}
        )


class Tools:
    class Valves(BaseModel):
        TWITTERAPI_IO_API_KEY: str = Field(
            default="",
            description="TwitterAPI.io API key (sent as the X-API-Key header). Get one at https://twitterapi.io",
            json_schema_extra={"input": {"type": "password"}},
        )
        BASE_URL: str = Field(
            default="https://api.twitterapi.io",
            description="TwitterAPI.io REST base URL",
        )
        MAX_RESULTS: int = Field(
            default=10,
            description="Maximum tweets or users returned to the model per call (1-20)",
        )
        TIMEOUT_SECONDS: int = Field(
            default=30, description="HTTP timeout per request in seconds"
        )

    def __init__(self) -> None:
        self.valves = self.Valves()
        self.citation = False

    # ------------------------------------------------------------------ helpers

    async def _get(self, path: str, params: Dict[str, Any]) -> Dict[str, Any]:
        if not self.valves.TWITTERAPI_IO_API_KEY:
            raise ValueError(
                "TWITTERAPI_IO_API_KEY is not set. Add it in this tool's Valves."
            )
        clean = {k: v for k, v in params.items() if v not in (None, "")}
        url = self.valves.BASE_URL.rstrip("/") + path
        timeout = aiohttp.ClientTimeout(total=self.valves.TIMEOUT_SECONDS)
        headers = {
            "X-API-Key": self.valves.TWITTERAPI_IO_API_KEY,
            "Accept": "application/json",
        }
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.get(url, params=clean, headers=headers) as resp:
                text = await resp.text()
                if resp.status != 200:
                    raise RuntimeError(f"HTTP {resp.status}: {text[:300]}")
                try:
                    data = json.loads(text)
                except json.JSONDecodeError as exc:
                    raise RuntimeError(f"Non-JSON response: {text[:300]}") from exc
        if not isinstance(data, dict):
            raise RuntimeError(f"Unexpected response type: {type(data).__name__}")
        if data.get("status") == "error":
            raise RuntimeError(data.get("msg") or data.get("message") or "API error")
        return data

    def _limit(self) -> int:
        return max(1, min(int(self.valves.MAX_RESULTS or 10), 20))

    @staticmethod
    def _tweet(t: Dict[str, Any]) -> Dict[str, Any]:
        author = t.get("author") or {}
        return {
            "id": t.get("id"),
            "url": t.get("url"),
            "text": t.get("text"),
            "created_at": t.get("createdAt"),
            "author": author.get("userName"),
            "author_name": author.get("name"),
            "likes": t.get("likeCount"),
            "retweets": t.get("retweetCount"),
            "replies": t.get("replyCount"),
            "views": t.get("viewCount"),
            "lang": t.get("lang"),
        }

    @staticmethod
    def _user(u: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "username": u.get("userName"),
            "name": u.get("name"),
            "id": u.get("id"),
            "bio": u.get("description"),
            "followers": u.get("followers"),
            "following": u.get("following"),
            "verified": u.get("isBlueVerified"),
            "created_at": u.get("createdAt"),
            "location": u.get("location"),
        }

    @staticmethod
    def _tweets_from(payload: Dict[str, Any]) -> List[Dict[str, Any]]:
        tweets = payload.get("tweets")
        if tweets is None and isinstance(payload.get("data"), dict):
            tweets = payload["data"].get("tweets")
        return tweets if isinstance(tweets, list) else []

    @staticmethod
    def _dump(title: str, body: Any) -> str:
        return f"{title}\n```json\n{json.dumps(body, ensure_ascii=False, indent=2)}\n```"

    async def _run(self, emitter, label: str, coro) -> str:
        await emit_status(emitter, label)
        try:
            result = await coro
        except Exception as exc:  # surface the reason to the model instead of failing silently
            await emit_status(emitter, f"TwitterAPI.io error: {exc}", True)
            return f"TwitterAPI.io request failed: {exc}"
        await emit_status(emitter, "Done", True)
        return result

    # -------------------------------------------------------------------- tools

    async def search_tweets(
        self,
        query: str,
        sort: str = "Latest",
        cursor: str = "",
        __event_emitter__: Optional[Callable[[Any], Awaitable[None]]] = None,
    ) -> str:
        """
        Search recent X (Twitter) posts. Supports X advanced search operators,
        e.g. "from:nasa", "#ai lang:en", "openai since:2026-01-01", "min_faves:100".
        :param query: Search query, X advanced-search syntax allowed.
        :param sort: "Latest" (newest first) or "Top" (most engaged).
        :param cursor: Pagination cursor from a previous call (optional).
        :return: Matching tweets as JSON plus a next_cursor if more pages exist.
        """

        async def go() -> str:
            data = await self._get(
                "/twitter/tweet/advanced_search",
                {
                    "query": query,
                    "queryType": "Top" if sort.lower() == "top" else "Latest",
                    "cursor": cursor,
                },
            )
            tweets = [self._tweet(t) for t in self._tweets_from(data)[: self._limit()]]
            return self._dump(
                f"{len(tweets)} tweets for '{query}'",
                {
                    "tweets": tweets,
                    "has_next_page": data.get("has_next_page"),
                    "next_cursor": data.get("next_cursor"),
                },
            )

        return await self._run(__event_emitter__, f"Searching X for: {query}", go())

    async def get_tweets_by_ids(
        self,
        tweet_ids: str,
        __event_emitter__: Optional[Callable[[Any], Awaitable[None]]] = None,
    ) -> str:
        """
        Fetch full data for one or more tweets by ID.
        :param tweet_ids: Comma-separated tweet IDs, e.g. "1846987139428634858,1866332878329168073".
        :return: Tweet text, author and engagement metrics as JSON.
        """

        async def go() -> str:
            ids = ",".join(i.strip() for i in tweet_ids.split(",") if i.strip())
            data = await self._get("/twitter/tweets", {"tweet_ids": ids})
            tweets = [self._tweet(t) for t in self._tweets_from(data)]
            return self._dump(f"{len(tweets)} tweets", {"tweets": tweets})

        return await self._run(__event_emitter__, "Looking up tweets", go())

    async def get_user(
        self,
        username: str,
        __event_emitter__: Optional[Callable[[Any], Awaitable[None]]] = None,
    ) -> str:
        """
        Get an X user's public profile by username (without @).
        :param username: X handle, e.g. "elonmusk".
        :return: Profile fields (bio, followers, following, verification) as JSON.
        """

        async def go() -> str:
            data = await self._get(
                "/twitter/user/info", {"userName": username.lstrip("@")}
            )
            user = data.get("data") if isinstance(data.get("data"), dict) else data
            return self._dump(f"Profile of @{username.lstrip('@')}", self._user(user))

        return await self._run(__event_emitter__, f"Fetching @{username}", go())

    async def get_user_tweets(
        self,
        username: str,
        include_replies: bool = False,
        cursor: str = "",
        __event_emitter__: Optional[Callable[[Any], Awaitable[None]]] = None,
    ) -> str:
        """
        Get an X user's latest tweets, newest first.
        :param username: X handle without @.
        :param include_replies: Include the user's replies as well as posts.
        :param cursor: Pagination cursor from a previous call (optional).
        :return: Recent tweets as JSON plus a next_cursor if more pages exist.
        """

        async def go() -> str:
            data = await self._get(
                "/twitter/user/last_tweets",
                {
                    "userName": username.lstrip("@"),
                    "includeReplies": "true" if include_replies else "false",
                    "cursor": cursor,
                },
            )
            tweets = [self._tweet(t) for t in self._tweets_from(data)[: self._limit()]]
            return self._dump(
                f"{len(tweets)} recent tweets from @{username.lstrip('@')}",
                {
                    "tweets": tweets,
                    "has_next_page": data.get("has_next_page"),
                    "next_cursor": data.get("next_cursor"),
                },
            )

        return await self._run(__event_emitter__, f"Reading @{username}'s tweets", go())

    async def search_users(
        self,
        query: str,
        __event_emitter__: Optional[Callable[[Any], Awaitable[None]]] = None,
    ) -> str:
        """
        Search X accounts by keyword (name, handle or bio).
        :param query: Keyword, e.g. "climate scientist".
        :return: Matching user profiles as JSON.
        """

        async def go() -> str:
            data = await self._get("/twitter/user/search", {"query": query})
            users = data.get("users")
            if users is None and isinstance(data.get("data"), dict):
                users = data["data"].get("users")
            users = [self._user(u) for u in (users or [])[: self._limit()]]
            return self._dump(f"{len(users)} users for '{query}'", {"users": users})

        return await self._run(__event_emitter__, f"Searching users: {query}", go())

    async def get_trends(
        self,
        woeid: int = 1,
        count: int = 20,
        __event_emitter__: Optional[Callable[[Any], Awaitable[None]]] = None,
    ) -> str:
        """
        Get trending topics on X for a location.
        :param woeid: Yahoo WOEID: 1 = worldwide, 23424977 = United States, 23424975 = United Kingdom.
        :param count: Number of trends to return.
        :return: Trend names and post volume as JSON.
        """

        async def go() -> str:
            data = await self._get("/twitter/trends", {"woeid": woeid, "count": count})
            trends = data.get("trends") or []
            slim = []
            for t in trends:
                item = t.get("trend", t) if isinstance(t, dict) else {}
                slim.append(
                    {
                        "name": item.get("name"),
                        "rank": item.get("rank"),
                        "post_count": (item.get("meta_description") or item.get("tweet_volume")),
                    }
                )
            return self._dump(f"Trends for WOEID {woeid}", {"trends": slim})

        return await self._run(__event_emitter__, "Fetching X trends", go())
