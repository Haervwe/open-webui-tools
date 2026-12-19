from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, patch
from tools import pixel_media as m


class Chat(IsolatedAsyncioTestCase):
    async def test_confirmation(self):
        for answer in (None, False, "true", True):
            with patch.object(
                m, "submit", return_value={"job_id": "abc", "status": "pending"}
            ) as post:
                await m.Tools().generate_media(
                    "Sky",
                    __user__={"valves": {"API_KEY": "demo", "ALLOW_PAID": True}},
                    __event_emitter__=AsyncMock(),
                    __event_call__=AsyncMock(return_value=answer),
                )
                self.assertEqual(post.call_count, int(answer is True))

    async def test_sandbox(self):
        emitter = AsyncMock()
        quote = dict(type="image", model="test/one", cost_usd=0.1)
        with patch.object(
            m,
            "request",
            side_effect=[
                quote,
                quote,
                dict(id="gen_1", status="completed", output="/media/result.png"),
            ],
        ) as api:
            msg = await m.Tools().generate_media(
                "Sky",
                __user__={"valves": {"API_KEY": "pr_test_demo"}},
                __event_emitter__=emitter,
            )
            self.assertNotIn("https", msg)
            self.assertIn("pixelrouter.ai/media/result.png", str(emitter.call_args))
            self.assertEqual(api.call_count, 3)

    async def test_resume(self):
        with patch.object(
            m,
            "request",
            return_value={
                "status": "completed",
                "output": {"video": "https://example.org/a.mp4"},
            },
        ) as api:
            msg = await m.Tools().check_media(
                "job_1", {"valves": {"API_KEY": "demo"}}, AsyncMock()
            )
            self.assertIn("displayed", msg)
            api.assert_called_once_with("demo", "jobs/job_1")

    async def test_cap(self):
        with patch.object(
            m,
            "request",
            return_value=dict(type="video", model="test/model", cost_usd=3),
        ) as api:
            await m.Tools().generate_media(
                "Sky",
                "video",
                __user__={"valves": {"API_KEY": "pr_test_demo"}},
                __event_emitter__=AsyncMock(),
            )
            self.assertEqual(api.call_count, 1)
