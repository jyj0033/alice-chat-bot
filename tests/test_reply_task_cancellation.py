"""普通插话的撤稿边界：换对话对象才撤，纯闲聊不撤。"""

import asyncio
import unittest

from core.adapter.base import Message
from main import GroupChatBot


class ReplyTaskCancellationTests(unittest.IsolatedAsyncioTestCase):
    def _bot(self) -> GroupChatBot:
        bot = GroupChatBot.__new__(GroupChatBot)
        bot.config = {"qq": {"self_id": "bot1"}}
        bot._reply_tasks = {}
        bot._reply_task_decisions = {}
        return bot

    def _message(self, *, message_type: str = "group", **overrides) -> Message:
        values = dict(
            message_id="m2",
            message_type=message_type,
            sender_id="u2",
            sender_name="小红",
            group_id="g1" if message_type == "group" else None,
            content="独裁……",
        )
        values.update(overrides)
        return Message(**values)

    async def _pending_task(self) -> asyncio.Task:
        async def wait_forever():
            await asyncio.Event().wait()

        task = asyncio.create_task(wait_forever())
        await asyncio.sleep(0)
        return task

    async def test_plain_group_message_keeps_pending_interjection(self):
        # 只是有人接着闲聊，没换对话对象：草稿留着继续发，不再机械作废。
        bot = self._bot()
        pending = await self._pending_task()
        bot._reply_tasks["group_g1"] = pending
        bot._reply_task_decisions["group_g1"] = {"explicit_directed": False}

        cancelled = bot._cancel_pending_group_interjection(self._message())

        self.assertFalse(cancelled)
        self.assertFalse(pending.cancelling())
        pending.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await pending

    async def test_message_to_someone_else_cancels_pending_interjection(self):
        # 新消息 @ 了别人：这一轮该由那条对话接手，旧草稿让位。
        bot = self._bot()
        pending = await self._pending_task()
        bot._reply_tasks["group_g1"] = pending
        bot._reply_task_decisions["group_g1"] = {"explicit_directed": False}

        cancelled = bot._cancel_pending_group_interjection(
            self._message(mentioned_user_ids=["u9"])
        )

        self.assertTrue(cancelled)
        with self.assertRaises(asyncio.CancelledError):
            await pending

    async def test_message_calling_bot_cancels_pending_interjection(self):
        bot = self._bot()
        pending = await self._pending_task()
        bot._reply_tasks["group_g1"] = pending
        bot._reply_task_decisions["group_g1"] = {"explicit_directed": False}

        cancelled = bot._cancel_pending_group_interjection(
            self._message(mentioned_me=True)
        )

        self.assertTrue(cancelled)
        with self.assertRaises(asyncio.CancelledError):
            await pending

    async def test_new_group_message_keeps_explicitly_directed_reply(self):
        bot = self._bot()
        pending = await self._pending_task()
        bot._reply_tasks["group_g1"] = pending
        bot._reply_task_decisions["group_g1"] = {"explicit_directed": True}

        cancelled = bot._cancel_pending_group_interjection(self._message())

        self.assertFalse(cancelled)
        self.assertFalse(pending.cancelling())
        pending.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await pending

    async def test_new_group_message_does_not_cut_off_reply_already_being_sent(self):
        bot = self._bot()
        pending = await self._pending_task()
        bot._reply_tasks["group_g1"] = pending
        bot._reply_task_decisions["group_g1"] = {
            "explicit_directed": False,
            "sending_started": True,
        }

        cancelled = bot._cancel_pending_group_interjection(self._message())

        self.assertFalse(cancelled)
        self.assertFalse(pending.cancelling())
        pending.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await pending

    async def test_private_message_does_not_cancel_group_interjection(self):
        bot = self._bot()
        pending = await self._pending_task()
        bot._reply_tasks["group_g1"] = pending
        bot._reply_task_decisions["group_g1"] = {"explicit_directed": False}

        cancelled = bot._cancel_pending_group_interjection(
            self._message(message_type="private")
        )

        self.assertFalse(cancelled)
        self.assertFalse(pending.cancelling())
        pending.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await pending


if __name__ == "__main__":
    unittest.main()
