"""普通插话的"过期"判据：换对话对象才算，纯闲聊不算。

背景：2026-12-09 之前，群里有任何新消息到达就取消正在生成的普通插话，
7 天里 73 次"判定该说"有 33 次死在这条机械信号上。改成看内容之后，
这些边界必须有测试兜住，避免又退回"有条消息就撤稿"。
"""

import unittest

from main import GroupChatBot


class _Item:
    """上下文窗口里的消息：只带被测代码会读到的字段。"""

    def __init__(
        self,
        message_id="m1",
        sender_id="u1",
        content="随便聊聊",
        is_bot=False,
        message_type="group",
        session_id="group_g1",
        timestamp=None,
        directed_to_bot=False,
        mentioned_me=False,
        mentioned_user_ids=None,
        reply_to_qq=None,
        reply_to_id=None,
    ):
        self.message_id = message_id
        self.sender_id = sender_id
        self.content = content
        self.is_bot = is_bot
        self.message_type = message_type
        self.session_id = session_id
        self.timestamp = timestamp
        self.directed_to_bot = directed_to_bot
        self.mentioned_me = mentioned_me
        self.mentioned_user_ids = list(mentioned_user_ids or [])
        self.reply_to_qq = reply_to_qq
        self.reply_to_id = reply_to_id


class _Window:
    def __init__(self, items):
        self._items = list(items)

    def get_recent(self, limit):
        return self._items[-limit:]


class _ContextManager:
    def __init__(self, items):
        self._window = _Window(items)

    def get_window(self, session_id):
        return self._window


class _FakeTask:
    def __init__(self):
        self.cancelled = False
        self._done = False

    def done(self):
        return self._done

    def cancel(self):
        self.cancelled = True
        self._done = True


def _bot(items=(), **reply_config) -> GroupChatBot:
    bot = GroupChatBot.__new__(GroupChatBot)
    bot.config = {
        "qq": {"self_id": "BOT1"},
        "reply": dict(reply_config),
    }
    bot.context_manager = _ContextManager(items)
    bot._reply_tasks = {}
    bot._reply_task_decisions = {}
    return bot


def _with_pending(bot, **decision):
    task = _FakeTask()
    bot._reply_tasks["group_g1"] = task
    bot._reply_task_decisions["group_g1"] = decision
    return task


class TargetShiftTests(unittest.TestCase):
    def test_plain_chatter_is_not_a_shift(self):
        bot = _bot()
        self.assertFalse(bot._interjection_target_shifted(_Item()))

    def test_directed_to_bot_is_a_shift(self):
        bot = _bot()
        self.assertTrue(
            bot._interjection_target_shifted(_Item(directed_to_bot=True))
        )

    def test_mentioned_me_is_a_shift(self):
        bot = _bot()
        self.assertTrue(bot._interjection_target_shifted(_Item(mentioned_me=True)))

    def test_mentioning_someone_else_is_a_shift(self):
        bot = _bot()
        self.assertTrue(
            bot._interjection_target_shifted(_Item(mentioned_user_ids=["u9"]))
        )

    def test_mentioning_bot_itself_is_not_a_shift_by_ids(self):
        bot = _bot()
        self.assertFalse(
            bot._interjection_target_shifted(_Item(mentioned_user_ids=["BOT1"]))
        )

    def test_quoting_someone_else_is_a_shift(self):
        bot = _bot()
        self.assertTrue(
            bot._interjection_target_shifted(_Item(reply_to_qq="u9"))
        )

    def test_quoting_bot_is_not_a_shift(self):
        bot = _bot()
        self.assertFalse(
            bot._interjection_target_shifted(_Item(reply_to_qq="BOT1"))
        )

    def test_unknown_quote_target_yields(self):
        bot = _bot()
        self.assertTrue(
            bot._interjection_target_shifted(_Item(reply_to_id="ctx-42"))
        )


class DraftStaleTests(unittest.TestCase):
    def _items(self, marker_id="m0", extra=()):
        return [_Item(message_id=marker_id, sender_id="u1")] + list(extra)

    def test_no_newer_message_is_not_stale(self):
        bot = _bot(self._items())
        decision = {"context_marker": ("m0", "u1")}
        self.assertFalse(bot._interjection_draft_stale("group_g1", decision))

    def test_single_chatter_is_not_stale(self):
        bot = _bot(self._items(extra=[_Item(message_id="m1", sender_id="u2")]))
        decision = {"context_marker": ("m0", "u1")}
        self.assertFalse(bot._interjection_draft_stale("group_g1", decision))

    def test_three_chatters_are_stale(self):
        extra = [_Item(message_id=f"m{i}", sender_id=f"u{i}") for i in (1, 2, 3)]
        bot = _bot(self._items(extra=extra))
        decision = {"context_marker": ("m0", "u1")}
        self.assertTrue(bot._interjection_draft_stale("group_g1", decision))

    def test_one_message_to_someone_else_is_stale(self):
        extra = [_Item(message_id="m1", sender_id="u2", mentioned_user_ids=["u9"])]
        bot = _bot(self._items(extra=extra))
        decision = {"context_marker": ("m0", "u1")}
        self.assertTrue(bot._interjection_draft_stale("group_g1", decision))

    def test_bot_messages_do_not_count(self):
        extra = [
            _Item(message_id=f"b{i}", sender_id="BOT1", is_bot=True)
            for i in (1, 2, 3)
        ]
        bot = _bot(self._items(extra=extra))
        decision = {"context_marker": ("m0", "u1")}
        self.assertFalse(bot._interjection_draft_stale("group_g1", decision))

    def test_threshold_is_configurable(self):
        extra = [_Item(message_id=f"m{i}", sender_id=f"u{i}") for i in (1, 2, 3)]
        bot = _bot(self._items(extra=extra), interjection_max_new_messages=5)
        decision = {"context_marker": ("m0", "u1")}
        self.assertFalse(bot._interjection_draft_stale("group_g1", decision))

    def test_missing_marker_is_never_stale(self):
        bot = _bot(self._items(extra=[_Item(message_id="m1", sender_id="u2")]))
        self.assertFalse(bot._interjection_draft_stale("group_g1", {}))

    def test_bad_threshold_falls_back_to_three(self):
        bot = _bot(self._items(), interjection_max_new_messages="oops")
        self.assertEqual(bot._interjection_max_new_messages(), 3)


class CancelPendingTests(unittest.TestCase):
    def test_chatter_keeps_pending_draft(self):
        bot = _bot()
        task = _with_pending(bot, explicit_directed=False)
        message = _Item(message_id="m2", sender_id="u2", content="接着说")
        self.assertFalse(bot._cancel_pending_group_interjection(message))
        self.assertFalse(task.cancelled)

    def test_calling_bot_cancels_pending_draft(self):
        bot = _bot()
        task = _with_pending(bot, explicit_directed=False)
        message = _Item(message_id="m2", sender_id="u2", directed_to_bot=True)
        self.assertTrue(bot._cancel_pending_group_interjection(message))
        self.assertTrue(task.cancelled)

    def test_directed_draft_is_never_cancelled(self):
        bot = _bot()
        task = _with_pending(bot, explicit_directed=True)
        message = _Item(message_id="m2", sender_id="u2", mentioned_me=True)
        self.assertFalse(bot._cancel_pending_group_interjection(message))
        self.assertFalse(task.cancelled)

    def test_draft_already_sending_is_never_cancelled(self):
        bot = _bot()
        task = _with_pending(bot, explicit_directed=False, sending_started=True)
        message = _Item(message_id="m2", sender_id="u2", mentioned_me=True)
        self.assertFalse(bot._cancel_pending_group_interjection(message))
        self.assertFalse(task.cancelled)

    def test_private_message_is_ignored(self):
        bot = _bot()
        task = _with_pending(bot, explicit_directed=False)
        message = _Item(message_id="m2", sender_id="u2", directed_to_bot=True)
        message.message_type = "private"
        self.assertFalse(bot._cancel_pending_group_interjection(message))
        self.assertFalse(task.cancelled)


if __name__ == "__main__":
    unittest.main()
