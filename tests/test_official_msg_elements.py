"""官方 msg_elements 必须按 message_type 分流，不能一律当成引用。

103=引用：说话人正文与被引用原文分开（既有约定，保持兼容）。
102=聊天记录：抽节点做成 forward 摘要，第一条不能写成 quoted_content。
101=并行消息：拆成多段文本/附件，同样不是引用。
"""

from __future__ import annotations

import json
import unittest

from core.adapter.official_adapter import OP_DISPATCH, OfficialQQAdapter
from core.adapter.rich_media import RichMediaEnricher, summarize_forward_nodes


APP_ID = "1020899999"
GROUP_OPENID = "B2C3D4E5F6A1B2C3D4E5F6A1B2C3D4E5"
MEMBER_OPENID = "A1B2C3D4E5F6A1B2C3D4E5F6A1B2C3D4"
OTHER_OPENID = "C3D4E5F6A1B2C3D4E5F6A1B2C3D4E5F6"

OWN_TEXT = "爱丽丝，来点幕后黑手的小说"
QUOTED_TEXT = "灵魂原来还有分辨率的吗……？"
RECORD_NODE_A = "周六吃火锅"
RECORD_NODE_B = "我带饮料"


async def _noop():
    return None


def _adapter(**overrides):
    config = {
        "self_id": APP_ID,
        "official": {"app_id": APP_ID, "app_secret": "secret-value"},
    }
    config.update(overrides)
    adapter = OfficialQQAdapter(config)
    adapter._connected = True
    return adapter


def _group_event(**overrides):
    payload = {
        "id": "ROBOT1.0_abc",
        "author": {
            "id": MEMBER_OPENID,
            "member_openid": MEMBER_OPENID,
            "member_role": "member",
            "username": "小明",
            "bot": False,
        },
        "content": "今天天气不错",
        "group_openid": GROUP_OPENID,
        "message_type": 0,
        "timestamp": "2026-07-21T10:00:00+08:00",
        "message_scene": {
            "source": "default",
            "ext": ["msg_idx=REFIDX_own==", "auth_token=xxx"],
        },
    }
    payload.update(overrides)
    return payload


def _quoted_event(**overrides):
    return _group_event(
        message_type=103,
        content=OWN_TEXT,
        msg_elements=[
            {
                "msg_idx": "REFIDX_bot==",
                "message_type": 103,
                "content": QUOTED_TEXT,
                "author": {"id": "BOTMEMBER", "bot": True},
            }
        ],
        message_scene={
            "source": "default",
            "ext": ["ref_msg_idx=REFIDX_bot==", "msg_idx=REFIDX_own=="],
        },
        **overrides,
    )


def _record_nodes():
    return [
        {
            "message_type": 0,
            "content": RECORD_NODE_A,
            "author": {
                "id": OTHER_OPENID,
                "member_openid": OTHER_OPENID,
                "username": "小红",
                "bot": False,
            },
        },
        {
            "message_type": 0,
            "content": RECORD_NODE_B,
            "author": {
                "id": MEMBER_OPENID,
                "member_openid": MEMBER_OPENID,
                "username": "小明",
                "bot": False,
            },
            "attachments": [
                {
                    "content_type": "image/jpeg",
                    "filename": "menu.jpg",
                    "url": "https://example.com/menu.jpg",
                }
            ],
        },
    ]


class OfficialMsgElementTests(unittest.IsolatedAsyncioTestCase):
    async def _receive(self, event, adapter=None):
        adapter = adapter or _adapter()
        received = []
        adapter.on_message_callback = lambda message: received.append(message) or _noop()
        await adapter._handle_ws_payload(
            json.dumps({
                "op": OP_DISPATCH,
                "s": 21,
                "t": "GROUP_MESSAGE_CREATE",
                "d": event,
            })
        )
        self.assertEqual(len(received), 1)
        return received[0]

    async def test_quote_103_keeps_content_and_quoted_content_apart(self):
        message = await self._receive(_quoted_event())
        self.assertEqual(message.content, OWN_TEXT)
        self.assertEqual(message.outer_text, OWN_TEXT)
        self.assertEqual(message.quoted_content, QUOTED_TEXT)
        self.assertNotIn(QUOTED_TEXT, message.content)
        self.assertEqual(message.reply_to_qq, APP_ID)
        self.assertTrue(message.reply_to_id)

    async def test_quote_103_without_element_type_still_works(self):
        """官方示例：事件 type=103，元素上可能不带 message_type。"""
        message = await self._receive(
            _group_event(
                message_type=103,
                content="同意",
                msg_elements=[{"content": QUOTED_TEXT, "msg_idx": "REFIDX_bot=="}],
                message_scene={
                    "source": "default",
                    "ext": ["ref_msg_idx=REFIDX_bot==", "msg_idx=REFIDX_own=="],
                },
            )
        )
        self.assertEqual(message.content, "同意")
        self.assertEqual(message.quoted_content, QUOTED_TEXT)
        self.assertEqual(message.reply_to_id, "REFIDX_bot==")

    async def test_plain_message_without_elements_is_unchanged(self):
        message = await self._receive(_group_event())
        self.assertEqual(message.content, "今天天气不错")
        self.assertEqual(message.outer_text, "今天天气不错")
        self.assertEqual(message.quoted_content, "")
        self.assertFalse(message.reply_to_id)
        self.assertFalse(message.reply_to_qq)

    async def test_typeless_elements_on_plain_event_are_not_treated_as_quote(self):
        """事件不是 103 时，不能再把第一条 typeless 元素当成引用。"""
        message = await self._receive(
            _group_event(
                message_type=0,
                content="看看这个",
                msg_elements=[{"content": "不该变成引用", "author": {"id": OTHER_OPENID, "username": "小红"}}],
            )
        )
        self.assertEqual(message.content, "看看这个")
        self.assertEqual(message.quoted_content, "")
        self.assertIsNone(message.reply_to_qq)

    async def test_chat_record_102_is_forward_summary_not_quote(self):
        message = await self._receive(
            _group_event(
                message_type=102,
                content="看看这段聊天",
                msg_elements=_record_nodes(),
            )
        )
        self.assertEqual(message.quoted_content, "")
        self.assertIsNone(message.reply_to_qq)
        self.assertFalse(message.reply_to_id)
        self.assertEqual(message.outer_text, "看看这段聊天")
        self.assertIn("看看这段聊天", message.content)
        self.assertIn("共2条", message.content)
        self.assertIn(f"小红：{RECORD_NODE_A}", message.content)
        self.assertIn(f"小明：{RECORD_NODE_B}", message.content)
        self.assertIn("一张图", message.content)
        self.assertNotEqual(message.rich_type, "")
        self.assertEqual(
            [seg.type for seg in message.segments if seg.type == "forward"],
            ["forward"],
        )
        forward = next(seg for seg in message.segments if seg.type == "forward")
        self.assertEqual(forward.data.get("source"), "official")
        self.assertTrue(forward.data.get("skip_remote_expand"))

    async def test_chat_record_wrapper_element_uses_nested_nodes(self):
        message = await self._receive(
            _group_event(
                message_type=0,
                content="转发了记录",
                msg_elements=[
                    {
                        "message_type": 102,
                        "content": "",
                        "msg_elements": _record_nodes(),
                    }
                ],
            )
        )
        self.assertEqual(message.quoted_content, "")
        self.assertEqual(message.outer_text, "转发了记录")
        self.assertIn(f"小红：{RECORD_NODE_A}", message.content)
        self.assertIn("共2条", message.content)

    async def test_chat_record_truncates_with_rich_media_forward_limits(self):
        nodes = [
            {
                "message_type": 0,
                "content": f"第{index}条" + ("长" * 40),
                "author": {"username": f"用户{index}"},
            }
            for index in range(1, 8)
        ]
        adapter = _adapter(
            rich_media={"forward": {"max_nodes": 3, "max_chars": 240}}
        )
        message = await self._receive(
            _group_event(message_type=102, content="", msg_elements=nodes),
            adapter=adapter,
        )
        self.assertIn("共7条", message.content)
        self.assertIn("另有4条", message.content)
        self.assertIn("用户1：", message.content)
        self.assertIn("用户3：", message.content)
        self.assertNotIn("用户4：", message.content)
        summary = next(seg.summary for seg in message.segments if seg.type == "forward")
        self.assertLessEqual(len(summary), 240)

    async def test_parallel_101_flattens_into_text_and_attachments(self):
        message = await self._receive(
            _group_event(
                message_type=101,
                content="第一段",
                msg_elements=[
                    {"message_type": 0, "content": "第一段"},
                    {"message_type": 0, "content": "第二段"},
                    {
                        "message_type": 0,
                        "content": "",
                        "attachments": [
                            {
                                "content_type": "image/png",
                                "filename": "shot.png",
                                "url": "https://example.com/shot.png",
                            }
                        ],
                    },
                ],
            )
        )
        self.assertEqual(message.quoted_content, "")
        self.assertIsNone(message.reply_to_qq)
        self.assertIn("第一段", message.content)
        self.assertIn("第二段", message.content)
        self.assertIn("一张图", message.content)
        # 外层已有的「第一段」不应被并行段再复制一遍
        self.assertEqual(message.outer_text.count("第一段"), 1)
        self.assertIn("第二段", message.outer_text)
        images = [seg for seg in message.segments if seg.type == "image"]
        self.assertEqual(len(images), 1)
        self.assertEqual(images[0].url, "https://example.com/shot.png")

    async def test_parallel_wrapper_element_flattens_nested_parts(self):
        message = await self._receive(
            _group_event(
                message_type=0,
                content="",
                msg_elements=[
                    {
                        "message_type": 101,
                        "msg_elements": [
                            {"content": "左气泡"},
                            {"content": "右气泡"},
                        ],
                    }
                ],
            )
        )
        self.assertEqual(message.quoted_content, "")
        self.assertIn("左气泡", message.content)
        self.assertIn("右气泡", message.content)
        self.assertIn("左气泡", message.outer_text)
        self.assertIn("右气泡", message.outer_text)

    async def test_official_forward_enrich_does_not_call_get_forward_msg(self):
        message = await self._receive(
            _group_event(
                message_type=102,
                content="看看这段聊天",
                msg_elements=_record_nodes(),
            )
        )
        calls = []

        async def api_call(action, params, timeout):
            calls.append((action, params, timeout))
            raise AssertionError(f"不应再调用 {action}")

        enricher = RichMediaEnricher({}, api_call)
        await enricher.enrich(message, directed=True)
        self.assertEqual(calls, [])
        self.assertIn(f"小红：{RECORD_NODE_A}", message.content)
        self.assertEqual(message.outer_text, "看看这段聊天")


class ForwardSummaryHelperTests(unittest.TestCase):
    def test_summarize_forward_nodes_uses_limits(self):
        nodes = [
            {"nickname": "甲", "content": "一"},
            {"nickname": "乙", "content": "二"},
            {"nickname": "丙", "content": "三"},
        ]
        summary = summarize_forward_nodes(nodes, max_nodes=2, max_chars=600)
        self.assertIn("共3条", summary)
        self.assertIn("另有1条", summary)
        self.assertIn("甲：一", summary)
        self.assertNotIn("丙：三", summary)


if __name__ == "__main__":
    unittest.main()
