import unittest
from unittest.mock import patch

import openai_server as gateway
from family_registry import family_by_id


class DoryGateway(unittest.TestCase):
    def test_dispatch_is_native_not_alias(self):
        family = family_by_id("dory")
        self.assertEqual(family.engine_artifact, "dory")
        self.assertEqual(family.internal_arch, "dory")
        self.assertEqual(family.limits.max_kv_slots, 1)
        self.assertTrue(family.capabilities.tools)

    def test_prompt_routes_to_own_template(self):
        messages = [{"role": "user", "content": "Hi"}]
        with patch.object(gateway, "ARCH", "dory"), patch.object(gateway, "CHAT_FLAVOR", None):
            self.assertEqual(gateway.render_chat_for_arch(messages, enable_thinking=False),
                             "<|im_start|>system\n<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n"
                             "<|im_start|>assistant\n<think></think>")

    def test_tool_none_hides_declarations(self):
        text = gateway.render_chat_dory([{"role": "user", "content": "Hi"}],
                 tools=[{"type": "function", "function": {"name": "test"}}], tool_choice="none")
        self.assertNotIn("<tools>", text)

    def test_required_and_named_choices_are_not_silently_dropped(self):
        tools = [{"type": "function", "function": {"name": name}} for name in ("first", "second")]
        messages = [{"role": "user", "content": "Hi"}]
        required = gateway.render_chat_dory(messages, tools=tools, tool_choice="required")
        self.assertIn(gateway.TOOL_CHOICE_REQUIRED_INSTRUCTION, required)
        forced = gateway.render_chat_dory(messages, tools=tools, tool_choice={
            "type": "function", "function": {"name": "second"}})
        self.assertIn("`second`", forced)
        self.assertNotIn("<name>first</name>", forced)

    def test_typed_tool_parser(self):
        tools = [{"type": "function", "function": {"name": "multiply",
                  "parameters": {"properties": {"a": {"type": "integer"}},
                                 "required": ["a"]}}}]
        raw = "<tool_call>\n<function=multiply>\n<parameter=a>\n7\n</parameter>\n</function>\n</tool_call>"
        with patch.object(gateway, "ARCH", "dory"), patch.object(gateway, "CHAT_FLAVOR", None):
            content, calls = gateway.parse_arch_tool_calls(raw, tools)
        self.assertEqual(content, "")
        self.assertEqual(calls[0]["function"]["arguments"], '{"a": 7}')
        for bad in (raw.replace("7\n", "oops\n"), raw.replace("<parameter=a>\n7\n</parameter>", ""),
                    raw[:-4], raw.replace("multiply", "undeclared"),
                    raw.replace("<parameter=a>\n7\n</parameter>", "<parameter=a>\n7\n</parameter>\n<parameter=a>\n8\n</parameter>")):
            with self.subTest(bad=bad), self.assertRaises(gateway.APIError):
                gateway.parse_dory_tool_calls(bad, tools)

    def test_bad_tool_history_is_rejected(self):
        with self.assertRaises(gateway.APIError):
            gateway.render_chat_dory([{"role": "assistant", "tool_calls": [
                {"function": {"name": "test", "arguments": "not json"}}]}])


if __name__ == "__main__":
    unittest.main()
