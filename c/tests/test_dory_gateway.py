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
        self.assertFalse(family.capabilities.tools)

    def test_prompt_routes_to_own_template(self):
        messages = [{"role": "user", "content": "Hi"}]
        with patch.object(gateway, "ARCH", "dory"), patch.object(gateway, "CHAT_FLAVOR", None):
            self.assertEqual(gateway.render_chat_for_arch(messages, enable_thinking=False),
                             "<|im_start|>system\n<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n"
                             "<|im_start|>assistant\n<think></think>")

    def test_tools_rejected_until_qualified(self):
        with self.assertRaises(gateway.APIError):
            gateway.render_chat_dory([{"role": "user", "content": "Hi"}],
                                      tools=[{"type": "function", "function": {"name": "test"}}])


if __name__ == "__main__":
    unittest.main()
