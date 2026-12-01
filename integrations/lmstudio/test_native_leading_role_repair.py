import unittest
from unittest.mock import patch
from native_leading_role_repair import HEADER, STOPS, LeadingAssistantGuard, eligible, install, single_user_prompt


class LeadingRepairTests(unittest.TestCase):
    def test_checkpoint_prompt_matches_exact_single_user_contract(self):
        for text in ['Hello', '  keep spaces  ', 'line1\nline2', 'café']:
            self.assertEqual(single_user_prompt([{'role': 'user', 'content': text}]),
                             '<|im_start|>user\n'+text+'<|im_end|>\n'+HEADER)
        for messages in [[], [{'role': 'system', 'content': 'x'}],
                         [{'role': 'user', 'content': []}],
                         [{'role': 'user', 'content': 'x'}]*2]:
            self.assertIsNone(single_user_prompt(messages))
        messages = [{'role': 'user', 'content': 'x'}]
        for kwargs in [{'tools': []}, {'enable_thinking': True}, {'add_generation_prompt': False}]:
            self.assertIsNone(single_user_prompt(messages, **kwargs))

    def test_fragmentation_strips_exactly_one_header_and_no_more(self):
        class Filter:
            def __init__(self): self.output = ''
            def feed(self, chunk): self.output += chunk
            def finish(self): pass
            def stopped(self): return False
        text = HEADER+'Hello'+HEADER+'later'
        for size in range(1, len(text)+1):
            sink = Filter(); guard = LeadingAssistantGuard(sink)
            for start in range(0, len(text), size):
                guard.feed(text[start:start+size])
            guard.finish()
            self.assertEqual(sink.output, 'Hello'+HEADER+'later')
            self.assertTrue(guard.header_suppressed)

    def test_partial_other_roles_and_nonzero_offset_are_not_suppressed(self):
        class Filter:
            def __init__(self): self.output = ''
            def feed(self, chunk): self.output += chunk
            def finish(self): pass
            def stopped(self): return False
        for text in [HEADER[:-1], '<|im_start|>user\n', ' '+HEADER, 'Hello', '<|im_end|>']:
            sink = Filter(); guard = LeadingAssistantGuard(sink)
            guard.feed(text); guard.finish()
            self.assertEqual(sink.output, text)
            self.assertFalse(guard.header_suppressed)

    def test_eligibility_excludes_explicit_stops_tools_reasoning_and_logprobs(self):
        body = {'model': 'b', 'messages': [], 'stream': True}
        self.assertTrue(eligible(body, True, STOPS, False))
        for extra in ('stop', 'tools', 'functions', 'logprobs', 'enable_thinking',
                      'reasoning_effort', 'chat_template_kwargs'):
            self.assertFalse(eligible(dict(body, **{extra: None}), True, STOPS, False))
        self.assertFalse(eligible(body, False, STOPS, False))
        self.assertFalse(eligible(body, True, STOPS, True))

    def test_installed_strict_filter_preserves_later_turn_boundaries(self):
        # Exercise production native StopFilter from the repository, not a loose
        # passthrough fixture. Its global boundary policy is never changed.
        import sys
        from pathlib import Path
        native = Path(__file__).resolve().parents[2]/'c'
        sys.path.insert(0, str(native))
        import openai_server as server
        for boundary in STOPS:
            for size in range(1, len(HEADER)+2):
                output = []; strict = server.StopFilter(STOPS, output.append)
                guard = LeadingAssistantGuard(strict)
                text = HEADER+'Hi'+boundary+'user\nMUST_NOT_LEAK'
                for start in range(0, len(text), size):
                    guard.feed(text[start:start+size])
                guard.finish()
                self.assertEqual(''.join(output), 'Hi')
                self.assertTrue(guard.stopped())

    def test_fingerprint_failure_cannot_mutate_native_policy(self):
        class Server:
            __file__ = 'no-such-native-server'
            stop_policy = object()
            StopFilter = object()
        server = Server(); original = server.stop_policy
        with patch('native_leading_role_repair.verify_checkpoint', side_effect=ValueError):
            with self.assertRaises(ValueError):
                install(server, '.')
        self.assertIs(server.stop_policy, original)


if __name__ == '__main__':
    unittest.main()
