import unittest
from unittest.mock import patch
from prompt_contract_diagnostic import EXTRA_THINK, mismatch_only_think, output_summary, paired_run


class PromptContractTests(unittest.TestCase):
    def test_only_exact_extra_think_difference_qualifies(self):
        prompt = '<|im_start|>assistant\n'
        self.assertTrue(mismatch_only_think(prompt+EXTRA_THINK, prompt))
        self.assertFalse(mismatch_only_think(prompt, prompt))
        self.assertFalse(mismatch_only_think('extra'+prompt+EXTRA_THINK, prompt))

    def test_output_summary_retains_counts_not_generated_content(self):
        response = {'model': 'b', 'choices': [{'text': 'public fixture', 'finish_reason': 'stop'}],
                    'usage': {'completion_tokens': 2, 'private': 'not retained'}}
        value = output_summary(response, 'b')
        self.assertTrue(value['non_whitespace_output'])
        self.assertNotIn('public fixture', str(value))
        self.assertNotIn('private', value['usage'])
        response['choices'][0]['text'] = ''
        self.assertFalse(output_summary(response, 'b')['non_whitespace_output'])
        with self.assertRaises(ValueError):
            output_summary(response, 'a')

    def test_occupied_port_refuses_before_engine_creation(self):
        with patch('prompt_contract_diagnostic.free_port', return_value=False), patch(
                'prompt_contract_diagnostic.ObservedEngine') as engine:
            with self.assertRaises(RuntimeError):
                paired_run({'gateway_port': 1, 'engine_port': 2}, 'b', ('x', 'y'), {})
        engine.assert_not_called()


if __name__ == '__main__':
    unittest.main()
