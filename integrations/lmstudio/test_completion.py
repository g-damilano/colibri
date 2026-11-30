import unittest
from types import SimpleNamespace
from gateway import CompletionEvidence

class CompletionTests(unittest.TestCase):
    def test_done_marker_split_across_chunks(self):
        evidence=CompletionEvidence(True)
        for chunk in (b'data: {"choices":[]}\r\n\r\nda',b'ta: [DO',b'NE]\r',b'\n\r\n'): evidence.feed(chunk)
        self.assertTrue(evidence.confirmed(SimpleNamespace(length=None)))
    def test_no_false_terminal_from_large_data_line(self):
        evidence=CompletionEvidence(True)
        evidence.feed(b'data: '+b'x'*100000+b'data: [DONE]\n\n')
        self.assertFalse(evidence.confirmed(SimpleNamespace(length=None)))
        self.assertLessEqual(len(evidence.line),256)
    def test_remaining_content_length_is_incomplete(self):
        evidence=CompletionEvidence(False)
        self.assertFalse(evidence.confirmed(SimpleNamespace(length=1)))
        self.assertTrue(evidence.confirmed(SimpleNamespace(length=0)))
