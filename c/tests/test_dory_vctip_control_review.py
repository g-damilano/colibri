import unittest
from tools import dory_vctip_control_review as c


class VctipControlReviewTests(unittest.TestCase):
    def test_setup_and_vendor_script_scopes_are_distinct(self):
        r=c.setup_facts('@echo off\nset "PATH=private;%PATH%"\nset "INCLUDE=private"\n')
        self.assertTrue(r["environment_assignments_only"])
        self.assertFalse(r["invokes_VsDevCmd"]);self.assertFalse(r["referenced_control_names"])
        r=c.setup_facts('call "VsDevCmd.bat"\nset VSCMD_SKIP_SENDTELEMETRY=1\n')
        self.assertTrue(r["invokes_VsDevCmd"])
        self.assertFalse(r["environment_assignments_only"])

    def test_literal_presence_is_counted_without_claiming_semantics(self):
        v=c.VARIABLES[0]
        r=c.literal_probe(v.encode()+b"\0"+v.encode("utf-16le"))
        self.assertEqual(r[v],dict(ASCII=1,UTF16LE=1))
        self.assertEqual(c.literal_probe(b"unrelated")[v],dict(ASCII=0,UTF16LE=0))

    def test_control_unknown_does_not_enable_a_retry_or_policy_change(self):
        r=c.decision()
        for key in("documented_applicable_per_build_control_established","targeted_change_qualified",
                   "compile_retry_allowed","registry_changes_allowed","executable_removal_allowed",
                   "G1_selected","live_release_available"):
            with self.subTest(key=key):self.assertFalse(r[key])
        self.assertEqual(r["compiler_attempts"],0)
