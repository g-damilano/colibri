import unittest

from tools import dory_provider_feasibility_audit as audit


class FeasibilityTests(unittest.TestCase):
    def xml(self, extra=""):
        return (f'<provider xmlns="urn:test" name="Microsoft-Windows-DxgKrnl" guid="{audit.GUID}">'
                '<tasks><task name="Adapter" value="123"/></tasks><events>'
                '<event value="24" version="2" task="123" opcode="3" keywords="0x40"/>'
                f'{extra}</events></provider>').encode()

    def test_version_and_task_join_uses_installed_metadata_not_fixed_ids(self):
        result = audit.audit(self.xml(), b'Xperf -start SchedulingLog\n"Xperf.exe" -stop\n')
        self.assertEqual(result["publisher"]["selected_task_events"][0]["version"], "2")
        self.assertEqual(result["publisher"]["selected_task_events"][0]["task"], "Adapter")
        self.assertTrue(result["gpuview_script"]["unqualified_stop_path"])
        self.assertFalse(result["publisher"]["payload_templates_exposed"])

    def test_metadata_or_payload_presence_never_qualifies_coverage(self):
        for extra in ('', '<template/><coverage complete="true"/><qualified>true</qualified>'):
            with self.subTest(extra=extra):
                result = audit.audit(self.xml(extra), b"")
                self.assertFalse(result["live_admission_qualified"])
                self.assertFalse(result["physical_interval_coverage_verified"])
                self.assertFalse(result["device_mapping_verified"])
                self.assertEqual(result["gpu_execution"], "HOLD")

    def test_provider_and_duplicate_version_fail_closed(self):
        with self.assertRaisesRegex(ValueError, "publisher"):
            audit.audit(self.xml().replace(b"Microsoft-Windows-DxgKrnl", b"Other"), b"")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            audit.audit(self.xml('<event value="24" version="2"/>'), b"")
        # Another version is a distinct schema, not a duplicate.
        self.assertEqual(audit.audit(self.xml('<event value="24" version="3"/>'), b"")["publisher"]["events"], 2)

    def test_input_budget(self):
        with self.assertRaisesRegex(ValueError, "budget"):
            audit.audit(self.xml(), b"x" * (1024 * 1024 + 1))
