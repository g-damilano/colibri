"""An ignored selector must not pass actual-kernel acceptance."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from dory_activity_run import verify_packed_activity


class PackedActivity(unittest.TestCase):
    def test_explicit_modes_require_corresponding_prefill_kernel(self):
        original = {"top_kernels": [{"name": "bd_gemv_f_fixed_k<4,113>"}]}
        packed = {"top_kernels": [{"name": "bd_gemv_f_packed_k<4,113>"}]}
        verify_packed_activity(original, True, "0")
        verify_packed_activity(packed, True, "1")
        with self.assertRaises(ValueError):
            verify_packed_activity(original, True, "1")
        with self.assertRaises(ValueError):
            verify_packed_activity(packed, True, "0")

    def test_decode_and_unset_mode_do_not_assume_prefill_dispatch(self):
        verify_packed_activity({"top_kernels": []}, False, "1")
        verify_packed_activity({"top_kernels": []}, True, "default")

    def test_serial_head_cannot_fake_multirow_activation(self):
        serial = {"top_kernels": [{"name": "_Z18bd_gemv_f_packed_kILi1ELi114EEv"}]}
        verify_packed_activity(serial, False, "default", "1")
        verify_packed_activity(serial, True, "0", "1")
        with self.assertRaises(ValueError):
            verify_packed_activity(serial, True, "1", "1")
        with self.assertRaises(ValueError):
            verify_packed_activity(serial, False, "default", "0")
