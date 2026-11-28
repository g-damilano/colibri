import copy
import unittest

from tools import dory_device_identity_check as check


class DeviceIdentityTests(unittest.TestCase):
    def setUp(self):
        self.observation = dict(devices=[dict(cuda_ordinal=0, cuda_uuid_hex="a" * 32,
            cuda_pci_bus_id="0000:C1:00.0", cuda_luid_hex="8f78010000000000",
            cuda_device_node_mask=1, tcc=False, dxgi_luid_match=True)])
        self.rows = [dict(uuid="GPU-aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa", pci_bus_id="00000000:c1:00.0")]

    def test_exact_join_is_not_exclusivity_or_engine_mapping(self):
        result = check.join(self.observation, self.rows)
        self.assertTrue(result["passed"])
        self.assertFalse(result["exclusive_ownership_verified"])
        self.assertFalse(result["scheduler_engine_mapping_verified"])
        self.assertFalse(result["performance_comparison_qualified"])

    def test_pci_domain_padding_normalized_not_index_or_product_id(self):
        self.assertEqual(check.pci("0000:C1:00.0"), check.pci("00000000:c1:00.0"))
        self.rows[0]["pci_bus_id"] = "0000:C2:00.0"
        with self.assertRaisesRegex(ValueError, "PCI address mismatch"):
            check.join(self.observation, self.rows)

    def test_mismatch_and_duplicate_uuid_rejected(self):
        for rows in (self.rows * 2, [dict(self.rows[0], uuid="MIG-instance")],
                     [dict(self.rows[0], uuid="GPU-bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb")]):
            with self.subTest(rows=rows):
                with self.assertRaises(ValueError):
                    check.join(self.observation, rows)

    def test_undefined_luid_tcc_or_missing_match_rejected(self):
        for field, value in (("tcc", True), ("dxgi_luid_match", False),
                             ("cuda_luid_hex", "00"), ("cuda_device_node_mask", 0)):
            with self.subTest(field=field):
                changed = copy.deepcopy(self.observation)
                changed["devices"][0][field] = value
                with self.assertRaises(ValueError):
                    check.join(changed, self.rows)

    def test_invalid_addresses_and_ambiguous_ordinals_rejected(self):
        for value in ("C1:00.0", "0000:C1:20.0", "0000:C1:00.8", "0000:C1:00", "0000:C1:00.0 extra"):
            with self.subTest(address=value):
                with self.assertRaises(ValueError):
                    check.pci(value)
        self.observation["devices"] *= 2
        with self.assertRaises(ValueError):
            check.join(self.observation, self.rows)
