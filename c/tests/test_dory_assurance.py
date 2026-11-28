"""Synthetic controls only; none are engine assurance rounds."""
import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import dory_assurance as assurance


class AssuranceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.ids = dict(scope_id="S-DORY-20261128-01", baseline_id="B-DORY-1AF",
                        source_id="1af3c5d520790325569f32a3d5819bd95fb7194b",
                        epoch="material-goal-20261128-01")
        self.result = dict(self.ids, passed=True, latency=10, performance_decision="accept")
        self.spec = dict(self.ids, applicable_scope=["G2"],
                         oracles={"o": dict(self.ids, status="VALID")},
                         evidence={"result.json": {
                             "oracle_id": "o", "covers": ["G2"],
                             "predicates": [
                                 {"path": ["passed"], "type": "bool", "op": "eq", "value": True},
                                 {"path": ["latency"], "type": "int", "op": "lte", "value": 10}]}})
        self.receipt = dict(self.ids, applicable_scope=["G2"], evidence={},
                            round_id="r1", work_id="work1", kind="discovery",
                            full_scope=True, decision="accept", clean=True,
                            improvement=False, defect=False, new_evidence=False)
        self.write_result()

    def write_result(self):
        raw = json.dumps(self.result).encode()
        (self.root / "result.json").write_bytes(raw)
        digest = hashlib.sha256(raw).hexdigest()
        self.spec["evidence"]["result.json"]["sha256"] = digest
        self.receipt["evidence"] = {"result.json": digest}

    def validate(self):
        return assurance.validate_receipt(self.root, self.spec, self.receipt)

    def test_positive_boundary_no_false_fail(self):
        self.assertEqual(self.validate()["status"], "PASS")
        self.result["latency"] = 9
        self.write_result()
        self.assertEqual(self.validate()["status"], "PASS")

    def test_false_pass_and_negative(self):
        for key, value in [("latency", 11), ("passed", False)]:
            with self.subTest(key=key):
                old = copy.deepcopy(self.result)
                self.result[key] = value
                self.write_result()
                self.assertEqual(self.validate()["status"], "FAIL")
                self.result = old

    def test_grouped_g2_contradiction(self):
        self.result["performance_decision"] = "reject"
        self.write_result()
        self.assertEqual(self.validate()["status"], "FAIL")

    def test_unknown_stale_missing_and_changed_content(self):
        for mode in ("oracle", "receipt", "result", "missing", "hash", "coverage"):
            with self.subTest(mode=mode):
                spec, receipt, result = copy.deepcopy((self.spec, self.receipt, self.result))
                if mode == "oracle":
                    self.spec["oracles"]["o"]["status"] = "UNKNOWN"
                elif mode == "receipt":
                    self.receipt["source_id"] = "stale"
                elif mode == "result":
                    self.result["epoch"] = "old"
                    self.write_result()
                elif mode == "missing":
                    self.receipt["evidence"] = {}
                elif mode == "hash":
                    (self.root / "result.json").write_text("{}")
                else:
                    self.spec["applicable_scope"].append("G1")
                self.assertEqual(self.validate()["status"], "UNKNOWN")
                self.spec, self.receipt, self.result = spec, receipt, result
                self.write_result()

    def test_valid_failure_not_hidden_by_unknown(self):
        self.result["passed"] = False
        self.write_result()
        self.receipt["epoch"] = "stale"
        self.assertEqual(self.validate()["status"], "FAIL")

    def test_stale_oracle_and_empty_predicates(self):
        self.spec["oracles"]["o"]["source_id"] = "old-source"
        self.assertEqual(self.validate()["status"], "UNKNOWN")
        self.spec["oracles"]["o"]["source_id"] = self.ids["source_id"]
        self.spec["evidence"]["result.json"]["predicates"] = []
        self.assertEqual(self.validate()["status"], "UNKNOWN")

    def test_path_rejection(self):
        for name in ("../result.json", "/result.json", "C:/result.json",
                     "a\\result.json", "./result.json", "a//result.json"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                assurance.evidence_path(self.root, name)

    def test_symlink_rejection(self):
        try:
            (self.root / "link.json").symlink_to(self.root / "result.json")
        except OSError:
            self.skipTest("OS does not permit symlink creation")
        with self.assertRaises(ValueError):
            assurance.evidence_path(self.root, "link.json")

    def test_types_missing_paths_and_gte(self):
        rule = {"path": ["v"], "type": "int", "op": "gte", "value": 2}
        self.assertTrue(assurance.predicate({"v": 2}, rule))
        self.assertFalse(assurance.predicate({"v": 1}, rule))
        for result in ({}, {"v": True}, {"v": "2"}):
            with self.assertRaises(ValueError):
                assurance.predicate(result, rule)

    def test_duplicate_renaming_and_seen_history(self):
        state = assurance.new_state(self.spec)
        state = assurance.record_round(state, self.spec, self.receipt, self.validate())
        self.assertEqual(state["streaks"]["discovery"], 1)
        self.receipt["round_id"] = "renamed"
        state = assurance.record_round(state, self.spec, self.receipt, self.validate())
        self.assertTrue(state["last"]["duplicate"])
        self.assertEqual(state["streaks"]["discovery"], 0)
        self.assertEqual(len(state["seen_ids"]), 2)

    def test_material_and_ineligible_reset(self):
        state = assurance.new_state(self.spec)
        state = assurance.record_round(state, self.spec, self.receipt, self.validate())
        self.receipt.update(round_id="r2", work_id="w2", improvement=True)
        state = assurance.record_round(state, self.spec, self.receipt, self.validate())
        self.assertEqual(state["streaks"]["discovery"], 0)
        state["streaks"]["validation"] = 4
        self.spec["epoch"] = "new"
        state = assurance.record_round(state, self.spec, self.receipt, self.validate())
        self.assertEqual(state["streaks"], dict.fromkeys(assurance.KINDS, 0))
        self.assertIn("r1", state["seen_ids"])

    def test_separate_thresholds_never_claim_closure(self):
        state = assurance.new_state(self.spec)
        for kind, count in assurance.KINDS.items():
            for i in range(count):
                self.receipt.update(kind=kind, round_id=f"{kind}-{i}", work_id=f"{kind}-work-{i}")
                state = assurance.record_round(state, self.spec, self.receipt, self.validate())
        self.assertTrue(state["thresholds_met"])
        self.assertFalse(state["closure"])
        self.assertEqual(state["streaks"], assurance.KINDS)

    def test_ineligible_validation_resets_only_validation(self):
        state = assurance.new_state(self.spec)
        state["streaks"].update(discovery=9, validation=9, representation=4)
        self.receipt.update(kind="validation", clean=False)
        state = assurance.record_round(state, self.spec, self.receipt, self.validate())
        self.assertEqual(state["streaks"], {
            "discovery": 9, "validation": 0, "representation": 4})
        self.assertFalse(state["thresholds_met"])
        self.receipt.update(clean=True, round_id="r2", work_id="w2")
        verdict = {"status": "UNKNOWN", "hold": True}
        state = assurance.record_round(state, self.spec, self.receipt, verdict)
        self.assertEqual(state["streaks"]["validation"], 0)


if __name__ == "__main__":
    unittest.main()
