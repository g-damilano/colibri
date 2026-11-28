import dataclasses
import json
import unittest
from tools import dory_prefix_retirement_contract as c


class RetirementContractTests(unittest.TestCase):
    def test_contract_bounds_and_current_source_gap(self):
        p=c.contract();self.assertFalse(p["execution_enabled"])
        self.assertFalse(p["reclamation_candidate_implemented"])
        self.assertEqual(p["bounds"],dict(unique_slots=8,rows=64,row_bytes=4,pending_leases=16,
                                        scenario_events=256,grow_shrink_rounds=16))
        gap=c.source_gap()
        self.assertTrue(gap["checked_completion_API_exists"])
        self.assertFalse(gap["checked_release_API_exists"])
        self.assertFalse(gap["actual_backend_retirement_qualified"])

    def test_all_bounded_adversarial_scenarios(self):
        r=c.scenarios();self.assertTrue(r["passed"])
        self.assertEqual(r["scenarios"]["partial_release_failure_or_unknown_positions"],8)
        self.assertEqual(r["scenarios"]["grow_short_preserve_invalidate_mock_release_rounds"],16)
        self.assertFalse(r["candidate_implemented"]);self.assertFalse(r["performance_qualified"])

    def test_no_change_even_dirty_valid_checkpoint_and_duplicate_aliases(self):
        m=c.RingContract(slots=("shared","shared","out"));m.save(64);m.save(4)
        self.assertEqual(len(m.buffers),4)
        before=m.snapshot()
        for checked in(False,True):
            r=m.retire(m.fence(),invalid_window_evidence=True,checked_release=checked)
            self.assertEqual(r["decision"],"PRESERVE_VALID_CHECKPOINT");self.assertEqual(m.snapshot(),before)
        # Dirty/restore users do not permit eviction either.
        m.lease("copy");before=m.snapshot()
        self.assertEqual(m.retire(None,invalid_window_evidence=True,checked_release=True)["released_bytes"],0)
        self.assertEqual(m.snapshot(),before)

    def test_pending_compute_and_copy_and_new_user_after_fence(self):
        m=c.RingContract();m.save(16);compute=m.lease("compute");copy=m.lease("copy");m.invalidate()
        before=m.snapshot()
        self.assertIsNone(m.fence())
        self.assertEqual(m.retire(None,invalid_window_evidence=True,checked_release=True)["decision"],"HOLD_PENDING_USERS")
        self.assertEqual(m.snapshot(),before);m.complete(compute)
        self.assertIsNone(m.fence());m.complete(copy);proof=m.fence()
        new=m.lease("compute");self.assertEqual(m.save(32),"HOLD_PENDING_USERS")
        m.complete(new)
        self.assertEqual(m.retire(proof,invalid_window_evidence=True,checked_release=True)["decision"],
                         "HOLD_STALE_OR_FOREIGN_PROOF")
        self.assertEqual(m.snapshot(),before)

    def test_foreign_stale_forged_proofs_and_closed_admissions(self):
        a=c.RingContract("A");b=c.RingContract("B")
        for m in(a,b):m.save(8);m.invalidate()
        foreign=b.fence();proof=a.fence()
        for bad in(None,foreign,dataclasses.replace(proof),c.Fence("wrong",proof.generation)):
            with self.subTest(proof=bad):
                r=a.retire(bad,invalid_window_evidence=True,checked_release=True)
                self.assertEqual(r["decision"],"HOLD_STALE_OR_FOREIGN_PROOF")
        a.invalidate()
        self.assertEqual(a.retire(proof,invalid_window_evidence=True,checked_release=True)["released_bytes"],0)
        a.retiring=True
        with self.assertRaisesRegex(ValueError,"admissions closed"):a.lease("copy")
        with self.assertRaisesRegex(ValueError,"admissions closed"):a.save(8)

    def test_unknown_eligibility_backend_and_full_context_exclusions(self):
        m=c.RingContract();m.save(64);m.invalidate();before=m.snapshot()
        self.assertEqual(m.eligibility(),"HOLD_ELIGIBILITY_UNKNOWN")
        self.assertEqual(m.eligibility(invalid_window_evidence=True),"HOLD_UNCHECKED_BACKEND")
        for args in(dict(prefix_enabled=False),dict(resident=False),dict(capacity=1024),dict(capacity=256)):
            with self.subTest(args=args):
                self.assertEqual(m.eligibility(**args),"OUT_OF_SCOPE");self.assertEqual(m.snapshot(),before)
        for value in(None,1,"yes"):
            self.assertEqual(m.eligibility(invalid_window_evidence=value),"HOLD_ELIGIBILITY_UNKNOWN")
            self.assertEqual(m.eligibility(invalid_window_evidence=True,checked_release=value),"HOLD_UNCHECKED_BACKEND")
        for value in(0,-1,True,1.0):
            with self.subTest(capacity=value),self.assertRaises(ValueError):m.eligibility(capacity=value)
        m=c.RingContract()
        self.assertEqual(m.eligibility(),"OUT_OF_SCOPE")

    def test_failed_stream_or_lease_completion_never_recovers(self):
        for kind in("compute","copy","lease"):
            for status in(False,None,1):
                m=c.RingContract();m.save(4);m.invalidate();before=m.snapshot()
                if kind=="lease":m.complete(m.lease("copy"),ok=status)
                else:m.fence(**{kind+"_ok":status})
                with self.subTest(kind=kind,status=status):
                    self.assertTrue(m.failed);self.assertEqual(m.snapshot(),before)
                    for action in(lambda:m.save(4),lambda:m.fence(),lambda:m.invalidate(),
                                  lambda:m.retire(None,invalid_window_evidence=True,checked_release=True)):
                        with self.assertRaisesRegex(ValueError,"quarantined"):action()

    def test_partial_unknown_cleanup_is_not_rollback_or_full_savings(self):
        for unknown in(False,True):
            for at in range(4):
                m=c.RingContract();m.save(16);m.invalidate();metadata=m.metadata
                r=m.retire(m.fence(),invalid_window_evidence=True,checked_release=True,
                           **{"unknown_at"if unknown else"fail_at":at})
                with self.subTest(unknown=unknown,at=at):
                    self.assertEqual(r["decision"],"QUARANTINED_RELEASE")
                    self.assertEqual(r["released_bytes"],at*64)
                    self.assertEqual(m.confirmed_released_bytes,at*64)
                    self.assertEqual(len(m.buffers),4-at)
                    self.assertEqual(m.metadata,metadata)
                    self.assertEqual(len(m.unknown),int(unknown))
                    with self.assertRaisesRegex(ValueError,"quarantined"):
                        m.retire(m.fence(),invalid_window_evidence=True,checked_release=True)

    def test_adverse_unsafe_invalidation_free_witness(self):
        # Deliberately violate the contract to show invalidation is insufficient.
        m=c.RingContract();m.save(8);lease=m.lease("copy");m.invalidate()
        m.buffers.clear()
        with self.assertRaisesRegex(ValueError,"pending user saw freed"):m.complete(lease)
        self.assertTrue(m.failed)

    def test_budgets_and_successful_unique_release_preserves_host_metadata(self):
        for rows in(0,-1,65,True):
            with self.subTest(rows=rows),self.assertRaises(ValueError):c.RingContract().save(rows)
        with self.assertRaises(ValueError):c.RingContract(slots=tuple(range(9)))
        m=c.RingContract();m.save(4)
        for _ in range(16):m.lease("compute")
        with self.assertRaisesRegex(ValueError,"lease budget"):m.lease("copy")
        m=c.RingContract();m.save(64);m.invalidate();metadata=m.metadata
        r=m.retire(m.fence(),invalid_window_evidence=True,checked_release=True)
        self.assertEqual(r["released_bytes"],1024);self.assertEqual(m.metadata,metadata)
        self.assertFalse(m.buffers);self.assertFalse(m.failed);self.assertFalse(m.valid)
        m.events=256
        with self.assertRaisesRegex(ValueError,"scenario budget"):m.save(4)
