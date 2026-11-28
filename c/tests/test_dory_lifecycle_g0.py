import copy
import json
import unittest

from tools import dory_lifecycle_g0 as audit


class LifecycleG0Tests(unittest.TestCase):
    def setUp(self):
        self.document = json.loads((audit.ROOT/
            "docs/experiments/dory-native/inventory.json").read_text())

    def test_current_source_scope_and_historical_count_match(self):
        result = audit.audit()
        self.assertTrue(result["source_contract"]["init_before_READY"])
        self.assertTrue(result["source_contract"]["request_tokenization_precedes_prefix_reuse"])
        self.assertTrue(result["source_contract"]["tokenizer_elapsed_fraction_unknown"])
        self.assertEqual(result["plan"]["scale_uploads"],217)
        self.assertEqual(result["plan"]["scale_payload_bytes"],4505600)
        self.assertEqual(result["plan"]["baseline_explicit_init_waits"],220)
        self.assertEqual(result["plan"]["proposed_explicit_init_waits"],4)
        history = json.loads((audit.ROOT/
            "docs/experiments/dory-native/packed-weight-arena-memory.json").read_text())
        for case in history["cases"]:
            metadata = next(r for r in case["rows"] if r["kind"]=="metadata")
            self.assertEqual(metadata["scale_payload_bytes"],4505600)
            self.assertEqual(metadata["separate_scale_allocations"],217)
            self.assertTrue(all(r["init_waits"]==220 for r in case["rows"] if r["kind"]=="state"))
        self.assertEqual(result["plan"]["warm_request_wait_calls_removed"],0)
        self.assertFalse(result["candidate_timing_allowed"])

    def test_immutable_staging_parity_and_naive_alias_counterexample(self):
        plan = audit.scale_plan(self.document)
        result = audit.lifetime_discriminator(plan)
        self.assertEqual(result["baseline_waits"],217)
        self.assertEqual(result["staged_waits"],1)
        self.assertEqual(result["compared_scale_bytes"],4505600)
        self.assertGreater(result["naive_reused_scratch_mismatched_buffers"],0)
        self.assertTrue(result["staged_complete_buffer_bitwise_equal"])

    def test_contiguous_nonoverlap_total_bytes_and_host_tradeoff(self):
        plan = audit.scale_plan(self.document)
        cursor = 0
        for e in plan["entries"]:
            self.assertEqual(e["offset_bytes"],cursor)
            cursor += e["bytes"]
        self.assertEqual(cursor,plan["immutable_scale_staging_bytes"])
        self.assertEqual(plan["original_reused_host_scratch_bytes"],524288)
        self.assertEqual(plan["extra_scale_phase_host_payload_bytes"],3981312)
        self.assertEqual(len({e["name"] for e in plan["entries"]}),217)

    def test_physical_payload_does_not_multiply_with_loop_depth(self):
        before = audit.scale_plan(self.document)
        self.document["metadata"]["dory.num_loops"]=2
        self.assertEqual(before,audit.scale_plan(self.document))

    def test_bounded_plan_refuses_invalid_metadata(self):
        for kind in ("pattern","width","output","overflow"):
            doc = copy.deepcopy(self.document)
            if kind=="pattern":doc["metadata"]["dory.layer_pattern"]="?"*72
            elif kind=="width":doc["metadata"]["dory.embedding_length"]=0
            elif kind=="output":
                next(t for t in doc["tensors"] if t["name"]=="output.weight")["dims"][0]=1
            else:doc["metadata"]["dory.feed_forward_length"]=1<<30
            with self.subTest(kind=kind),self.assertRaises(ValueError):
                audit.scale_plan(doc)

    def test_pending_or_failed_completion_never_releases_staging(self):
        queue = audit.DeferredCopies()
        queue.submit(bytearray(b"scale"))
        with self.assertRaisesRegex(ValueError,"completion proof"):
            queue.release_staging()
        self.assertFalse(queue.finish(fail=True))
        with self.assertRaises(ValueError):
            queue.release_staging()
        with self.assertRaises(ValueError):
            queue.finish()
        with self.assertRaises(ValueError):
            queue.submit(b"retry")

    def test_source_scope_or_expression_drift_fails_closed(self):
        resident = (audit.ROOT/"c/dory_cuda_resident.h").read_text()
        serve = (audit.ROOT/"c/dory_serve.h").read_text()
        chain = (audit.ROOT/"c/cuda_chain.cu").read_text()
        for r,s,c in ((resident.replace("tmp[j]=a*a;","tmp[j]=a;",1),serve,chain),
                      (resident,serve.replace("while (!eof)","dory_state_init(0);while (!eof)"),chain),
                      (resident,serve,chain.replace("cudaMemcpyAsync(","different_copy(")),
                      (resident,serve.replace("tok_encode(","different_encode("),chain)):
            with self.assertRaises(ValueError):
                audit.source_contract(r,s,c)
