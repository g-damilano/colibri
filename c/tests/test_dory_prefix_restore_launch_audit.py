import copy
import json
import unittest
from tools import dory_prefix_restore_launch_audit as a


class RestoreLaunchAuditTests(unittest.TestCase):
    def test_disabled_plan_complete_and_bounded(self):
        p=json.loads(a.PLAN.read_text(encoding="utf-8"));a.validate_plan(p)
        blocks=sum(len(v)for v in p["synthetic_blocks"]["batch_rows"].values())*2*2
        self.assertEqual(blocks*6,p["max_synthetic_cases"])
        self.assertEqual(len(p["actual_model_cases"]),p["max_actual_model_cases"])

    def test_enablement_PDL_and_gate_relaxation_rejected(self):
        original=json.loads(a.PLAN.read_text(encoding="utf-8"))
        for change in("enable","timing","PDL","budget","numeric","cosine","coverage"):
            p=copy.deepcopy(original)
            if change=="enable":p["execution_enabled"]=True
            if change=="timing":p["candidate_timing_allowed"]=True
            if change=="PDL":p["native_variant"]["COLI_CUDA_PDL"]="1"
            if change=="budget":p["max_actual_model_forward_tokens"]+=1
            if change=="numeric":p["compare"]["absolute_error_max"]=.01
            if change=="cosine":p["compare"]["zero_norm_cosine"]="pass"
            if change=="coverage":del p["coverage"]["resize"]
            with self.subTest(change=change),self.assertRaises(ValueError):a.validate_plan(p)

    def test_symbols_require_complete_unique_kernel_set(self):
        names={n:"_Z"+str(len(n))+n+"v"for n in a.NAMES}
        ptx="\n".join(".entry "+s+"(\n)\n{\n}\n"for s in names.values())
        self.assertEqual(a.symbols(ptx),names)
        with self.assertRaises(ValueError):a.symbols(ptx.replace(".entry "+names[a.NAMES[0]],".missing"))
        with self.assertRaises(ValueError):a.symbols(ptx+"\n.entry "+names[a.NAMES[0]]+"x(\n)\n{\n}\n")

    def test_parser_missing_SASS_or_PTX_rejects(self):
        with self.assertRaises(ValueError):a.analyze("","",{"one":"_Z3onev"})

    def test_SM120_wait_lowering_and_PTX_SASS_mismatch(self):
        ptx=".entry _Z3onev(\n)\n{\ngriddepcontrol.wait;\n}\n"
        sass=("Function : _Z3onev\n"
              "/*0000*/ ACQBULK ; /* 0x0000000000000000 */\n"
              "/* 0x0000000000000000 */\n")
        r=a.analyze(ptx,sass,{"one":"_Z3onev"})
        self.assertEqual(r[0]["wait_opcodes"],["ACQBULK"])
        with self.assertRaises(ValueError):a.analyze(ptx,sass.replace("ACQBULK","NOP"),{"one":"_Z3onev"})
