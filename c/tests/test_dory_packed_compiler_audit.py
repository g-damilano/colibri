import unittest

from tools.dory_packed_compiler_audit import (
    bound_liveness, encoding_hash, instructions, life_peak, ptx_conversions,
    ptx_functions, q6_address_audit, q6_streams, sass_functions,
)


def dump(records):
    return "\n".join(f"/*{i*16:04x}*/ {text}; /* 0x{i:016x} */\n"
                     f"/* 0x{(i+1):016x} */" for i, text in enumerate(records))


class PackedCompilerAuditTests(unittest.TestCase):
    def test_instruction_encoding_not_header_whitespace(self):
        a = dump(["MOV R1, R2", "EXIT"])
        self.assertEqual(encoding_hash(instructions(a)), encoding_hash(instructions("\nheader\n" + a)))
        with self.assertRaises(ValueError):
            instructions(a.replace("/*0010*/", "/*0030*/"))
        with self.assertRaises(ValueError):
            sass_functions(a, "missing")
        self.assertEqual(len(sass_functions("Function : f\n" + a + "\nFunction : g\n", "f")), 1)

    def test_q6_nine_load_streams_and_address_versioning(self):
        lines = []
        for base in (10, 12):
            lines.extend(f"{'@P1 ' if off == 32 else ''}LDG.E.CONSTANT R{40+off//4}, "
                         f"desc[UR8][R{base}.64+{hex(off)}]" for off in range(0, 36, 4))
        # Reusing a physical address register later must not merge metadata into payload.
        lines += ["MOV R10, R2", "LDG.E.CONSTANT R2, desc[UR8][R10.64]"]
        streams = q6_streams(instructions(dump(lines)))
        self.assertEqual([r["unaligned_word_loads"] for r in streams], [9, 9])
        with self.assertRaises(ValueError):
            q6_streams(instructions(dump(lines[:-4])))
        with self.assertRaises(ValueError):
            q6_streams(instructions(dump(lines).replace("@P1 ", "")))
        with self.assertRaises(ValueError):
            q6_streams(instructions(dump(lines[:9] + [
                "ISETP.NE.U32.AND P1, PT, R1, RZ, PT"] + lines[9:])))
        with self.assertRaises(ValueError):
            q6_streams(instructions(dump(lines[:9] + ["BRA 0x100"] + lines[9:])))

    def test_virtual_conversion_repetition_and_redefinition_guards(self):
        for nr in (1, 4):
            for fmt in (113, 114):
                with self.subTest(nr=nr, fmt=fmt):
                    text = "\n".join(f"and.b32 %r{r}, %r90, 31;" for r in range(100, 132))
                    if fmt == 113:
                        text += "\ncvt.rn.f32.u32 %r900, %r1;\ncvt.rn.f32.u32 %r901, %r2;"
                    for row in range(nr):
                        text += "\n" + "\n".join(
                            f"cvt.rn.f32.{'u32' if fmt == 113 else 's32'} "
                            f"%r{1000+row*32+r}, %r{100+r};\n"
                            f"mul.f32 %r{2000+row*32+r}, %r{1000+row*32+r}, %r90;" for r in range(32))
                    result = ptx_conversions(text, nr, fmt)
                    self.assertEqual(result["code_conversions"], nr * 32)
                    self.assertEqual(result["textual_virtual_code_interval_peak"], 32)
                    with self.assertRaises(ValueError):
                        ptx_conversions(text + "\nmov.b32 %r100, 0;", nr, fmt)
                    with self.assertRaises(ValueError):
                        ptx_conversions(text + "\n  @%p1 mov.b32 %r100, 0;", nr, fmt)
                    with self.assertRaises(ValueError):
                        ptx_conversions(text + "\nld.shared.v2.b32 {%r99, %r100}, [%r1];", nr, fmt)

    def test_liveness_requires_actual_annotations(self):
        self.assertEqual(life_peak("/*0000*/ MOV R2, R1; // |  17 | 2 |\n"
                                   "/*0010*/ EXIT; // |  9 | 1 |"), 17)
        with self.assertRaises(ValueError):
            life_peak("unannotated assembly")

    def test_q6_layout_reconstruction_and_final_row_padding(self):
        rows = q6_address_audit()
        self.assertEqual(sum(r["reconstructed_word_checks"] for r in rows), 7296)
        self.assertEqual(sum(r["source_units"] for r in rows), 456)
        for row in rows:
            self.assertLess(row["maximum_read_byte"], row["row_bytes"])
        with self.assertRaises(ValueError):
            q6_address_audit((257,))

    def test_aggregate_ptx_and_liveness_are_bound_to_function_and_encoding(self):
        text = ".entry kernel(\n)\n{\n{mov.u32 %r1, 1;}\n}\n"
        self.assertEqual(ptx_functions(text, "kernel"), [text.strip()])
        with self.assertRaises(ValueError):
            ptx_functions(text[:-3], "kernel")
        asm = dump(["MOV R1, R2", "EXIT"])
        annotated = "\n".join(line + (" // | 17 |" if line.startswith("/* 0x") else "")
                              for line in asm.splitlines())
        live = '\t.section\t.text.kernel,"ax"\n' + annotated
        result = bound_liveness(live, "kernel", instructions(asm))
        self.assertEqual(result["peak_live_gpr"], 17)
        with self.assertRaises(ValueError):
            bound_liveness(live, "kernel", instructions(
                asm.replace("0x0000000000000000", "0x0000000000000009", 1)))
        padded = instructions(dump(["MOV R1, R2", "EXIT", "NOP"]))
        self.assertEqual(bound_liveness(live, "kernel", padded)["omitted_trailing_nops"], 1)
