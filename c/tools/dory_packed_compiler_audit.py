#!/usr/bin/env python3
"""CPU-only analysis of existing matched cuobjdump/nvdisasm text; no compilation."""
import argparse
import collections
import hashlib
import json
from pathlib import Path
import re


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def symbol(nr, fmt):
    return f"_Z18bd_gemv_f_packed_kILi{nr}ELi{fmt}EEvPfPKfPKjS4_iiiiii"


def sass_functions(text, name):
    result = []
    for match in re.finditer(r"Function : " + re.escape(name) + r"\s*\n", text):
        tail = text[match.end():]
        end = re.search(r"\n\s*(?:Function :|Fatbin elf code:|Fatbin ptx code:)", tail)
        result.append(tail[:end.start()] if end else tail)
    if not result:
        raise ValueError("missing SASS function")
    return result


def instructions(text):
    pattern = (r"/\*([0-9a-f]+)\*/\s+(.*?)\s*;\s*/\* (0x[0-9a-f]{16}) \*/"
               r"\s*\n\s*/\* (0x[0-9a-f]{16}) \*/")
    rows = []
    for match in re.finditer(pattern, text):
        parts = match[2].split(None, 1)
        predicate = None
        if parts[0].startswith("@"):
            predicate = parts[0][1:]
            parts = parts[1].split(None, 1)
        rows.append(dict(pc=int(match[1], 16), predicate=predicate, opcode=parts[0],
                         operands=parts[1] if len(parts) > 1 else "",
                         encoding=[match[3], match[4]]))
    if not rows or [r["pc"] for r in rows] != list(range(0, len(rows) * 16, 16)):
        raise ValueError("missing/noncontiguous SASS instruction encoding")
    return rows


def encoding_hash(rows):
    return hashlib.sha256(("\n".join(x for row in rows for x in row["encoding"]) +
                           "\n").encode()).hexdigest()


def ptx_functions(text, name):
    result = []
    for match in re.finditer(r"\.entry " + re.escape(name) + r"\(", text):
        begin = text.find("\n{", match.end())
        if begin < 0:
            raise ValueError("missing PTX body")
        depth, end = 0, None
        for i in range(begin + 1, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    end = i + 1
                    break
        if end is None:
            raise ValueError("unterminated PTX body")
        result.append(text[match.start():end])
    if not result:
        raise ValueError("missing PTX function")
    return result


def bound_liveness(text, name, expected_rows):
    marker = '\t.section\t.text.' + name + ','
    if text.count(marker) != 1:
        raise ValueError("liveness function missing or ambiguous")
    start = text.index(marker)
    end = text.find("\n\t.section\t", start + len(marker))
    part = text[start:end if end >= 0 else len(text)]
    rows = instructions(re.sub(r"//[^\n]*", "", part))
    if (len(rows) > len(expected_rows) or
            encoding_hash(rows) != encoding_hash(expected_rows[:len(rows)]) or
            any(r["opcode"] != "NOP" for r in expected_rows[len(rows):])):
        raise ValueError("liveness/SASS encoding mismatch")
    values = [(int(m[1], 16), int(m[2])) for m in re.finditer(
        r"/\*([0-9a-f]+)\*/[^\n]*\n[^\n]*// \|\s*(\d+)\s*\|", part)]
    if [pc for pc, _ in values] != [r["pc"] for r in rows]:
        raise ValueError("liveness annotation coverage differs from instructions")
    return dict(peak_live_gpr=max(n for _, n in values),
                annotated_instruction_slots=len(rows),
                omitted_trailing_nops=len(expected_rows) - len(rows),
                slice_lf_sha256=hashlib.sha256(part.encode()).hexdigest())


def q6_streams(rows):
    """Address-register versions prevent confusing later metadata with payload."""
    versions, uniform, predicates = (collections.Counter() for _ in range(3))
    groups = collections.defaultdict(list)
    for row in rows:
        if row["opcode"] == "LDG.E.CONSTANT":
            address = re.search(r"desc\[(UR\d+)\]\[(R\d+)\.64(?:\+(0x[0-9a-f]+))?\]",
                                row["operands"])
            if address:
                base = int(address[2][1:])
                pred = row["predicate"]
                groups[(address[1], uniform[address[1]], base,
                        versions[base], versions[base + 1])].append(
                    dict(pc=hex(row["pc"]), offset=int(address[3] or "0", 16),
                         predicate=pred, predicate_version=predicates[(pred or "").lstrip("!")]))
        destination = re.match(r"R(\d+)\b", row["operands"])
        if destination:
            first = int(destination[1])
            width = 4 if ".128" in row["opcode"] else (
                2 if ".64" in row["opcode"] or ".WIDE" in row["opcode"] else 1)
            for reg in range(first, first + width):
                versions[reg] += 1
        target = re.match(r"(UR\d+)\b", row["operands"])
        if target:
            uniform[target[1]] += 1
            if ".64" in row["opcode"] or ".WIDE" in row["opcode"]:
                uniform["UR" + str(int(target[1][2:]) + 1)] += 1
        if row["opcode"].startswith(("ISETP", "FSETP", "PSETP")):
            for pred in row["operands"].split(",")[:2]:
                pred = pred.strip()
                if re.fullmatch(r"P\d+", pred):
                    predicates[pred] += 1
    streams = []
    for key, loads in groups.items():
        if sorted(r["offset"] for r in loads) != list(range(0, 36, 4)):
            continue
        last = next(r for r in loads if r["offset"] == 32)
        if last["predicate"] is None or any(r["predicate"] is not None for r in loads
                                            if r["offset"] != 32):
            raise ValueError("unexpected aligned/unaligned stream predication")
        streams.append(dict(descriptor=key[0], base_register="R" + str(key[2]), loads=loads,
                            aligned_word_loads=8, unaligned_word_loads=9))
    last = [next(r for r in s["loads"] if r["offset"] == 32) for s in streams]
    if (len(streams) != 2 or len({(r["predicate"], r["predicate_version"]) for r in last}) != 1):
        raise ValueError("two verified Q6 streams required")
    lo = min(int(r["pc"], 16) for s in streams for r in s["loads"])
    hi = max(int(r["pc"], 16) for s in streams for r in s["loads"])
    if any(r["opcode"].startswith(("BRA", "CALL", "RET", "EXIT")) and lo <= r["pc"] <= hi for r in rows):
        raise ValueError("payload region is not straight-line predicated code")
    return streams


def ptx_conversions(text, nr, fmt):
    rows = [(m.start(), m[1], m[2]) for m in re.finditer(
        r"cvt\.rn\.f32\.[su]32\s+(%r\d+),\s*(%r\d+);", text)]
    counts = collections.Counter(source for _, _, source in rows)
    if fmt == 113:
        if len(rows) != 32 * nr + 2:
            raise ValueError("Q5 conversion coverage changed")
        codes = [source for _, _, source in rows[2:]] if nr == 1 else [
            source for source, count in counts.items() if count == nr]
    elif fmt == 114 and len(rows) == 32 * nr:
        codes = list(counts)
    else:
        raise ValueError("Q6 conversion coverage changed")
    code_set = set(codes)
    if len(code_set) != 32 or any(counts[r] != nr for r in code_set):
        raise ValueError("32 code sources with NR uses required")
    intervals = []
    operations = list(re.finditer(
        r"^[ \t]*(@!?%p\d+[ \t]+)?([a-z][\w.]*)[ \t]+([^;]+);", text, re.MULTILINE))
    for source in sorted(code_set):
        definitions = []
        for op in operations:
            first = op[3].split("}", 1)[0] if op[3].startswith("{") else op[3].split(",", 1)[0]
            if source in re.findall(r"%r\d+", first):
                if op[1]:
                    raise ValueError("predicated code definition is outside audit scope")
                definitions.append(op)
        uses = [position for position, _, reg in rows if reg == source]
        if len(definitions) != 1 or definitions[0].start() >= min(uses):
            raise ValueError("code source redefined or used before definition")
        intervals.append((definitions[0].start(), max(uses)))
    for position, destination, source in rows:
        if source in code_set and not any(op.start() > position and op[2] in ("mul.f32", "fma.rn.f32")
                and destination in re.findall(r"%r\d+", op[3].split(",", 1)[-1]) for op in operations):
            raise ValueError("converted code has no subsequent float dot consumer")
    points = sorted({x for interval in intervals for x in interval})
    peak = max(sum(a <= p <= b for a, b in intervals) for p in points)
    return dict(total_u32_s32_conversions=len(rows), distinct_code_sources=32,
                code_conversions=32 * nr, uses_per_code=nr,
                textual_virtual_code_interval_peak=peak,
                limits="PTX textual intervals, not physical-register or CFG liveness")


def life_peak(text):
    values = [int(x) for x in re.findall(
        r"/\*[0-9a-f]+\*/.*?// \|\s*(\d+)\s*\|", text)]
    if not values:
        raise ValueError("missing nvdisasm GPR life counts")
    return max(values)


def q6_address_audit(widths=(256, 512, 2560, 4096, 7168)):
    """Independent source-layout oracle; byte reconstruction and padded-row bounds."""
    results = []
    for width in widths:
        if width < 256 or width % 256:
            raise ValueError("complete Q6_K blocks required")
        blocks = width // 256
        row_bytes = ((blocks * 210 + 3) // 4) * 4
        data = bytes((73 * i + 19) % 256 for i in range(row_bytes))
        checks, maximum = 0, 0
        for block in range(blocks):
            base = block * 210
            for group in range(8):
                low = base + (group >> 2) * 64 + (group & 1) * 32
                high = base + 128 + (group >> 2) * 32
                for stream in (low, high):
                    aligned = []
                    for k in range(8):
                        byte = stream + 4 * k
                        first = byte & ~3
                        addresses = [first] if byte % 4 == 0 else [first, first + 4]
                        aligned.extend(addresses)
                        if any(p + 4 > row_bytes for p in addresses):
                            raise ValueError("payload read leaves padded row")
                        a = int.from_bytes(data[first:first+4], "little")
                        reconstructed = a if byte % 4 == 0 else (
                            (a >> 16) | (int.from_bytes(data[first+4:first+8], "little") << 16)) & 0xffffffff
                        if reconstructed != int.from_bytes(data[byte:byte+4], "little"):
                            raise ValueError("halfword-offset reconstruction mismatch")
                        maximum = max(maximum, max(addresses) + 3)
                        checks += 1
                    expected = 9 if base % 4 else 8
                    if len(set(aligned)) != expected:
                        raise ValueError("unexpected distinct aligned-word count")
                for field in (base + 192 + group * 2, base + 208):
                    maximum = max(maximum, (field & ~3) + 3)
                    if (field & ~3) + 4 > row_bytes:
                        raise ValueError("scale/d load leaves padded row")
        results.append(dict(input_width=width, blocks=blocks, row_bytes=row_bytes,
                            padding_bytes=row_bytes - blocks * 210,
                            source_units=blocks * 8, reconstructed_word_checks=checks,
                            maximum_read_byte=maximum, row_bounds_passed=True))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--dll", type=Path, required=True)
    parser.add_argument("--prefill-dll", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[2]
    docs = repo / "docs/experiments/dory-native"
    serial = json.loads((docs / "matrix-serial-packed-counters.json").read_text())
    prefill = json.loads((docs / "matrix-packed-prefill-counters.json").read_text())
    if digest(args.dll) != serial["backend_sha256"] or digest(args.prefill_dll) != prefill["backend_sha256"]:
        raise ValueError("DLL/profile identity mismatch")
    source = (args.input / "matched-packed.sass.txt").read_text()
    historical = (args.input / "historical-prefill.sass.txt").read_text()
    resources = (args.input / "matched-packed.resources.txt").read_text()
    aggregate_ptx = (args.input / "matched-packed.ptx.txt").read_text()
    aggregate_life = (args.input / "matched-packed.liveness-encoding.txt").read_text()
    results = []
    for nr in (1, 4):
        for fmt in (113, 114):
            name = symbol(nr, fmt)
            copies = [instructions(s) for s in sass_functions(source, name)]
            hashes = [encoding_hash(x) for x in copies]
            if len(copies) != 2 or len(set(hashes)) != 1:
                raise ValueError("translation-unit copies differ or missing")
            rows = copies[0]
            regs = [int(x) for x in re.findall(r"Function " + re.escape(name) +
                    r":\s+REG:(\d+) STACK:0 SHARED:1024 LOCAL:0", resources)]
            profile = serial if nr == 1 else prefill
            expected = {int(k["resources"]["launch__registers_per_thread"]["value"])
                        for k in profile["kernels"] if f"<{nr}, {fmt}>" in k["name"]}
            if not regs or set(regs) != expected:
                raise ValueError("compiled/profile register resources differ")
            historical_hashes = []
            if nr == 4:
                historical_hashes = [encoding_hash(instructions(s)) for s in
                                     sass_functions(historical, name)]
                if historical_hashes != hashes:
                    raise ValueError("historical prefill code differs")
            ptx_copies = ptx_functions(aggregate_ptx, name)
            normalized = [re.sub(r"\$L__BB\d+_", "$L__BB_", p) for p in ptx_copies]
            if len(normalized) != 2 or normalized[0] != normalized[1]:
                raise ValueError("PTX copies differ beyond basic-block label ordinals")
            ptx = ptx_copies[0]
            converted = ptx_conversions(ptx, nr, fmt)
            live = bound_liveness(aggregate_life, name, rows)
            opcodes = collections.Counter(r["opcode"] for r in rows)
            if any(op.startswith(("LDL", "STL")) for op in opcodes):
                raise ValueError("unexpected local spill instructions")
            if nr == 4 and opcodes.get("I2FP.F32." + ("U32" if fmt == 113 else "S32"), 0) != (
                    130 if fmt == 113 else 128):
                raise ValueError("SASS conversion count no longer confirms PTX")
            results.append(dict(
                nr=nr, format=fmt, symbol=name, instruction_slots=len(rows),
                encoding_sha256=hashes[0], identical_translation_unit_copies=len(copies),
                matched_prefill_encoding_hashes=historical_hashes,
                registers=regs[0], stack_bytes=0, local_bytes=0,
                nvdisasm_peak_live_gpr=live["peak_live_gpr"],
                nvdisasm_annotated_slots=live["annotated_instruction_slots"],
                nvdisasm_omitted_trailing_nops=live["omitted_trailing_nops"],
                bound_liveness_slice_lf_sha256=live["slice_lf_sha256"],
                bound_ptx_slice_lf_sha256=hashlib.sha256(ptx.encode()).hexdigest(),
                conversion_opcodes={k: v for k, v in opcodes.items() if k.startswith("I2F")},
                ptx=converted, q6_payload_streams=q6_streams(rows) if fmt == 114 else []))
    private_files = ["matched-packed.sass.txt", "matched-packed.ptx.txt",
                     "matched-packed.resources.txt", "matched-packed.liveness-encoding.txt",
                     "historical-prefill.sass.txt", "tool-manifest.json"]
    result = dict(
        passed=True, experiment_id="EXP-PACKED-COMPILER-G0-001",
        baseline="05cef55a6859ba5ec9ad4d52e0e2523227a7c7ca",
        cpu_only=True, builds=0, gpu_runs=0, installed_mutations=0,
        serial_backend_sha256=digest(args.dll), prefill_backend_sha256=digest(args.prefill_dll),
        parser_lf_sha256=hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
        cuda_bd_lf_sha256=hashlib.sha256((repo / "c/cuda_bd.cuh").read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
        tools=json.loads((args.input / "tool-manifest.json").read_text()),
        private_inputs_sha256={name: digest(args.input / name) for name in private_files},
        functions=results,
        q6_source_address_oracle=q6_address_audit(),
        decisions=dict(q6_rolling_loads="REJECT_ALREADY_OPTIMIZED_IN_SASS",
                       source_wv32_liveness="NOT_A_PHYSICAL_REGISTER_BUDGET",
                       nr4_conversion_reuse="NEW_COMPILE_ONLY_DISCRIMINATOR_NOT_IMPLEMENTED"),
        limitations=["No dynamic instruction-count or throughput prediction from static counts",
                     "PTX is not allocated SASS; nvdisasm liveness is a static analysis",
                     "Matching NR4 encoding permits static resource evidence reuse, not full-DLL equivalence",
                     "Q6 stream recognizer is scoped to manually mapped sm_120 payload addresses, not generic CFG proof",
                     "NR4 static conversion counts assume four live rows; dispatch and tails can execute fewer"])
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("PASS: 4 functions, 2 identical SASS copies each; matched profile identities/resources")
    print("REJECT Q6 rolling loads: 9 unique aligned words/unaligned stream already implemented")
    print("NEW G0: NR4 repeats 32 code conversions across 4 rows (128 payload conversions)")


if __name__ == "__main__":
    main()
