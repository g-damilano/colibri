#!/usr/bin/env python3
"""Compare imported tokenizer + native tok.h with NVIDIA's GGUF vocabulary."""
import argparse
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

from gguf_reader import GGUFReader
from gguf_import import tokenizer_files

CASES = [
    "", "Hello, world!", "I'm WE'RE can't shouldn't", "0123456789 1234567 2026",
    "Caffè déjà vu Straße Ελληνικά 中文 日本語 한국어", "🙂 🚀 e\u0301\t\r\n  ",
    "JSON: {\"key\": [1, 2.5, true]}\n", "foo/bar:// !?/\n\n",
    "<|im_start|>system\n<|im_end|>\n<|im_start|>assistant\n<think></think>",
    "<tool_call>\n<function=add>\n<parameter=x>\n2\n</parameter>\n</function>",
    "UPPER lower CamelCase ABCdef XYZ's\n123٤٥٦७८९", " \n\t trailing   ",
]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--native", type=Path, required=True)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    with tempfile.TemporaryDirectory(prefix="dory-tok-") as tmp:
        root = Path(tmp)
        with GGUFReader(str(args.model)) as reader:
            tok, _, _ = tokenizer_files(reader.metadata)
        tokenizer = root / "tokenizer.json"
        tokenizer.write_text(json.dumps(tok, ensure_ascii=False), encoding="utf-8")
        files = []
        for i, text in enumerate(CASES):
            file = root / f"{i}.txt"
            file.write_bytes(text.encode("utf-8"))
            files.append(str(file))
        outputs = []
        for binary, model in ((args.native, tokenizer), (args.reference, args.model)):
            result = subprocess.run([str(binary.resolve()), str(model.resolve()), *files],
                                    capture_output=True, timeout=60, check=True)
            outputs.append(result.stdout.decode().splitlines())
        if len(outputs[0]) != len(CASES) or outputs[0] != outputs[1]:
            raise AssertionError([(i, a, b) for i, (a, b) in
                                  enumerate(zip(*outputs)) if a != b])
        record = {"passed": True, "cases": len(CASES),
                  "add_special": False, "parse_special": True,
                  "tokenizer_sha256": hashlib.sha256(tokenizer.read_bytes()).hexdigest(),
                  "native_sha256": hashlib.sha256(args.native.read_bytes()).hexdigest(),
                  "reference_sha256": hashlib.sha256(args.reference.read_bytes()).hexdigest(),
                  "results": [{"text": text, "ids": [int(x) for x in ids.split()]}
                              for text, ids in zip(CASES, outputs[0])]}
        args.out.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n",
                            encoding="utf-8")
        print(f"Tokenizer exact parity: {len(CASES)} cases PASS")


if __name__ == "__main__":
    main()
