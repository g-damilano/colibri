#!/usr/bin/env python3
"""Verify native Python rendering against the actual GGUF Jinja template."""
import argparse
import hashlib
import itertools
import json
import sys
from pathlib import Path

from jinja2 import Environment, StrictUndefined
from gguf_reader import GGUFReader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from openai_server import render_chat_dory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with GGUFReader(str(args.model)) as r:
        source = r.metadata["tokenizer.chat_template"]
    template = Environment(trim_blocks=True, lstrip_blocks=True,
                           undefined=StrictUndefined).from_string(source)
    histories = [
        [{"role": "user", "content": "Hello!"}],
        [{"role": "system", "content": "Be concise."}, {"role": "user", "content": "こんにちは"}],
        [{"role": "user", "content": "First"}, {"role": "assistant", "content": " Answer ",
          "reasoning_content": " Old reasoning "}, {"role": "user", "content": "Next"}],
        [{"role": "user", "content": "First"}, {"role": "assistant", "content": "<think>why</think>done"}],
        [{"role": "system", "content": ""}, {"role": "user", "content": "Hi"},
         {"role": "assistant", "content": None}],
    ]
    count = 0
    for messages, thinking, medium, add in itertools.product(histories, (False, True), (False, True), (False, True)):
        expected = template.render(messages=messages, enable_thinking=thinking,
                                   medium_effort=medium, add_generation_prompt=add)
        actual = render_chat_dory(messages, thinking, "medium" if medium else None,
                                  add_generation_prompt=add)
        if actual != expected:
            raise AssertionError((messages, thinking, medium, add, repr(actual), repr(expected)))
        count += 1
    record = {"passed": True, "cases": count,
              "scope": "text-only; tools explicitly rejected",
              "gguf_template_sha256": hashlib.sha256(source.encode()).hexdigest()}
    args.out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"GGUF template parity: {count} cases PASS")


if __name__ == "__main__":
    main()
