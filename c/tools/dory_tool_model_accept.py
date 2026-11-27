#!/usr/bin/env python3
"""Separate model-level tool qualification, without enabling the API tool adapter.

Only two local, deterministic test functions can execute. The official imported
template is the oracle here; this does not establish API tool-call support.
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

from jinja2 import Environment, StrictUndefined

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import openai_server as gateway

TOOLS = [
    {"type": "function", "function": {"name": "get_inventory",
     "description": "Return the current inventory count for an item.",
     "parameters": {"type": "object", "properties": {"item": {"type": "string"}},
                    "required": ["item"]}}},
    {"type": "function", "function": {"name": "multiply",
     "description": "Multiply two integers.",
     "parameters": {"type": "object", "properties": {"a": {"type": "integer"},
                    "b": {"type": "integer"}}, "required": ["a", "b"]}}},
]


def execute_stub(name, arguments, executed):
    """The only executable operations in these acceptance tests."""
    if name == "get_inventory":
        assert not executed and arguments == {"item": "widget"}
        result = {"count": 7}
    elif name == "multiply":
        assert executed == ["get_inventory"]
        assert set(arguments) == {"a", "b"}
        assert all(type(v) is int for v in arguments.values())
        assert sorted(arguments.values()) == [6, 7]
        result = {"result": arguments["a"] * arguments["b"]}
    else:
        raise AssertionError("undeclared function")
    executed.append(name)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--engine", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    config = json.loads((args.model / "tokenizer_config.json").read_text(encoding="utf-8"))
    template = Environment(trim_blocks=True, lstrip_blocks=True,
                           undefined=StrictUndefined).from_string(config["chat_template"])
    env = dict(os.environ, CTX="2048", GQ_EXACT="1", COLI_CUDA="1", DORY_LOOPS="4")
    gateway.ARCH = "dory"
    engine = gateway.Engine(args.engine.resolve(), args.model.resolve(), env=env, max_tokens=128)
    evidence = {"passed": False, "scope": "model-level only; API tools remain disabled",
                "loops": 4, "turns": [], "executed": [], "tools": TOOLS,
                "engine_sha256": hashlib.sha256(args.engine.read_bytes()).hexdigest(),
                "template_sha256": hashlib.sha256(config["chat_template"].encode()).hexdigest()}
    try:
        messages = [{"role": "user", "content":
                     "Use get_inventory to look up the inventory for widget. Then use multiply "
                     "to multiply that count by 6. Report the resulting number. Do not guess "
                     "inventory or arithmetic results; use both tools."}]
        for turn in range(4):
            prompt = template.render(messages=messages, tools=TOOLS, enable_thinking=False,
                                     add_generation_prompt=True)
            chunks = []
            stats = engine.generate(prompt, 128, 0.0, 1.0, chunks.append)
            raw = "".join(chunks)
            content, calls = gateway.parse_qwen_tool_calls(raw, TOOLS)
            evidence["turns"].append({"raw": raw, "content": content, "tool_calls": calls, "stats": stats})
            if not calls:
                assert evidence["executed"] == ["get_inventory", "multiply"]
                assert "42" in content
                break
            assert not stats["length_limited"], "tool output truncated"
            normalized = []
            results = []
            for call in calls:
                fn = call["function"]
                name, arguments = fn["name"], json.loads(fn["arguments"])
                result = execute_stub(name, arguments, evidence["executed"])
                normalized.append(dict(call, function={"name": name, "arguments": arguments}))
                results.append({"role": "tool", "content": json.dumps(result),
                                "tool_call_id": call["id"]})
            messages.append({"role": "assistant", "content": content, "tool_calls": normalized})
            messages.extend(results)
        else:
            raise AssertionError("autonomous task did not finish within four turns")
        chunks = []
        prompt = template.render(messages=[{"role": "user", "content":
                                 "Say exactly HELLO. Do not call any tools."}],
                                 tools=TOOLS, enable_thinking=False, add_generation_prompt=True)
        engine.generate(prompt, 32, 0.0, 1.0, chunks.append)
        content, calls = gateway.parse_qwen_tool_calls("".join(chunks), TOOLS)
        assert not calls and content.strip() == "HELLO"
        evidence.update(passed=True, no_tool_choice=content)
    except Exception as error:
        evidence["failure"] = str(error)
        raise
    finally:
        engine.close()
        args.out.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    print("Model-level tool choice, typed arguments and autonomous two-tool task: PASS")


if __name__ == "__main__":
    main()
