#!/usr/bin/env python3
"""Exercise the real Dory engine through Colibri's shared gateway protocol."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import openai_server as gateway
from family_registry import resolve_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--resident", action="store_true")
    parser.add_argument("--batch",type=int,default=1)
    parser.add_argument("--prefix-reuse", action="store_true")
    parser.add_argument("--cache", choices=("per_loop", "last_loop"), default="per_loop")
    parser.add_argument("--loops", type=int, choices=range(5), default=1,
                        help="0 uses the checkpoint's stored default")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.resident and not args.cuda:
        parser.error("--resident requires --cuda")
    if not 1<=args.batch<=128 or (args.batch>1 and not args.resident):
        parser.error("--batch requires 1..128 and resident CUDA for values >1")
    gateway.ARCH = "dory"
    family = resolve_model(args.model).descriptor
    assert family.id == "dory" and family.engine_artifact == "dory"
    env = dict(os.environ, CTX="128", DORY_LOOPS="1", GQ_EXACT="1",
               COLI_CUDA="1" if args.cuda else "0", DORY_CUDA_RESIDENT="1" if args.resident else "0",
                DORY_PREFILL_BATCH=str(args.batch), DORY_KV_CACHE=args.cache,
                DORY_PREFIX_REUSE="1" if args.prefix_reuse else "0")
    if args.loops:
        env["DORY_LOOPS"] = str(args.loops)
    else:
        env.pop("DORY_LOOPS", None)
    engine = gateway.Engine(args.engine.resolve(), args.model.resolve(), env=env, max_tokens=8)
    cases = []
    try:
        prompt = gateway.render_chat_dory([{"role": "user", "content": "Say hello."}])
        for name, text, limit, cancel_after in [
            ("first", prompt, 4, None), ("different_prompt", "The capital of France is", 4, None),
            ("replay", prompt, 4, None), ("cancel", prompt, 64, 1),
            ("after_cancel", prompt, 4, None),
        ]:
            chunks = []
            try:
                stats = engine.generate(text, limit, 0.0, 1.0, chunks.append,
                                        cancelled=lambda: cancel_after is not None and len(chunks) >= cancel_after)
                assert cancel_after is None, "cancel was not observed"
            except gateway.ClientCancelled:
                assert cancel_after is not None
                stats = {"cancelled": True}
            cases.append({"name": name, "text": "".join(chunks), "chunks": len(chunks), "stats": stats})
        assert cases[0]["text"] == cases[2]["text"] == cases[4]["text"]
        assert cases[0]["chunks"] > 0
        assert cases[3]["stats"]["cancelled"] and cases[3]["chunks"] < 64
        chunks = []
        stop_stats = engine.generate(prompt, 64, 0.0, 1.0, chunks.append,
                                     stopped=lambda: len(chunks) >= 1)
        assert stop_stats["completion_tokens"] < 64
        cases.append({"name": "stop", "text": "".join(chunks), "stats": stop_stats})
        chunks = []
        eos_prompt = gateway.render_chat_dory([{"role": "user", "content": "Say exactly OK and nothing else."}])
        eos_stats = engine.generate(eos_prompt, 64, 0.0, 1.0, chunks.append)
        assert not eos_stats["length_limited"], "EOS termination not observed"
        cases.append({"name": "eos", "text": "".join(chunks), "stats": eos_stats})
        assert engine.alive
    finally:
        engine.close()
    record = {"passed": True, "family": family.id, "cuda": args.cuda,
              "resident": args.resident,
              "prefix_reuse_requested": args.prefix_reuse, "cache": args.cache,
              "prefill_batch_capacity":args.batch,
              "requested_exact_float_rows":os.environ.get("COLI_CUDA_BD_FLOAT_NR","4"),
              "requested_exact_float_input":os.environ.get("COLI_CUDA_BD_FLOAT_X","shared"),
              "loops_override": args.loops or None,
              "engine_sha256": hashlib.sha256(args.engine.read_bytes()).hexdigest(), "cases": cases}
    args.out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
