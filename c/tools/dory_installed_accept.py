#!/usr/bin/env python3
"""Exercise the existing desktop/API and real model switches, without another server."""
import argparse
import json
from pathlib import Path
import time
import urllib.request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api", required=True)
    parser.add_argument("--ui", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    record = {"passed": False, "checks": []}

    def request(base, path, body=None):
        headers = {"Content-Type": "application/json", "X-Colibri-UI": "1"}
        req = urllib.request.Request(base + path, None if body is None else json.dumps(body).encode(), headers)
        return urllib.request.urlopen(req, timeout=600)

    def get(base, path):
        with request(base, path) as response:
            return json.load(response)

    def check(name, **details):
        record["checks"].append({"check": name, **details})
        args.out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        print(name, details, flush=True)

    def chat():
        model = get(args.api, "/v1/models")["data"][0]["id"]
        body = {"model": model, "messages": [{"role": "user", "content": "Say hello."}],
                "temperature": 0, "max_tokens": 4, "enable_thinking": False}
        with request(args.api, "/v1/chat/completions", body) as response:
            result = json.load(response)
        text = result["choices"][0]["message"]["content"]
        assert text, result
        return model, body, text

    def switch(path, tier):
        before = get(args.ui, "/models/catalog")
        with request(args.ui, "/models/use", {"path": path, "tier": tier}) as response:
            job = json.load(response)
        deadline = time.monotonic() + 600
        while True:
            jobs = get(args.ui, "/models/jobs")["jobs"]
            current = next(j for j in jobs if j["id"] == job["id"])
            if current["state"] in ("done", "error", "failed", "cancelled"):
                if current["state"] != "done":
                    raise RuntimeError(current)
                break
            if time.monotonic() > deadline:
                raise TimeoutError(current)
            time.sleep(1)
        after = get(args.ui, "/models/catalog")
        assert Path(after["in_use"]) == Path(path), after["in_use"]
        assert after["in_use_tier"] == tier
        check("desktop_switch", target=Path(path).name, tier=tier,
              previous=Path(before["in_use"]).name if before["in_use"] else None)

    try:
        catalog = get(args.ui, "/models/catalog")
        profiles = sorted([r for r in catalog["installed"] if r.get("family") == "dory"],
                          key=lambda r: r["path"])
        assert len(profiles) == 4 and catalog["can_switch"]
        check("desktop_discovery", profiles=4, windows_switch_enabled=True)
        if get(args.api, "/v1/models")["data"][0]["id"] != "dory-4b-q5_k_m-loops1":
            switch(profiles[0]["path"], "gpu")
        model, body, text = chat()
        check("cuda_inference", model=model, text=text)
        with request(args.api, "/v1/chat/completions", dict(body, stream=True)) as response:
            lines = response.read().decode().splitlines()
        chunks = [json.loads(line[6:]) for line in lines if line.startswith("data: ") and line != "data: [DONE]"]
        streamed = "".join(chunk["choices"][0].get("delta", {}).get("content") or ""
                           for chunk in chunks if chunk.get("choices"))
        assert streamed == text and "data: [DONE]" in lines
        check("streaming", matches_nonstream=True)
        cancelled_before = get(args.api, "/health")["scheduler"]["cancelled"]
        with request(args.api, "/v1/chat/completions", dict(body, stream=True, max_tokens=512,
                     messages=[{"role": "user", "content": "Count from 1 to 100, one number per line."}])) as response:
            while True:
                line = response.readline()
                if not line:
                    raise RuntimeError("stream ended before cancellation")
                if line.startswith(b"data: ") and b'"content"' in line and b'"content": ""' not in line:
                    break
        deadline = time.monotonic() + 120
        while True:
            scheduler = get(args.api, "/health")["scheduler"]
            if not scheduler["active"] and not scheduler["queued"]:
                break
            if time.monotonic() > deadline:
                raise TimeoutError("cancelled turn did not drain")
            time.sleep(.5)
        assert scheduler["cancelled"] > cancelled_before, scheduler
        chat()
        check("cancellation_and_recovery", cancellation_recorded=True)
        switch(profiles[0]["path"], "ram")
        model, _, text = chat()
        check("cpu_reload_inference", model=model, text=text)
        qwen = next(r for r in catalog["installed"] if "qwen35-9b" in r["path"])
        switch(qwen["path"], "gpu")
        model, _, text = chat()
        check("existing_qwen_inference", model=model, nonempty=bool(text))
        switch(profiles[3]["path"], "gpu")
        model, _, text = chat()
        check("four_loop_reload_inference", model=model, text=text)
        switch(profiles[0]["path"], "gpu")
        chat()
        check("cuda_final_reload", model=get(args.api, "/v1/models")["data"][0]["id"])
        record["passed"] = True
    except Exception as error:
        record["failure"] = str(error)
        raise
    finally:
        args.out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
