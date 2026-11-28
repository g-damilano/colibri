"""CPU-only installed ETW metadata audit. This tool cannot qualify admission."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET


GUID = "802ec45a-1e99-4b83-9920-87c98277ba9d"
TASKS = ("Adapter", "Device", "Context", "DmaPacket", "QueuePacket", "HwQueue",
         "SchedulingLog", "SchedulingLogContextStateChange")


def audit(publisher_bytes, script_bytes):
    if len(publisher_bytes) > 4 * 1024 * 1024 or len(script_bytes) > 1024 * 1024:
        raise ValueError("metadata input budget")
    root = ET.fromstring(publisher_bytes)
    local = lambda node: node.tag.split("}")[-1]
    if (local(root) != "provider" or root.get("name") != "Microsoft-Windows-DxgKrnl" or
            root.get("guid", "").strip("{}").lower() != GUID):
        raise ValueError("unexpected publisher identity")
    nodes = list(root.iter())
    tasks = {n.get("value"): n.get("name") for n in nodes if local(n) == "task"}
    events = [n for n in nodes if local(n) == "event"]
    selected = []
    keys = set()
    for node in events:
        key = (node.get("value"), node.get("version"))
        if key in keys:
            raise ValueError("duplicate event/version metadata")
        keys.add(key)
        if tasks.get(node.get("task")) in TASKS:
            selected.append(dict(task=tasks[node.get("task")], **{
                k: node.get(k) for k in ("value", "version", "opcode", "keywords")}))
    script = script_bytes.decode("utf-8-sig")
    # Inventory only. Never execute batch text or convert it into a trace command.
    fixed_starts = re.findall(r'(?im)^[^\r\n]*Xperf(?:\.exe)?\s+-start\s+(\w+)', script)
    unqualified_stop = bool(re.search(r'(?im)^["%~dp0.\w\\ ]*Xperf\.exe"?\s+-stop\s*$', script))
    scheduler = re.search(r"(?im)^SET SCHEDULER_LOG_STATE=(.*)$", script)
    return dict(
        passed=True, scope="CPU metadata/source feasibility inventory only; NOT event/coverage/device observation",
        publisher=dict(name=root.get("name"), guid=GUID, events=len(events),
                       selected_task_events=selected,
                       payload_templates_exposed=any(local(n) == "template" for n in nodes)),
        gpuview_script=dict(fixed_logger_names=sorted(set(fixed_starts)),
                            unqualified_stop_path=unqualified_stop,
                            scheduler_state_expression=scheduler[1].strip() if scheduler else None,
                            executable_wrapper_approved=False),
        input_sha256=dict(publisher=hashlib.sha256(publisher_bytes).hexdigest(),
                          gpuview_script=hashlib.sha256(script_bytes).hexdigest()),
        physical_interval_coverage_verified=False, device_mapping_verified=False,
        live_admission_qualified=False, gpu_execution="HOLD",
        trace_sessions_started=0, gpu_queries=0, gpu_runs=0,
        unresolved=["payload schema/version decoding", "existing-context rundown closure",
                    "cross-process all-engine scope", "loss/overrun detection",
                    "producer-through-cleanup watermark and clock correlation",
                    "CUDA UUID/LUID/node to NVML/DXGI mapping",
                    "OS/driver/HAGS/partition scope", "owner authorization and preservation"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publisher-xml", type=Path, required=True)
    parser.add_argument("--gpuview-script", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.publisher_xml.read_bytes(), args.gpuview_script.read_bytes())
    result["source_lf_sha256"] = hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(dict(events=result["publisher"]["events"],
                          selected=len(result["publisher"]["selected_task_events"]),
                          payload_templates_exposed=result["publisher"]["payload_templates_exposed"],
                          unqualified_stop_path=result["gpuview_script"]["unqualified_stop_path"],
                          gpu_execution=result["gpu_execution"], gpu_queries=0)))


if __name__ == "__main__":
    main()
