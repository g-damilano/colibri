#!/usr/bin/env python3
"""Read-only Windows CUPTI counter-access probe; never changes driver policy.

ABI: official CUPTI 13.2.23 cupti_pmsampling.h / cupti_profiler_target.h.
Queries availability only: no replay, sampling session or counter collection.
"""
import argparse
import ctypes as c
import hashlib
import json
import os
from pathlib import Path
import sys

class Initialize(c.Structure):
    _fields_ = [("structSize", c.c_size_t), ("pPriv", c.c_void_p)]

class CounterAvailability(c.Structure):
    _fields_ = [("structSize", c.c_size_t), ("pPriv", c.c_void_p),
                ("deviceIndex", c.c_size_t), ("counterAvailabilityImageSize", c.c_size_t),
                ("pCounterAvailabilityImage", c.c_void_p)]

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cudart", type=Path, required=True)
    p.add_argument("--cupti", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if sys.platform != "win32" or c.sizeof(c.c_void_p) != 8:
        p.error("this pinned SDK ABI probe requires Windows x64")
    # Process-scoped DLL search only, not PATH or registry modifications.
    with os.add_dll_directory(str(args.cupti.resolve().parent)):
        runtime = c.WinDLL(str(args.cudart.resolve()))
        cupti = c.WinDLL(str(args.cupti.resolve()))
        runtime.cudaSetDevice.argtypes = [c.c_int]
        runtime.cudaSetDevice.restype = c.c_int
        runtime.cudaFree.argtypes = [c.c_void_p]
        runtime.cudaFree.restype = c.c_int
        cupti.cuptiGetResultString.argtypes = [c.c_int, c.POINTER(c.c_char_p)]
        cupti.cuptiGetResultString.restype = c.c_int
        cupti.cuptiProfilerInitialize.argtypes = [c.POINTER(Initialize)]
        cupti.cuptiProfilerInitialize.restype = c.c_int
        cupti.cuptiPmSamplingGetCounterAvailability.argtypes = [c.POINTER(CounterAvailability)]
        cupti.cuptiPmSamplingGetCounterAvailability.restype = c.c_int
        def name(code):
            text = c.c_char_p()
            result = cupti.cuptiGetResultString(code, c.byref(text))
            return text.value.decode() if not result and text.value else f"result_{code}"
        result = {"passed": False, "read_only": True, "driver_policy_changed": False,
                  "sdk_abi": "CUPTI 13.2.23 Windows x64", "device_index": 0, "calls": []}
        device = runtime.cudaSetDevice(0)
        context = runtime.cudaFree(None) if not device else device
        result["cuda_runtime"] = {"set_device": device, "initialize_context": context}
        if not context:
            init = Initialize(c.sizeof(Initialize), None)
            code = cupti.cuptiProfilerInitialize(c.byref(init))
            result["calls"].append({"api": "cuptiProfilerInitialize", "code": code, "result": name(code)})
            if not code:
                query = CounterAvailability(c.sizeof(CounterAvailability), None, 0, 0, None)
                code = cupti.cuptiPmSamplingGetCounterAvailability(c.byref(query))
                result["calls"].append({"api": "cuptiPmSamplingGetCounterAvailability(size)",
                                        "code": code, "result": name(code)})
                if not code and query.counterAvailabilityImageSize:
                    buffer = c.create_string_buffer(query.counterAvailabilityImageSize)
                    query.pCounterAvailabilityImage = c.cast(buffer, c.c_void_p)
                    code = cupti.cuptiPmSamplingGetCounterAvailability(c.byref(query))
                    result["calls"].append({"api": "cuptiPmSamplingGetCounterAvailability(image)",
                                            "code": code, "result": name(code)})
                    result["passed"] = code == 0
                    if result["passed"]:
                        result["counter_availability_bytes"] = query.counterAvailabilityImageSize
                        result["counter_availability_sha256"] = hashlib.sha256(buffer.raw[:query.counterAvailabilityImageSize]).hexdigest()
        result["counter_permission_denied"] = any("INSUFFICIENT_PRIVILEGES" in x["result"] for x in result["calls"])
        if result["counter_permission_denied"]:
            result["blocker"] = "NVIDIA driver denies hardware performance-counter access; a user/admin policy decision is required. No bypass or elevation attempted."
        result["cupti_dll_sha256"] = hashlib.sha256(args.cupti.read_bytes()).hexdigest()
        args.out.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
        print(json.dumps(result, indent=2))
        return 0 if result["passed"] else 1

if __name__ == "__main__":
    raise SystemExit(main())
