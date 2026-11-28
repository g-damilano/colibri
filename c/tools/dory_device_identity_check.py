"""Pure CPU join of authorized CUDA/DXGI observations and NVIDIA UUID/BDF rows."""

import re


def pci(value):
    match = re.fullmatch(r"([0-9a-fA-F]{4,8}):([0-9a-fA-F]{2}):([0-9a-fA-F]{2})\.([0-7])", value)
    if match is None:
        raise ValueError("invalid full PCI address")
    result = tuple(int(x, 16) for x in match.groups())
    if result[2] > 31:
        raise ValueError("invalid PCI slot")
    return result


def join(observation, nvidia_rows):
    by_uuid = {}
    for row in nvidia_rows:
        match = re.fullmatch(r"GPU-([0-9a-fA-F]{8})-([0-9a-fA-F]{4})-([0-9a-fA-F]{4})-"
                             r"([0-9a-fA-F]{4})-([0-9a-fA-F]{12})", row["uuid"])
        if match is None:
            raise ValueError("unsupported/nonphysical NVIDIA UUID")
        key = "".join(match.groups()).lower()
        if key in by_uuid:
            raise ValueError("ambiguous NVIDIA UUID")
        by_uuid[key] = row
    devices = observation["devices"]
    if not devices or len({d["cuda_ordinal"] for d in devices}) != len(devices):
        raise ValueError("empty/ambiguous CUDA ordinal inventory")
    result, seen = [], set()
    for device in devices:
        key = device["cuda_uuid_hex"].lower()
        if not re.fullmatch(r"[0-9a-f]{32}", key) or key in seen or key not in by_uuid:
            raise ValueError("CUDA UUID mismatch/ambiguity")
        seen.add(key)
        row = by_uuid[key]
        if pci(device["cuda_pci_bus_id"]) != pci(row["pci_bus_id"]):
            raise ValueError("PCI address mismatch")
        if (device["tcc"] is not False or device["dxgi_luid_match"] is not True or
                not re.fullmatch(r"[0-9a-fA-F]{16}", device["cuda_luid_hex"]) or
                type(device["cuda_device_node_mask"]) is not int or device["cuda_device_node_mask"] <= 0):
            raise ValueError("unsupported/unmatched CUDA-DXGI adapter identity")
        result.append(dict(cuda_ordinal=device["cuda_ordinal"], nvidia_uuid=row["uuid"],
                           cuda_pci_bus_id=device["cuda_pci_bus_id"], nvidia_pci_bus_id=row["pci_bus_id"],
                           luid_hex=device["cuda_luid_hex"], device_node_mask=device["cuda_device_node_mask"],
                           uuid_pci_match=True, dxgi_luid_match=True))
    return dict(passed=True, scope="observed process-local CUDA/NVIDIA UUID+PCI and DXGI adapter join only",
                devices=result, scheduler_engine_mapping_verified=False,
                exclusive_ownership_verified=False, interval_coverage_verified=False,
                performance_comparison_qualified=False)
