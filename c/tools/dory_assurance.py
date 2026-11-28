"""Bounded receipt checks, not a full engine oracle or evidence authenticity proof."""
import hashlib
import json
import math
from pathlib import Path, PureWindowsPath


KINDS = {"discovery": 10, "validation": 10, "representation": 5}
IDENTITY = ("scope_id", "baseline_id", "source_id", "epoch")


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def evidence_path(root, name):
    """Accept only strict project-relative paths, with no link/reparse traversal."""
    if not isinstance(name, str) or not name or "\\" in name or ":" in name:
        raise ValueError("not a strict relative path")
    parts = name.split("/")
    if any(p in ("", ".", "..") for p in parts) or PureWindowsPath(name).is_absolute():
        raise ValueError("not a strict relative path")
    root = Path(root).resolve()
    candidate = root.joinpath(*parts)
    current = root
    for part in parts:
        current = current / part
        if current.is_symlink() or (hasattr(current, "is_junction") and current.is_junction()):
            raise ValueError("link/reparse evidence path")
    if not candidate.resolve().is_relative_to(root) or not candidate.is_file():
        raise ValueError("missing or escaped evidence")
    return candidate


def predicate(result, rule):
    value = result
    for key in rule["path"]:
        if not isinstance(key, str) or not isinstance(value, dict) or key not in value:
            raise ValueError("missing predicate path")
        value = value[key]
    types = {"bool": bool, "int": int, "float": float, "str": str,
             "list": list, "dict": dict, "null": type(None)}
    if rule["type"] not in types or type(value) is not types[rule["type"]]:
        raise ValueError("predicate type mismatch")
    expected = rule["value"]
    if type(value) in (int, float) and not math.isfinite(value):
        raise ValueError("nonfinite value")
    if rule["op"] == "eq":
        return type(value) is type(expected) and value == expected
    if rule["op"] in ("lte", "gte"):
        if (type(value) not in (int, float) or type(expected) not in (int, float)
                or not math.isfinite(expected)):
            raise ValueError("invalid numeric predicate")
        return value <= expected if rule["op"] == "lte" else value >= expected
    raise ValueError("unknown predicate operator")


def validate_receipt(root, spec, receipt):
    """Spec is a trusted, frozen input, never taken from a receipt.

    UNKNOWN covers absent/stale/unknown oracles and malformed evidence. FAIL
    requires hash-matched evidence evaluated with a valid frozen oracle.
    """
    unknown, failures = [], []
    for key in IDENTITY:
        if not spec.get(key) or receipt.get(key) != spec[key]:
            unknown.append("stale/missing " + key)
    scope = spec.get("applicable_scope")
    if (not isinstance(scope, list) or not scope or len(set(scope)) != len(scope)
            or receipt.get("applicable_scope") != scope):
        unknown.append("incomplete applicable scope")
    definitions = spec.get("evidence", {})
    supplied = receipt.get("evidence")
    if not definitions or not isinstance(supplied, dict) or set(supplied) != set(definitions):
        unknown.append("incomplete evidence set")
    covered = set()
    for name, definition in definitions.items():
        try:
            oracle = spec.get("oracles", {}).get(definition["oracle_id"], {})
            if oracle.get("status") != "VALID" or any(
                    oracle.get(k) != spec.get(k) for k in IDENTITY):
                unknown.append(name + ": missing/stale/unknown oracle")
                continue
            if not isinstance(supplied, dict) or supplied.get(name) != definition["sha256"]:
                unknown.append(name + ": receipt hash mismatch")
                continue
            raw = evidence_path(root, name).read_bytes()
            if hashlib.sha256(raw).hexdigest() != definition["sha256"]:
                unknown.append(name + ": content hash mismatch")
                continue
            result = json.loads(raw)
            if not isinstance(result, dict):
                raise ValueError("result must be an object")
            if any(result.get(k) != spec.get(k) for k in IDENTITY):
                unknown.append(name + ": stale result")
                continue
            rules = definition["predicates"]
            if not rules or not definition.get("covers"):
                unknown.append(name + ": empty predicates/coverage")
                continue
            checks = [predicate(result, rule) for rule in rules]
            covered.update(definition["covers"])
            if not all(checks):
                failures.append(name + ": frozen predicate failed")
            # A top-level success flag never overrides a grouped G2 rejection.
            if receipt.get("decision") == "accept" and result.get("performance_decision") == "reject":
                failures.append(name + ": contradictory G2 acceptance")
        except (KeyError, TypeError, ValueError, OSError) as exc:
            unknown.append(name + ": " + str(exc))
    if not isinstance(scope, list) or covered != set(scope):
        unknown.append("unmapped full-scope coverage")
    status = "FAIL" if failures else "UNKNOWN" if unknown else "PASS"
    return {"status": status, "hold": status != "PASS",
            "failures": failures, "unknown": unknown,
            "boundary": "receipt integrity and explicit predicates only"}


def new_state(spec):
    return {"binding": fingerprint(spec), "streaks": dict.fromkeys(KINDS, 0),
            "seen_ids": [], "seen_fingerprints": [], "closure": False}


def record_round(state, spec, receipt, validation):
    """Return a new state; seen history survives all resets.

    Fingerprints omit round_id: renaming a receipt cannot earn duplicate credit.
    Caller must obtain validation from validate_receipt, not from receipt claims.
    """
    state = json.loads(json.dumps(state))
    kind = receipt.get("kind")
    payload = {k: v for k, v in receipt.items() if k != "round_id"}
    digest = fingerprint(payload)
    rid = receipt.get("round_id")
    duplicate = rid in state["seen_ids"] or digest in state["seen_fingerprints"]
    changed = state["binding"] != fingerprint(spec) or receipt.get("material_change") is True
    eligible = (
        not changed and not duplicate and isinstance(rid, str) and bool(rid)
        and kind in KINDS and validation.get("status") == "PASS"
        and validation.get("hold") is False
        and receipt.get("full_scope") is True
        and receipt.get("decision") == "accept"
        and receipt.get("clean") is True
        and receipt.get("improvement") is False
        and receipt.get("defect") is False
        and receipt.get("new_evidence") is False
        and isinstance(receipt.get("work_id"), str) and bool(receipt["work_id"])
    )
    if changed or kind not in KINDS:
        state["streaks"] = dict.fromkeys(KINDS, 0)
    elif eligible:
        state["streaks"][kind] += 1
    else:
        state["streaks"][kind] = 0
    if isinstance(rid, str) and rid not in state["seen_ids"]:
        state["seen_ids"].append(rid)
    if digest not in state["seen_fingerprints"]:
        state["seen_fingerprints"].append(digest)
    state["binding"] = fingerprint(spec)
    # Thresholds are necessary, not sufficient, for externally governed closure.
    state["thresholds_met"] = all(state["streaks"][k] >= n for k, n in KINDS.items())
    state["closure"] = False
    state["last"] = {"eligible": eligible, "duplicate": duplicate, "material_change": changed}
    return state
