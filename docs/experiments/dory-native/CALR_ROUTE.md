# CALR_ROUTE / RVR-CALR: provisional operational route

Primary procedure: [DORY_OPTIMISATION.pdl.json](DORY_OPTIMISATION.pdl.json).
Its operational label is **ADAPTIVE_TRANSFER_DOE**: recover, model, adaptive
G0–G5, transfer deferred, close bounded. This CALR route and prior streak
requirements are supplemental; applicability is not fully defined. They do
not block independent engine work or require new metaprocess artifacts.
This is repository-local structured JSON, **not an invented external standard**.
Local CALR/STE100/PDL searches returned none; no canonical grammar or AST metric
was supplied. Canonical binding is UNKNOWN/HOLD. AST-STE100 target is 0.8;
actual is null. No compliance is claimed. Independent engine work can continue.

Frozen scope `S-DORY-20261128-01`, baseline `B-DORY-1AF`, source
`1af3c5d520790325569f32a3d5819bd95fb7194b`, epoch
`material-goal-20261128-01`. Installed incumbent remains untouched.

## Route gates

For each option evaluate relevance (R), sufficiency (S), necessity (N),
lifecycle economy (L), compatibility (C), and verifiability (V).
SELECT means operational reuse, not canonical conformance.

| Option | R | S | N | L | C | V | Disposition and rationale |
|---|---|---|---|---|---|---|---|
| O0 primary structured PDL | Procedure directly relevant | Sufficient provisionally, external binding unknown | One primary procedure needed | Low-cost JSON reuse | Preserves existing gate sequence | JSON readable; external AST unmeasured | SELECT provisionally; canonical claim HOLD |
| O1 existing decision table / ledger | Actual admission decisions | Existing progressive/Pareto rules suffice | Reuse required, new notation unnecessary | Avoid duplication | Existing G0..G5 | Source-linked decisions reviewable | REUSE `OPTIMIZATION_LEDGER.md` |
| O2 DMN | Could encode decisions | No executor exists | Not necessary now | Conversion exceeds demonstrated benefit | No integration established | No executable oracle supplied | NOT NEEDED; reconsider only for a real executor |
| O3 BPMN | Human workflow is relevant | Primary steps already cover flow | Separate diagram unnecessary | Low incremental value | No runtime integration needed | Human review only | NOT NEEDED; no arbitrary extra view |
| O4 statechart | State transitions relevant | Embedded states suffice | Separate artifact unnecessary | Reuse avoids drift | Same primary procedure | Explicit transitions reviewable | REUSE embedded states |
| O5 formal verification | Could strengthen safety proof | No formal engine spec/proof | Not justified as a current claim | Cost unbounded without spec | Binding unknown | Python tests are not formal proof | HOLD; do not relabel tests as verification |
| O6 landscape | Actual mechanism reuse relevant | Existing source/decision evidence plus owned landscape | Needed to avoid rediscovery | Reuse reduces engineering waste | Preserve provenance and strict arithmetic | Trace to actual source and evidence | SELECT for actual reuse; `LANDSCAPE.md`/`TRANSFER_REGISTRY.md` remain other-agent owned |

Revise a route only for a real unmet need. Record all six gates and rationale;
do not add representations merely to fill a list.

## Bounded RVR checks

`c/tools/dory_assurance.py` accepts a trusted frozen spec and an untrusted
receipt. Freeze scope/baseline/source/epoch, the ordered complete applicable
scope, valid same-identity oracles, evidence path/hash pairs, coverage and
explicit predicates before evaluation. Evidence paths must be strict project
relative paths and must not traverse symlinks/junctions or escape the project.
Hashes establish content identity, not truth, authenticity or provenance.

Each evidence definition names an oracle, covered scope items, SHA-256 and
nonempty predicates with string-key JSON `path`, exact `type`, `op` (`eq`,
`lte`, `gte`) and `value`. These are bounded result checks, not a substitute
for a full numerical oracle. An `accept` receipt with a hash-matched result
`performance_decision: reject` fails, even if `passed: true` (grouped G2 case).
Missing/stale evidence or oracle yields UNKNOWN/HOLD; a valid hash-matched
predicate failure or contradiction yields FAIL. FAIL is not hidden by other
unknown coverage. There is no blanket engine PASS from this validator.

Call `validate_receipt` then pass its returned result to `record_round`;
never pass receipt-authored validation flags. The caller owns trusted spec,
state persistence, oracle provenance and independent-work adjudication.
This is a small library, not an engine execution or signed-receipt service.

Positive, negative, boundary, stale, contradictory, missing and duplicate
controls are synthetic tests. No test case earns a workflow round.

## Consecutive accounting and closure

Maintain **separate** discovery (10), validation (10) and representation (5)
streaks. Every credited receipt needs distinct ID and content fingerprint,
full frozen scope, valid oracles, explicit clean/no-improvement/no-defect
outcome and a distinct work identity. Discovery also requires no new evidence;
new evidence is material to the closure review, not a clean round. All
streaks start at zero. Five representation rounds do not replace validation.

Renaming a receipt cannot earn credit. Ineligible/duplicate rounds reset their
kind's streak; material spec/goal changes reset all streaks without forgetting
seen history. Distinct fingerprints alone cannot establish authentic,
independent work. Do not manufacture rounds through repeated reads.

E0..E5 alias existing G0..G5, not six new proofs. Preserve valid historical
observations and reuse proof only for demonstrably unchanged identities.
The new material goal resets closure claims, not measured historical facts.
All thresholds are necessary but insufficient: external canonical/AST binding,
R1..R9 and full-engine scope/oracle coverage still gate closure.
[ASSURANCE_STATUS.json](ASSURANCE_STATUS.json) therefore remains HOLD,
with no all-gate PASS/FAIL claim and zero credited rounds.
