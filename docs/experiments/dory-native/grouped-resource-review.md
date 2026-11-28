# Frozen grouped G1: static resource review

## Decision

**Do not add `const __grid_constant__` to this candidate now.** Actual DLL
resource metadata reports zero frame/minimum-stack bytes for both the grouped
kernel and original generic NR1. There is no measured descriptor-local-copy
problem to fix. Candidate sources/harnesses remain frozen and unchanged.

This is a read-only resource review, not a performance or bitwise qualification.
Parent reports the strict DLL build and CPU ABI mock passed. The GPU harness
has not been compiled/run by this workstream; parent owns that next gate.
No CUDA calls, GPU jobs, compiler jobs or timing experiments were run here.

## Artifact and method

Inspected parent DLL:
`C:\Users\giaco\AppData\Local\Temp\opencode\dory-group-projection-v1\coli_cuda.dll`

Verified SHA-256:
`e3aaf897ef3e2aef08c992e7f2c13b8cd5e59ada20bef9ac671d988deb3abb30`

The supplied `dory-cuda\cuda\bin\cuobjdump.exe` is **absent**. Recursive
search under the approved temporary tools root found neither `cuobjdump.exe`
nor `nvdisasm.exe`. Retained `backend-build.stderr` is empty, and stdout
contains compilation filenames, not a ptxas verbose resource report.
No tool download, installation, rebuild or substitute compilation was attempted.

Instead, a small read-only Python `struct` inspection decoded the DLL's
embedded ELF64 little-endian section/symbol tables and `.nv.info` attributes.
Relevant ELF begins at DLL file offset **18897048**, machine **190**, flags
**0x6007802**. Attribute decoding follows the public
[CuAssembler CuNVInfo mapping](https://github.com/cloudcores/CuAssembler/blob/master/CuAsm/CuNVInfo.py):
`0x2f04` register count, `0x1104` frame size, `0x1204` minimum stack,
`0x2304` maximum stack, `0x1903` parameter bytes.
Function indices were resolved through this ELF's symbol table, not guessed
from kernel-name strings in the DLL.

Both normal `.nv.info` and `.nv.merc.nv.info` records agree on register,
frame and minimum-stack values. A second read-only extraction asserted every
reported value, parameter size and section size against the private capture.
Maximum-stack attributes are absent for these functions, **not reported zero**.

## Results

| Static resource | Grouped `bd_gemv_f_group_k` | Original `bd_gemv_f_k<1>` |
|---|---:|---:|
| Register count | **40** | **64** |
| Frame size | **0 bytes** | **0 bytes** |
| Minimum stack | **0 bytes** | **0 bytes** |
| Function-local `.nv.local*` section | absent | absent |
| Static `.nv.shared` section | 1024 bytes | 1024 bytes |
| Kernel parameter bytes | 152 | 56 |
| `.text` section bytes | 40704 | 165632 |

Exact symbols and indices:

- Group: `_Z17bd_gemv_f_group_k12BdFloatGroup`, symbol index **992**.
- Original: `_Z11bd_gemv_f_kILi1EEvPfPKfPKjS4_iiiiii`, symbol index **586**.

The 152-byte by-value group parameter is **not** a 152-byte per-thread frame.
The zero frame/min-stack records do not support the proposed materialized
descriptor-array local-copy hypothesis in this built artifact. Lower registers
and smaller text are consistent with its restricted fixed-format code, but do
not isolate grouping or establish faster execution.

Dynamic input-staging shared memory is launch-supplied and unchanged by the
CTA-union design; the static shared-section row is **not total shared memory**.
Register count alone does not establish occupancy, its limiting resource, or
runtime benefit.

### Spill/SASS limitation

**No SASS disassembly or spill load/store instruction count was obtained.**
Explicit ptxas spill statistics and runtime local-memory counters are also
unavailable. Do not rewrite these unknown fields as "zero spill instructions."
What is established is zero static frame/minimum stack and no named local
section. With that evidence, an extra parameter qualifier is unwarranted.
If instruction-level confirmation is desired, parent can provide the missing
read-only disassembler and inspect the already-built DLL without recompiling.

Private capture:
`C:\Users\giaco\AppData\Local\Temp\opencode\dory-group-projection-v1\group-resource-review.private.json`

Capture SHA-256:
`29b9cb2ce9cd7bddacac7ad7d66f957c8650d3c021fa07c1be0b24709eefde79`

## Overlap with the positive serial packed decoder

Read-only inspection of current main `c/cuda_bd.cuh:1585-1694,1934-1992`
shows two changes beyond the generic baseline:

1. Format-specialized template dispatch for 113/114.
2. `bdf_decode_packed<FMT-100>` integer field extraction, retaining the float
   dot expressions. NR1 selection is enabled by
   `COLI_CUDA_BD_FLOAT_PACKED_DECODE=1`; `COLI_CUDA_BD_FLOAT_PACKED=1` selects
   the multirow helper when static-format dispatch is enabled.

The frozen grouped branch already performs **(1)** in each uniform member
CTA, but uses the original `bdf_decode`, not **(2)**. Therefore any future
group-on/off gain versus generic NR1 includes both reduced submissions and
format folding/resource changes. It cannot be added to the parent's positive
serial packed-helper gains as an independent effect.

Parent-supplied NR1 improvements (+26.5% short/+19.1% long and approximately
+39% held-out depth-2/cache cases) are not measurements from this review.
They strengthen the case for measuring grouping's **incremental** value over
an already-specialized decoder, rather than projecting additive gains.
The group DLL remains the independent baseline-6b build; setting packed-helper
selectors on it does not import the main branch's implementation.

## Next best discriminator, after the parent's current GPU family

1. **First run the existing grouped GPU bitwise/preflight/failure harness.**
   A strict build is not arithmetic qualification.
2. For a later, explicitly authorized attribution experiment, compare serial
   **fixed-format NR1 using original decoding** against this grouped
   fixed-format/original-decoding kernel, with identical input, packed weights,
   per-projection logical grids and dot tree. This matched-decoder comparison
   is the cleanest discriminator for the marginal value of grouping.
   The baseline already has a fixed-format wrapper template, but dispatching
   NR1 to it would require a separate future diagnostic change/build; none
   was made while frozen.
3. Retain serial generic NR1 and the separately qualified serial packed-helper
   arm as context. Grouped versus generic alone cannot distinguish the shared
   format-folding win. Grouped versus packed alone also changes two factors.
4. Only if the matched-decoder grouping margin is worthwhile should parent
   authorize a grouped-packed-body integration and qualify that combination
   independently. Do not combine branches mechanically or assume gains add.

Use the rebuilt candidate host, fixed rows=1, unchanged depth/cache/context,
same primed absolute positions, complete-vector parity and timing-disabled
alternating arms. No new timing or integration is authorized by this report.
All original candidate/harness hashes remain as recorded in the G1 report.

## Updated G4 context and narrow graph feasibility discriminator

Parent's completed combined-serial G4, **not remeasured here**, changes the
priority context: short-decode matrix time is 90.415 ms of approximately
120.565 ms summed kernel groups (**75.0%**); normalization 9.729 ms plus
residual 12.296 ms is **18.3%**. Kernel-active union is 120.567/169.195 ms
ROI (**71.3%**). The remaining 48.628 ms is **not automatically removable
host overhead**. Runtime launch-API union 93.866 ms overlaps device work and
must not be added to kernel time. Prefill matrix/attention shares are
76.3%/17.3%. These are the newer combined artifact's measurements, not the
older grouped-baseline DLL's performance. They do not establish graph benefit.

A cheap **source-only next gate**, not graph implementation, is a mutation/
lifetime manifest for one fixed-row decode-forward interior in
`dory_device_forward_rows`. The actual chain currently only issues to a
stream; begin/submit do not capture graphs. Enumerate:

- **Token and absolute position:** embedding token ID is by value; Q/K
  `CcRope.cs_off` advances by `pos*hd`. `CcDoryAttention.position`, derived
  `first`/`visible`, score-grid extent and short-path dynamic shared bytes
  are launch parameters, not automatically refreshed on replay. Cache writes
  use `position%cap`; ring wrap must not reset absolute RoPE.
- **Topology versus arguments:** `visible<=64` selects fused attention versus
  three kernels, with the existing shared-memory guard. Full-context layers
  continue growing when sliding layers saturate; score grids change at
  64-position boundaries. Initially assess two positions within the same
  regime, then explicitly inventory 64->65 and window/wrap transitions.
  Do not force an alternate attention path to manufacture stable topology.
- **Pointers and ownership:** weights/decoder tables are model-owned and
  scratch, scales, logits and per-virtual-layer KV buffers are request-state
  allocations. Verify no lazy module/table/scratch allocation in the warmed
  selected S1 dispatcher. Key any future executable to these exact owners,
  shapes, cache mode, selectors and row/headless/logit schedule; invalidate
  before state free, reserve/reallocation, model unload or device loss.
- **Capture boundary:** exclude host trace reads, timing-marker collection,
  `cc_read`/finish and CPU callbacks. Preserve the necessary final CPU-logit
  dependency outside replay. Do not reuse host stack argument arrays or
  assume recorded by-value scalars follow later host changes.

**Discriminator:** can that manifest identify a bounded set of scalar/grid
updates and stable pointers for successive positions, with no allocation,
synchronization or arithmetic/topology substitutions inside the selected
interior? If yes, parent can separately authorize measuring graph-node update
cost versus saved critical-path submission time. If the proposed approach
needs recapture or hundreds of per-node updates every token, quantify that
cost before implementation or promotion. A persistent device parameter block
is a different kernel-interface change, not a free fix. No graph code,
capture, new reference search, build or GPU experiment was performed.
