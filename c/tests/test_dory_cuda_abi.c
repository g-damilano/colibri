/* CPU-only capability gate: an older/smaller DLL table must not call Dory ops.
 * No CUDA compiler, runtime library or device is needed. */
#include <assert.h>
#include <stdio.h>
#include "../cuda_chain.h"

static ColiCudaChainOps table;
static int calls;
static int norm_stub(CcBuf *x, CcBuf *y, const CcDoryNorm *p) {
    (void)x; (void)y; (void)p; calls++; return 42;
}
static int residual_stub(CcBuf *r, CcBuf *b, CcBuf *a, CcBuf *y, const CcDoryResidual *p) {
    (void)r; (void)b; (void)a; (void)y; (void)p; calls++; return 84;
}
const ColiCudaChainOps *coli_cuda_chain_ops(void) { return &table; }

int main(void) {
    table.size = offsetof(ColiCudaChainOps, dory_norm);
    table.dory_norm = norm_stub;
    table.dory_residual = residual_stub;
    assert(!cc_dory_ready());
    assert(!cc_dory_resident_ready());
    assert(!cc_dory_timing_ready());
    assert(!cc_dory_norm(NULL, NULL, NULL));
    assert(!cc_dory_residual(NULL, NULL, NULL, NULL, NULL));
    assert(calls == 0);
    table.size = sizeof table;
    table.dory_residual = NULL;
    assert(!cc_dory_ready());
    assert(!cc_dory_norm(NULL, NULL, NULL));
    assert(calls == 0);
    table.dory_residual = residual_stub;
    assert(cc_dory_ready());
    assert(!cc_dory_resident_ready()); /* old Dory norm/residual DLL is not a resident engine */
    assert(cc_dory_norm(NULL, NULL, NULL) == 42);
    assert(cc_dory_residual(NULL, NULL, NULL, NULL, NULL) == 84);
    assert(calls == 2);
    puts("PASS Dory optional ABI: legacy/partial tables refused; complete table dispatches (CPU only)");
    return 0;
}
