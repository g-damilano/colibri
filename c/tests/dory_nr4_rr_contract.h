#pragma once
#include <cstddef>
#include <cstring>

// Separate closed reference-only ABI. The old paired-worker contract is unchanged.
static inline int nr4_rr_warmup(const char *id) {
    if (!id) return 0;
    if (!std::strcmp(id,"RR-1") || !std::strcmp(id,"RR-4")) return 64;
    if (!std::strcmp(id,"RR-2") || !std::strcmp(id,"RR-3")) return 4096;
    return 0;
}
static inline bool nr4_rr_entry(int argc, char **argv) {
    return argc == 10 && !std::strcmp(argv[1],"--nr4-reference-noise-v1") &&
        !std::strcmp(argv[2],"e3bed67bbc9d6ec037abb5378f81681a") && nr4_rr_warmup(argv[3]) != 0;
}
static inline bool nr4_rr_schedule(const unsigned char *data, size_t count) {
    if (!data || count != 12) return false;
    for (int start = 0; start < 12; start += 6) {
        int ones = 0;
        for (int j = start; j < start+6; j++) {
            if (data[j] != '0' && data[j] != '1') return false;
            ones += data[j] == '1';
        }
        if (ones != 3) return false;
    }
    return true;
}
static inline size_t nr4_rr_copies(size_t l2) {
    const size_t weight_bytes = 15052800, other_bytes = 28672+20480;
    const size_t limit = 256u*1024u*1024u;
    if (!l2 || l2 > limit) return 0;
    size_t n = (2*l2+weight_bytes-1)/weight_bytes+1;
    if (n > 32 || n*weight_bytes > limit-other_bytes) return 0;
    return n;
}
