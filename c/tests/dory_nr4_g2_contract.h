#pragma once
#include <cstddef>
#include <cstring>

// Closed finite workload contract. No CUDA or file/environment dependency.
struct Nr4G2Shape {
    const char *id;
    int fmt, I, O, S, nr;
    bool rotating;
};
static const Nr4G2Shape nr4_g2_shapes[] = {
    {"P0",113,2560,7168,4,4,false}, {"P1",113,2560,4096,2,2,true},
    {"P2",114,7168,2560,8,3,true}, {"P3",114,2560,1024,3,3,false},
    {"N0",113,2560,7168,1,1,false}, {"N1",114,7168,2560,1,1,true},
    {"H0",113,2560,7168,5,4,true}, {"H1",114,7168,2560,7,3,false}
};
static inline const Nr4G2Shape *nr4_g2_shape(const char *id) {
    if (!id) return nullptr;
    for (const auto &s : nr4_g2_shapes) if (!std::strcmp(id, s.id)) return &s;
    return nullptr;
}
static inline bool nr4_g2_entry(int argc, char **argv) {
    return argc == 10 && !std::strcmp(argv[1], "--nr4-desktop-paired-v1") &&
        !std::strcmp(argv[2], "e3bed67bbc9d6ec037abb5378f81681a") && nr4_g2_shape(argv[3]);
}
static inline bool nr4_g2_schedule(const unsigned char *data, size_t size) {
    if (!data || size != 24) return false;
    for (int stage = 0; stage < 3; stage++) {
        const int start = stage == 0 ? 0 : stage == 1 ? 6 : 18;
        const int count = stage == 1 ? 12 : 6;
        int ones = 0;
        for (int j = start; j < start+count; j++) {
            if (data[j] != '0' && data[j] != '1') return false;
            ones += data[j] == '1';
        }
        if (ones*2 != count) return false;
    }
    return true;
}
static inline size_t nr4_g2_copies(size_t l2, size_t weights, size_t other, bool rotating) {
    const size_t limit = 256u*1024u*1024u;
    if (!weights || weights > limit || other > limit || (rotating && (!l2 || l2 > limit)))
        return 0;
    const size_t n = rotating ? (2*l2+weights-1)/weights+1 : 1;
    if (n > 32 || n*weights > limit-other) return 0;
    return n;
}
