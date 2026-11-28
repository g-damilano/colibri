#ifndef DORY_NR4_REQUEST_H
#define DORY_NR4_REQUEST_H
#include <climits>
#include <cstring>
#include <cstddef>

struct Nr4Request {
    int device, fmt, I, O, S, rowWords;
    size_t cap;
    const char *weights, *activations, *output;
};

static inline bool nr4_valid_request(const Nr4Request &r) {
    return r.device >= 0 && (r.fmt == 113 || r.fmt == 114) &&
        r.I > 0 && r.I <= 22528 && r.I % 256 == 0 &&
        r.O > 0 && r.O <= 9 && r.S > 0 && r.S <= 8 &&
        r.rowWords == (r.I / 256 * (r.fmt == 113 ? 176 : 210) + 3) / 4 &&
        r.cap <= INT_MAX && r.weights && *r.weights &&
        r.activations && *r.activations && r.output && *r.output &&
        std::strcmp(r.weights, r.output) && std::strcmp(r.activations, r.output);
}

static inline bool nr4_unsigned_int(const char *text, int &value) {
    if (!text || !*text) return false;
    int result = 0;
    for (const char *p = text; *p; ++p) {
        if (*p < '0' || *p > '9' || result > (INT_MAX - (*p - '0')) / 10) return false;
        result = result * 10 + (*p - '0');
    }
    value = result;
    return true;
}

static inline bool nr4_parse_request(int argc, const char *const *argv, Nr4Request &out) {
    if (argc != 12 || !argv || !argv[1] || std::strcmp(argv[1], "--case")) return false;
    int fields[7];
    for (int i = 0; i < 7; ++i)
        if (!nr4_unsigned_int(argv[i + 2], fields[i])) return false;
    Nr4Request request = {fields[6], fields[0], fields[1], fields[2], fields[3],
                          fields[4], (size_t)fields[5], argv[9], argv[10], argv[11]};
    if (!nr4_valid_request(request)) return false;
    out = request;  // Do not partially update caller state on parse failure.
    return true;
}
#endif
