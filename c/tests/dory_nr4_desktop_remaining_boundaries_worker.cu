/* Remaining listed intermediate-cap/width boundaries only; no strict admission. */
#define main dory_nr4_strict_hold_main
#include "dory_nr4_g1_worker.cu"
#undef main

int main(int argc, char **argv) {
    Nr4Request r = {};
    if (argc != 14 || std::strcmp(argv[1], "--desktop-correctness-screen") ||
        std::strlen(argv[2]) != 32 || !nr4_parse_request(argc - 2, argv + 2, r))
        return 2;
    for (int i = 0; i < 32; ++i)
        if (!((argv[2][i] >= '0' && argv[2][i] <= '9') ||
              (argv[2][i] >= 'a' && argv[2][i] <= 'f'))) return 2;
    const bool intermediate = r.I == 512 &&
        (r.cap == 4639 || r.cap == 4640 || r.cap == 6959 || r.cap == 6960);
    const bool width = r.cap == 99 * 1024 &&
        (r.I == 5376 || r.I == 5632 || r.I == 7424 || r.I == 7680 ||
         r.I == 11008 || r.I == 11264 || r.I == 22272 || r.I == 22528);
    if (r.O != 9 || r.S != 8 || r.device != 0 || (!intermediate && !width)) return 2;
    if (bd_gemv_f_smem(r.I, 1) > r.cap) return dory_nr4_prepared_device_case(&r);
    cudaDeviceProp prop = {};
    if (cudaGetDeviceProperties(&prop, r.device) != cudaSuccess ||
        prop.major != 12 || prop.minor != 0) return 4;
    char uuid[33] = {};
    for (int i = 0; i < 16; ++i)
        std::snprintf(uuid + 2 * i, 3, "%02x", (unsigned)(unsigned char)prop.uuid.bytes[i]);
    if (std::strcmp(uuid, argv[2])) return 4;
    return dory_nr4_prepared_device_case(&r);
}
