/* Separately authorized correctness diagnostic, NOT strict G1 admission.
 * Keep the original worker main and all installed code unchanged. */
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
    const bool selected =
        (r.fmt == 113 && r.I == 512  && r.O == 9 && r.S == 2) ||
        (r.fmt == 114 && r.I == 4096 && r.O == 1 && r.S == 3) ||
        (r.fmt == 113 && r.I == 2560 && r.O == 9 && r.S == 5) ||
        (r.fmt == 114 && r.I == 4096 && r.O == 9 && r.S == 5);
    if (!selected || r.cap != 99 * 1024 || r.device != 0) return 2;
    cudaDeviceProp prop = {};
    if (cudaGetDeviceProperties(&prop, r.device) != cudaSuccess ||
        prop.major != 12 || prop.minor != 0) return 4;
    char uuid[33] = {};
    for (int i = 0; i < 16; ++i)
        std::snprintf(uuid + 2 * i, 3, "%02x", (unsigned)(unsigned char)prop.uuid.bytes[i]);
    if (std::strcmp(uuid, argv[2])) return 4;
    return dory_nr4_prepared_device_case(&r);
}
