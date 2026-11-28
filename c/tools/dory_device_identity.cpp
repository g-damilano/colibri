/* Read-only identity diagnostic. No kernels, allocation, stream or model calls.
 * Only run with explicit GPU-use authorization. Not an ownership/interval proof. */
#include <cstdio>
#include <cstring>
#include <cuda_runtime_api.h>
#include <windows.h>
#include <dxgi1_4.h>

static void hex(const void *data, size_t size) {
    const unsigned char *bytes = static_cast<const unsigned char *>(data);
    for (size_t i = 0; i < size; ++i) std::printf("%02x", (unsigned)bytes[i]);
}

int main() {
    int count = 0;
    cudaError_t error = cudaGetDeviceCount(&count);
    if (error != cudaSuccess || count <= 0 || count > 16) {
        std::fprintf(stderr, "CUDA device inventory unavailable: %s\n", cudaGetErrorString(error));
        return 1;
    }
    IDXGIFactory4 *factory = nullptr;
    HRESULT hr = CreateDXGIFactory1(__uuidof(IDXGIFactory4), reinterpret_cast<void **>(&factory));
    if (FAILED(hr)) return 2;
    std::printf("{\"scope\":\"authorized read-only device identity, not exclusivity\","
                "\"devices\":[");
    bool ok = true;
    for (int device = 0; device < count; ++device) {
        cudaDeviceProp prop = {};
        char pci[64] = {};
        if (cudaGetDeviceProperties(&prop, device) != cudaSuccess ||
            cudaDeviceGetPCIBusId(pci, sizeof(pci), device) != cudaSuccess) {
            ok = false;
            break;
        }
        LUID luid = {};
        static_assert(sizeof(luid) == sizeof(prop.luid), "LUID layout");
        std::memcpy(&luid, prop.luid, sizeof(luid));
        IDXGIAdapter1 *adapter = nullptr;
        DXGI_ADAPTER_DESC1 desc = {};
        bool matched = false;
        if (!prop.tccDriver &&
            SUCCEEDED(factory->EnumAdapterByLuid(luid, __uuidof(IDXGIAdapter1),
                                                reinterpret_cast<void **>(&adapter)))) {
            matched = SUCCEEDED(adapter->GetDesc1(&desc)) &&
                      std::memcmp(&luid, &desc.AdapterLuid, sizeof(luid)) == 0;
            adapter->Release();
        }
        if (device) std::printf(",");
        std::printf("{\"cuda_ordinal\":%d,\"cuda_uuid_hex\":\"", device);
        hex(prop.uuid.bytes, sizeof(prop.uuid.bytes));
        std::printf("\",\"cuda_pci_bus_id\":\"%s\",\"cuda_luid_hex\":\"", pci);
        hex(prop.luid, sizeof(prop.luid));
        std::printf("\",\"cuda_device_node_mask\":%u,\"tcc\":%s,\"dxgi_luid_match\":%s,"
                    "\"dxgi_vendor_id\":%u,\"dxgi_product_device_id\":%u,"
                    "\"scheduler_engine_mapping_verified\":false}",
                    prop.luidDeviceNodeMask, prop.tccDriver ? "true" : "false",
                    matched ? "true" : "false", desc.VendorId, desc.DeviceId);
    }
    factory->Release();
    std::printf("],\"kernels_launched\":0,\"allocations_requested\":0,"
                "\"exclusive_ownership_verified\":false}\n");
    return ok ? 0 : 3;
}
