#include "gnn/core/torch_cache_release.h"

#ifdef GNN_CUDA_ENABLED
#include <ATen/cuda/CachingHostAllocator.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAFunctions.h>
#endif

namespace mdb::gnn {

#ifdef GNN_CUDA_ENABLED
namespace {

bool device_allocator_initialized() {
    auto* allocator = c10::cuda::CUDACachingAllocator::get();
    return allocator != nullptr && allocator->initialized();
}

}  // namespace
#endif

ProcedureMemory::CacheBytes torch_cache_bytes() {
    ProcedureMemory::CacheBytes out;
#ifdef GNN_CUDA_ENABLED
    using c10::CachingAllocator::StatType;
    const auto aggregate = static_cast<size_t>(StatType::AGGREGATE);
    if (device_allocator_initialized()) {
        const int devices = static_cast<int>(c10::cuda::device_count());
        for (int d = 0; d < devices; ++d) {
            const auto stats = c10::cuda::CUDACachingAllocator::getDeviceStats(
                static_cast<c10::DeviceIndex>(d));
            out.device_reserved  += static_cast<uint64_t>(stats.reserved_bytes[aggregate].current);
            out.device_allocated += static_cast<uint64_t>(stats.allocated_bytes[aggregate].current);
        }
    }
    const auto host = at::cuda::CachingHostAllocator_getStats();
    out.host_reserved  = static_cast<uint64_t>(host.reserved_bytes.current);
    out.host_allocated = static_cast<uint64_t>(host.allocated_bytes.current);
#endif
    return out;
}

void release_torch_caches() {
#ifdef GNN_CUDA_ENABLED
    if (device_allocator_initialized()) {
        c10::cuda::CUDACachingAllocator::emptyCache();
    }
    at::cuda::CachingHostAllocator_emptyCache();
#endif
}

void install_procedure_memory_hooks() {
#ifdef GNN_CUDA_ENABLED
    ProcedureMemory::set_cuda_cache_hooks(&torch_cache_bytes, &release_torch_caches);
#endif
}

}  // namespace mdb::gnn
