#pragma once

#include "misc/procedure_memory.h"

namespace mdb::gnn {

/**
 * @brief Bytes LibTorch's device and pinned host caching allocators hold.
 *
 * Reads the allocators' own counters. Reports zero for the device when no
 * device allocator was initialised in this process, so a run that never
 * touched the GPU does not create a CUDA context just to be measured.
 */
ProcedureMemory::CacheBytes torch_cache_bytes();

/**
 * @brief Returns to the driver the cached blocks no tensor uses.
 *
 * Empties the device caching allocator (only when it was initialised) and the
 * pinned host caching allocator. A block a live tensor still owns stays where
 * it is, so no tensor changes and no result can.
 */
void release_torch_caches();

/// Installs the two functions above as ProcedureMemory's CUDA hooks.
void install_procedure_memory_hooks();

}  // namespace mdb::gnn
