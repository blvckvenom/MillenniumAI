#pragma once

#include <cstdint>
#include <string>

/**
 * @file procedure_memory.h
 * @brief What a CALL'd procedure leaves behind in the server, and handing it back.
 *
 * The server is a long-lived process and the GNN pipeline runs its stages as
 * consecutive procedures inside it (graph_project, the topology bakes,
 * gnn_offline_sample, gnn_build_feature_store, gnn_train). Each stage frees
 * its own structures when it returns, but freeing is not returning:
 *
 *   - glibc keeps freed chunks of every arena on its free lists. A stage that
 *     ran sixteen worker threads leaves sixteen arenas holding whatever their
 *     last allocations were, and the next stage, which runs other threads,
 *     cannot reuse that memory from its own arenas. It stays resident, or is
 *     swapped out, until the process exits.
 *   - LibTorch's caching allocators keep freed device blocks and freed pinned
 *     host blocks for reuse. Pinned host memory is locked: the kernel can
 *     neither swap it nor reclaim it, so a cached pinned block shrinks the
 *     page cache of every later stage by its full size.
 *
 * after_procedure() runs when a procedure returns (or throws). It can log the
 * process memory at that point and then hand the free memory back:
 *
 *   MDB_PROCEDURE_MEMORY_REPORT (default true): one `[MEMORY]` line on stderr
 *     per procedure with RssAnon and VmSwap, the bytes glibc holds free in its
 *     arenas, the bytes LibTorch holds in its caches, the resident bytes of the
 *     server's buffer pools, and RssAnon again after the release. Logging only.
 *     The arena figure counts free chunks whether their pages are resident or
 *     were already handed back, so the release itself is read from the two
 *     RssAnon figures, not from it.
 *   MDB_PROCEDURE_MALLOC_TRIM (default true): malloc_trim(0), which returns
 *     the free pages of every glibc arena to the kernel. false: no call.
 *   MDB_PROCEDURE_RELEASE_CUDA_CACHES (default true): empties LibTorch's
 *     device caching allocator and its pinned host caching allocator, freeing
 *     only blocks no tensor uses. false: no call.
 *
 * None of the three changes a result: the allocators hand out memory with the
 * same contents whether it came from a cache or from the kernel.
 */
namespace ProcedureMemory {

/// Bytes held by an external cache, as measured just before the release.
struct CacheBytes {
    uint64_t device_reserved  = 0;  ///< device memory the caching allocator holds
    uint64_t device_allocated = 0;  ///< of which live tensors use
    uint64_t host_reserved    = 0;  ///< pinned host memory the host cache holds
    uint64_t host_allocated   = 0;  ///< of which live tensors use
};

/// Measures the external caches; called before the release for the report.
using CacheProbe = CacheBytes (*)();
/// Empties the external caches.
using CacheReleaser = void (*)();

/**
 * @brief Installs the functions that measure and empty the LibTorch caches.
 *
 * The core library does not link LibTorch, so the GNN module installs them at
 * model start-up. Without them the CUDA switch is still declared and its line
 * says the build cannot act on it.
 */
void set_cuda_cache_hooks(CacheProbe probe, CacheReleaser release);

/**
 * @brief Names a fixed buffer pool of the server for the report.
 *
 * The page, string and tensor managers allocate their pools once, as anonymous
 * memory touched lazily, so a stage that reads the database through them
 * leaves those pages resident as cache for every later stage. The report
 * counts each pool's resident bytes (mincore) so that cache is told apart
 * from the heap. Registration only records the range.
 */
void register_pool(const char* name, const void* base, uint64_t bytes);

/// Called once per CALL'd procedure, after it returns or throws.
void after_procedure(const std::string& procedure_name);

}  // namespace ProcedureMemory
