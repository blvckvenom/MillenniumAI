#include "misc/procedure_memory.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <mutex>
#include <string>
#include <vector>

#include <sys/mman.h>
#include <unistd.h>

#if defined(__GLIBC__)
#include <malloc.h>
#endif

#include "misc/ablation_registry.h"
#include "misc/logger.h"

namespace ProcedureMemory {

namespace {

std::atomic<CacheProbe>    g_probe { nullptr };
std::atomic<CacheReleaser> g_release { nullptr };

struct Pool {
    std::string name;
    const void* base;
    uint64_t    bytes;
};

std::mutex& pools_mutex() {
    static std::mutex m;
    return m;
}

std::vector<Pool>& pools() {
    static std::vector<Pool> p;
    return p;
}

// Resident bytes of [base, base + bytes) by mincore(2), rounded out to pages.
// 0 when the call fails.
uint64_t resident_bytes(const void* base, uint64_t bytes) {
    if (base == nullptr || bytes == 0) return 0;
    const uintptr_t page = static_cast<uintptr_t>(::sysconf(_SC_PAGESIZE));
    const uintptr_t lo = reinterpret_cast<uintptr_t>(base) / page * page;
    const uintptr_t hi = (reinterpret_cast<uintptr_t>(base) + bytes + page - 1) / page * page;
    std::vector<unsigned char> vec((hi - lo) / page);
    if (::mincore(reinterpret_cast<void*>(lo), hi - lo, vec.data()) != 0) return 0;
    uint64_t resident = 0;
    for (unsigned char v : vec) resident += (v & 1u);
    return resident * page;
}

struct ProcStatus {
    long rss_anon_kb = -1;
    long vm_swap_kb  = -1;
};

// RssAnon and VmSwap of this process, in kB, from /proc/self/status. -1 when
// the file or the field is missing (non-Linux, or a kernel without RssAnon).
ProcStatus read_proc_status() {
    ProcStatus st;
    std::FILE* f = std::fopen("/proc/self/status", "r");
    if (f == nullptr) return st;
    char line[256];
    while (std::fgets(line, sizeof(line), f) != nullptr) {
        long v = 0;
        if (std::sscanf(line, "RssAnon: %ld kB", &v) == 1) st.rss_anon_kb = v;
        else if (std::sscanf(line, "VmSwap: %ld kB", &v) == 1) st.vm_swap_kb = v;
    }
    std::fclose(f);
    return st;
}

std::string mb(long kb) {
    if (kb < 0) return "na";
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.1f", static_cast<double>(kb) / 1024.0);
    return buf;
}

std::string mb_bytes(uint64_t bytes) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.1f", static_cast<double>(bytes) / (1024.0 * 1024.0));
    return buf;
}

}  // namespace

void register_pool(const char* name, const void* base, uint64_t bytes) {
    std::lock_guard<std::mutex> lk(pools_mutex());
    pools().push_back(Pool { name, base, bytes });
}

void set_cuda_cache_hooks(CacheProbe probe, CacheReleaser release) {
    g_probe.store(probe);
    g_release.store(release);
}

void after_procedure(const std::string& procedure_name) {
    // All three are read on every procedure, so a run that calls any procedure
    // declares them, whatever the procedure was.
    static const bool report = Ablation::flag("MDB_PROCEDURE_MEMORY_REPORT", true);
#if defined(__GLIBC__)
    static const bool trim = Ablation::flag("MDB_PROCEDURE_MALLOC_TRIM", true);
#else
    Ablation::inert("MDB_PROCEDURE_MALLOC_TRIM", "malloc_trim is a glibc extension");
    const bool trim = false;
#endif
    const CacheReleaser release = g_release.load();
    const CacheProbe    probe   = g_probe.load();
    bool release_cuda = false;
    if (release != nullptr) {
        static const bool cuda = Ablation::flag("MDB_PROCEDURE_RELEASE_CUDA_CACHES", true);
        release_cuda = cuda;
    } else {
        Ablation::inert("MDB_PROCEDURE_RELEASE_CUDA_CACHES", "no LibTorch in this build");
    }

    if (!report && !trim && !release_cuda) return;

    ProcStatus before;
    CacheBytes caches;
    uint64_t heap_free = 0, heap_mmap = 0, heap_arena = 0;
    std::string pool_fields;
    if (report) {
        before = read_proc_status();
        uint64_t pools_total = 0;
        {
            std::lock_guard<std::mutex> lk(pools_mutex());
            for (const auto& p : pools()) {
                const uint64_t r = resident_bytes(p.base, p.bytes);
                pools_total += r;
                pool_fields += " pool_" + p.name + "_mb=" + mb_bytes(r);
            }
        }
        pool_fields = " pools_resident_mb=" + mb_bytes(pools_total) + pool_fields;
        if (probe != nullptr) caches = probe();
#if defined(__GLIBC__) && (__GLIBC__ > 2 || (__GLIBC__ == 2 && __GLIBC_MINOR__ >= 33))
        const struct mallinfo2 mi = mallinfo2();
        heap_free  = mi.fordblks;  // free bytes in the arenas, resident or not
        heap_mmap  = mi.hblkhd;    // bytes in chunks served by their own mmap
        heap_arena = mi.arena;     // bytes the arenas took from the kernel
#endif
    }

    const auto t0 = std::chrono::steady_clock::now();
    if (release_cuda) release();
#if defined(__GLIBC__)
    if (trim) malloc_trim(0);
#endif
    const double release_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();

    if (!report) return;
    const ProcStatus after = read_proc_status();

    char ms[32];
    std::snprintf(ms, sizeof(ms), "%.1f", release_ms);
    std::string line = "[MEMORY] after=" + procedure_name
        + " rss_anon_mb=" + mb(before.rss_anon_kb)
        + " vm_swap_mb=" + mb(before.vm_swap_kb)
        + " heap_arena_mb=" + mb_bytes(heap_arena)
        + " heap_free_mb=" + mb_bytes(heap_free)
        + " heap_mmap_mb=" + mb_bytes(heap_mmap)
        + " cuda_device_reserved_mb=" + mb_bytes(caches.device_reserved)
        + " cuda_device_allocated_mb=" + mb_bytes(caches.device_allocated)
        + " cuda_host_reserved_mb=" + mb_bytes(caches.host_reserved)
        + " cuda_host_allocated_mb=" + mb_bytes(caches.host_allocated)
        + pool_fields
        + " trim=" + (trim ? "yes" : "no")
        + " cuda_release=" + (release_cuda ? "yes" : "no")
        + " rss_anon_after_mb=" + mb(after.rss_anon_kb)
        + " vm_swap_after_mb=" + mb(after.vm_swap_kb)
        + " release_ms=" + ms + '\n';
    Logger::write_unformatted(std::cerr, line);
}

}  // namespace ProcedureMemory
