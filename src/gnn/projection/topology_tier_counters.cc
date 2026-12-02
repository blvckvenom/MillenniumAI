#include "gnn/projection/topology_tier_counters.h"

#include <algorithm>
#include <atomic>
#include <mutex>
#include <sstream>
#include <vector>

namespace mdb::gnn::topology_tier_counters {

namespace {

struct Block;

// The registry is allocated once and never freed: a worker thread can exit
// during static destruction at process end, and its block must still find the
// registry to fold its counts into.
struct Registry {
    std::mutex          mutex;
    std::vector<Block*> live;
    Totals              retired;
};

Registry& registry() {
    static Registry* r = new Registry();
    return *r;
}

// One per thread. Only the owning thread stores into it; snapshot() reads it
// from another thread, which is why the fields are atomics read and written
// with relaxed order: the values a snapshot sees are each some count the owner
// already wrote, and the owner never pays for a locked instruction.
struct Block {
    std::array<std::atomic<std::uint64_t>, kSources> lookups;
    std::array<std::atomic<std::uint64_t>, kSources> neighbors;

    Block() {
        for (std::size_t i = 0; i < kSources; ++i) {
            lookups[i].store(0, std::memory_order_relaxed);
            neighbors[i].store(0, std::memory_order_relaxed);
        }
        Registry& r = registry();
        std::lock_guard<std::mutex> lock(r.mutex);
        r.live.push_back(this);
    }

    ~Block() {
        Registry& r = registry();
        std::lock_guard<std::mutex> lock(r.mutex);
        for (std::size_t i = 0; i < kSources; ++i) {
            r.retired.lookups[i]   += lookups[i].load(std::memory_order_relaxed);
            r.retired.neighbors[i] += neighbors[i].load(std::memory_order_relaxed);
        }
        r.live.erase(std::remove(r.live.begin(), r.live.end(), this), r.live.end());
    }

    Block(const Block&)            = delete;
    Block& operator=(const Block&) = delete;
};

Block& local_block() {
    thread_local Block block;
    return block;
}

}  // namespace

Totals Totals::operator-(const Totals& before) const noexcept {
    Totals d;
    for (std::size_t i = 0; i < kSources; ++i) {
        d.lookups[i]   = lookups[i] - before.lookups[i];
        d.neighbors[i] = neighbors[i] - before.neighbors[i];
    }
    return d;
}

void record_many(Source s, std::uint64_t lookups, std::uint64_t n) noexcept {
    Block& b = local_block();
    const std::size_t i = static_cast<std::size_t>(s);
    b.lookups[i].store(b.lookups[i].load(std::memory_order_relaxed) + lookups,
                       std::memory_order_relaxed);
    b.neighbors[i].store(b.neighbors[i].load(std::memory_order_relaxed) + n,
                         std::memory_order_relaxed);
}

void record(Source s, std::uint64_t n) noexcept {
    record_many(s, 1, n);
}

Totals snapshot() {
    Registry& r = registry();
    std::lock_guard<std::mutex> lock(r.mutex);
    Totals t = r.retired;
    for (const Block* b : r.live) {
        for (std::size_t i = 0; i < kSources; ++i) {
            t.lookups[i]   += b->lookups[i].load(std::memory_order_relaxed);
            t.neighbors[i] += b->neighbors[i].load(std::memory_order_relaxed);
        }
    }
    return t;
}

const char* name(Source s) noexcept {
    switch (s) {
        case Source::L1_HASH:    return "l1";
        case Source::L2_CSR:     return "l2";
        case Source::L3_SIDECAR: return "l3";
        case Source::L4_BPTREE:  return "l4";
        case Source::CACHE:      return "cache";
        case Source::CSR:        return "csr";
        case Source::BPTREE:     return "bptree";
        case Source::SEEK:       return "seek";
        case Source::SWEEP:      return "sweep";
        case Source::COUNT:      break;
    }
    return "unknown";
}

std::string format(const Totals& t) {
    std::ostringstream os;
    for (std::size_t i = 0; i < kSources; ++i) {
        const char* n = name(static_cast<Source>(i));
        if (i > 0) os << ' ';
        os << n << "_lookups=" << t.lookups[i] << ' ' << n << "_neighbors=" << t.neighbors[i];
    }
    return os.str();
}

}  // namespace mdb::gnn::topology_tier_counters
