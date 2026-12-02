#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

namespace mdb::gnn::topology_tier_counters {

/**
 * @brief Where one neighbor-list lookup of the CPU sampler was served from.
 *
 * The first four are the tiers of the four-level topology store. CACHE, CSR
 * and BPTREE are the three paths TopologyAccessor takes when that store is
 * off: the in-memory adjacency cache, the mmap'd topology CSR sidecar
 * (topology_fwd.csr / topology_rev.csr) and a B+Tree range query. SEEK and
 * SWEEP count the frontier nodes of a layer handed whole to the batch
 * samplers, which read the B+Tree themselves and report no neighbor count.
 *
 * A lookup is one directional fetch: an UNDIRECTED request that the store or
 * the accessor serves as an out fetch plus an in fetch counts twice, once per
 * source it touched. A symmetric-tier fetch counts once.
 */
enum class Source : std::uint8_t {
    L1_HASH = 0,
    L2_CSR,
    L3_SIDECAR,
    L4_BPTREE,
    CACHE,
    CSR,
    BPTREE,
    SEEK,
    SWEEP,
    COUNT
};

constexpr std::size_t kSources = static_cast<std::size_t>(Source::COUNT);

/// Process-wide totals: lookups and neighbor entries returned, per source.
struct Totals {
    std::array<std::uint64_t, kSources> lookups{};
    std::array<std::uint64_t, kSources> neighbors{};

    std::uint64_t lookups_of(Source s) const noexcept {
        return lookups[static_cast<std::size_t>(s)];
    }
    std::uint64_t neighbors_of(Source s) const noexcept {
        return neighbors[static_cast<std::size_t>(s)];
    }

    /// Element-wise difference, for the counts of one interval between two
    /// snapshots. The counters only grow, so after - before never wraps.
    Totals operator-(const Totals& before) const noexcept;
};

/**
 * @brief Counts one lookup served by `s` that returned `neighbors` entries.
 *
 * Each thread writes its own block of counters, so the hot path is two plain
 * loads and stores on memory no other thread writes: no lock and no atomic
 * read-modify-write. A thread's counts are folded into a process-wide
 * accumulator when the thread exits, so a worker pool that is torn down after
 * its run loses nothing.
 */
void record(Source s, std::uint64_t neighbors) noexcept;

/// Counts `lookups` lookups at once, for the batch samplers (SEEK, SWEEP),
/// which take a whole layer per call.
void record_many(Source s, std::uint64_t lookups, std::uint64_t neighbors) noexcept;

/// Sum over every live thread's block plus the counts of exited threads.
Totals snapshot();

/// Short lower-case name of a source, used as the key in format().
const char* name(Source s) noexcept;

/// One line of key=value pairs: <name>_lookups and <name>_neighbors per source.
std::string format(const Totals& t);

}  // namespace mdb::gnn::topology_tier_counters
