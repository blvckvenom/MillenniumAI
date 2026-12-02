// topology_tier_counters_test.cc
//
// Per-source lookup counters of the CPU sampler's topology reads.
//
// Coverage:
//   1. SnapshotDelta_OneThread: record() and record_many() show up in the
//      difference of two snapshots, per source, and nowhere else.
//   2. ExitedThreads_AreFolded: counts of threads that exited before the
//      snapshot are kept, as for a worker pool torn down after its run.
//   3. LiveThreads_AreSummed: counts of threads still running are read too.
//   4. StoreDispatch_CountsTier: each FourLevelTopologyStore dispatch path
//      (L1, L2, L3 absent so L4, L4) counts one lookup and its neighbors under
//      its own tier, and an UNDIRECTED request without a symmetric tier counts
//      its out and in fetches separately.
//   5. Format_NamesEverySource: the log line carries every source.
//   6. RecordCost_PrintsNsPerCall: prints the cost of one record() call on
//      this machine; asserts only a loose bound, so a loaded host does not fail.

#include <atomic>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <memory>
#include <thread>
#include <unordered_map>
#include <vector>

#include <gtest/gtest.h>

#include "gnn/projection/adj_entry.h"
#include "gnn/projection/four_level_topology_store.h"
#include "gnn/projection/l1_hash_cache.h"
#include "gnn/projection/l2_compact_csr.h"
#include "gnn/projection/topology_tier_counters.h"
#include "graph_models/object_id.h"

using mdb::gnn::AdjEntry;
using mdb::gnn::FourLevelTopologyStore;
using mdb::gnn::L1HashCache;
using mdb::gnn::L2CompactCsr;
namespace ttc = mdb::gnn::topology_tier_counters;
using ttc::Source;

namespace {

void expect_only(const ttc::Totals& d, Source s, uint64_t lookups, uint64_t neighbors) {
    for (std::size_t i = 0; i < ttc::kSources; ++i) {
        const auto si = static_cast<Source>(i);
        if (si == s) {
            EXPECT_EQ(lookups, d.lookups[i]) << ttc::name(si);
            EXPECT_EQ(neighbors, d.neighbors[i]) << ttc::name(si);
        } else {
            EXPECT_EQ(0u, d.lookups[i]) << ttc::name(si);
            EXPECT_EQ(0u, d.neighbors[i]) << ttc::name(si);
        }
    }
}

}  // namespace

TEST(TopologyTierCounters, SnapshotDelta_OneThread) {
    const auto before = ttc::snapshot();
    ttc::record(Source::CSR, 7);
    ttc::record(Source::CSR, 3);
    ttc::record_many(Source::CSR, 5, 0);
    expect_only(ttc::snapshot() - before, Source::CSR, 7, 10);

    const auto mid = ttc::snapshot();
    ttc::record_many(Source::SEEK, 1024, 0);
    expect_only(ttc::snapshot() - mid, Source::SEEK, 1024, 0);
}

TEST(TopologyTierCounters, ExitedThreads_AreFolded) {
    const auto before = ttc::snapshot();
    constexpr int kThreads = 8;
    constexpr int kCalls   = 10000;
    std::vector<std::thread> pool;
    for (int t = 0; t < kThreads; ++t) {
        pool.emplace_back([] {
            for (int i = 0; i < kCalls; ++i) ttc::record(Source::L2_CSR, 2);
        });
    }
    for (auto& th : pool) th.join();
    expect_only(ttc::snapshot() - before, Source::L2_CSR,
                uint64_t(kThreads) * kCalls, uint64_t(kThreads) * kCalls * 2);
}

TEST(TopologyTierCounters, LiveThreads_AreSummed) {
    const auto before = ttc::snapshot();
    std::atomic<bool> recorded{false};
    std::atomic<bool> release{false};
    std::thread th([&] {
        ttc::record(Source::L1_HASH, 40);
        recorded.store(true);
        while (!release.load()) std::this_thread::yield();
    });
    while (!recorded.load()) std::this_thread::yield();
    expect_only(ttc::snapshot() - before, Source::L1_HASH, 1, 40);
    release.store(true);
    th.join();
    expect_only(ttc::snapshot() - before, Source::L1_HASH, 1, 40);
}

TEST(TopologyTierCounters, StoreDispatch_CountsTier) {
    // Node 0 in L1, node 1 in L2, node 2 in tier 3 with no sidecar (falls to
    // L4), node 3 in tier 4.
    const std::vector<uint8_t> tiers = { 1, 2, 3, 4 };
    L1HashCache l1_fwd(tiers);
    L1HashCache l1_rev(tiers);
    L2CompactCsr l2_fwd, l2_rev;
    l1_fwd.insert(0, std::vector<AdjEntry>{ {1, 100}, {2, 101}, {3, 102} }, /*row_idx=*/0);
    l2_fwd.add_node(1, std::vector<AdjEntry>{ {0, 0}, {2, 0} });
    l2_fwd.freeze();
    l2_rev.freeze();

    auto oracle = std::make_shared<std::unordered_map<uint64_t, std::vector<AdjEntry>>>();
    (*oracle)[2] = { {0, 7}, {1, 8}, {3, 9}, {1, 10} };
    (*oracle)[3] = { {2, 11} };
    FourLevelTopologyStore::L4Lookup l4 = [oracle](ObjectId v) -> std::vector<AdjEntry> {
        auto it = oracle->find(v.id);
        return it == oracle->end() ? std::vector<AdjEntry>{} : it->second;
    };

    FourLevelTopologyStore::Config cfg;
    FourLevelTopologyStore store(
        l1_fwd, l1_rev, l2_fwd, l2_rev,
        /*l3_fwd=*/nullptr, /*l3_rev=*/nullptr,
        l4, l4, tiers, [](ObjectId v) -> uint64_t { return v.id; }, cfg);

    auto d0 = ttc::snapshot();
    EXPECT_EQ(1u, store.get_out_neighbors(ObjectId(0)).tier);
    expect_only(ttc::snapshot() - d0, Source::L1_HASH, 1, 3);

    auto d1 = ttc::snapshot();
    EXPECT_EQ(2u, store.get_out_neighbors(ObjectId(1)).tier);
    expect_only(ttc::snapshot() - d1, Source::L2_CSR, 1, 2);

    auto d2 = ttc::snapshot();
    EXPECT_EQ(4u, store.get_out_neighbors(ObjectId(2)).tier);
    expect_only(ttc::snapshot() - d2, Source::L4_BPTREE, 1, 4);

    auto d3 = ttc::snapshot();
    EXPECT_EQ(4u, store.get_out_neighbors(ObjectId(3)).tier);
    expect_only(ttc::snapshot() - d3, Source::L4_BPTREE, 1, 1);

    // UNDIRECTED without a symmetric tier: one out fetch and one in fetch.
    FourLevelTopologyStore::Config ucfg;
    ucfg.orientation = mdb::gnn::EdgeOrientation::UNDIRECTED;
    FourLevelTopologyStore ustore(
        l1_fwd, l1_rev, l2_fwd, l2_rev, nullptr, nullptr,
        l4, l4, tiers, [](ObjectId v) -> uint64_t { return v.id; }, ucfg);
    auto du = ttc::snapshot();
    (void) ustore.get_neighbors(ObjectId(3));
    expect_only(ttc::snapshot() - du, Source::L4_BPTREE, 2, 2);
}

TEST(TopologyTierCounters, Format_NamesEverySource) {
    ttc::Totals t;
    t.lookups[static_cast<std::size_t>(Source::L3_SIDECAR)]   = 12;
    t.neighbors[static_cast<std::size_t>(Source::L3_SIDECAR)] = 345;
    const std::string line = ttc::format(t);
    for (const char* key : {"l1_lookups=0", "l2_lookups=0", "l3_lookups=12",
                            "l3_neighbors=345", "l4_lookups=0", "cache_lookups=0",
                            "csr_lookups=0", "bptree_lookups=0", "seek_lookups=0",
                            "sweep_lookups=0"}) {
        EXPECT_NE(std::string::npos, line.find(key)) << key << " in " << line;
    }
}

TEST(TopologyTierCounters, RecordCost_PrintsNsPerCall) {
    constexpr uint64_t kCalls = 100000000;
    const auto before = ttc::snapshot();
    const auto t0 = std::chrono::steady_clock::now();
    for (uint64_t i = 0; i < kCalls; ++i) {
        ttc::record(static_cast<Source>(i & 3), i & 15);
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double ns = std::chrono::duration<double, std::nano>(t1 - t0).count() / kCalls;
    std::cout << "[topology_tier_counters] record(): " << ns << " ns per call over "
              << kCalls << " calls\n";
    const auto d = ttc::snapshot() - before;
    uint64_t total = 0;
    for (std::size_t i = 0; i < 4; ++i) total += d.lookups[i];
    EXPECT_EQ(kCalls, total);
    EXPECT_LT(ns, 100.0);
}
