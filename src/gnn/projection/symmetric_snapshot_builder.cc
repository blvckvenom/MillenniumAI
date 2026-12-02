#include "gnn/projection/symmetric_snapshot_builder.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <filesystem>
#include <iostream>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

#include "gnn/projection/edge_orientation.h"
#include "gnn/projection/topology_accessor.h"
#include "graph_models/gql/projection/projection_storage.h"
#include "graph_models/gql/projection/topology_snapshot_from_leaf.h"
#include "graph_models/gql/projection/topology_snapshot_reader.h"
#include "graph_models/gql/projection/topology_snapshot_writer.h"
#include "graph_models/gql/projection/topology_symmetric_merge.h"
#include "graph_models/object_id.h"
#include "misc/ablation_registry.h"

namespace fs = std::filesystem;

namespace mdb::gnn {

namespace {

// HASH-SET PATH — the bake as it was before the sorted merge, kept as the off
// side of MDB_GNN_SYMMETRIC_SORTED_MERGE: parallel concat straight from the two
// directional narrow CSR sidecars. Eligible when both topology_{fwd,rev}.csr are present, narrow
// (id_width==4) and carry edge_ids: then the undirected merge is the edge_id-
// keyed dedup over DISTINCT ids, which removes nothing, i.e. a pure concat
// (out(u) ++ in(u)) — byte-identical to the accessor concat path. Concat needs
// no per-node hash set, so it parallelizes trivially across node ranges and
// reads raw col_idx32 rows (no per-node Neighbors object), exploiting every
// core + the NVMe instead of the single-threaded accessor 2-pass. Reading the
// mmap'd sidecars touches no B+Tree, so no QueryContext propagation is needed.
uint64_t build_symmetric_concat_hash_(
    const fs::path&                                proj_dir,
    uint64_t                                       N,
    GQL::Projection::TopologySnapshotReader&       rf,
    GQL::Projection::TopologySnapshotReader&       rr,
    bool                                           dedup_by_node) {
    using GQL::Projection::TopologySnapshotWriter;

    // Per-row undirected merge out(u) ++ in(u). On a SIMPLE graph
    // (dedup_by_node) a u<->v mutual pair is ONE undirected neighbor, so dedup
    // by node id; on a multigraph keep every entry (pure concat) so real
    // parallel edges survive. The dedup set is per-row (O(degree)), so the bake
    // stays out-of-core and parallel across disjoint node ranges.
    auto merge_row = [dedup_by_node](const uint32_t* f, uint64_t fd,
                                     const uint32_t* r, uint64_t rd,
                                     std::vector<uint64_t>& dst,
                                     std::unordered_set<uint32_t>& seen) {
        if (!dedup_by_node) {
            for (uint64_t i = 0; i < fd; ++i) dst.push_back(f[i]);
            for (uint64_t i = 0; i < rd; ++i) dst.push_back(r[i]);
            return;
        }
        seen.clear();
        for (uint64_t i = 0; i < fd; ++i) if (seen.insert(f[i]).second) dst.push_back(f[i]);
        for (uint64_t i = 0; i < rd; ++i) if (seen.insert(r[i]).second) dst.push_back(r[i]);
    };

    // PASS 1 — row_ptr degrees. Concat degree is an O(1) ROW_PTR subtraction;
    // the dedup degree is the realized per-row merge length, computed in
    // parallel across disjoint ranges (each writes disjoint degrees[] slots).
    std::vector<uint64_t> degrees(static_cast<std::size_t>(N));
    if (!dedup_by_node) {
        for (uint64_t u = 0; u < N; ++u) degrees[u] = rf.degree(u) + rr.degree(u);
    } else {
        std::atomic<bool> failed1{false};
        std::string err1;
        std::mutex err1_mu;
        auto counter = [&](uint64_t lo, uint64_t hi) {
            try {
                std::vector<uint64_t> dst;
                std::unordered_set<uint32_t> seen;
                for (uint64_t u = lo; u < hi; ++u) {
                    dst.clear();
                    merge_row(rf.col_idx32_row(u), rf.degree(u),
                              rr.col_idx32_row(u), rr.degree(u), dst, seen);
                    degrees[u] = dst.size();
                }
            } catch (const std::exception& e) {
                std::lock_guard<std::mutex> lk(err1_mu);
                if (err1.empty()) err1 = e.what();
                failed1.store(true);
            }
        };
        unsigned W1 = std::max(1u, std::thread::hardware_concurrency());
        if (N < static_cast<uint64_t>(W1) * 4096ULL)
            W1 = std::max(1u, static_cast<unsigned>(std::max<uint64_t>(1, N / 4096ULL)));
        std::vector<std::thread> pool1;
        pool1.reserve(W1);
        const uint64_t per1 = (N + W1 - 1) / W1;
        for (unsigned w = 0; w < W1; ++w) {
            const uint64_t lo = std::min<uint64_t>(N, static_cast<uint64_t>(w) * per1);
            const uint64_t hi = std::min<uint64_t>(N, lo + per1);
            if (lo >= hi) break;
            pool1.emplace_back(counter, lo, hi);
        }
        for (auto& t : pool1) t.join();
        if (failed1.load())
            throw std::runtime_error(
                "build_symmetric_snapshot(dedup degree pass): " + err1);
    }

    TopologySnapshotWriter writer(
        proj_dir,
        std::string("topology_sym.csr"),
        std::vector<fs::path>{proj_dir / "from_to_edge.leaf",
                              proj_dir / "to_from_edge.leaf"},
        N, std::move(degrees), /*include_edge_ids=*/false,
        /*symmetric_format=*/true);

    // Worker pool sized to the machine — dynamic by available cores. Each worker
    // owns a disjoint, contiguous src range and pwrites its COL_IDX slice via the
    // parallel-safe append_subrange (no shared mutable writer state on that path).
    unsigned hw = std::thread::hardware_concurrency();
    unsigned W = std::max(1u, hw);
    // Don't oversubscribe tiny graphs.
    if (N < static_cast<uint64_t>(W) * 4096ULL) {
        W = static_cast<unsigned>(std::max<uint64_t>(1, N / 4096ULL));
        W = std::max(1u, W);
    }

    std::atomic<bool> failed{false};
    std::string err;
    std::mutex err_mu;
    auto worker = [&](uint64_t lo, uint64_t hi) {
        try {
            // Out-of-core bake: flush per row-chunk so resident RAM is
            // O(chunk edges) instead of O(range edges). On huge undirected
            // graphs the previous whole-range dst materialized the entire
            // undirected COL_IDX in heap (~M_undir * 8 B, ~26 GB on papers100M)
            // across W workers and OOMed the auto-bake before sampling even
            // started. append_subrange pwrites each sub-range at row_ptr[cs],
            // so the chunked output is byte-identical to the whole-range write.
            static const std::vector<uint64_t> kNoEids;
            constexpr uint64_t kChunkRows = 1ULL << 20;  // 1M rows per flush
            std::vector<uint64_t> dst;
            std::unordered_set<uint32_t> seen;
            for (uint64_t cs = lo; cs < hi; cs += kChunkRows) {
                const uint64_t ce = std::min<uint64_t>(hi, cs + kChunkRows);
                std::size_t cap = 0;
                for (uint64_t u = cs; u < ce; ++u) cap += rf.degree(u) + rr.degree(u);
                dst.clear();
                dst.reserve(cap);
                for (uint64_t u = cs; u < ce; ++u) {
                    merge_row(rf.col_idx32_row(u), rf.degree(u),
                              rr.col_idx32_row(u), rr.degree(u), dst, seen);
                }
                writer.append_subrange(cs, ce, dst, kNoEids);
            }
        } catch (const std::exception& e) {
            std::lock_guard<std::mutex> lk(err_mu);
            if (err.empty()) err = e.what();
            failed.store(true);
        }
    };

    std::vector<std::thread> pool;
    pool.reserve(W);
    const uint64_t per = (N + W - 1) / W;
    for (unsigned w = 0; w < W; ++w) {
        const uint64_t lo = std::min<uint64_t>(N, static_cast<uint64_t>(w) * per);
        const uint64_t hi = std::min<uint64_t>(N, lo + per);
        if (lo >= hi) break;
        pool.emplace_back(worker, lo, hi);
    }
    for (auto& t : pool) t.join();
    if (failed.load()) {
        throw std::runtime_error(
            "build_symmetric_snapshot(parallel concat): " + err);
    }

    writer.finalize();
    return writer.bytes_written();
}


// Per-row undirected merge out(u) ++ in(u). On a SIMPLE graph (dedup_by_node) a
// u<->v mutual pair is ONE undirected neighbor, so the row keeps the first
// occurrence of each node id, in order: the distinct out-neighbors, then the
// distinct in-neighbors that are not out-neighbors. On a multigraph every entry
// stays (pure concat) so real parallel edges survive.
//
// Both directional rows come from B+Tree leaves keyed (src, dst, edge_id) and
// (dst, src, edge_id), so each row is non-decreasing in node id. For sorted rows
// the first-occurrence order is computed with two pointers and no hash set: an
// out-neighbor is new when it differs from its predecessor, and an in-neighbor
// is new when it differs from its predecessor and is absent from the out-row.
// That is exactly what the per-row hash set produces, so the bytes are the same.
// A row that is not sorted (possible only when node ids of several types mix in
// one projection), or any row when `sorted_merge` is off, takes the hash set.
template <bool kEmit, class Out = std::vector<uint64_t>>
uint64_t merge_row_(const uint32_t* f, uint64_t fd, const uint32_t* r, uint64_t rd,
                    bool dedup_by_node, bool sorted_merge, Out& dst,
                    std::unordered_set<uint32_t>& seen) {
    if (!dedup_by_node) {
        if constexpr (kEmit) {
            for (uint64_t i = 0; i < fd; ++i) dst.push_back(f[i]);
            for (uint64_t i = 0; i < rd; ++i) dst.push_back(r[i]);
        }
        return fd + rd;
    }
    if (!sorted_merge || !std::is_sorted(f, f + fd) || !std::is_sorted(r, r + rd)) {
        seen.clear();
        uint64_t n = 0;
        for (uint64_t i = 0; i < fd; ++i)
            if (seen.insert(f[i]).second) { if constexpr (kEmit) dst.push_back(f[i]); ++n; }
        for (uint64_t i = 0; i < rd; ++i)
            if (seen.insert(r[i]).second) { if constexpr (kEmit) dst.push_back(r[i]); ++n; }
        return n;
    }
    uint64_t n = 0;
    for (uint64_t i = 0; i < fd; ++i) {
        if (i == 0 || f[i] != f[i - 1]) { if constexpr (kEmit) dst.push_back(f[i]); ++n; }
    }
    uint64_t j = 0;
    for (uint64_t k = 0; k < rd; ++k) {
        const uint32_t v = r[k];
        if (k > 0 && v == r[k - 1]) continue;
        while (j < fd && f[j] < v) ++j;
        if (j < fd && f[j] == v) continue;
        if constexpr (kEmit) dst.push_back(v);
        ++n;
    }
    return n;
}

// Splits [0, N) into contiguous chunks of about the same number of entries, given
// as the prefix `entries_upto(u)` of entries in rows [0, u), so a range of hub
// nodes is not left to a single thread while the others idle. Rows per chunk are
// capped so one flush never holds too many entries in RAM.
template <class Prefix>
std::vector<uint64_t> chunk_bounds_(uint64_t N, uint64_t total, unsigned workers, Prefix entries_upto) {
    const uint64_t chunks = std::max<uint64_t>(1, static_cast<uint64_t>(workers) * 16);
    const uint64_t target = std::max<uint64_t>(1, total / chunks);
    std::vector<uint64_t> bounds{0};
    uint64_t next = target;
    constexpr uint64_t kMaxRows = 1ULL << 20;
    for (uint64_t u = 0; u < N; ++u) {
        const uint64_t off = entries_upto(u + 1);
        if (off >= next || u + 1 - bounds.back() >= kMaxRows) {
            bounds.push_back(u + 1);
            next = off + target;
        }
    }
    if (bounds.back() != N) bounds.push_back(N);
    return bounds;
}

// Runs fn(lo, hi) over every chunk with a pool of `workers` threads that take the
// chunks in order; the first exception is rethrown after all threads join.
template <class Fn>
void for_each_chunk_(const std::vector<uint64_t>& bounds, unsigned workers, Fn fn,
                     const char* what) {
    std::atomic<std::size_t> next{0};
    std::atomic<bool> failed{false};
    std::string err;
    std::mutex err_mu;
    auto run = [&]() {
        try {
            for (;;) {
                const std::size_t c = next.fetch_add(1);
                if (c + 1 >= bounds.size() || failed.load()) return;
                fn(bounds[c], bounds[c + 1]);
            }
        } catch (const std::exception& e) {
            std::lock_guard<std::mutex> lk(err_mu);
            if (err.empty()) err = e.what();
            failed.store(true);
        }
    };
    std::vector<std::thread> pool;
    pool.reserve(workers);
    for (unsigned w = 0; w < workers; ++w) pool.emplace_back(run);
    for (auto& t : pool) t.join();
    if (failed.load()) throw std::runtime_error(std::string(what) + ": " + err);
}

unsigned bake_workers_(uint64_t N) {
    unsigned W = std::max(1u, std::thread::hardware_concurrency());
    if (N < static_cast<uint64_t>(W) * 4096ULL)
        W = std::max(1u, static_cast<unsigned>(std::max<uint64_t>(1, N / 4096ULL)));
    return W;
}

// SORTED-MERGE PATH — parallel bake from the two directional narrow CSR sidecars
// with the two-pointer merge, over chunks of equal edge count handed out
// dynamically. Reading the mmap'd sidecars touches no B+Tree, so no QueryContext
// propagation is needed.
uint64_t build_symmetric_concat_parallel_(
    const fs::path&                                proj_dir,
    uint64_t                                       N,
    GQL::Projection::TopologySnapshotReader&       rf,
    GQL::Projection::TopologySnapshotReader&       rr,
    bool                                           dedup_by_node) {
    using GQL::Projection::TopologySnapshotWriter;

    const unsigned W = bake_workers_(N);
    const uint64_t* rp_f = rf.row_ptr_base();
    const uint64_t* rp_r = rr.row_ptr_base();
    const std::vector<uint64_t> bounds = chunk_bounds_(N, rp_f[N] + rp_r[N], W,
        [&](uint64_t u) { return rp_f[u] + rp_r[u]; });

    // PASS 1 — the merged degree of every row (each chunk writes its own slots).
    std::vector<uint64_t> degrees(static_cast<std::size_t>(N));
    for_each_chunk_(bounds, W, [&](uint64_t lo, uint64_t hi) {
        std::vector<uint64_t> none;
        std::unordered_set<uint32_t> seen;
        for (uint64_t u = lo; u < hi; ++u) {
            degrees[u] = merge_row_<false>(rf.col_idx32_row(u), rf.degree(u),
                                           rr.col_idx32_row(u), rr.degree(u),
                                           dedup_by_node, true, none, seen);
        }
    }, "build_symmetric_snapshot(dedup degree pass)");

    TopologySnapshotWriter writer(
        proj_dir,
        std::string("topology_sym.csr"),
        std::vector<fs::path>{proj_dir / "from_to_edge.leaf",
                              proj_dir / "to_from_edge.leaf"},
        N, std::move(degrees), /*include_edge_ids=*/false,
        /*symmetric_format=*/true);

    // PASS 2 — each chunk merges its rows and pwrites its COL_IDX slice through
    // the parallel-safe append_subrange; resident RAM is one chunk per thread.
    for_each_chunk_(bounds, W, [&](uint64_t lo, uint64_t hi) {
        static const std::vector<uint64_t> kNoEids;
        std::vector<uint64_t> dst;
        std::unordered_set<uint32_t> seen;
        std::size_t cap = 0;
        for (uint64_t u = lo; u < hi; ++u) cap += rf.degree(u) + rr.degree(u);
        dst.reserve(cap);
        for (uint64_t u = lo; u < hi; ++u) {
            merge_row_<true>(rf.col_idx32_row(u), rf.degree(u),
                             rr.col_idx32_row(u), rr.degree(u),
                             dedup_by_node, true, dst, seen);
        }
        writer.append_subrange(lo, hi, dst, kNoEids);
    }, "build_symmetric_snapshot(parallel concat)");

    writer.finalize();
    return writer.bytes_written();
}

// LEAF PATH — parallel bake from the two edge-index leaves, for a projection with
// no directional sidecars. from_to_edge.leaf holds (src, dst, edge_id) and
// to_from_edge.leaf holds (dst, src, edge_id), both sorted, so a range of source
// nodes reads the same out-rows and in-rows, in the same order, that the
// directional sidecars would hold, and the merge writes the same bytes as the
// sidecar paths. Pass 1 reads both leaves for the degrees, pass 2 reads them again
// and writes. Returns false, having written nothing, when the leaves are not in
// the BITSET layout or the two leaves disagree on the number of records.
bool build_symmetric_from_leaves_(GQL::ProjectionStorage& storage,
                                  const fs::path& proj_dir, uint64_t N,
                                  bool sorted_merge, uint64_t* bytes) {
    using GQL::Projection::LeafRowReader;
    using GQL::Projection::TopologySnapshotWriter;

    if (N == 0
        || storage.get_leaf_format() != BPT::LeafFormat::BITSET
        || storage.get_graph_storage() != BPT::GraphStorage::BTREE) {
        return false;
    }
    const fs::path fwd_leaf = proj_dir / "from_to_edge.leaf";
    const fs::path rev_leaf = proj_dir / "to_from_edge.leaf";
    std::error_code ec;
    if (!fs::exists(fwd_leaf, ec) || !fs::exists(rev_leaf, ec)) return false;

    const LeafRowReader lf(fwd_leaf);
    const LeafRowReader lr(rev_leaf);
    const bool dedup_by_node = !storage.has_parallel_edges();
    const unsigned W = bake_workers_(N);

    // PASS 1 — uniform node chunks handed out in order, so the threads sweep
    // both files roughly front to back.
    std::vector<uint64_t> bounds1{0};
    {
        const uint64_t step =
            std::max<uint64_t>(1, N / (static_cast<uint64_t>(W) * 64));
        for (uint64_t u = step; u < N; u += step) bounds1.push_back(u);
        bounds1.push_back(N);
    }
    std::vector<uint64_t> degrees(static_cast<std::size_t>(N));
    std::atomic<uint64_t> total_f{0};
    std::atomic<uint64_t> total_r{0};
    for_each_chunk_(bounds1, W, [&](uint64_t lo, uint64_t hi) {
        std::vector<uint64_t> of, orr, none;
        std::vector<uint32_t> f, r;
        std::unordered_set<uint32_t> seen;
        lf.read_rows(lo, hi, of, f);
        lr.read_rows(lo, hi, orr, r);
        total_f.fetch_add(f.size(), std::memory_order_relaxed);
        total_r.fetch_add(r.size(), std::memory_order_relaxed);
        for (uint64_t u = lo; u < hi; ++u) {
            const std::size_t i = static_cast<std::size_t>(u - lo);
            degrees[u] = merge_row_<false>(f.data() + of[i], of[i + 1] - of[i],
                                           r.data() + orr[i], orr[i + 1] - orr[i],
                                           dedup_by_node, sorted_merge, none, seen);
        }
    }, "build_symmetric_snapshot(leaf degree pass)");

    if (total_f.load() != total_r.load()) {
        std::cerr << "build_symmetric_snapshot: from_to_edge.leaf holds "
                  << total_f.load() << " records and to_from_edge.leaf "
                  << total_r.load() << "; baking from the B+Tree instead\n";
        return false;
    }

    uint64_t total = 0;
    std::vector<uint64_t> upto(static_cast<std::size_t>(N) + 1, 0);
    for (uint64_t u = 0; u < N; ++u) { total += degrees[u]; upto[u + 1] = total; }
    const std::vector<uint64_t> bounds2 = chunk_bounds_(N, total, W,
        [&](uint64_t u) { return upto[u]; });
    std::vector<uint64_t>().swap(upto);

    TopologySnapshotWriter writer(
        proj_dir,
        std::string("topology_sym.csr"),
        std::vector<fs::path>{fwd_leaf, rev_leaf},
        N, std::move(degrees), /*include_edge_ids=*/false,
        /*symmetric_format=*/true);
    const std::vector<uint64_t>& row_ptr = writer.row_ptr();

    // PASS 2 — each chunk reads its rows again, merges them and pwrites its
    // COL_IDX slice through append_subrange.
    for_each_chunk_(bounds2, W, [&](uint64_t lo, uint64_t hi) {
        static const std::vector<uint64_t> kNoEids;
        std::vector<uint64_t> of, orr, dst;
        std::vector<uint32_t> f, r;
        std::unordered_set<uint32_t> seen;
        lf.read_rows(lo, hi, of, f);
        lr.read_rows(lo, hi, orr, r);
        dst.reserve(static_cast<std::size_t>(row_ptr[hi] - row_ptr[lo]));
        for (uint64_t u = lo; u < hi; ++u) {
            const std::size_t i = static_cast<std::size_t>(u - lo);
            merge_row_<true>(f.data() + of[i], of[i + 1] - of[i],
                             r.data() + orr[i], orr[i + 1] - orr[i],
                             dedup_by_node, sorted_merge, dst, seen);
        }
        writer.append_subrange(lo, hi, dst, kNoEids);
    }, "build_symmetric_snapshot(leaf concat)");

    writer.finalize();
    *bytes = writer.bytes_written();
    std::cerr << "build_symmetric_snapshot: baked from the edge-index leaves ("
              << W << " threads, " << (dedup_by_node ? "simple graph" : "multigraph")
              << ", " << (sorted_merge ? "sorted merge" : "hash-set merge") << ")\n";
    return true;
}

// LEAF PATH, ONE PASS — the same bake as build_symmetric_from_leaves_, reading
// each leaf once. The COL_IDX offset of the slice depends only on N, so the
// writer is opened before any degree is known, with ROW_PTR deferred. Chunks of
// nodes are handed out in order; a thread reads a chunk's rows from both
// leaves, merges them into its own buffer and records the chunk's entry count.
// Once every earlier chunk has its count, the chunk's position in COL_IDX is
// their sum, and the buffer is written there. Offsets are assigned in chunk
// order by whichever thread completes the frontier, and a thread may run at
// most kWindow chunks ahead of it, which bounds the buffers held in RAM. Each
// row is merged by merge_row_ exactly as in the two-pass bake and lands at the
// same offset, so the bytes are the same. Returns false when the leaves are
// not in the BITSET layout or disagree on the number of records, and then the
// unfinished file is removed and nothing is written.
bool build_symmetric_from_leaves_one_pass_(GQL::ProjectionStorage& storage,
                                           const fs::path& proj_dir, uint64_t N,
                                           bool sorted_merge, uint64_t* bytes) {
    using GQL::Projection::LeafRowReader;
    using GQL::Projection::TopologySnapshotWriter;

    if (N == 0
        || storage.get_leaf_format() != BPT::LeafFormat::BITSET
        || storage.get_graph_storage() != BPT::GraphStorage::BTREE) {
        return false;
    }
    const fs::path fwd_leaf = proj_dir / "from_to_edge.leaf";
    const fs::path rev_leaf = proj_dir / "to_from_edge.leaf";
    std::error_code ec;
    if (!fs::exists(fwd_leaf, ec) || !fs::exists(rev_leaf, ec)) return false;

    const LeafRowReader lf(fwd_leaf);
    const LeafRowReader lr(rev_leaf);
    const bool dedup_by_node = !storage.has_parallel_edges();
    const unsigned W = bake_workers_(N);

    // The same uniform chunks as the first pass of the two-pass bake.
    std::vector<uint64_t> bounds{0};
    {
        const uint64_t step =
            std::max<uint64_t>(1, N / (static_cast<uint64_t>(W) * 64));
        for (uint64_t u = step; u < N; u += step) bounds.push_back(u);
        bounds.push_back(N);
    }
    const std::size_t C = bounds.size() - 1;
    const std::size_t kWindow = static_cast<std::size_t>(W) * 4;

    TopologySnapshotWriter writer(
        proj_dir,
        std::string("topology_sym.csr"),
        std::vector<fs::path>{fwd_leaf, rev_leaf},
        N, TopologySnapshotWriter::DeferredRowPtr{},
        /*symmetric_format=*/true);

    std::vector<uint64_t> degrees(static_cast<std::size_t>(N));
    std::vector<std::vector<uint32_t>> pending(C);
    std::vector<char> ready(C, 0);
    std::size_t frontier = 0;       // first chunk without an assigned offset
    uint64_t    assigned = 0;       // entries in chunks [0, frontier)
    std::mutex mu;
    std::condition_variable cv;
    std::atomic<std::size_t> next{0};
    std::atomic<bool> failed{false};
    std::atomic<uint64_t> total_f{0};
    std::atomic<uint64_t> total_r{0};
    std::string err;

    auto run = [&]() {
        try {
            std::vector<uint64_t> of, orr;
            std::vector<uint32_t> f, r;
            std::unordered_set<uint32_t> seen;
            struct Job { uint64_t offset; std::vector<uint32_t> data; };
            std::vector<Job> jobs;
            for (;;) {
                const std::size_t c = next.fetch_add(1);
                if (c >= C) return;
                {
                    std::unique_lock<std::mutex> lk(mu);
                    cv.wait(lk, [&] { return c < frontier + kWindow || failed.load(); });
                }
                if (failed.load()) return;
                const uint64_t lo = bounds[c], hi = bounds[c + 1];
                lf.read_rows(lo, hi, of, f);
                lr.read_rows(lo, hi, orr, r);
                total_f.fetch_add(f.size(), std::memory_order_relaxed);
                total_r.fetch_add(r.size(), std::memory_order_relaxed);
                std::vector<uint32_t> out;
                out.reserve(f.size() + r.size());
                for (uint64_t u = lo; u < hi; ++u) {
                    const std::size_t i = static_cast<std::size_t>(u - lo);
                    const std::size_t before = out.size();
                    merge_row_<true>(f.data() + of[i], of[i + 1] - of[i],
                                     r.data() + orr[i], orr[i + 1] - orr[i],
                                     dedup_by_node, sorted_merge, out, seen);
                    degrees[u] = out.size() - before;
                }
                jobs.clear();
                {
                    std::lock_guard<std::mutex> lk(mu);
                    pending[c] = std::move(out);
                    ready[c] = 1;
                    while (frontier < C && ready[frontier]) {
                        const uint64_t n = pending[frontier].size();
                        jobs.push_back(Job{assigned, std::move(pending[frontier])});
                        assigned += n;
                        ++frontier;
                    }
                }
                if (!jobs.empty()) cv.notify_all();
                for (auto& j : jobs) {
                    writer.append_narrow_at(j.offset, j.data.data(), j.data.size());
                    std::vector<uint32_t>().swap(j.data);
                }
            }
        } catch (const std::exception& e) {
            {
                std::lock_guard<std::mutex> lk(mu);
                if (err.empty()) err = e.what();
                failed.store(true);
            }
            cv.notify_all();
        }
    };
    std::vector<std::thread> pool;
    pool.reserve(W);
    for (unsigned w = 0; w < W; ++w) pool.emplace_back(run);
    for (auto& t : pool) t.join();
    if (failed.load()) {
        throw std::runtime_error("build_symmetric_snapshot(leaf one pass): " + err);
    }

    if (total_f.load() != total_r.load()) {
        std::cerr << "build_symmetric_snapshot: from_to_edge.leaf holds "
                  << total_f.load() << " records and to_from_edge.leaf "
                  << total_r.load() << "; baking from the B+Tree instead\n";
        return false;
    }

    writer.finalize_deferred(std::move(degrees));
    *bytes = writer.bytes_written();
    std::cerr << "build_symmetric_snapshot: read each edge-index leaf once ("
              << C << " chunks)\n";
    std::cerr << "build_symmetric_snapshot: baked from the edge-index leaves ("
              << W << " threads, " << (dedup_by_node ? "simple graph" : "multigraph")
              << ", " << (sorted_merge ? "sorted merge" : "hash-set merge") << ")\n";
    return true;
}

}  // namespace

uint64_t build_symmetric_snapshot(GQL::ProjectionStorage& storage,
                                  bool verify, uint64_t verify_sample,
                                  bool* refused) {
    using GQL::Projection::TopologySnapshotWriter;
    using GQL::Projection::TopologySnapshotReader;
    *refused = false;

    if (storage.get_from_to_edge_index() == nullptr
        || storage.get_to_from_edge_index() == nullptr) {
        throw std::runtime_error(
            "build_symmetric_snapshot: both FROM_TO_EDGE and TO_FROM_EDGE "
            "indexes must be open to build topology_sym.csr");
    }

    const uint64_t N = storage.get_node_count();
    const fs::path proj_dir = storage.get_projection_dir();
    // Two-pointer merge over edge-balanced chunks; off restores the per-row hash
    // set over one contiguous range per thread. Both write the same bytes.
    static const bool sorted_merge = Ablation::flag("MDB_GNN_SYMMETRIC_SORTED_MERGE", true);

    // FAST PATH: both directional narrow sidecars present + carrying edge_ids =>
    // the merge is a pure concat (distinct edge_ids remove nothing) => parallel.
    {
        auto rf = TopologySnapshotReader::open(
            proj_dir, TopologySnapshotReader::Direction::FORWARD);
        auto rr = TopologySnapshotReader::open(
            proj_dir, TopologySnapshotReader::Direction::REVERSE);
        const bool fast =
            rf.has_data() && rr.has_data()
            && rf.id_width() == 4 && rr.id_width() == 4
            && rf.num_nodes() == N && rr.num_nodes() == N
            && (rf.has_edge_ids() || rr.has_edge_ids());
        if (fast) {
            // PRESERVE duplicate (parallel) neighbors ONLY on a genuine
            // multigraph; a simple graph node-id dedups its mutual edges.
            const bool is_multigraph = storage.has_parallel_edges();
            return sorted_merge
                ? build_symmetric_concat_parallel_(proj_dir, N, rf, rr,
                                                   /*dedup_by_node=*/!is_multigraph)
                : build_symmetric_concat_hash_(proj_dir, N, rf, rr,
                                               /*dedup_by_node=*/!is_multigraph);
        }
    }

    // LEAF PATH: no directional sidecars, so read the two edge-index leaves in
    // parallel. Skipped when a self-verify is asked for, which the B+Tree path
    // below performs.
    // Part of the symmetric slice inside graph_project: off restores the B+Tree
    // fallback for a projection without directional sidecars.
    static const bool from_leaves = Ablation::flag("MDB_PROJECTION_SYMMETRIC_SLICE", true);
    if (!verify && from_leaves) {
        // Each leaf read once, with ROW_PTR written at the end; off restores the
        // degree pass followed by a second read of both leaves. The one-pass
        // writer needs the narrow layout, so N >= 2^32 keeps the two passes.
        static const bool one_pass = Ablation::flag("MDB_PROJECTION_SYMMETRIC_SINGLE_PASS", true);
        uint64_t bytes = 0;
        const bool baked = (one_pass && N < (uint64_t{1} << 32))
            ? build_symmetric_from_leaves_one_pass_(storage, proj_dir, N, sorted_merge, &bytes)
            : build_symmetric_from_leaves_(storage, proj_dir, N, sorted_merge, &bytes);
        if (baked) return bytes;
    }

    // FALLBACK: accessor 2-pass — handles node-id dedup (no real edge_ids) and
    // the no-sidecar / B+Tree case. Single-threaded, but always correct.
    TopologyAccessor acc(storage);
    Neighbors out_n, in_n;
    std::vector<uint64_t> out_dst, out_eid, in_dst, in_eid, m_dst, m_eid;

    auto fetch = [&](uint64_t u) {
        acc.get_out_neighbors_into(ObjectId{u}, out_n);
        acc.get_in_neighbors_into(ObjectId{u}, in_n);
        out_dst.clear(); out_eid.clear(); in_dst.clear(); in_eid.clear();
        for (auto& x : out_n.node_ids) out_dst.push_back(x.id);
        for (auto& x : out_n.edge_ids) out_eid.push_back(x.id);
        for (auto& x : in_n.node_ids)  in_dst.push_back(x.id);
        for (auto& x : in_n.edge_ids)  in_eid.push_back(x.id);
    };
    // PRESERVE parallel edges only on a true multigraph; a simple graph
    // (even with real edge_ids) node-id dedups its mutual edges. Computed once
    // over the from_to B+Tree.
    const bool is_multigraph = storage.has_parallel_edges();

    std::vector<uint64_t> degrees(N, 0);
    for (uint64_t u = 0; u < N; ++u) {
        fetch(u);
        degrees[u] = GQL::Projection::merge_symmetric_row(
            out_dst, out_eid, in_dst, in_eid, is_multigraph, m_dst, m_eid);
    }

    TopologySnapshotWriter writer(
        proj_dir,
        std::string("topology_sym.csr"),
        std::vector<fs::path>{proj_dir / "from_to_edge.leaf",
                              proj_dir / "to_from_edge.leaf"},
        N, std::move(degrees), /*include_edge_ids=*/false,
        /*symmetric_format=*/true);

    std::mt19937_64 vrng(0xC0FFEE);
    for (uint64_t u = 0; u < N; ++u) {
        fetch(u);
        GQL::Projection::merge_symmetric_row(
            out_dst, out_eid, in_dst, in_eid, is_multigraph, m_dst, m_eid);
        for (uint64_t d : m_dst) {
            writer.append_edge(ObjectId{u},
                               ObjectId{d & ObjectId::VALUE_MASK}, ObjectId{});
        }
        const bool check = verify
            && (N <= 10'000'000ULL || (vrng() % N) < verify_sample);
        if (check) {
            Neighbors live;
            acc.get_neighbors_into(ObjectId{u},
                                   EdgeOrientation::UNDIRECTED, live);
            if (live.node_ids.size() != m_dst.size()) {
                throw std::runtime_error(
                    "build_symmetric_snapshot: self-verify degree mismatch at "
                    "node " + std::to_string(u));
            }
            for (std::size_t i = 0; i < m_dst.size(); ++i) {
                if ((live.node_ids[i].id & ObjectId::VALUE_MASK)
                    != (m_dst[i] & ObjectId::VALUE_MASK)) {
                    throw std::runtime_error(
                        "build_symmetric_snapshot: self-verify node mismatch at "
                        "node " + std::to_string(u));
                }
            }
        }
    }
    writer.finalize();
    return writer.bytes_written();
}

}  // namespace mdb::gnn
