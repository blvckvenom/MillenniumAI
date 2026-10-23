#include "gnn/projection/symmetric_snapshot_builder.h"

#include <algorithm>
#include <atomic>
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

namespace fs = std::filesystem;

namespace mdb::gnn {

namespace {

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
// That is exactly what the per-row hash set produced, so the bytes are the same.
// A row that is not sorted (possible only when node ids of several types mix in
// one projection) takes the hash-set merge, as before.
template <bool kEmit>
uint64_t merge_row_(const uint32_t* f, uint64_t fd, const uint32_t* r, uint64_t rd,
                    bool dedup_by_node, std::vector<uint64_t>& dst,
                    std::unordered_set<uint32_t>& seen) {
    if (!dedup_by_node) {
        if constexpr (kEmit) {
            for (uint64_t i = 0; i < fd; ++i) dst.push_back(f[i]);
            for (uint64_t i = 0; i < rd; ++i) dst.push_back(r[i]);
        }
        return fd + rd;
    }
    if (!std::is_sorted(f, f + fd) || !std::is_sorted(r, r + rd)) {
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

// Splits [0, N) into contiguous chunks of about the same number of directional
// entries (out-degree plus in-degree), so a range of hub nodes is not left to a
// single thread while the others idle. Chunks are handed out dynamically.
std::vector<uint64_t> chunk_bounds_by_edges_(uint64_t N, const uint64_t* rp_f,
                                             const uint64_t* rp_r, unsigned workers) {
    const uint64_t total = rp_f[N] + rp_r[N];
    const uint64_t chunks = std::max<uint64_t>(1, static_cast<uint64_t>(workers) * 16);
    const uint64_t target = std::max<uint64_t>(1, total / chunks);
    std::vector<uint64_t> bounds{0};
    uint64_t next = target;
    // Rows per chunk are capped so one flush never holds too many entries in RAM.
    constexpr uint64_t kMaxRows = 1ULL << 20;
    for (uint64_t u = 0; u < N; ++u) {
        const uint64_t off = rp_f[u + 1] + rp_r[u + 1];
        if (off >= next || u + 1 - bounds.back() >= kMaxRows) {
            bounds.push_back(u + 1);
            next = off + target;
        }
    }
    if (bounds.back() != N) bounds.push_back(N);
    return bounds;
}

// Runs fn(lo, hi) over every chunk with a pool of `workers` threads; the first
// exception is rethrown after all threads join.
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

// FAST PATH — parallel bake straight from the two directional narrow CSR
// sidecars. Eligible when both topology_{fwd,rev}.csr are present, narrow
// (id_width==4) and carry edge_ids. Reading the mmap'd sidecars touches no
// B+Tree, so no QueryContext propagation is needed.
uint64_t build_symmetric_concat_parallel_(
    const fs::path&                                proj_dir,
    uint64_t                                       N,
    GQL::Projection::TopologySnapshotReader&       rf,
    GQL::Projection::TopologySnapshotReader&       rr,
    bool                                           dedup_by_node) {
    using GQL::Projection::TopologySnapshotWriter;

    const unsigned W = bake_workers_(N);
    const std::vector<uint64_t> bounds =
        chunk_bounds_by_edges_(N, rf.row_ptr_base(), rr.row_ptr_base(), W);

    // PASS 1 — the merged degree of every row (each chunk writes its own slots).
    std::vector<uint64_t> degrees(static_cast<std::size_t>(N));
    for_each_chunk_(bounds, W, [&](uint64_t lo, uint64_t hi) {
        std::vector<uint64_t> none;
        std::unordered_set<uint32_t> seen;
        for (uint64_t u = lo; u < hi; ++u) {
            degrees[u] = merge_row_<false>(rf.col_idx32_row(u), rf.degree(u),
                                           rr.col_idx32_row(u), rr.degree(u),
                                           dedup_by_node, none, seen);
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
                             dedup_by_node, dst, seen);
        }
        writer.append_subrange(lo, hi, dst, kNoEids);
    }, "build_symmetric_snapshot(parallel concat)");

    writer.finalize();
    return writer.bytes_written();
}

// Whether the projection has two distinct edges with the same (src, dst). The
// forward sidecar lists each node's out-edges in B+Tree order (dst, edge_id), so
// a parallel edge is two equal adjacent entries in a row: the same answer as the
// single-threaded B+Tree scan of detect_parallel_edges, read in parallel from
// the mmap'd sidecar. Returns -1 when a row is not sorted, so the caller falls
// back to the B+Tree scan.
int has_parallel_edges_in_sidecar_(GQL::Projection::TopologySnapshotReader& rf,
                                   GQL::Projection::TopologySnapshotReader& rr,
                                   uint64_t N) {
    const unsigned W = bake_workers_(N);
    const std::vector<uint64_t> bounds =
        chunk_bounds_by_edges_(N, rf.row_ptr_base(), rr.row_ptr_base(), W);
    std::atomic<bool> parallel{false};
    std::atomic<bool> unsorted{false};
    for_each_chunk_(bounds, W, [&](uint64_t lo, uint64_t hi) {
        for (uint64_t u = lo; u < hi && !parallel.load(std::memory_order_relaxed)
                                     && !unsorted.load(std::memory_order_relaxed); ++u) {
            const uint32_t* f = rf.col_idx32_row(u);
            const uint64_t fd = rf.degree(u);
            for (uint64_t i = 1; i < fd; ++i) {
                if (f[i] < f[i - 1]) { unsorted.store(true); return; }
                if (f[i] == f[i - 1]) { parallel.store(true); return; }
            }
        }
    }, "build_symmetric_snapshot(parallel-edge scan)");
    if (unsorted.load()) return -1;
    return parallel.load() ? 1 : 0;
}

// Chunks of [0, N) with about the same number of merged entries, from the
// slice's own degrees; rows per chunk are capped as in chunk_bounds_by_edges_.
std::vector<uint64_t> chunk_bounds_by_degrees_(const std::vector<uint64_t>& degrees,
                                               unsigned workers) {
    const uint64_t N = degrees.size();
    uint64_t total = 0;
    for (uint64_t d : degrees) total += d;
    const uint64_t chunks = std::max<uint64_t>(1, static_cast<uint64_t>(workers) * 16);
    const uint64_t target = std::max<uint64_t>(1, total / chunks);
    std::vector<uint64_t> bounds{0};
    uint64_t next = target, off = 0;
    constexpr uint64_t kMaxRows = 1ULL << 20;
    for (uint64_t u = 0; u < N; ++u) {
        off += degrees[u];
        if (off >= next || u + 1 - bounds.back() >= kMaxRows) {
            bounds.push_back(u + 1);
            next = off + target;
        }
    }
    if (bounds.back() != N) bounds.push_back(N);
    return bounds;
}

// Parallel bake from the two edge-index leaves, for a projection that has no
// directional sidecars. from_to_edge.leaf holds (src, dst, edge_id) and
// to_from_edge.leaf holds (dst, src, edge_id), both sorted, so a range of
// source nodes reads the same out-rows and in-rows, in the same order, that the
// directional sidecars would hold: the merge, the parallel-edge test and the
// bytes written are those of the fast path. Pass 1 reads both leaves for the
// degrees, pass 2 reads them again and writes; nothing else is written.
// Returns false, having written nothing, when the leaves are not in the BITSET
// layout or the two leaves disagree on the number of records.
bool build_symmetric_from_leaves_(GQL::ProjectionStorage& storage,
                                  const fs::path& proj_dir, uint64_t N,
                                  uint64_t* bytes) {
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
    const unsigned W = bake_workers_(N);

    // PASS 1 — uniform node chunks handed out in order, so the threads sweep
    // both files roughly front to back. Each row yields its deduplicated and
    // its concatenated degree, and the out-row is checked for parallel edges.
    std::vector<uint64_t> bounds1{0};
    {
        const uint64_t step =
            std::max<uint64_t>(1, N / (static_cast<uint64_t>(W) * 64));
        for (uint64_t u = step; u < N; u += step) bounds1.push_back(u);
        bounds1.push_back(N);
    }
    std::vector<uint64_t> deg_dedup(static_cast<std::size_t>(N));
    std::vector<uint64_t> deg_concat(static_cast<std::size_t>(N));
    std::atomic<bool> parallel{false};
    std::atomic<bool> unsorted{false};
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
        bool par = false, uns = false;
        for (uint64_t u = lo; u < hi; ++u) {
            const std::size_t i = static_cast<std::size_t>(u - lo);
            const uint32_t* fp = f.data() + of[i];
            const uint64_t fd = of[i + 1] - of[i];
            const uint32_t* rp = r.data() + orr[i];
            const uint64_t rd = orr[i + 1] - orr[i];
            for (uint64_t k = 1; k < fd; ++k) {
                if (fp[k] < fp[k - 1]) uns = true;
                else if (fp[k] == fp[k - 1]) par = true;
            }
            deg_concat[u] = fd + rd;
            deg_dedup[u] = merge_row_<false>(fp, fd, rp, rd, /*dedup_by_node=*/true,
                                             none, seen);
        }
        if (par) parallel.store(true, std::memory_order_relaxed);
        if (uns) unsorted.store(true, std::memory_order_relaxed);
    }, "build_symmetric_snapshot(leaf degree pass)");

    if (total_f.load() != total_r.load()) {
        std::cerr << "build_symmetric_snapshot: from_to_edge.leaf holds "
                  << total_f.load() << " records and to_from_edge.leaf "
                  << total_r.load() << "; baking from the B+Tree instead\n";
        return false;
    }

    // Same decision as the fast path: a row out of order sends the question to
    // the single-threaded B+Tree scan.
    const bool is_multigraph = unsorted.load()
        ? GQL::Projection::detect_parallel_edges(storage.get_from_to_edge_index(), N)
        : parallel.load();
    std::vector<uint64_t> degrees = is_multigraph ? std::move(deg_concat)
                                                  : std::move(deg_dedup);
    std::vector<uint64_t>().swap(is_multigraph ? deg_dedup : deg_concat);

    const std::vector<uint64_t> bounds2 = chunk_bounds_by_degrees_(degrees, W);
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
                             !is_multigraph, dst, seen);
        }
        writer.append_subrange(lo, hi, dst, kNoEids);
    }, "build_symmetric_snapshot(leaf concat)");

    writer.finalize();
    *bytes = writer.bytes_written();
    std::cerr << "build_symmetric_snapshot: baked from the edge-index leaves ("
              << W << " threads, " << (is_multigraph ? "multigraph" : "simple graph")
              << ")\n";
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
            // multigraph; a simple graph node-id dedups its mutual edges. The
            // forward sidecar answers this in parallel; an unsorted row sends the
            // question back to the single-threaded B+Tree scan.
            const int in_sidecar = has_parallel_edges_in_sidecar_(rf, rr, N);
            const bool is_multigraph = in_sidecar >= 0
                ? in_sidecar == 1
                : GQL::Projection::detect_parallel_edges(
                      storage.get_from_to_edge_index(), N);
            return build_symmetric_concat_parallel_(
                proj_dir, N, rf, rr, /*dedup_by_node=*/!is_multigraph);
        }
    }

    // LEAF PATH: no directional sidecars, so read the two edge-index leaves in
    // parallel. Skipped when a self-verify is asked for, which the B+Tree path
    // below performs.
    if (!verify) {
        uint64_t bytes = 0;
        if (build_symmetric_from_leaves_(storage, proj_dir, N, &bytes)) {
            return bytes;
        }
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
    const bool is_multigraph = GQL::Projection::detect_parallel_edges(
        storage.get_from_to_edge_index(), N);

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
