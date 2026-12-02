/**
 * @file sorter_dispatch.cc
 * @brief Implementation of the projection sorter dispatch facade.
 *
 * See sorter_dispatch.h for design rationale, including the signature
 * adaptation versus the original plan (we accept a `build_from_sorter`
 * callback rather than a non-existent static API).
 */

#include "graph_models/gql/projection/sorter_dispatch.h"

#include <cstdlib>
#include <filesystem>
#include <mutex>
#include <string>

#if defined(__GLIBC__)
#include <malloc.h>
#endif

#include "graph_models/gql/projection/external_record_sort.h"
#include "graph_models/gql/projection/radix_partition_sort.h"
#include "graph_models/gql/projection/streaming_record_buffer.h"
#include "misc/ablation_registry.h"
#include "storage/index/bplus_tree/bpt_mem_import.h"

namespace GQL {

namespace {

// Cached backend, set once on first call.
SorterBackend cached_backend_ = SorterBackend::CLASSIC;
std::once_flag cached_backend_flag_;

void init_cached_backend() {
    // Which backend sorted the indexes decided an entire measurement campaign,
    // and until now the run left no record of it: the only trace was that the
    // RADIX path prints [RADIX] lines from another file, so the CLASSIC arm was
    // identified by the ABSENCE of output. Resolving through the registry makes
    // the arm a stated fact instead of an inference.
    //
    // Truth rule is unchanged: only "radix" selects RADIX, everything else is
    // CLASSIC. What is new is that "radxi" is now reported as unrecognised
    // rather than silently reading as the default.
    const std::string v = Ablation::choice("MDB_PROJECTION_SORTER", "classic",
                                           {"classic", "radix"});
    cached_backend_ = (v == "radix") ? SorterBackend::RADIX
                                     : SorterBackend::CLASSIC;
}

/**
 * @brief CLASSIC-backend write helper for CSR-hybrid graph storage on edge indexes.
 *
 * Invoked only when the caller requests CSR_HYBRID on an edge-index
 * (Record<3>). In CSR-hybrid storage the B+Tree leaf pages themselves carry
 * the CSR layout: each leaf groups all out-neighbors of a source node into a
 * v3 chain-head page plus optional continuation pages, rather than storing
 * individual (src, dst, edge_id) tuples in the standard BITSET/DELTA_VARINT
 * format. Drains the populated `sorter` in key order and streams each
 * record through `BPTLeafCSRWriter<N>`, which groups by record[0] (src) and
 * emits those v3 chain-head + continuation pages. A trivial (key_count=0)
 * root directory page is written alongside — lookups route unconditionally
 * to leaf 0 and walk the `next_leaf` chain to locate the target src. This
 * layout is correctness-first; dir-keyed routing that narrows to the
 * specific chain-head page is a future optimization.
 *
 * The writer's `append()` contract requires records sorted by record[0]
 * (src) — this matches the sorter's output. A return value of `unique_count`
 * is used as the post-dedup row count; CSR deduplication at the writer
 * level is a design deferral (see bpt_mem_import.h class comment), so the
 * streaming loop runs a single-record adjacent-equals check on the full
 * Record<N> to preserve the B+Tree invariant that identical records are
 * collapsed.
 */
template<std::size_t N>
std::size_t build_index_csr_from_sorter_(
    ExternalRecordSort<N>&                           sorter,
    const std::string&                               index_base_path,
    typename Projection::SortedRunFilter<N>::Widths  widths,
    Projection::IndexBuildStats*                     stats_out)
{
    // Enable the parallel edge_id stream for N == 3 edge indexes
    // (FROM_TO_EDGE / TO_FROM_EDGE). For N < 3 there is no third field to
    // emit, so the flag collapses to false inside the writer. Storing
    // edge_ids alongside the dst stream in the v3 CSR leaf ensures that
    // count(e) queries and other edge_id-dependent MATCH patterns return
    // the same cardinality under graphStorage: CSR_HYBRID as they do under
    // the standard BTREE layout.
    constexpr bool emit_edge_ids = (N >= 3);
    BPTLeafCSRWriter<N> leaf_writer(index_base_path + ".leaf",
                                     emit_edge_ids);
    // Dtor emits a single empty root dir page (key_count=0, children[0]=0).
    // With the CSR leaf chain walked via next_leaf from page 0, any
    // search_leaf(min) lands at leaf 0 and the forward chain covers the
    // rest — preserving correctness at the cost of an O(num_pages) scan
    // per range lookup. Proper src-keyed dir entries that narrow the search
    // to the specific chain-head page are a future performance optimization.
    BPTDirWriter<N>  dir_writer(index_base_path + ".dir");

    if (sorter.total_records() == 0) {
        leaf_writer.make_empty();
        return 0;
    }

    Projection::SortedRunFilter<N> filter(widths);

    sorter.stream_sorted([&](const Record<N>& record) {
        if (!filter.accept(record)) {
            return;  // inline dedup, matches BITSET/DELTA_VARINT paths
        }
        leaf_writer.append(record);
    });

    // Flush any pending staged src + the current chain-head page.
    leaf_writer.flush_finalize();

    if (stats_out) *stats_out = filter.stats();
    return filter.unique_count();
}

/**
 * @brief Shared CLASSIC-backend body.
 *
 * Mirrors the existing `build_index_with_streaming_sort` helper in
 * `projection_storage.cc`. Kept here so the dispatch facade can own the
 * full sort → build → trim lifecycle once callers migrate to it.
 */
template<std::size_t N>
std::size_t run_classic(
    StreamingRecordBuffer<N>&    input_stream,
    const std::string&           index_base_path,
    const BuildFromSorterFn<N>&  build_from_sorter,
    const std::string&           sort_temp_dir,
    std::size_t                  sort_buffer_bytes
) {
    // Finalize the buffer (flush any remaining memory to disk if spilled).
    input_stream.finalize();

    std::size_t count = 0;
    {
        // Inner scope: ensure `sorter` (and any large std::vector buffers
        // it owned during Phase 1 in-memory sort / Phase 2 K-way merge)
        // is destructed before we call malloc_trim below. Without the
        // scope, the sorter would stay alive until function exit, AFTER
        // the trim call.
        ExternalRecordSort<N> sorter(sort_temp_dir, sort_buffer_bytes);

        // Add spill files directly to sorter (no memory copy).
        const auto& spill_paths  = input_stream.get_spill_paths();
        const auto& spill_counts = input_stream.get_spill_counts();
        for (std::size_t i = 0; i < spill_paths.size(); ++i) {
            // A spill the buffer sorted before writing is merged in place; the
            // others go through run formation as before.
            if (input_stream.spill_is_sorted(i)) {
                sorter.add_sorted_run(spill_paths[i], spill_counts[i]);
            } else {
                sorter.add_run(spill_paths[i], spill_counts[i]);
            }
        }

        // Add in-memory records (moved, not copied).
        if (input_stream.memory_buffer_size() > 0) {
            sorter.add_memory_records(input_stream.take_memory_buffer());
        }

        // Build index with streaming sort (caller-supplied B+tree writer).
        count = build_from_sorter(sorter, index_base_path);
    }  // sorter destructs here, releasing std::vector storage it owned.

    // Clear buffer (removes spill files).
    input_stream.clear();

    // Release retained heap pages to the kernel so the NEXT index build
    // starts from a low RSS baseline. Without this, glibc keeps freed
    // chunks in its free-lists; a 10-index projection on 100M+ nodes can
    // pile multiple GB of inaccessible heap before hitting the
    // virtual-memory ceiling.
    trim_heap_after_index_build();

    return count;
}

}  // namespace

SorterBackend get_sorter_backend() {
    std::call_once(cached_backend_flag_, init_cached_backend);
    return cached_backend_;
}

void trim_heap_after_index_build() {
    // Declared on every index build so a cora run lists it, whichever backend
    // built the index. true: malloc_trim(0) hands the free heap pages of every
    // glibc arena back to the kernel; false: no call, so glibc keeps the freed
    // chunks and the resident set between builds stays near the last build's
    // high-water mark. Only memory changes: no index byte depends on the trim.
#if defined(__GLIBC__)
    static const bool trim = Ablation::flag("MDB_PROJECTION_MALLOC_TRIM", true);
    if (trim) malloc_trim(0);
#else
    Ablation::inert("MDB_PROJECTION_MALLOC_TRIM", "malloc_trim is a glibc extension");
#endif
}

template<std::size_t N>
std::size_t sort_and_build_index(
    StreamingRecordBuffer<N>&    input_stream,
    const std::string&           index_base_path,
    std::uint64_t                estimated_count,
    const BuildFromSorterFn<N>&  build_from_sorter,
    const std::string&           sort_temp_dir,
    BPT::LeafFormat              leaf_format,
    BPT::GraphStorage            graph_storage,
    typename Projection::SortedRunFilter<N>::Widths widths,
    Projection::IndexBuildStats* stats_out,
    std::size_t                  sort_buffer_bytes
) {
    // CSR-hybrid graph storage applies only to Record<3> edge indexes. The
    // caller is responsible for passing CSR_HYBRID exclusively for the
    // FROM_TO_EDGE / TO_FROM_EDGE builds — those are the only two topology
    // indexes that hold (src, dst, edge_id) triples and benefit from the
    // CSR leaf layout. Non-edge widths must keep BTREE; this constexpr
    // check enforces the scope at compile time so a slip through to
    // BPTLeafCSRWriter<1> (which would be instantiation-failing anyway)
    // never silently drops to an incorrect write path.
    const bool csr_edge =
        (graph_storage == BPT::GraphStorage::CSR_HYBRID) && (N == 3);

    switch (get_sorter_backend()) {
        case SorterBackend::CLASSIC: {
            (void)estimated_count;  // Unused in CLASSIC.
            // CLASSIC does not directly honor `leaf_format` in this layer —
            // the caller's `build_from_sorter` callback closes over the
            // ProjectionStorage instance and reads `requested_leaf_format`
            // from there when it calls build_index_streaming. We accept the
            // parameter for signature symmetry and to satisfy the unit-
            // level API contract (unit tests pass BITSET explicitly to pin
            // default behavior).
            (void)leaf_format;

            if (csr_edge) {
                // Drain input into the sorter (same prologue as run_classic)
                // and write v3 CSR leaves directly, bypassing the caller's
                // BITSET/DELTA_VARINT-oriented build_from_sorter callback.
                input_stream.finalize();
                std::size_t count = 0;
                {
                    ExternalRecordSort<N> sorter(sort_temp_dir, sort_buffer_bytes);
                    const auto& spill_paths  = input_stream.get_spill_paths();
                    const auto& spill_counts = input_stream.get_spill_counts();
                    for (std::size_t i = 0; i < spill_paths.size(); ++i) {
                        if (input_stream.spill_is_sorted(i)) {
                            sorter.add_sorted_run(spill_paths[i], spill_counts[i]);
                        } else {
                            sorter.add_run(spill_paths[i], spill_counts[i]);
                        }
                    }
                    if (input_stream.memory_buffer_size() > 0) {
                        sorter.add_memory_records(input_stream.take_memory_buffer());
                    }
                    if constexpr (N == 3) {
                        count = build_index_csr_from_sorter_<N>(sorter, index_base_path, widths, stats_out);
                    } else {
                        // Unreachable — csr_edge already requires N == 3.
                        (void)build_from_sorter;
                    }
                }
                input_stream.clear();
                trim_heap_after_index_build();
                return count;
            }

            return run_classic<N>(
                input_stream, index_base_path, build_from_sorter, sort_temp_dir,
                sort_buffer_bytes);
        }
        case SorterBackend::RADIX: {
            // RADIX backend pipeline for building B+Tree indexes:
            //   Phase 1: scan + partition by top-bits of record[0]
            //   Phase 2: parallel per-partition sort (in-memory or external fallback)
            //   Phase 3: concatenate sorted partitions into BPT{V1,V2}LeafWriter
            //            / BPTDirWriter depending on `leaf_format`.
            // The `build_from_sorter` callback is unused here because RADIX's own
            // write_btree_from_sorted_partitions<N> performs the B+Tree write
            // directly (mirroring the page-level process_block pattern used by
            // ProjectionStorage::build_index_streaming). Under BITSET, the
            // resulting .leaf / .dir files are bit-identical to the CLASSIC
            // backend's output on the same input (validated by a golden-compare
            // script). Under DELTA_VARINT (delta + LEB128-varint leaf encoding),
            // the .leaf file starts with the v2 header (byte 0 = 0x02).
            (void)build_from_sorter;

            typename RadixPartitionSort<N>::Config cfg;
            cfg.scratch_dir =
                (std::filesystem::path(sort_temp_dir) / ".radix_scratch").string();
            cfg.leaf_format = leaf_format;
            // Propagate the edge-index CSR gate so the RADIX backend's
            // Phase 3 writer (write_btree_from_sorted_partitions_csr_)
            // replaces the BITSET/DELTA_VARINT writers when the caller
            // requests CSR-hybrid storage on an edge index (i.e., the
            // B+Tree leaf pages will carry the CSR layout directly).
            cfg.graph_storage = csr_edge
                ? BPT::GraphStorage::CSR_HYBRID
                : BPT::GraphStorage::BTREE;
            cfg.widths = widths;
            // Balanced bucket shift (default on); "0" restores the legacy
            // shift that collapses dense ids into one partition, for A/B.
            static const bool balanced_key =
                Ablation::choice("MDB_PROJECTION_RADIX_BALANCED_KEY", "1", {"0", "1"}) != "0";
            cfg.balanced_key = balanced_key;
            // Reuse sort_temp_dir's subdirectory so each projection has its own
            // scratch area — build_all_indexes_bulk passes the same
            // sort_temp_dir across all 14 index builds, but `.radix_scratch`
            // is recreated per call (ctor creates it; dtor removes it), so
            // there is no cross-call collision.

            RadixPartitionSort<N> sorter(cfg);
            sorter.scan_and_partition(input_stream, estimated_count);

            // Mirror the post-sort cleanup the CLASSIC path does:
            //   - input_stream.clear() releases buffer state (including spill
            //     files) so subsequent index builds start from a fresh state;
            //   - malloc_trim(0) releases glibc-retained heap between index
            //     builds to bound RSS growth across the 14 index sequence.
            std::size_t written = sorter.sort_and_write(index_base_path);
            if (stats_out) *stats_out = sorter.last_build_stats();
            input_stream.clear();
            trim_heap_after_index_build();
            return written;
        }
    }
    return 0;  // unreachable
}

// Explicit instantiations.
template std::size_t sort_and_build_index<1>(
    StreamingRecordBuffer<1>&, const std::string&, std::uint64_t,
    const BuildFromSorterFn<1>&, const std::string&, BPT::LeafFormat,
    BPT::GraphStorage, typename Projection::SortedRunFilter<1>::Widths,
    Projection::IndexBuildStats*, std::size_t);
template std::size_t sort_and_build_index<2>(
    StreamingRecordBuffer<2>&, const std::string&, std::uint64_t,
    const BuildFromSorterFn<2>&, const std::string&, BPT::LeafFormat,
    BPT::GraphStorage, typename Projection::SortedRunFilter<2>::Widths,
    Projection::IndexBuildStats*, std::size_t);
template std::size_t sort_and_build_index<3>(
    StreamingRecordBuffer<3>&, const std::string&, std::uint64_t,
    const BuildFromSorterFn<3>&, const std::string&, BPT::LeafFormat,
    BPT::GraphStorage, typename Projection::SortedRunFilter<3>::Widths,
    Projection::IndexBuildStats*, std::size_t);

}  // namespace GQL
