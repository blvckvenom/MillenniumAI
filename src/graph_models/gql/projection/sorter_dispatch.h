#pragma once

/**
 * @file sorter_dispatch.h
 * @brief Thin dispatch facade that selects a sorting backend for projection
 *        B+tree index building.
 *
 * Introduced together with the RADIX backend. Reads the environment
 * variable MDB_PROJECTION_SORTER once on first call:
 *
 *   - unset (or any unrecognized value)  → SorterBackend::CLASSIC  (default)
 *   - "radix"                            → SorterBackend::RADIX
 *
 * The RADIX case runs the RadixPartitionSort backend end-to-end (parallel
 * scan → per-partition sort → B+Tree build); CLASSIC preserves the
 * pre-facade ExternalRecordSort path unchanged.
 *
 * ## Why `sort_and_build_index` takes a build callback
 *
 * A natural-looking static API such as
 * `ExternalRecordSort<N>::build_index_from_stream(buffer, base_path)` does
 * NOT exist in this codebase. The real flow (see
 * `ProjectionStorage::build_all_indexes_bulk`) is:
 *
 *   1. Drain a `StreamingRecordBuffer<N>` (spill paths + in-memory records)
 *      into an `ExternalRecordSort<N>` instance.
 *   2. Call a member B+tree builder (`ProjectionStorage::build_index_streaming`)
 *      that consumes `sorter.stream_sorted(...)` and writes `.leaf` / `.dir`
 *      pages with inline deduplication.
 *
 * To keep the facade a minimal, honest dispatch layer without duplicating the
 * B+tree-build logic, `sort_and_build_index` accepts a `build_from_sorter`
 * callback that performs step 2. Callers already hold a reference to a
 * `ProjectionStorage` instance, so they pass a lambda like:
 *
 *   [this](ExternalRecordSort<N>& s, const std::string& p) {
 *       return this->build_index_streaming<N>(s, p);
 *   }
 *
 * This mirrors the existing pattern in `projection_storage.cc`. A future
 * refactor could promote `build_index_streaming` to a free function and drop
 * the callback parameter.
 */

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>

#include "graph_models/gql/projection/external_record_sort.h"
#include "graph_models/gql/projection/sorted_run_filter.h"
#include "graph_models/gql/projection/streaming_record_buffer.h"
#include "storage/index/bplus_tree/bpt_leaf_format.h"

namespace GQL {

enum class SorterBackend {
    CLASSIC,  ///< Existing ExternalRecordSort path (default).
    RADIX,    ///< RadixPartitionSort path. Selected via env var.
};

/**
 * @brief Reads the MDB_PROJECTION_SORTER env var.
 *        Cached after first call. Unknown values fall back to CLASSIC.
 *        Thread-safe (std::call_once).
 */
SorterBackend get_sorter_backend();

/**
 * @brief Hands the heap glibc retained during an index build back to the
 *        kernel (malloc_trim(0)).
 *
 * Called after every index build (each backend) and after every pass of the
 * serialized builder, so the next build starts from a low resident set.
 * MDB_PROJECTION_MALLOC_TRIM=0 skips the malloc_trim(0) call (default on);
 * the indexes are the same either way, only the memory between builds moves.
 * The switch is declared on the first call; on a non-glibc build it is
 * declared inert, since malloc_trim does not exist there.
 */
void trim_heap_after_index_build();

/**
 * @brief Callback used by `sort_and_build_index` to perform the B+tree build
 *        step once records are streamed out of the selected sorter backend.
 *
 * @tparam N Record arity.
 */
template<std::size_t N>
using BuildFromSorterFn =
    std::function<std::size_t(ExternalRecordSort<N>&, const std::string&)>;

/**
 * @brief Unified facade for sorting records and building a B+Tree index.
 *
 * Replaces direct `ExternalRecordSort<N>` construction at the caller site.
 * In CLASSIC mode, performs the same work as the pre-refactor
 * `build_index_with_streaming_sort` helper: finalize the buffer, transfer
 * spills + memory into an `ExternalRecordSort<N>`, run the caller-supplied
 * `build_from_sorter` (typically a wrapper over
 * `ProjectionStorage::build_index_streaming`), then release the sorter and
 * trim glibc heap on supported platforms.
 *
 * @tparam N                Record arity (1, 2, or 3 for the projection subsystem).
 * @param  input_stream     StreamingRecordBuffer to consume (drained into
 *                          the sorter). Its spill files and memory buffer
 *                          are moved into the sorter and cleared.
 * @param  index_base_path  Path prefix for `.leaf` and `.dir` output files.
 * @param  estimated_count  Consumed by the RADIX backend's scan-and-partition
 *                          step for its adaptive partition-count calculation.
 *                          Unused by the CLASSIC backend.
 * @param  build_from_sorter Callback that consumes the populated sorter and
 *                          writes the B+tree index. Typically a lambda
 *                          forwarding to `ProjectionStorage::build_index_streaming`.
 * @param  sort_temp_dir    Directory for the sorter's temporary files.
 *                          Usually `<projection_dir>/sort_tmp`.
 * @param  leaf_format      Selects the on-disk B+Tree leaf encoding for this
 *                          index build. BITSET (default) uses the legacy v1
 *                          leaf format — byte-for-byte identical to builds
 *                          before the delta + LEB128-varint leaf encoding was
 *                          introduced. DELTA_VARINT opts into the v2 encoding
 *                          (zigzag-delta LEB128 varints), which typically
 *                          reduces leaf-file size by ~75-80% on sorted integer
 *                          edge indexes. The RADIX backend propagates this into
 *                          RadixPartitionSort<N>::Config.leaf_format; the
 *                          CLASSIC backend relies on the caller-supplied
 *                          `build_from_sorter` callback picking up the same
 *                          per-projection preset from ProjectionStorage
 *                          (the callback closes over `this` and reads
 *                          `requested_leaf_format` directly, so the value
 *                          does not need to be re-threaded through the
 *                          callback signature).
 * @param  graph_storage    Controls whether edge-index B+Tree leaves are
 *                          written in the standard B+Tree format or in the
 *                          CSR-hybrid format where the leaf pages themselves
 *                          encode a Compressed Sparse Row layout (v3 leaves).
 *                          When CSR_HYBRID AND N == 3 (the arity of edge
 *                          indexes), the dispatch emits v3 CSR leaves via
 *                          BPTLeafCSRWriter — the edge-index B+Tree leaves
 *                          become the CSR, enabling O(1) neighbor slices
 *                          without a separate sidecar file. The caller is
 *                          expected to pass CSR_HYBRID only for FROM_TO_EDGE /
 *                          TO_FROM_EDGE index builds; non-edge indexes
 *                          (N != 3 or other semantic positions) must keep
 *                          the default BTREE. The CLASSIC backend bypasses
 *                          the caller-supplied `build_from_sorter` callback
 *                          when this gate fires and emits pages directly
 *                          through BPTLeafCSRWriter, matching the RADIX
 *                          path's self-contained write_btree_from_sorted_
 *                          partitions_csr_ helper. Default BTREE preserves
 *                          byte-for-byte behavior relative to builds that
 *                          predate the CSR-hybrid graph storage mode.
 * @return Total unique records written to the B+Tree (return value of the
 *         caller's build callback).
 * @param widths Identity and observe widths for the inline deduplication; the
 *        default keeps every distinct record and preserves historical output
 *        byte for byte.
 * @param stats_out When non-null, receives the kept count and the observe
 *        report of the build.
 * @param sort_buffer_bytes Explicit sort buffer for the CLASSIC backend; 0
 *        keeps the adaptive sizing. Concurrent builds pass a share of the
 *        adaptive total so the resident sum is unchanged.
 */
template<std::size_t N>
std::size_t sort_and_build_index(
    StreamingRecordBuffer<N>&    input_stream,
    const std::string&           index_base_path,
    std::uint64_t                estimated_count,
    const BuildFromSorterFn<N>&  build_from_sorter,
    const std::string&           sort_temp_dir,
    BPT::LeafFormat              leaf_format   = BPT::LeafFormat::BITSET,
    BPT::GraphStorage            graph_storage = BPT::GraphStorage::BTREE,
    typename Projection::SortedRunFilter<N>::Widths widths    = {},
    Projection::IndexBuildStats* stats_out     = nullptr,
    std::size_t                  sort_buffer_bytes = 0
);

// Explicit instantiations (declared here, defined in .cc).
extern template std::size_t sort_and_build_index<1>(
    StreamingRecordBuffer<1>&, const std::string&, std::uint64_t,
    const BuildFromSorterFn<1>&, const std::string&, BPT::LeafFormat,
    BPT::GraphStorage, typename Projection::SortedRunFilter<1>::Widths,
    Projection::IndexBuildStats*, std::size_t);
extern template std::size_t sort_and_build_index<2>(
    StreamingRecordBuffer<2>&, const std::string&, std::uint64_t,
    const BuildFromSorterFn<2>&, const std::string&, BPT::LeafFormat,
    BPT::GraphStorage, typename Projection::SortedRunFilter<2>::Widths,
    Projection::IndexBuildStats*, std::size_t);
extern template std::size_t sort_and_build_index<3>(
    StreamingRecordBuffer<3>&, const std::string&, std::uint64_t,
    const BuildFromSorterFn<3>&, const std::string&, BPT::LeafFormat,
    BPT::GraphStorage, typename Projection::SortedRunFilter<3>::Widths,
    Projection::IndexBuildStats*, std::size_t);

}  // namespace GQL
