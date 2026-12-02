#pragma once

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <functional>
#include <vector>

#include "gnn/storage/feature_matrix_header.h"
#include "gnn/storage/gnn_dtype.h"

namespace mdb::gnn {

/**
 * @brief Immutable flat [N, D] matrix stored on disk with memory-mapped read access.
 *
 * Thread-safe for concurrent reads (read-only mmap after construction).
 * No locks needed. File is immutable after create()/create_streaming() returns.
 *
 * Usage:
 *   auto fm = FeatureMatrix::create("features.fmat", N, D, FLOAT32, data_ptr);
 *   auto fm = FeatureMatrix::open("features.fmat");
 *   const float* row0 = fm.row_as<float>(0);
 *   fm.scan([](uint64_t i, const void* data) { ... });
 */
class FeatureMatrix {
public:
    // --- Construction (one-time writes) ---

    static FeatureMatrix create(
        const std::filesystem::path& path,
        uint64_t num_rows,
        uint64_t num_cols,
        GnnDtype dtype,
        const void* data
    );

    using RowWriter = std::function<void(uint64_t row_id, void* dest, uint64_t row_bytes)>;
    static FeatureMatrix create_streaming(
        const std::filesystem::path& path,
        uint64_t num_rows,
        uint64_t num_cols,
        GnnDtype dtype,
        RowWriter writer
    );

    /**
     * Parallel variant of create_streaming. Pre-allocates the output via
     * ftruncate, then dispatches num_workers std::threads each handling a
     * disjoint contiguous row range via pwrite() at the appropriate file
     * offset. The supplied RowWriter MUST be thread-safe — it is called
     * concurrently from multiple threads on different (row_id, dest) pairs.
     *
     * num_workers == 0 falls back to the sequential single-thread path.
     *
     * On any worker exception the partial file is removed and the first
     * captured exception is rethrown after all workers join.
     */
    static FeatureMatrix create_parallel(
        const std::filesystem::path& path,
        uint64_t num_rows,
        uint64_t num_cols,
        GnnDtype dtype,
        RowWriter writer,
        unsigned num_workers
    );

    static FeatureMatrix open(const std::filesystem::path& path);

    // --- Move only (owns mmap) ---
    FeatureMatrix(FeatureMatrix&& other) noexcept;
    FeatureMatrix& operator=(FeatureMatrix&& other) noexcept;
    FeatureMatrix(const FeatureMatrix&) = delete;
    FeatureMatrix& operator=(const FeatureMatrix&) = delete;
    ~FeatureMatrix();

    // --- Row access (O(1), thread-safe) ---

    const void* row(uint64_t row_id) const;

    template<typename T>
    const T* row_as(uint64_t row_id) const {
        assert(sizeof(T) == dtype_size(header_.get_dtype())
               && "row_as<T>() type size mismatch with stored dtype");
        return static_cast<const T*>(row(row_id));
    }

    // --- Sequential scan (MADV_SEQUENTIAL) ---

    using RowCallback = std::function<void(uint64_t row_id, const void* data)>;
    void scan(RowCallback callback) const;

    // --- Batch extraction (sorted I/O + MADV_WILLNEED) ---
    // Output order matches INPUT order of row_ids.
    void extract_rows(const std::vector<uint64_t>& row_ids, void* out) const;

    // --- Reordering (for MinHash L3) ---
    // permutation[i] = source row that goes to position i in output.
    // `fingerprint` (default 0) is embedded in header.reserved[0..7] so
    // the feature store can detect a reordered.fmat built for a different
    // permutation (e.g. after a sample rebuild that changes the MinHash order)
    // and recompute it instead of silently opening it with the wrong row mapping.
    static FeatureMatrix create_reordered(
        const FeatureMatrix& source,
        const std::vector<uint64_t>& permutation,
        const std::filesystem::path& output_path,
        uint64_t fingerprint = 0
    );

    // --- Metadata ---
    uint64_t    num_rows()    const { return header_.num_rows; }
    uint64_t    num_cols()    const { return header_.num_cols; }
    GnnDtype    dtype()       const { return header_.get_dtype(); }
    size_t      row_bytes()   const { return header_.row_bytes(); }
    size_t      total_bytes() const { return header_.data_bytes(); }
    const std::filesystem::path& path()    const { return path_; }

    // Content fingerprint embedded in header.reserved[0..7] at
    // create_reordered() time. 0 = absent (legacy files, or non-reordered FMs).
    // Used by the feature store to detect stale reordered files whose permutation
    // no longer matches the current sample; a mismatch triggers a rebuild.
    uint64_t fingerprint() const {
        uint64_t f;
        std::memcpy(&f, header_.reserved, sizeof(f));
        return f;
    }

    /**
     * @brief Hint the kernel that the mapped region can be evicted from
     *        the page cache. Useful after a single-pass scan where the
     *        caller won't read these pages again soon.
     *
     * On large graphs (e.g. papers100M) the 56 GB source matrix plus the
     * 56 GB reordered matrix plus on-disk caches easily exceed 30 GB of host
     * RAM. At the end of gnn_build_feature_store, downstream callers such as
     * gnn_train benefit from a clean page-cache budget instead of inheriting
     * over 100 GB of stale mapped pages competing for eviction.
     */
    void release_cache() const;

    /**
     * @brief madvise(2) over the whole mapping. Pass MADV_NORMAL to undo.
     *
     * For one-pass readers that walk the rows in ascending order. Under
     * MADV_SEQUENTIAL (or MADV_RANDOM) the kernel does not count accesses
     * through this mapping as recent use, so the pages it maps are reclaimed
     * like any page read once instead of being protected as a working set;
     * without it, a scan of a matrix larger than RAM makes reclaim swap out
     * anonymous memory to keep those pages.
     */
    void advise_mapping(int advice) const;

    /**
     * @brief Drops this process's page-table entries for rows [begin, end).
     *
     * MADV_DONTNEED on a read-only file mapping: the pages stay in the page
     * cache, unmapped, so reclaim takes them before anonymous memory, and the
     * next access maps them again. Contents never change. The range is
     * rounded inward to whole pages, so pages shared with a neighbouring row
     * stay mapped.
     */
    void drop_mapped_rows(uint64_t begin, uint64_t end) const;

    /**
     * @brief Mark the mapping for scattered single-row reads from now on.
     *
     * Sets MADV_RANDOM on the whole mapping, so a page fault reads its page
     * and no readahead around it, and makes extract_rows() skip its
     * MADV_WILLNEED hint. That hint covers the whole mapping, not the rows
     * asked for, so on a matrix larger than RAM every call would ask the
     * kernel to read the whole file ahead, and calls from several threads
     * would keep resetting each other's advice. Mappings that never call
     * this keep the old hints.
     */
    void advise_random_rows();

private:
    // External-sort reorder helper — needs access to private mmap members for
    // the source mapping and to construct the result via the same path as
    // create_reordered. Used when the source matrix is larger than available
    // RAM and a bucket-based external-sort pass is required to apply the
    // permutation without loading the full matrix into memory at once.
    static FeatureMatrix create_reordered_external_sort_(
        const FeatureMatrix& source,
        const std::vector<uint64_t>& permutation,
        const std::filesystem::path& output_path,
        uint64_t fingerprint = 0);

    FeatureMatrix() = default;

    FeatureMatrixHeader header_{};
    std::filesystem::path path_;
    void*    mmap_ptr_  = nullptr;  // points to start of mmap (includes header)
    size_t   mmap_size_ = 0;        // total mmap size (header + data)
    bool     random_rows_ = false;  // set by advise_random_rows()

    const void* data_ptr() const;   // pointer to start of data (after header)
};

/**
 * @brief MDB_GNN_SOURCE_SCAN_RELEASE (default true), one resolution per process.
 *
 * true: the one-pass readers of a feature matrix in this store build (the L1
 * and L2 cache gathers when they read in row order, and the slim packer's
 * partition scan) advise the mapping MADV_SEQUENTIAL and drop the rows they
 * have passed from the page tables. false: they read through the mapping as
 * it is, with MADV_NORMAL. Only page-cache residency changes; no byte read or
 * written does.
 */
bool source_scan_release_enabled();

} // namespace mdb::gnn
