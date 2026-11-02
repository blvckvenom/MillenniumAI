#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <algorithm>
#include <vector>

#include "graph_models/object_id.h"

namespace mdb::gnn {

/**
 * @brief Immutable mmap-backed array mapping row indices to ObjectIds.
 *
 * File layout: [Header: 16 bytes][ObjectId[0]: 8 bytes][ObjectId[1]: 8 bytes]...
 * Header: MAGIC(4) + VERSION(4) + count(8)
 *
 * Thread-safe for concurrent reads after construction. Both the mmap region
 * and the internal sorted index (built lazily on first find()) are read-only
 * once initialized.
 *
 * Usage:
 *   auto rm = RowMapping::create("mapping.rmap", object_ids);
 *   auto rm = RowMapping::open("mapping.rmap");
 *   ObjectId oid = rm.get(row_index);
 *   auto idx = rm.find(some_oid);  // O(log N) binary search lookup
 */
class RowMapping {
public:
    static constexpr size_t   HEADER_SIZE = 16; // magic(4) + version(4) + count(8)

    static RowMapping create(const std::filesystem::path& path, const std::vector<ObjectId>& ids);
    static RowMapping open(const std::filesystem::path& path);

    // Move only (owns mmap)
    RowMapping(RowMapping&& other) noexcept;
    RowMapping& operator=(RowMapping&& other) noexcept;
    RowMapping(const RowMapping&) = delete;
    RowMapping& operator=(const RowMapping&) = delete;
    ~RowMapping();

    /// Get the ObjectId at a given row index. O(1).
    ObjectId get(uint64_t row_index) const;

    /// Binary search lookup for an ObjectId. Returns its row index if found. O(log N).
    /// The index is built lazily on the first call (thread-safe via std::call_once).
    /// For duplicate ObjectIds, returns the first occurrence.
    std::optional<uint64_t> find(ObjectId target) const;

    /// The @p i-th entry in ascending ObjectId order, as (oid.id, row index),
    /// for i < size(). Walking i from 0 visits the nodes in the order the edge
    /// B+Trees key them. Same sorted index as find(), built on first use.
    std::pair<uint64_t, uint64_t> sorted_entry(uint64_t i) const;

    /// Number of entries.
    uint64_t size() const { return count_; }

    /// Order-sensitive 64-bit fingerprint of the .rmap permutation — the SAME
    /// value bound into the persisted .idx sidecar (IDX_VERSION 2). Lets a
    /// dependent artifact (e.g. the consolidated slim file,
    /// consolidated_slim.h) detect at open that it was built from a DIFFERENT permutation at
    /// the same count, instead of silently serving wrong rows. Returns 0 for an
    /// empty mapping (no permutation to bind). O(N); requires a valid mmap.
    uint64_t perm_fingerprint() const;

    const std::filesystem::path& path() const { return path_; }

private:
    static constexpr uint32_t MAGIC   = 0x524D4150; // "RMAP"
    static constexpr uint32_t VERSION = 1;

    // Persistent sorted index: sidecar file `<path>.idx` stores
    // the (oid, row) pairs already sorted by oid. On open() we mmap it
    // and find() works directly off the mmap'd region — skipping the
    // O(N log N) build_index() that takes ~30 s on papers100M-scale.
    static constexpr uint32_t IDX_MAGIC   = 0x52494458; // "RIDX"
    // IDX_VERSION 2: the .idx header now carries a 64-bit fingerprint of
    // the .rmap permutation it indexes. The previous v1 guard validated
    // only magic+version+count, so a sidecar built from a DIFFERENT
    // permutation at the same N was silently adopted and find() returned
    // wrong rows (e.g. after a MinHash reorder rebuilds the feature matrix
    // permutation without invalidating the sidecar). v2 binds the sidecar
    // to its exact permutation via perm_fingerprint(); a v1 (no-fingerprint)
    // sidecar is rejected by the version check and lazily rebuilt.
    // Header grows 16 -> 24 bytes.
    static constexpr uint32_t IDX_VERSION     = 2;
    static constexpr size_t   IDX_HEADER_SIZE = 24; // magic(4)+version(4)+count(8)+perm_fp(8)

    RowMapping() = default;

    void build_index() const;
    void persist_sorted_index_() const;
    bool try_load_persisted_index_();

    /// The (oid.id, row) pairs sorted by oid.id: the mmap'd sidecar when one
    /// was loaded, otherwise sorted_index_, built on the first call.
    const std::pair<uint64_t, uint64_t>* sorted_pairs_() const;

    /// 64-bit fingerprint of the .rmap permutation (order-sensitive FNV-1a
    /// over the ObjectId array). Binds a persisted .idx sidecar to the exact
    /// permutation it was built from, so a stale sidecar at the same count is
    /// detected at load instead of returning wrong rows. Requires a valid mmap.
    uint64_t compute_perm_fingerprint_() const;

    std::filesystem::path path_;
    void*    mmap_ptr_  = nullptr;
    size_t   mmap_size_ = 0;
    uint64_t count_     = 0;

    // Separate mmap region for the persisted sorted index sidecar (.idx).
    // Non-null iff we loaded the persisted index successfully.
    void*    idx_mmap_ptr_  = nullptr;
    size_t   idx_mmap_size_ = 0;
    const std::pair<uint64_t, uint64_t>* idx_data_ = nullptr;

    /// Lazy init flag for sorted_index_. Built on first find() via std::call_once.
    mutable std::unique_ptr<std::once_flag> build_index_flag_ = std::make_unique<std::once_flag>();

    /// (oid.id, row_idx) pairs sorted by oid.id. Built lazily on first find().
    /// Empty when idx_data_ points to a mmap'd persisted index.
    mutable std::vector<std::pair<uint64_t, uint64_t>> sorted_index_;

    const ObjectId* data_ptr() const;
};

} // namespace mdb::gnn
