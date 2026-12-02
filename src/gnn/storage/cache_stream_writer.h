#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include <sys/mman.h>

#include "gnn/common/posix_io.h"
#include "gnn/storage/cache_file.h"
#include "gnn/storage/feature_matrix.h"
#include "misc/ablation_registry.h"

namespace mdb::gnn {

/**
 * @brief MDB_GNN_CACHE_STREAMED_WRITE, shared by the GPU and CPU cache builders.
 *
 * true (default): the cache file is written through a bounded buffer, a slice
 * of rows at a time. false: the builder gathers the whole file (header, OID
 * table and every row) into one buffer and writes it at once, which holds the
 * size of the file in anonymous memory until the write ends. Both write the
 * same bytes in the same order. One resolution for both builders, so an L1/L2
 * build cannot write one tier each way.
 */
inline bool cache_streamed_write_enabled() {
    static const bool on = Ablation::flag("MDB_GNN_CACHE_STREAMED_WRITE", true);
    return on;
}

/**
 * @brief Writes a GNNC cache file body to @p fd in bounded slices.
 *
 * Layout and order are those of the single-buffer writer: the header, then
 * entries[i].oid for every i, then the source row of entries[i] for every i.
 * Only the peak changes: the OID table goes out in slices of 2^20 ids and the
 * rows in slices of @p slice_bytes (64 MiB unless a test asks for less), so the
 * builder holds one slice instead of the file. Rows of a slice are gathered by @p workers threads over disjoint
 * output ranges, as in the single-buffer gather, so the bytes do not depend
 * on the worker count.
 *
 * When @p rows_ascending (the entries are sorted by source row) and
 * MDB_GNN_SOURCE_SCAN_RELEASE is on, the source mapping is advised
 * MADV_SEQUENTIAL for the gather and the rows each slice has passed are
 * dropped from the page tables, so the scan does not hold the source as a
 * working set against anonymous memory.
 */
template <class Entry>
void write_cache_file_streamed(int                       fd,
                               const std::string&        path,
                               const CacheFileHeader&    header,
                               const std::vector<Entry>& entries,
                               const FeatureMatrix&      features,
                               unsigned                  workers,
                               bool                      rows_ascending,
                               uint64_t                  slice_bytes = uint64_t{64} << 20)
{
    const uint64_t N         = entries.size();
    const size_t   row_bytes = features.row_bytes();
    // Resolved before any early return so every streamed build declares it.
    const bool     release   = source_scan_release_enabled() && rows_ascending;

    write_all(fd, &header, sizeof(header), path);

    constexpr uint64_t kOidSlice = uint64_t{1} << 20;
    {
        std::vector<uint64_t> oids;
        oids.reserve(static_cast<size_t>(std::min(N, kOidSlice)));
        for (uint64_t lo = 0; lo < N; lo += kOidSlice) {
            const uint64_t hi = std::min(N, lo + kOidSlice);
            oids.clear();
            for (uint64_t i = lo; i < hi; ++i) oids.push_back(entries[i].oid.id);
            write_all(fd, oids.data(), oids.size() * sizeof(uint64_t), path);
        }
    }

    if (N == 0 || row_bytes == 0) return;

    const uint64_t slice_rows = std::max<uint64_t>(1, slice_bytes / row_bytes);
    std::vector<char> buf(static_cast<size_t>(std::min(N, slice_rows) * row_bytes));

    struct AdviceGuard {
        const FeatureMatrix* fm;
        ~AdviceGuard() { if (fm != nullptr) fm->advise_mapping(MADV_NORMAL); }
    } advice_guard { release ? &features : nullptr };
    if (release) features.advise_mapping(MADV_SEQUENTIAL);

    uint64_t dropped_upto = 0;  // source rows below this are already dropped
    for (uint64_t lo = 0; lo < N; lo += slice_rows) {
        const uint64_t hi = std::min(N, lo + slice_rows);
        auto gather_range = [&](uint64_t a, uint64_t b) {
            for (uint64_t i = a; i < b; ++i) {
                std::memcpy(buf.data() + (i - lo) * row_bytes,
                            features.row(entries[i].row), row_bytes);
            }
        };
        const uint64_t n = hi - lo;
        if (workers <= 1 || n < workers) {
            gather_range(lo, hi);
        } else {
            std::vector<std::thread> gw;
            const uint64_t chunk = (n + workers - 1) / workers;
            for (unsigned w = 0; w < workers; ++w) {
                const uint64_t a = lo + static_cast<uint64_t>(w) * chunk;
                const uint64_t b = std::min<uint64_t>(a + chunk, hi);
                if (a >= b) break;
                gw.emplace_back(gather_range, a, b);
            }
            for (auto& t : gw) t.join();
        }
        write_all(fd, buf.data(), static_cast<size_t>(n * row_bytes), path);

        if (release) {
            // Every row below the slice's last one has been read; the last one
            // may share a page with the next slice's first, so it stays.
            const uint64_t last = entries[hi - 1].row;
            features.drop_mapped_rows(dropped_upto, last);
            dropped_upto = std::max(dropped_upto, last);
        }
    }
}

}  // namespace mdb::gnn
