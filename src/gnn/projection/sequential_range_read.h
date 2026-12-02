#pragma once

// sequential_range_read.h
//
// Reads one contiguous byte range of a file front to back in large blocks.
//
// The topology sidecars are mapped with MADV_RANDOM, which is right for the
// sampler (it touches rows in seed order) but wrong for a caller that copies a
// whole section once: with readahead off, every 4 KiB page of the section is a
// separate synchronous page fault at queue depth 1. This helper is the
// alternative for such a copy. It opens the file again with O_DIRECT, so each
// block is one large read that the block layer splits into many requests in
// flight and that leaves the page cache alone, and falls back to buffered reads
// with sequential advice when the file system refuses O_DIRECT.
//
// The bytes delivered are the bytes of the file; only how they are fetched
// changes. No CUDA dependency: the GPU upload drives it with pinned buffers and
// an asynchronous consumer, the host copy with one bounce buffer.

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>

namespace mdb::gnn {

/// Alignment of buffer address, file offset and read length that O_DIRECT
/// needs. 4 KiB covers the logical block size of the NVMe and SATA devices in
/// use; a device with a larger one makes the first read fail with EINVAL, and
/// the reader then retries the whole range with buffered reads.
inline constexpr std::size_t kSequentialReadAlign = 4096;

/// How a range was read, for the caller's log line.
struct SequentialReadStats {
    bool          direct     = false;  // true: O_DIRECT; false: buffered reads
    std::uint64_t file_bytes = 0;      // bytes fetched from the file (aligned span)
    std::size_t   reads      = 0;      // pread calls that returned data
};

/// Called before buffer `index` is overwritten, so an asynchronous consumer of
/// its previous contents can be waited for.
using RangeBufferWait = std::function<void(std::size_t index)>;

/// Receives `len` bytes at `data` (inside buffer `index`). `range_offset` is
/// the position of `data[0]` relative to the start of the requested range, so
/// the destination is `dst + range_offset`.
using RangeBufferConsume = std::function<void(std::size_t index,
                                              const std::uint8_t* data,
                                              std::size_t len,
                                              std::uint64_t range_offset)>;

/**
 * @brief Streams bytes [offset, offset + length) of `path` through caller-owned
 *        staging buffers, in order, cycling over them.
 *
 * Each of the `num_buffers` buffers holds `buffer_bytes`; every buffer must be
 * aligned to kSequentialReadAlign and `buffer_bytes` must be a non-zero
 * multiple of it. The range itself may start and end anywhere: reads are
 * widened to aligned boundaries and only the requested bytes are handed to
 * `consume`.
 *
 * If an O_DIRECT read fails with EINVAL the whole range is read again with
 * buffered reads, so `consume` may see the same range offsets twice; a consumer
 * that writes to `dst + range_offset` is unaffected.
 *
 * @return true when every byte of the range was delivered. false on any open
 *         or read failure, or when the file ends before the range does; the
 *         reason is written to `*error` when non-null, and whatever was
 *         delivered must be discarded by the caller.
 */
bool stream_file_range(const std::string&        path,
                       std::uint64_t             offset,
                       std::uint64_t             length,
                       std::uint8_t* const*      buffers,
                       std::size_t               num_buffers,
                       std::size_t               buffer_bytes,
                       const RangeBufferWait&    before_fill,
                       const RangeBufferConsume& consume,
                       SequentialReadStats*      stats,
                       std::string*              error);

/**
 * @brief Copies bytes [offset, offset + length) of `path` into `dst`, which may
 *        have any alignment, through one aligned bounce buffer of at most
 *        `block_bytes` (rounded up to kSequentialReadAlign).
 *
 * @return true when the whole range was copied; false otherwise, with the
 *         reason in `*error` when non-null. `dst` is then partly written.
 */
bool read_file_range(const std::string&   path,
                     std::uint64_t        offset,
                     std::uint64_t        length,
                     void*                dst,
                     std::size_t          block_bytes,
                     SequentialReadStats* stats,
                     std::string*         error);

}  // namespace mdb::gnn
