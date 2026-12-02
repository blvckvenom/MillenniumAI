#include "gnn/projection/sequential_range_read.h"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>

namespace mdb::gnn {

namespace {

std::uint64_t round_up(std::uint64_t v, std::uint64_t a) {
    return (v + a - 1) / a * a;
}

void set_error(std::string* error, const std::string& what) {
    if (error != nullptr) *error = what;
}

// Reads up to `want` bytes at `pos`, retrying partial reads. Returns the bytes
// read (fewer than `want` only at end of file) or -1 with errno set.
long long pread_full(int fd, std::uint8_t* buf, std::size_t want, std::uint64_t pos) {
    std::size_t got = 0;
    while (got < want) {
        const ssize_t n = ::pread(fd, buf + got, want - got,
                                  static_cast<off_t>(pos + got));
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) break;  // end of file
        got += static_cast<std::size_t>(n);
    }
    return static_cast<long long>(got);
}

enum class PassResult { OK, FAILED, DIRECT_REFUSED };

// One pass over the range with an already open descriptor. `align` is the
// O_DIRECT alignment, or 1 for buffered reads.
PassResult stream_pass(int fd, std::uint64_t align, std::uint64_t offset,
                       std::uint64_t length, std::uint8_t* const* buffers,
                       std::size_t num_buffers, std::size_t buffer_bytes,
                       const RangeBufferWait& before_fill,
                       const RangeBufferConsume& consume,
                       SequentialReadStats& st, std::string* error) {
    const std::uint64_t end = offset + length;
    std::uint64_t pos = offset - offset % align;
    std::size_t   k   = 0;
    while (pos < end) {
        const std::size_t i = k % num_buffers;
        if (before_fill) before_fill(i);
        const std::uint64_t want = std::min<std::uint64_t>(
            buffer_bytes, round_up(end - pos, align));
        const long long got = pread_full(fd, buffers[i],
                                         static_cast<std::size_t>(want), pos);
        if (got < 0) {
            const int e = errno;
            if (align > 1 && e == EINVAL) return PassResult::DIRECT_REFUSED;
            set_error(error, std::string("pread failed: ") + std::strerror(e));
            return PassResult::FAILED;
        }
        const std::uint64_t got_end = pos + static_cast<std::uint64_t>(got);
        const std::uint64_t lo = std::max(pos, offset);
        const std::uint64_t hi = std::min(got_end, end);
        if (hi <= lo) {
            set_error(error, "file ends before the requested range");
            return PassResult::FAILED;
        }
        consume(i, buffers[i] + (lo - pos), static_cast<std::size_t>(hi - lo),
                lo - offset);
        st.file_bytes += static_cast<std::uint64_t>(got);
        st.reads += 1;
        if (got_end < end && static_cast<std::uint64_t>(got) < want) {
            set_error(error, "file ends before the requested range");
            return PassResult::FAILED;
        }
        pos = got_end;
        ++k;
    }
    return PassResult::OK;
}

}  // namespace

bool stream_file_range(const std::string&        path,
                       std::uint64_t             offset,
                       std::uint64_t             length,
                       std::uint8_t* const*      buffers,
                       std::size_t               num_buffers,
                       std::size_t               buffer_bytes,
                       const RangeBufferWait&    before_fill,
                       const RangeBufferConsume& consume,
                       SequentialReadStats*      stats,
                       std::string*              error) {
    SequentialReadStats st;
    if (length == 0) {
        if (stats != nullptr) *stats = st;
        return true;
    }
    if (buffers == nullptr || num_buffers == 0 || buffer_bytes == 0
        || buffer_bytes % kSequentialReadAlign != 0) {
        set_error(error, "staging buffers must be a non-zero multiple of the alignment");
        return false;
    }
    for (std::size_t i = 0; i < num_buffers; ++i) {
        if (buffers[i] == nullptr
            || reinterpret_cast<std::uintptr_t>(buffers[i]) % kSequentialReadAlign != 0) {
            set_error(error, "staging buffer is null or not aligned");
            return false;
        }
    }

    // O_DIRECT first: one large read per block, no page cache traffic.
    int fd = ::open(path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
    if (fd >= 0) {
        st.direct = true;
        const PassResult r = stream_pass(fd, kSequentialReadAlign, offset, length,
                                         buffers, num_buffers, buffer_bytes,
                                         before_fill, consume, st, error);
        ::close(fd);
        if (r == PassResult::OK) {
            if (stats != nullptr) *stats = st;
            return true;
        }
        if (r == PassResult::FAILED) return false;
        st = SequentialReadStats{};  // DIRECT_REFUSED: retry buffered below
    }

    fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        set_error(error, std::string("open failed: ") + std::strerror(errno));
        return false;
    }
    // Readahead over the range; best effort, failure only costs speed.
    ::posix_fadvise(fd, static_cast<off_t>(offset), static_cast<off_t>(length),
                    POSIX_FADV_SEQUENTIAL);
    st.direct = false;
    const PassResult r = stream_pass(fd, 1, offset, length, buffers, num_buffers,
                                     buffer_bytes, before_fill, consume, st, error);
    ::close(fd);
    if (r != PassResult::OK) return false;
    if (stats != nullptr) *stats = st;
    return true;
}

bool read_file_range(const std::string&   path,
                     std::uint64_t        offset,
                     std::uint64_t        length,
                     void*                dst,
                     std::size_t          block_bytes,
                     SequentialReadStats* stats,
                     std::string*         error) {
    if (length == 0) {
        if (stats != nullptr) *stats = SequentialReadStats{};
        return true;
    }
    // No larger than the range needs (plus one alignment unit on each side for
    // an unaligned start), and never zero.
    std::size_t cap = static_cast<std::size_t>(std::min<std::uint64_t>(
        round_up(std::max<std::size_t>(block_bytes, 1), kSequentialReadAlign),
        round_up(length, kSequentialReadAlign) + 2 * kSequentialReadAlign));
    void* bounce = nullptr;
    if (::posix_memalign(&bounce, kSequentialReadAlign, cap) != 0 || bounce == nullptr) {
        set_error(error, "bounce buffer allocation failed");
        return false;
    }
    std::uint8_t* bufs[1] = {static_cast<std::uint8_t*>(bounce)};
    auto* out = static_cast<std::uint8_t*>(dst);
    const bool ok = stream_file_range(
        path, offset, length, bufs, 1, cap, RangeBufferWait{},
        [out](std::size_t, const std::uint8_t* data, std::size_t len,
              std::uint64_t range_offset) {
            std::memcpy(out + range_offset, data, len);
        },
        stats, error);
    std::free(bounce);
    return ok;
}

}  // namespace mdb::gnn
