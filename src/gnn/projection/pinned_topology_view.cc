#include "gnn/projection/pinned_topology_view.h"

#include <cstring>
#include <stdexcept>

#ifdef GNN_CUDA_ENABLED
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <iostream>
#include <string>

#include "gnn/core/cuda_context.h"  // CUDA_CHECK / CudaException
#include "gnn/projection/sequential_range_read.h"
#endif

namespace mdb::gnn {

#ifdef GNN_CUDA_ENABLED
namespace {

// True iff at least one CUDA device is visible at runtime. A build compiled with
// CUDA can still run on a host without a GPU (or with the driver absent); in that
// case registration must be a clean no-op rather than an error.
bool gpu_present_() noexcept {
    int count = 0;
    cudaError_t e = cudaGetDeviceCount(&count);
    if (e != cudaSuccess) {
        cudaGetLastError();  // clear the sticky error so later CUDA calls are sane
        return false;
    }
    return count > 0;
}

// Uploads bytes [offset, offset + bytes) of `path` to `d_dst` with two pinned
// staging buffers: while one is filled by a large sequential read, the other is
// copied to the device asynchronously, so the PCIe transfer hides behind the
// disk read. Returns false, after waiting for every copy it issued, on any read
// or CUDA failure; the caller then redoes the whole upload from the mapping,
// which overwrites whatever this one wrote.
bool upload_file_range_to_device_(const std::string& path, std::uint64_t offset,
                                  std::size_t bytes, void* d_dst,
                                  SequentialReadStats* stats, std::string* why) {
    // 64 MiB per read is the block size at which a direct read of the slice
    // reached the device's sequential rate on this host; two of them are
    // enough because the device copy is faster than the read that feeds it.
    // A small slice gets buffers no larger than itself (plus the alignment
    // slack at both ends): pinning costs time in proportion to the size.
    constexpr std::size_t kMaxBlock = std::size_t(64) << 20;
    constexpr std::size_t kBuffers  = 2;
    const std::size_t kBlock = std::min<std::size_t>(
        kMaxBlock, (bytes + 3 * kSequentialReadAlign - 1) / kSequentialReadAlign
                       * kSequentialReadAlign);

    cudaStream_t  stream = nullptr;
    std::uint8_t* bufs[kBuffers]    = {};
    cudaEvent_t   done[kBuffers]    = {};
    bool          pending[kBuffers] = {};
    cudaError_t   cuda_err          = cudaSuccess;

    auto cleanup = [&]() noexcept {
        if (stream != nullptr) cudaStreamSynchronize(stream);
        for (std::size_t i = 0; i < kBuffers; ++i) {
            if (done[i] != nullptr) cudaEventDestroy(done[i]);
            if (bufs[i] != nullptr) cudaFreeHost(bufs[i]);
        }
        if (stream != nullptr) cudaStreamDestroy(stream);
        cudaGetLastError();  // leave no sticky error behind for the fallback
    };

    cuda_err = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
    for (std::size_t i = 0; i < kBuffers && cuda_err == cudaSuccess; ++i) {
        void* p = nullptr;
        cuda_err = cudaHostAlloc(&p, kBlock, cudaHostAllocDefault);
        bufs[i] = static_cast<std::uint8_t*>(p);
        if (cuda_err == cudaSuccess) {
            cuda_err = cudaEventCreateWithFlags(&done[i], cudaEventDisableTiming);
        }
    }
    if (cuda_err != cudaSuccess) {
        *why = std::string("staging setup failed: ") + cudaGetErrorString(cuda_err);
        cleanup();
        return false;
    }

    auto wait = [&](std::size_t i) {
        if (pending[i] && cuda_err == cudaSuccess) {
            cuda_err = cudaEventSynchronize(done[i]);
        }
        pending[i] = false;
    };
    auto consume = [&](std::size_t i, const std::uint8_t* data, std::size_t len,
                       std::uint64_t range_offset) {
        if (cuda_err != cudaSuccess) return;
        cuda_err = cudaMemcpyAsync(static_cast<std::uint8_t*>(d_dst) + range_offset,
                                   data, len, cudaMemcpyHostToDevice, stream);
        if (cuda_err == cudaSuccess) cuda_err = cudaEventRecord(done[i], stream);
        pending[i] = cuda_err == cudaSuccess;
    };

    const bool read_ok = stream_file_range(path, offset, bytes, bufs, kBuffers,
                                           kBlock, wait, consume, stats, why);
    if (cuda_err == cudaSuccess) cuda_err = cudaStreamSynchronize(stream);
    if (read_ok && cuda_err != cudaSuccess) {
        *why = std::string("device copy failed: ") + cudaGetErrorString(cuda_err);
    }
    cleanup();
    return read_ok && cuda_err == cudaSuccess;
}

}  // namespace
#endif

PinnedTopologyView::~PinnedTopologyView() {
    release();
}

void PinnedTopologyView::build_and_register(const HostCsrArrays& fwd,
                                            const HostCsrArrays& rev) {
    if (registered_) {
        throw std::logic_error(
            "PinnedTopologyView::build_and_register called while already "
            "registered; call release() first");
    }
#ifdef GNN_CUDA_ENABLED
    if (!gpu_present_()) {
        return;  // no-op: no capable GPU at runtime
    }
    try {
        register_dir_(fwd, fwd_, fwd_active_, fwd_reg_);
        register_dir_(rev, rev_, rev_active_, rev_reg_);
    } catch (...) {
        release();  // undo any partial registration before propagating
        throw;
    }
    registered_ = fwd_active_ || rev_active_;
#else
    (void)fwd;
    (void)rev;  // no-op: compiled without CUDA
#endif
}

void PinnedTopologyView::build_and_register_tiled(const HostCsrArrays& fwd,
                                                  const HostCsrArrays& rev,
                                                  std::size_t window_cap_edges) {
    if (registered_) {
        throw std::logic_error(
            "PinnedTopologyView::build_and_register_tiled called while already "
            "registered; call release() first");
    }
#ifdef GNN_CUDA_ENABLED
    if (!gpu_present_()) {
        return;  // no-op: no capable GPU at runtime
    }
    try {
        register_dir_tiled_(fwd, fwd_, fwd_active_, fwd_reg_, window_cap_edges);
        register_dir_tiled_(rev, rev_, rev_active_, rev_reg_, window_cap_edges);
    } catch (...) {
        release();  // undo any partial registration before propagating
        throw;
    }
    registered_ = fwd_active_ || rev_active_;
#else
    (void)fwd;
    (void)rev;
    (void)window_cap_edges;  // no-op: compiled without CUDA
#endif
}

void PinnedTopologyView::build_and_register_resident(const HostCsrArrays& fwd,
                                                     const HostCsrArrays& rev) {
    if (registered_) {
        throw std::logic_error(
            "PinnedTopologyView::build_and_register_resident called while already "
            "registered; call release() first");
    }
#ifdef GNN_CUDA_ENABLED
    if (!gpu_present_()) {
        return;  // no-op: no capable GPU at runtime
    }
    try {
        register_dir_resident_(fwd, fwd_, fwd_active_, fwd_reg_);
        register_dir_resident_(rev, rev_, rev_active_, rev_reg_);
    } catch (...) {
        release();  // free any partial device buffers before propagating
        throw;
    }
    registered_ = fwd_active_ || rev_active_;
#else
    (void)fwd;
    (void)rev;  // no-op: compiled without CUDA
#endif
}

const uint32_t* PinnedTopologyView::map_col_window(const PinnedDirView& dir,
                                                   std::uint64_t edge_lo,
                                                   std::uint64_t edge_hi) const {
    if (!dir.tiled) {
        return dir.d_col_idx;  // non-tiled: whole COL_IDX already device-visible
    }
    const std::uint64_t span = edge_hi - edge_lo;
    if (span > dir.window_cap_edges || dir.h_col_window == nullptr
        || dir.h_col_src == nullptr) {
        throw std::logic_error(
            "PinnedTopologyView::map_col_window: window span exceeds buffer "
            "capacity or tiled buffers are unset");
    }
    std::memcpy(dir.h_col_window, dir.h_col_src + edge_lo,
                static_cast<std::size_t>(span) * sizeof(uint32_t));
    return dir.d_col_window;
}

#ifdef GNN_CUDA_ENABLED
void PinnedTopologyView::register_dir_(const HostCsrArrays& src,
                                       PinnedDirView&       out,
                                       bool&                active_flag,
                                       HostRegistration&    reg) {
    active_flag = false;
    if (src.row_ptr == nullptr || src.col_idx == nullptr) {
        return;  // direction not present (e.g. NATURAL passes no reverse)
    }

    auto* host_row = const_cast<uint64_t*>(src.row_ptr);
    auto* host_col = const_cast<uint32_t*>(src.col_idx);

    // Register each host region as device-mapped, stashing the host pointer into
    // `reg` immediately after each success so a throw on the second call still
    // lets release() unregister the first.
    CUDA_CHECK(cudaHostRegister(host_row, (src.n_rows + 1) * sizeof(uint64_t),
                                cudaHostRegisterMapped));
    reg.row_ptr = host_row;
    CUDA_CHECK(cudaHostRegister(host_col, src.n_edges * sizeof(uint32_t),
                                cudaHostRegisterMapped));
    reg.col_idx = host_col;

    void* d_row = nullptr;
    void* d_col = nullptr;
    CUDA_CHECK(cudaHostGetDevicePointer(&d_row, host_row, 0));
    CUDA_CHECK(cudaHostGetDevicePointer(&d_col, host_col, 0));

    out.d_row_ptr    = static_cast<const uint64_t*>(d_row);
    out.d_col_idx    = static_cast<const uint32_t*>(d_col);
    out.dst_type_tag = src.dst_type_tag;
    out.n_rows       = src.n_rows;
    out.n_edges      = src.n_edges;
    active_flag      = true;
}

void PinnedTopologyView::register_dir_tiled_(const HostCsrArrays& src,
                                             PinnedDirView&       out,
                                             bool&                active_flag,
                                             HostRegistration&    reg,
                                             std::size_t          window_cap_edges) {
    active_flag = false;
    if (src.row_ptr == nullptr || src.col_idx == nullptr) {
        return;  // direction not present
    }

    auto* host_row = const_cast<uint64_t*>(src.row_ptr);

    // Pin ROW_PTR whole ((N+1)*8 ~= 0.9 GB on papers100M). COL_IDX is NOT
    // registered: it is streamed window-by-window through the reusable pinned
    // staging buffer below, so its ~12.9 GB never coexist as a pinned host copy.
    CUDA_CHECK(cudaHostRegister(host_row, (src.n_rows + 1) * sizeof(uint64_t),
                                cudaHostRegisterMapped));
    reg.row_ptr = host_row;

    void* d_row = nullptr;
    CUDA_CHECK(cudaHostGetDevicePointer(&d_row, host_row, 0));

    // One reusable pinned, device-mapped staging buffer sized to the window cap.
    const std::size_t cap = window_cap_edges > 0 ? window_cap_edges : 1;
    void* h_win = nullptr;
    CUDA_CHECK(cudaHostAlloc(&h_win, cap * sizeof(uint32_t), cudaHostAllocMapped));
    reg.col_window = h_win;  // freed by release() via cudaFreeHost
    void* d_win = nullptr;
    CUDA_CHECK(cudaHostGetDevicePointer(&d_win, h_win, 0));

    out.d_row_ptr        = static_cast<const uint64_t*>(d_row);
    out.d_col_idx        = nullptr;  // windowed: fed per-launch via map_col_window
    out.dst_type_tag     = src.dst_type_tag;
    out.n_rows           = src.n_rows;
    out.n_edges          = src.n_edges;  // FULL edge count (window math)
    out.h_row_ptr        = src.row_ptr;
    out.h_col_src        = src.col_idx;  // mmap/heap base (NEVER registered)
    out.h_col_window     = static_cast<uint32_t*>(h_win);
    out.d_col_window     = static_cast<uint32_t*>(d_win);
    out.window_cap_edges = cap;
    out.tiled            = true;
    active_flag          = true;
}

void PinnedTopologyView::register_dir_resident_(const HostCsrArrays& src,
                                                PinnedDirView&       out,
                                                bool&                active_flag,
                                                HostRegistration&    reg) {
    active_flag = false;
    if (src.row_ptr == nullptr || src.col_idx == nullptr) {
        return;  // direction not present
    }

    const std::size_t row_bytes = (src.n_rows + 1) * sizeof(uint64_t);
    const std::size_t col_bytes = src.n_edges * sizeof(uint32_t);

    // Allocate the CSR in DEVICE memory and stream it up from the (mmap/heap)
    // source ONCE, so the kernel reads adjacency from HBM instead of host pages
    // over PCIe. Stash each device buffer in `reg` right after cudaMalloc so a
    // throw on a later call still lets release() cudaFree the partial allocation.
    void* d_row = nullptr;
    void* d_col = nullptr;
    CUDA_CHECK(cudaMalloc(&d_row, row_bytes));
    reg.d_row_owned = d_row;
    CUDA_CHECK(cudaMalloc(&d_col, col_bytes));
    reg.d_col_owned = d_col;

    // ROW_PTR whole; COL_IDX in bounded chunks so the driver's bounce buffer for
    // the pageable (mmap) source stays small. No madvise on the source: it may be
    // a heap buffer (MADV_DONTNEED zero-fills anonymous pages), and the faulted
    // mmap pages are reclaimable + this upload is one-time.
    CUDA_CHECK(cudaMemcpy(d_row, src.row_ptr, row_bytes, cudaMemcpyHostToDevice));
    bool col_uploaded = false;
    if (!src.col_file_path.empty() && col_bytes > 0) {
        // The source is a file section: read it sequentially instead of
        // faulting it in page by page through the mapping. Same bytes, so the
        // device CSR and every sample drawn from it are unchanged.
        const auto t0 = std::chrono::steady_clock::now();
        SequentialReadStats st;
        std::string why;
        col_uploaded = upload_file_range_to_device_(src.col_file_path,
                                                    src.col_file_offset, col_bytes,
                                                    d_col, &st, &why);
        const double ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        if (col_uploaded) {
            std::cerr << "[PinnedTopologyView] resident COL_IDX upload: " << col_bytes
                      << " bytes read sequentially from " << src.col_file_path
                      << " (" << (st.direct ? "O_DIRECT" : "buffered") << ", "
                      << st.reads << " reads) in " << ms << " ms\n";
        } else {
            std::cerr << "[PinnedTopologyView] sequential COL_IDX upload failed ("
                      << why << "); copying from the mapping instead\n";
        }
    }
    if (!col_uploaded) {
        auto* cdst = reinterpret_cast<uint8_t*>(d_col);
        const auto* csrc = reinterpret_cast<const uint8_t*>(src.col_idx);
        const std::size_t CHUNK = std::size_t(256) << 20;  // 256 MB
        for (std::size_t off = 0; off < col_bytes; off += CHUNK) {
            const std::size_t len = (col_bytes - off < CHUNK) ? (col_bytes - off)
                                                              : CHUNK;
            CUDA_CHECK(cudaMemcpy(cdst + off, csrc + off, len,
                                  cudaMemcpyHostToDevice));
        }
    }

    out.d_row_ptr    = static_cast<const uint64_t*>(d_row);
    out.d_col_idx    = static_cast<const uint32_t*>(d_col);
    out.dst_type_tag = src.dst_type_tag;
    out.n_rows       = src.n_rows;
    out.n_edges      = src.n_edges;
    out.resident     = true;
    out.tiled        = false;
    active_flag      = true;
}
#else
void PinnedTopologyView::register_dir_(const HostCsrArrays&,
                                       PinnedDirView&,
                                       bool&,
                                       HostRegistration&) {}
void PinnedTopologyView::register_dir_tiled_(const HostCsrArrays&,
                                             PinnedDirView&,
                                             bool&,
                                             HostRegistration&,
                                             std::size_t) {}
void PinnedTopologyView::register_dir_resident_(const HostCsrArrays&,
                                                PinnedDirView&,
                                                bool&,
                                                HostRegistration&) {}
#endif

void PinnedTopologyView::release() noexcept {
#ifdef GNN_CUDA_ENABLED
    auto unregister = [](void* host_ptr) noexcept {
        if (host_ptr != nullptr) {
            cudaError_t e = cudaHostUnregister(host_ptr);
            (void)e;
            cudaGetLastError();  // swallow — release() is noexcept / best-effort
        }
    };
    unregister(fwd_reg_.row_ptr);
    unregister(fwd_reg_.col_idx);
    unregister(rev_reg_.row_ptr);
    unregister(rev_reg_.col_idx);
    auto free_window = [](void* host_ptr) noexcept {
        if (host_ptr != nullptr) {
            cudaError_t e = cudaFreeHost(host_ptr);
            (void)e;
            cudaGetLastError();  // swallow — release() is noexcept / best-effort
        }
    };
    free_window(fwd_reg_.col_window);
    free_window(rev_reg_.col_window);
    auto free_device = [](void* dev_ptr) noexcept {
        if (dev_ptr != nullptr) {
            cudaError_t e = cudaFree(dev_ptr);
            (void)e;
            cudaGetLastError();  // swallow — release() is noexcept / best-effort
        }
    };
    free_device(fwd_reg_.d_row_owned);
    free_device(fwd_reg_.d_col_owned);
    free_device(rev_reg_.d_row_owned);
    free_device(rev_reg_.d_col_owned);
#endif
    fwd_reg_    = {};
    rev_reg_    = {};
    fwd_        = {};
    rev_        = {};
    fwd_active_ = false;
    rev_active_ = false;
    registered_ = false;
}

}  // namespace mdb::gnn
