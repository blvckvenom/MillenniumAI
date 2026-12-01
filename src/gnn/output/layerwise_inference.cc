#include "gnn/output/layerwise_inference.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <functional>
#include <future>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <c10/util/Half.h>

#include "graph_models/gql/projection/projection_storage.h"
#include "storage/index/bplus_tree/bplus_tree.h"
// Last: through the batch assembler it can pull in <liburing.h>, which defines
// BLOCK_SIZE as a macro and would break a later header that declares one.
#include "gnn/output/embedding_writer.h"

namespace mdb::gnn {

// =============================================================================
// BptNeighborScan
// =============================================================================

struct BptNeighborScan::Cursor {
    BPlusTree<3>*    index = nullptr;
    bool             interruption_requested = false;  // the iterator keeps its address
    BptIter<3>       it;
    const Record<3>* rec = nullptr;

    void rewind() {
        it  = index->get_range(&interruption_requested,
                               Record<3>{0, 0, 0},
                               Record<3>{UINT64_MAX, UINT64_MAX, UINT64_MAX});
        rec = it.next();
    }

    // Records are (this endpoint, other endpoint, edge id), sorted, so the
    // records of a node are contiguous and those of smaller ids come first.
    void take(uint64_t node_id, std::vector<uint64_t>& out) {
        while (rec != nullptr && (*rec)[0] < node_id) {
            rec = it.next();
        }
        while (rec != nullptr && (*rec)[0] == node_id) {
            out.push_back((*rec)[1]);
            rec = it.next();
        }
    }
};

BptNeighborScan::BptNeighborScan(GQL::ProjectionStorage& storage, EdgeOrientation orientation) {
    // Same directions, in the same order, as lookup_neighbors_by_range():
    // the forward records of a node before its reverse ones.
    auto open = [](BPlusTree<3>* index, const char* name) {
        if (index == nullptr) {
            throw std::invalid_argument(std::string("BptNeighborScan: the projection has no ")
                                        + name + " index");
        }
        auto cursor = std::make_unique<Cursor>();
        cursor->index = index;
        return cursor;
    };
    if (orientation == EdgeOrientation::NATURAL || orientation == EdgeOrientation::UNDIRECTED) {
        forward_ = open(storage.get_from_to_edge_index(), "from_to_edge");
    }
    if (orientation == EdgeOrientation::REVERSE || orientation == EdgeOrientation::UNDIRECTED) {
        reverse_ = open(storage.get_to_from_edge_index(), "to_from_edge");
    }
}

BptNeighborScan::~BptNeighborScan() = default;

void BptNeighborScan::rewind() {
    if (forward_) forward_->rewind();
    if (reverse_) reverse_->rewind();
}

void BptNeighborScan::neighbors(uint64_t node_id, std::vector<uint64_t>& out) {
    out.clear();
    if (forward_) forward_->take(node_id, out);
    if (reverse_) reverse_->take(node_id, out);
}

namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

// =============================================================================
// Scratch matrix: one intermediate layer, [rows, cols], indexed by feature row
// =============================================================================

class ScratchMatrix {
public:
    ScratchMatrix(std::filesystem::path path, uint64_t rows, uint64_t cols,
                  LayerwiseInference::ScratchPrecision precision)
        : path_(std::move(path))
        , cols_(cols)
        , half_(precision == LayerwiseInference::ScratchPrecision::FLOAT16)
        , bytes_(rows * cols * (half_ ? sizeof(c10::Half) : sizeof(float)))
    {
        fd_ = ::open(path_.c_str(), O_CREAT | O_TRUNC | O_RDWR, 0644);
        if (fd_ < 0) {
            throw std::runtime_error("LayerwiseInference: cannot create scratch file "
                                     + path_.string() + ": " + std::strerror(errno));
        }
        if (::ftruncate(fd_, static_cast<off_t>(bytes_)) != 0) {
            const int err = errno;
            release_();
            throw std::runtime_error("LayerwiseInference: cannot size scratch file "
                                     + path_.string() + ": " + std::strerror(err));
        }
        void* p = ::mmap(nullptr, bytes_, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, 0);
        if (p == MAP_FAILED) {
            const int err = errno;
            release_();
            throw std::runtime_error("LayerwiseInference: cannot map scratch file "
                                     + path_.string() + ": " + std::strerror(err));
        }
        data_ = static_cast<char*>(p);
    }

    ~ScratchMatrix() { release_(); }

    ScratchMatrix(const ScratchMatrix&) = delete;
    ScratchMatrix& operator=(const ScratchMatrix&) = delete;

    uint64_t bytes() const { return bytes_; }

    // Once the layer is complete it is only read, at random rows.
    void advise_random() const {
        ::madvise(data_, bytes_, MADV_RANDOM);
    }

    const char* row_address(uint64_t row) const {
        return data_ + row * cols_ * (half_ ? sizeof(c10::Half) : sizeof(float));
    }
    uint64_t row_bytes() const { return cols_ * (half_ ? sizeof(c10::Half) : sizeof(float)); }

    void write_row(uint64_t row, const float* src) {
        if (half_) {
            auto* dst = reinterpret_cast<c10::Half*>(data_) + row * cols_;
            for (uint64_t j = 0; j < cols_; ++j) dst[j] = c10::Half(src[j]);
        } else {
            std::memcpy(reinterpret_cast<float*>(data_) + row * cols_, src, cols_ * sizeof(float));
        }
    }

    void copy_row(uint64_t row, float* dst) const {
        if (half_) {
            const auto* src = reinterpret_cast<const c10::Half*>(data_) + row * cols_;
            for (uint64_t j = 0; j < cols_; ++j) dst[j] = static_cast<float>(src[j]);
        } else {
            std::memcpy(dst, reinterpret_cast<const float*>(data_) + row * cols_, cols_ * sizeof(float));
        }
    }

    void add_row(uint64_t row, float* acc) const {
        if (half_) {
            const auto* src = reinterpret_cast<const c10::Half*>(data_) + row * cols_;
            for (uint64_t j = 0; j < cols_; ++j) acc[j] += static_cast<float>(src[j]);
        } else {
            const auto* src = reinterpret_cast<const float*>(data_) + row * cols_;
            for (uint64_t j = 0; j < cols_; ++j) acc[j] += src[j];
        }
    }

private:
    void release_() {
        if (data_ != nullptr) ::munmap(data_, bytes_);
        if (fd_ >= 0) ::close(fd_);
        data_ = nullptr;
        fd_   = -1;
        std::error_code ec;
        std::filesystem::remove(path_, ec);
    }

    std::filesystem::path path_;
    uint64_t              cols_;
    bool                  half_;
    uint64_t              bytes_;
    int                   fd_   = -1;
    char*                 data_ = nullptr;
};

// The representation a layer reads: the feature matrix for the outermost hop,
// the previous layer's scratch matrix afterwards.
struct LayerInput {
    const FeatureMatrix* features = nullptr;
    const ScratchMatrix* scratch  = nullptr;
    uint64_t             cols     = 0;

    void copy_row(uint64_t row, float* dst) const {
        if (scratch != nullptr) {
            scratch->copy_row(row, dst);
        } else if (features->dtype() == GnnDtype::FLOAT32) {
            std::memcpy(dst, features->row(row), cols * sizeof(float));
        } else {
            const auto* src = static_cast<const double*>(features->row(row));
            for (uint64_t j = 0; j < cols; ++j) dst[j] = static_cast<float>(src[j]);
        }
    }

    // Asks the kernel to start reading the pages of a row, without waiting.
    // Each gather thread reads its neighbours' rows one page fault at a time
    // on a random-access mapping, which keeps few reads in flight; issuing
    // the whole chunk's rows first lets the disk serve them concurrently.
    // Only a hint: the rows read afterwards, and so the results, are the same.
    void prefetch_row(uint64_t row) const {
        const char* addr;
        uint64_t    len;
        if (scratch != nullptr) {
            addr = scratch->row_address(row);
            len  = scratch->row_bytes();
        } else {
            addr = static_cast<const char*>(features->row(row));
            len  = cols * (features->dtype() == GnnDtype::FLOAT32 ? sizeof(float) : sizeof(double));
        }
        static const uintptr_t page = static_cast<uintptr_t>(::sysconf(_SC_PAGESIZE));
        const uintptr_t first = reinterpret_cast<uintptr_t>(addr) & ~(page - 1);
        const uintptr_t last  = reinterpret_cast<uintptr_t>(addr) + len;
        ::madvise(reinterpret_cast<void*>(first), last - first, MADV_WILLNEED);
    }

    void add_row(uint64_t row, float* acc) const {
        if (scratch != nullptr) {
            scratch->add_row(row, acc);
        } else if (features->dtype() == GnnDtype::FLOAT32) {
            const auto* src = static_cast<const float*>(features->row(row));
            for (uint64_t j = 0; j < cols; ++j) acc[j] += src[j];
        } else {
            const auto* src = static_cast<const double*>(features->row(row));
            for (uint64_t j = 0; j < cols; ++j) acc[j] += static_cast<float>(src[j]);
        }
    }
};

// =============================================================================
// One chunk of consecutive nodes (in ObjectId order) and its drawn neighbours
// =============================================================================

struct Chunk {
    uint64_t              begin = 0;     ///< Position of the first node
    uint64_t              count = 0;
    std::vector<uint64_t> node_ids;      ///< [count] raw ObjectIds
    std::vector<uint64_t> self_rows;     ///< [count] feature rows
    std::vector<uint64_t> offsets{0};    ///< [count + 1] into neighbor_ids
    std::vector<uint64_t> neighbor_ids;  ///< drawn neighbours, node by node, in draw order
    torch::Tensor         self;          ///< [count, cols] float32
    torch::Tensor         mean;          ///< [count, cols] float32
    double                gather_ms = 0.0;
    std::future<void>     gathered;
};

// Fills a chunk's self rows, read from self_in (the node's input features),
// and its neighbour means over in (the neighbours' previous layer). Each
// node's mean is summed in draw order by one thread, which keeps it
// independent of the threads.
void gather(Chunk& c, const LayerInput& self_in, const LayerInput& in, const RowMapping& rows) {
    const auto start = Clock::now();
    float* self = c.self.data_ptr<float>();
    float* mean = c.mean.data_ptr<float>();
    // Resolve every neighbour's row first; the sums below then hint the pages
    // of the rows a fixed distance ahead, so that many reads are in flight
    // per thread without pulling in more than the cache can hold.
    std::vector<uint64_t> nbr_rows(c.neighbor_ids.size());
    for (uint64_t j = 0; j < c.neighbor_ids.size(); ++j) {
        const auto row = rows.find(ObjectId(c.neighbor_ids[j]));
        if (!row) {
            uint64_t i = 0;
            while (c.offsets[i + 1] <= j) ++i;
            throw std::runtime_error(
                "LayerwiseInference: neighbour " + std::to_string(c.neighbor_ids[j])
                + " of node " + std::to_string(c.node_ids[i])
                + " has no row in the feature matrix");
        }
        nbr_rows[j] = *row;
    }
    constexpr uint64_t kLookahead = 256;  // rows hinted ahead of the sums, per thread
    uint64_t hinted = 0;
    const uint64_t total = nbr_rows.size();
    for (uint64_t i = 0; i < c.count; ++i) {
        self_in.copy_row(c.self_rows[i], self + i * self_in.cols);
        float* acc = mean + i * in.cols;
        const uint64_t first = c.offsets[i];
        const uint64_t last  = c.offsets[i + 1];
        for (uint64_t j = first; j < last; ++j) {
            for (const uint64_t limit = std::min(total, j + kLookahead); hinted < limit; ++hinted) {
                in.prefetch_row(nbr_rows[hinted]);
            }
            in.add_row(nbr_rows[j], acc);
        }
        if (last > first) {
            const float degree = static_cast<float>(last - first);
            for (uint64_t d = 0; d < in.cols; ++d) acc[d] /= degree;
        }
    }
    c.gather_ms = ms_since(start);
}

// =============================================================================
// Gathering workers
// =============================================================================

class GatherPool {
public:
    explicit GatherPool(uint64_t threads) {
        for (uint64_t t = 0; t < threads; ++t) {
            workers_.emplace_back([this] { work_(); });
        }
    }

    // Tasks still queued are dropped; a running one finishes before the join
    // returns, so the chunks it writes must outlive the pool.
    ~GatherPool() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stop_ = true;
        }
        cv_.notify_all();
        for (auto& w : workers_) w.join();
    }

    std::future<void> submit(std::function<void()> fn) {
        std::packaged_task<void()> task(std::move(fn));
        auto future = task.get_future();
        {
            std::lock_guard<std::mutex> lock(mutex_);
            queue_.push_back(std::move(task));
        }
        cv_.notify_one();
        return future;
    }

private:
    void work_() {
        for (;;) {
            std::packaged_task<void()> task;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                cv_.wait(lock, [this] { return stop_ || !queue_.empty(); });
                if (stop_) return;
                task = std::move(queue_.front());
                queue_.pop_front();
            }
            task();  // an exception is stored in the task's future
        }
    }

    std::mutex                             mutex_;
    std::condition_variable                cv_;
    std::deque<std::packaged_task<void()>> queue_;
    bool                                   stop_ = false;
    std::vector<std::thread>               workers_;
};

} // namespace

// =============================================================================
// LayerwiseInference
// =============================================================================

LayerwiseInference::LayerwiseInference(GraphSAGEModel&      model,
                                       const FeatureMatrix& features,
                                       const RowMapping&    rows,
                                       OrderedNeighborScan& scan,
                                       Config               config)
    : model_(model)
    , features_(features)
    , rows_(rows)
    , scan_(scan)
    , config_(std::move(config))
{
    const auto& mc = model_.config();
    if (config_.fanouts.size() != static_cast<size_t>(mc.num_layers)) {
        throw std::invalid_argument(
            "LayerwiseInference: " + std::to_string(config_.fanouts.size())
            + " fanouts for a model with " + std::to_string(mc.num_layers) + " layers");
    }
    if (features_.num_rows() != rows_.size()) {
        throw std::invalid_argument(
            "LayerwiseInference: the feature matrix has " + std::to_string(features_.num_rows())
            + " rows but the row mapping has " + std::to_string(rows_.size()));
    }
    if (features_.num_cols() != static_cast<uint64_t>(mc.input_dim)) {
        throw std::invalid_argument(
            "LayerwiseInference: the feature matrix has " + std::to_string(features_.num_cols())
            + " columns but the model reads " + std::to_string(mc.input_dim));
    }
    if (features_.dtype() != GnnDtype::FLOAT32 && features_.dtype() != GnnDtype::FLOAT64) {
        throw std::invalid_argument("LayerwiseInference: the feature matrix holds "
                                    + dtype_name(features_.dtype())
                                    + "; only float32 and float64 are supported");
    }
    if (config_.batch_size == 0 || config_.threads == 0) {
        throw std::invalid_argument("LayerwiseInference: batch_size and threads must be positive");
    }
    if (mc.num_layers > 1 && config_.scratch_dir.empty()) {
        throw std::invalid_argument("LayerwiseInference: a model with more than one layer "
                                    "needs a scratch directory");
    }
}

LayerwiseInference::Result LayerwiseInference::run(Sink& sink) {
    const auto start = Clock::now();
    const auto& mc = model_.config();
    const uint64_t K      = static_cast<uint64_t>(mc.num_layers);
    const uint64_t hidden = static_cast<uint64_t>(mc.hidden_dim);
    const uint64_t N      = rows_.size();

    Result result;
    result.nodes         = N;
    result.embedding_dim = hidden;
    result.layers        = K;
    if (N == 0) {
        result.total_ms = ms_since(start);
        return result;
    }

    model_.eval();
    torch::NoGradGuard no_grad;
    torch::Device device(torch::kCPU);
    if (!model_.parameters().empty()) {
        device = model_.parameters().begin()->device();
    }

    // Build the sorted index here, once, before the workers call find().
    (void)rows_.sorted_entry(0);

    if (K > 1) {
        std::filesystem::create_directories(config_.scratch_dir);
    }
    const bool half = config_.scratch_precision == ScratchPrecision::FLOAT16;
    uint64_t live_scratch = 0;

    // A node's own input to layer k is not its H_{k+1} but its representation
    // without neighbours, as the offline sampler builds the training batches:
    // it draws neighbours only for the frontier of each hop, so in layer k a
    // node closer to the seed than hop k aggregates nothing. That chain is
    // S_K = x, S_j = layer_j(S_{j+1}, 0), and it depends on the node's own
    // features only, so each chunk recomputes S_{k+1} from x instead of
    // keeping it in scratch. The neighbours contribute H_{k+1}, and the
    // embedding of v is H_0(v) = layer_0(S_1(v), mean_u H_1(u)), the seed's
    // representation in training.
    LayerInput self_in;
    self_in.features = &features_;
    self_in.cols     = features_.num_cols();

    std::unique_ptr<ScratchMatrix> input_scratch;  // H_{k+1}, once k+1 < K
    std::vector<uint64_t> list;
    std::vector<uint64_t> picks;

    for (int64_t k = static_cast<int64_t>(K) - 1; k >= 0; --k) {
        LayerInput in;
        if (input_scratch) {
            in.scratch = input_scratch.get();
            in.cols    = hidden;
        } else {
            in.features = &features_;
            in.cols     = features_.num_cols();
        }

        std::unique_ptr<ScratchMatrix> output_scratch;
        if (k > 0) {
            const auto name = "layer_" + std::to_string(k) + (half ? ".f16" : ".f32");
            output_scratch = std::make_unique<ScratchMatrix>(
                config_.scratch_dir / name, N, hidden, config_.scratch_precision);
            live_scratch += output_scratch->bytes();
            result.peak_scratch_bytes = std::max(result.peak_scratch_bytes, live_scratch);
        }

        const uint64_t fanout   = config_.fanouts[static_cast<size_t>(k)];
        const uint64_t capacity = 2 * config_.threads;  // chunks in flight
        scan_.rewind();

        // Declared before the pool: a worker may still be writing a chunk
        // when an exception unwinds this scope, and the pool joins first.
        std::deque<Chunk> window;
        GatherPool pool(config_.threads);
        uint64_t next = 0;

        while (next < N || !window.empty()) {
            while (next < N && window.size() < capacity) {
                const auto scan_start = Clock::now();
                Chunk& c = window.emplace_back();
                c.begin = next;
                c.count = std::min(config_.batch_size, N - next);
                c.node_ids.reserve(c.count);
                c.self_rows.reserve(c.count);
                c.offsets.reserve(c.count + 1);
                for (uint64_t i = 0; i < c.count; ++i) {
                    const auto [node_id, row] = rows_.sorted_entry(next + i);
                    c.node_ids.push_back(node_id);
                    c.self_rows.push_back(row);
                    scan_.neighbors(node_id, list);
                    if (!list.empty()) {
                        EmbeddingWriter::keyed_choose(
                            list.size(), fanout,
                            EmbeddingWriter::keyed_stream_seed(config_.seed,
                                                               static_cast<uint64_t>(k),
                                                               node_id),
                            picks);
                        for (uint64_t p : picks) {
                            c.neighbor_ids.push_back(list[p]);
                        }
                    }
                    c.offsets.push_back(c.neighbor_ids.size());
                }
                next += c.count;
                const auto n = static_cast<int64_t>(c.count);
                const auto d = static_cast<int64_t>(in.cols);
                c.self = torch::empty({n, static_cast<int64_t>(self_in.cols)}, torch::kFloat32);
                c.mean = torch::zeros({n, d}, torch::kFloat32);
                result.scan_ms += ms_since(scan_start);

                Chunk* chunk = &c;  // deque::emplace_back keeps references valid
                c.gathered = pool.submit([chunk, &self_in, &in, this] {
                    gather(*chunk, self_in, in, rows_);
                });
            }

            Chunk& c = window.front();
            c.gathered.get();  // rethrows a worker's exception
            result.gather_ms += c.gather_ms;

            const auto compute_start = Clock::now();
            auto self_dev = c.self.to(device);
            for (int64_t j = static_cast<int64_t>(K) - 1; j > k; --j) {
                self_dev = model_.apply_layer(j, self_dev, torch::zeros_like(self_dev));
            }
            auto out = model_.apply_layer(k, self_dev, c.mean.to(device))
                           .to(torch::kCPU, torch::kFloat32)
                           .contiguous();
            result.compute_ms += ms_since(compute_start);

            const auto write_start = Clock::now();
            const float* o = out.data_ptr<float>();
            for (uint64_t i = 0; i < c.count; ++i) {
                if (output_scratch) {
                    output_scratch->write_row(c.self_rows[i], o + i * hidden);
                } else {
                    sink.put(c.begin + i, ObjectId(c.node_ids[i]), o + i * hidden);
                }
            }
            result.write_ms += ms_since(write_start);
            window.pop_front();
        }

        if (output_scratch) {
            output_scratch->advise_random();
        }
        if (input_scratch) {
            live_scratch -= input_scratch->bytes();
        }
        input_scratch = std::move(output_scratch);  // the layer read is deleted here
    }

    result.total_ms = ms_since(start);
    return result;
}

} // namespace mdb::gnn
