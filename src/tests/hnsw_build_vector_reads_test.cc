// An HNSW index built from a property reads each vector from the tensor store
// once, and builds the same graph wherever in tensors.dat the vectors lie.
//
// The builders insert one node at a time, and every insertion measures its
// distance to hundreds of nodes already in the graph, in no order of tensor
// id. The TensorManager keeps the first tensors-static bytes of tensors.dat
// in memory and serves the rest through a cache of 64 KB frames, so when a
// property lies past the static part and does not fit in the frames, most of
// those distances miss and read a whole 64 KB block with pread to get one
// vector of a kilobyte. That is the geometry a property written after another
// one has: the whole of it sits past the static part.
//
// The builds here put the vectors in that geometry, one block of static
// memory and two frames, through index_property over a Quad Model property,
// and count the read system calls the build makes (syscr in /proc/self/io).
// The scan visits the vectors in the order of their ObjectIds, float tensors
// before double ones and each kind by position in the file. They are written
// in that order, so reading each vector once reads each block once.
//
// The second test builds the index twice over the same database, once with
// index_property and once by feeding index_single the same records in the
// same order, a path that reads every vector from the tensor store, and
// checks that both write the same hnsw.dat byte for byte. The vectors mix
// float and double tensors, because the index measures double tensors after
// casting them to float, and carry one tensor of the wrong width in the
// middle, which the builders skip without creating a node.

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include <unistd.h>

#include <gtest/gtest.h>

#include "graph_models/model_destroyer.h"
#include "graph_models/object_id.h"
#include "graph_models/quad_model/quad_model.h"
#include "graph_models/quad_model/quad_object_id.h"
#include "misc/bytes_encoder.h"
#include "storage/index/bplus_tree/bplus_tree.h"
#include "storage/index/hnsw/hnsw_index.h"
#include "storage/index/hnsw/hnsw_index_manager.h"
#include "storage/index/hnsw/hnsw_metric.h"
#include "storage/index/record.h"
#include "storage/page/page.h"
#include "system/file_manager.h"
#include "system/system.h"
#include "system/tensor_manager.h"

namespace fs = std::filesystem;

namespace {

constexpr uint64_t MIB = 1024ull * 1024;
constexpr uint64_t BLOCK = TensorManager::BLOCK_SIZE;

constexpr uint64_t DIM = 256;
constexpr uint64_t NUM_VECTORS = 500;
constexpr uint64_t MAX_NEIGHBORS = 8;
constexpr uint64_t EF_CONSTRUCTION = 40;
constexpr char KEY[] = "vec";

// The last quarter of the vectors is stored as double tensors.
bool stored_as_double(uint64_t i)
{
    return i >= NUM_VECTORS - NUM_VECTORS / 4;
}

std::vector<std::vector<float>> make_vectors()
{
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<std::vector<float>> vectors(NUM_VECTORS, std::vector<float>(DIM));
    for (auto& v : vectors) {
        for (auto& x : v) {
            x = dist(rng);
        }
    }
    return vectors;
}

uint64_t read_syscalls()
{
    std::ifstream io("/proc/self/io");
    std::string field;
    uint64_t value = 0;
    while (io >> field >> value) {
        if (field == "syscr:") {
            return value;
        }
    }
    ADD_FAILURE() << "no syscr line in /proc/self/io";
    return 0;
}

// Appends tensors to a tensors.dat with the layout TensorManager::create_id
// gives them: a varint byte count followed by the bytes, starting on the next
// block when fewer than MIN_PAGE_REMAINING_BYTES remain in the current one.
// append returns the tensor id, the offset of the count.
class TensorFile {
public:
    explicit TensorFile(const fs::path& path) :
        out(path, std::ios::binary | std::ios::trunc)
    { }

    template<typename T>
    uint64_t append(const std::vector<T>& values)
    {
        const uint64_t num_bytes = values.size() * sizeof(T);
        const uint64_t remaining_in_block = BLOCK - (end % BLOCK);
        if (remaining_in_block < TensorManager::MIN_PAGE_REMAINING_BYTES) {
            const char padding[TensorManager::MIN_PAGE_REMAINING_BYTES] = {};
            out.write(padding, static_cast<std::streamsize>(remaining_in_block));
            end += remaining_in_block;
        }
        const uint64_t id = end;
        char size_buf[TensorManager::MAX_SIZE_BYTES];
        const uint64_t size_bytes = BytesEncoder::write_size(size_buf, num_bytes);
        out.write(size_buf, static_cast<std::streamsize>(size_bytes));
        out.write(reinterpret_cast<const char*>(values.data()), static_cast<std::streamsize>(num_bytes));
        end += size_bytes + num_bytes;
        return id;
    }

private:
    std::ofstream out;
    uint64_t end = 0;
};

std::string read_file(const fs::path& path)
{
    std::ifstream in(path, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

// A Quad Model database whose property KEY holds the vectors of make_vectors,
// with the tensor buffers given.
class VectorDatabase {
public:
    // (value, node) of every record under KEY, in the order of key_value_object
    const std::vector<std::pair<uint64_t, uint64_t>> records;

    VectorDatabase(const fs::path& db, uint64_t tensor_static, uint64_t tensor_dynamic) :
        records { write_files(db) },
        system { db.string(), 8 * MIB, 8 * MIB, 32 * MIB, 8 * MIB, tensor_static, tensor_dynamic, 1 },
        model { QuadModel::init() }
    {
        const ObjectId key = QuadObjectId::get_string(KEY);
        for (const auto& [value, node] : records) {
            quad_model.key_value_object->insert({ key.id, value, node });
        }
    }

    std::unique_ptr<HNSW::HNSWIndex> new_index(const std::string& name) const
    {
        auto index = HNSW::HNSWIndex::create(
            name,
            DIM,
            MAX_NEIGHBORS,
            EF_CONSTRUCTION,
            HNSW::metric_type2metric_func(HNSW::MetricType::COSINE_DISTANCE)
        );
        index->set_level_seed(42);
        return index;
    }

    uint64_t tensor_file_blocks() const
    {
        return (tensor_manager.get_end() + BLOCK - 1) / BLOCK;
    }

private:
    System system;
    std::unique_ptr<ModelDestroyer> model;

    // tensors.dat is written before the TensorManager starts, as an import or
    // an earlier server leaves it, so its first tensors-static bytes are what
    // the manager loads into memory at startup. Returns the records to insert.
    static std::vector<std::pair<uint64_t, uint64_t>> write_files(const fs::path& db)
    {
        fs::create_directories(db);
        // An empty B+tree is one zeroed page in each of its two files.
        const std::vector<char> zeroed(Page::SIZE, 0);
        for (const char* file : { "key_value_object.dir", "key_value_object.leaf" }) {
            std::ofstream out(db / file, std::ios::binary);
            out.write(zeroed.data(), static_cast<std::streamsize>(zeroed.size()));
        }

        const auto vectors = make_vectors();
        std::vector<std::pair<uint64_t, uint64_t>> records;
        TensorFile file(db / TensorManager::TENSORS_FILENAME);
        for (uint64_t i = 0; i < NUM_VECTORS; ++i) {
            const uint64_t node = ObjectId::MASK_ANON_INLINED | i;
            if (stored_as_double(i)) {
                const std::vector<double> as_double(vectors[i].begin(), vectors[i].end());
                records.emplace_back(ObjectId::MASK_TENSOR_DOUBLE_EXTERN | file.append(as_double), node);
            } else {
                records.emplace_back(ObjectId::MASK_TENSOR_FLOAT_EXTERN | file.append(vectors[i]), node);
            }
            if (i == NUM_VECTORS / 2) {
                // A tensor of another width, which the builders must skip.
                const uint64_t narrow = file.append(std::vector<float> { 1.0f, 2.0f, 3.0f });
                records.emplace_back(ObjectId::MASK_TENSOR_FLOAT_EXTERN | narrow,
                                     ObjectId::MASK_ANON_INLINED | (NUM_VECTORS + 1));
            }
        }
        std::sort(records.begin(), records.end());
        return records;
    }
};

class HnswBuildVectorReads : public ::testing::Test {
protected:
    fs::path db;

    void SetUp() override
    {
        const std::string test_name = ::testing::UnitTest::GetInstance()->current_test_info()->name();
        db = fs::temp_directory_path() / ("mdb_hnsw_build_reads_" + std::to_string(::getpid()) + "_" + test_name);
        fs::remove_all(db);
    }

    void TearDown() override
    {
        fs::remove_all(db);
    }
};

// One block of static memory and two frames: all but the first 63 vectors
// lie past the static part, spread over nine blocks.
constexpr uint64_t SMALL_STATIC = BLOCK;
constexpr uint64_t SMALL_DYNAMIC = 2 * BLOCK;

TEST_F(HnswBuildVectorReads, ABuildReadsEachBlockOfTheTensorFileOnce)
{
    const VectorDatabase database(db, SMALL_STATIC, SMALL_DYNAMIC);
    auto index = database.new_index("vectors");

    // Reading /proc/self/io is itself a read, counted after its own value.
    const uint64_t probe_reads = read_syscalls();
    const uint64_t probe_cost = read_syscalls() - probe_reads;

    const uint64_t reads_before = read_syscalls();
    const uint64_t inserted = index->index_property(KEY);
    const uint64_t reads = read_syscalls() - reads_before - probe_cost;

    const uint64_t blocks = database.tensor_file_blocks();
    RecordProperty("reads", std::to_string(reads));
    RecordProperty("tensor_file_blocks", std::to_string(blocks));
    ASSERT_EQ(inserted, NUM_VECTORS);
    ASSERT_GT(blocks, 4u) << "the vectors must spread over several blocks";
    EXPECT_LE(reads, blocks) << "the build read " << reads << " times from a tensor file of " << blocks << " blocks";
}

TEST_F(HnswBuildVectorReads, TheIndexIsTheOneBuiltFromTheTensorStore)
{
    const VectorDatabase database(db, SMALL_STATIC, SMALL_DYNAMIC);
    HNSW::HNSWIndexManager manager;

    auto built = database.new_index("built");
    ASSERT_EQ(built->index_property(KEY), NUM_VECTORS);
    manager.write_to_disk("built", built.get());

    auto from_store = database.new_index("from_store");
    uint64_t inserted = 0;
    for (const auto& [value, node] : database.records) {
        inserted += from_store->index_single<false>(ObjectId(node), ObjectId(value)) ? 1 : 0;
    }
    ASSERT_EQ(inserted, NUM_VECTORS);
    manager.write_to_disk("from_store", from_store.get());

    const fs::path dir = file_manager.get_file_path(HNSW::HNSWIndexManager::HNSW_INDEX_DIR);
    const std::string built_bytes = read_file(fs::path(dir) / "built" / HNSW::HNSWIndex::DATA_FILENAME);
    const std::string store_bytes = read_file(fs::path(dir) / "from_store" / HNSW::HNSWIndex::DATA_FILENAME);
    ASSERT_GT(built_bytes.size(), NUM_VECTORS * sizeof(HNSW::HNSWNode));
    EXPECT_TRUE(built_bytes == store_bytes) << "hnsw.dat differs: " << built_bytes.size() << " and "
                                            << store_bytes.size() << " bytes";
}

} // namespace
