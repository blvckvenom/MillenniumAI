#include <gtest/gtest.h>

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <sys/resource.h>
#include <unistd.h>

#include "gnn/storage/block_store.h"
#include "gnn/storage/cache_file.h"
#include "gnn/storage/cache_stream_writer.h"
#include "gnn/storage/cpu_cache.h"
#include "gnn/storage/four_level_store.h"
#include "gnn/storage/gpu_cache.h"
#include "gnn/storage/feature_matrix.h"
#include "gnn/storage/gnn_dtype.h"
#include "gnn/storage/packed_batch_store.h"
#include "gnn/storage/row_mapping.h"
#include "gnn/sampling/graph_sample.h"
#include "gnn/sampling/minhash_reorderer.h"
#include "gnn/sampling/sample_storage.h"
#include "gnn/sampling/sampling_config.h"
#include "gnn/training/batch_assembler.h"
#include "graph_models/object_id.h"
#include "gnn/tests/test_helpers.h"
#include "misc/ablation_registry.h"

namespace fs = std::filesystem;
using namespace mdb::gnn;

namespace {

// The value a boolean ablation switch takes in this process, decided the way
// Ablation::flag decides it: unset gives the fallback; "0", "false", "no" or
// the empty string, in any letter case, give false; anything else gives true.
// The OFF ctest entries set the variable for the whole binary, so a test that
// tells the two arms apart reads it to know which arm it is checking.
bool ablation_flag_expected(const char* name, bool fallback) {
    const char* v = std::getenv(name);
    if (v == nullptr) return fallback;
    std::string low(v);
    for (auto& c : low) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return !(low.empty() || low == "0" || low == "false" || low == "no");
}

}  // namespace

// =============================================================================
// Test Fixture
// =============================================================================

class FourLevelStoreTest : public GnnStorageTest {
protected:
    static constexpr uint64_t N = 8;
    static constexpr uint64_t D = 4;

    // Known feature values: row r, col c -> value = (r+1)*100 + (c+1)
    // Row 0: [101, 102, 103, 104]
    // Row 7: [801, 802, 803, 804]
    std::vector<ObjectId> node_oids_;
    std::vector<float> features_;
    std::unique_ptr<FeatureMatrix> fm_;
    std::unique_ptr<RowMapping> rm_;

    void SetUp() override {
        GnnStorageTest::SetUp();

        node_oids_.resize(N);
        for (uint64_t i = 0; i < N; ++i)
            node_oids_[i] = ObjectId(0xD400000000000000ULL | i);

        features_.resize(N * D);
        for (uint64_t r = 0; r < N; ++r)
            for (uint64_t c = 0; c < D; ++c)
                features_[r * D + c] = static_cast<float>((r + 1) * 100 + (c + 1));

        auto fmat_path = test_dir_ / "test.fmat";
        auto rmap_path = test_dir_ / "test.rmap";
        auto fm_tmp = FeatureMatrix::create(fmat_path, N, D, GnnDtype::FLOAT32, features_.data());
        fm_ = std::make_unique<FeatureMatrix>(std::move(fm_tmp));
        auto rm_tmp = RowMapping::create(rmap_path, node_oids_);
        rm_ = std::make_unique<RowMapping>(std::move(rm_tmp));
    }

    float expected_feature(uint64_t row, uint64_t dim) const {
        return static_cast<float>((row + 1) * 100 + (dim + 1));
    }
};

// =============================================================================
// CpuCache: Build and Load — verify contents round-trip
// =============================================================================

TEST_F(FourLevelStoreTest, CpuCache_BuildAndLoad) {
    auto cache_path = test_dir_ / "cpu_cache.bin";
    std::vector<ObjectId> nodes = {node_oids_[0], node_oids_[1], node_oids_[2]};
    CpuCache::build(nodes, *fm_, *rm_, cache_path);

    CpuCache cache(cache_path);
    EXPECT_EQ(cache.num_nodes(), 3u);
    EXPECT_EQ(cache.feature_dim(), D);
    EXPECT_TRUE(cache.contains(node_oids_[0]));
    EXPECT_TRUE(cache.contains(node_oids_[1]));
    EXPECT_TRUE(cache.contains(node_oids_[2]));
    EXPECT_FALSE(cache.contains(node_oids_[5]));
    EXPECT_FALSE(cache.contains(node_oids_[7]));

    // Lookup: 2 hits (node 0, node 2), 1 miss (node 5)
    auto result = cache.lookup({node_oids_[0], node_oids_[5], node_oids_[2]});
    ASSERT_EQ(result.hit_positions.size(), 2u);
    ASSERT_EQ(result.miss_positions.size(), 1u);
    EXPECT_EQ(result.hit_positions[0], 0u);   // node_oids_[0] at input position 0
    EXPECT_EQ(result.hit_positions[1], 2u);   // node_oids_[2] at input position 2
    EXPECT_EQ(result.miss_positions[0], 1u);  // node_oids_[5] at input position 1
    EXPECT_EQ(result.feature_dim, D);
    EXPECT_EQ(result.elem_size, sizeof(float));

    auto* data = reinterpret_cast<const float*>(result.features.data());
    // First hit is node 0 -> features [101, 102, 103, 104]
    EXPECT_FLOAT_EQ(data[0], 101.0f);
    EXPECT_FLOAT_EQ(data[1], 102.0f);
    EXPECT_FLOAT_EQ(data[2], 103.0f);
    EXPECT_FLOAT_EQ(data[3], 104.0f);
    // Second hit is node 2 -> features [301, 302, 303, 304]
    EXPECT_FLOAT_EQ(data[D + 0], 301.0f);
    EXPECT_FLOAT_EQ(data[D + 1], 302.0f);
    EXPECT_FLOAT_EQ(data[D + 2], 303.0f);
    EXPECT_FLOAT_EQ(data[D + 3], 304.0f);
}

// =============================================================================
// CacheFile: GNNC magic and header validation
// =============================================================================

TEST_F(FourLevelStoreTest, CacheFile_MagicAndHeader) {
    auto cache_path = test_dir_ / "cpu_header.bin";
    std::vector<ObjectId> nodes = {node_oids_[0]};
    CpuCache::build(nodes, *fm_, *rm_, cache_path);

    // Read raw header from file and validate
    std::ifstream f(cache_path, std::ios::binary);
    ASSERT_TRUE(f.is_open());
    CacheFileHeader hdr{};
    f.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    ASSERT_TRUE(f.good());

    EXPECT_EQ(hdr.magic, CacheFileHeader::MAGIC);
    EXPECT_EQ(hdr.version, 1u);
    EXPECT_EQ(hdr.num_nodes, 1u);
    EXPECT_EQ(hdr.feature_dim, D);
    EXPECT_EQ(hdr.get_dtype(), GnnDtype::FLOAT32);
    EXPECT_TRUE(hdr.is_valid());

    // Validate total file size
    auto file_size = fs::file_size(cache_path);
    size_t expected = CacheFileHeader::SIZE        // 32 bytes
                    + 1 * sizeof(uint64_t)         // 1 ObjectId
                    + 1 * D * sizeof(float);       // 1 row of features
    EXPECT_EQ(file_size, expected);
}

// =============================================================================
// CpuCache: Empty cache (0 nodes)
// =============================================================================

TEST_F(FourLevelStoreTest, CpuCache_EmptyCache) {
    auto cache_path = test_dir_ / "cpu_empty.bin";
    std::vector<ObjectId> nodes = {};
    CpuCache::build(nodes, *fm_, *rm_, cache_path);

    CpuCache cache(cache_path);
    EXPECT_EQ(cache.num_nodes(), 0u);
    EXPECT_EQ(cache.feature_dim(), D);
    EXPECT_EQ(cache.memory_bytes(), 0u);
    EXPECT_EQ(cache.data_ptr(), nullptr);

    // All lookups should miss
    auto result = cache.lookup({node_oids_[0], node_oids_[1]});
    EXPECT_EQ(result.hit_positions.size(), 0u);
    EXPECT_EQ(result.miss_positions.size(), 2u);
    EXPECT_EQ(result.miss_positions[0], 0u);
    EXPECT_EQ(result.miss_positions[1], 1u);
    EXPECT_TRUE(result.features.empty());
}

// =============================================================================
// CpuCache: All nodes cached — every lookup is a hit
// =============================================================================

TEST_F(FourLevelStoreTest, CpuCache_AllNodesCached) {
    auto cache_path = test_dir_ / "cpu_full.bin";
    CpuCache::build(node_oids_, *fm_, *rm_, cache_path);

    CpuCache cache(cache_path);
    EXPECT_EQ(cache.num_nodes(), N);
    EXPECT_EQ(cache.memory_bytes(), N * D * sizeof(float));
    EXPECT_NE(cache.data_ptr(), nullptr);

    // Lookup all nodes
    auto result = cache.lookup(node_oids_);
    EXPECT_EQ(result.hit_positions.size(), N);
    EXPECT_EQ(result.miss_positions.size(), 0u);

    // Verify all feature values
    auto* data = reinterpret_cast<const float*>(result.features.data());
    for (uint64_t r = 0; r < N; ++r) {
        for (uint64_t c = 0; c < D; ++c) {
            EXPECT_FLOAT_EQ(data[r * D + c], expected_feature(r, c))
                << "Node " << r << ", dim " << c;
        }
    }
}

// =============================================================================
// CpuCache: Single node — minimal non-empty cache
// =============================================================================

TEST_F(FourLevelStoreTest, CpuCache_SingleNode) {
    auto cache_path = test_dir_ / "cpu_single.bin";
    std::vector<ObjectId> nodes = {node_oids_[5]};
    CpuCache::build(nodes, *fm_, *rm_, cache_path);

    CpuCache cache(cache_path);
    EXPECT_EQ(cache.num_nodes(), 1u);
    EXPECT_TRUE(cache.contains(node_oids_[5]));
    EXPECT_FALSE(cache.contains(node_oids_[0]));

    // Hit on the only cached node
    auto result = cache.lookup({node_oids_[5]});
    ASSERT_EQ(result.hit_positions.size(), 1u);
    EXPECT_EQ(result.hit_positions[0], 0u);

    auto* data = reinterpret_cast<const float*>(result.features.data());
    // Node 5 -> features [601, 602, 603, 604]
    EXPECT_FLOAT_EQ(data[0], 601.0f);
    EXPECT_FLOAT_EQ(data[1], 602.0f);
    EXPECT_FLOAT_EQ(data[2], 603.0f);
    EXPECT_FLOAT_EQ(data[3], 604.0f);
}

// =============================================================================
// CpuCache: Lookup with duplicate ObjectIds in request
// =============================================================================

TEST_F(FourLevelStoreTest, CpuCache_DuplicateLookup) {
    auto cache_path = test_dir_ / "cpu_dup.bin";
    std::vector<ObjectId> nodes = {node_oids_[3]};
    CpuCache::build(nodes, *fm_, *rm_, cache_path);

    CpuCache cache(cache_path);

    // Same node requested twice -> two hits, same features
    auto result = cache.lookup({node_oids_[3], node_oids_[3]});
    ASSERT_EQ(result.hit_positions.size(), 2u);
    EXPECT_EQ(result.hit_positions[0], 0u);
    EXPECT_EQ(result.hit_positions[1], 1u);
    EXPECT_EQ(result.miss_positions.size(), 0u);

    auto* data = reinterpret_cast<const float*>(result.features.data());
    // Both hits return features for node 3 -> [401, 402, 403, 404]
    for (int h = 0; h < 2; ++h) {
        EXPECT_FLOAT_EQ(data[h * D + 0], 401.0f) << "hit " << h;
        EXPECT_FLOAT_EQ(data[h * D + 1], 402.0f) << "hit " << h;
        EXPECT_FLOAT_EQ(data[h * D + 2], 403.0f) << "hit " << h;
        EXPECT_FLOAT_EQ(data[h * D + 3], 404.0f) << "hit " << h;
    }
}

// =============================================================================
// CpuCache: Lookup with empty request
// =============================================================================

TEST_F(FourLevelStoreTest, CpuCache_EmptyLookup) {
    auto cache_path = test_dir_ / "cpu_elookup.bin";
    std::vector<ObjectId> nodes = {node_oids_[0]};
    CpuCache::build(nodes, *fm_, *rm_, cache_path);

    CpuCache cache(cache_path);
    auto result = cache.lookup({});
    EXPECT_EQ(result.hit_positions.size(), 0u);
    EXPECT_EQ(result.miss_positions.size(), 0u);
    EXPECT_TRUE(result.features.empty());
}

// =============================================================================
// CpuCache: Move semantics
// =============================================================================

TEST_F(FourLevelStoreTest, CpuCache_MoveConstructor) {
    auto cache_path = test_dir_ / "cpu_move.bin";
    std::vector<ObjectId> nodes = {node_oids_[0], node_oids_[1]};
    CpuCache::build(nodes, *fm_, *rm_, cache_path);

    CpuCache original(cache_path);
    ASSERT_EQ(original.num_nodes(), 2u);

    CpuCache moved(std::move(original));
    EXPECT_EQ(moved.num_nodes(), 2u);
    EXPECT_TRUE(moved.contains(node_oids_[0]));
    EXPECT_TRUE(moved.contains(node_oids_[1]));
    EXPECT_NE(moved.data_ptr(), nullptr);

    // Moved-from should be empty
    EXPECT_EQ(original.num_nodes(), 0u);
    EXPECT_EQ(original.data_ptr(), nullptr);
}

TEST_F(FourLevelStoreTest, CpuCache_MoveAssignment) {
    auto cache_path1 = test_dir_ / "cpu_move1.bin";
    auto cache_path2 = test_dir_ / "cpu_move2.bin";
    CpuCache::build({node_oids_[0]}, *fm_, *rm_, cache_path1);
    CpuCache::build({node_oids_[7]}, *fm_, *rm_, cache_path2);

    CpuCache cache1(cache_path1);
    CpuCache cache2(cache_path2);
    ASSERT_TRUE(cache1.contains(node_oids_[0]));
    ASSERT_TRUE(cache2.contains(node_oids_[7]));

    cache1 = std::move(cache2);
    EXPECT_TRUE(cache1.contains(node_oids_[7]));
    EXPECT_FALSE(cache1.contains(node_oids_[0]));
    EXPECT_EQ(cache2.num_nodes(), 0u);
}

// =============================================================================
// CpuCache: Non-sequential node subset preserves correct features
// =============================================================================

TEST_F(FourLevelStoreTest, CpuCache_NonSequentialNodes) {
    auto cache_path = test_dir_ / "cpu_nonseq.bin";
    // Cache nodes 1, 4, 7 (non-contiguous)
    std::vector<ObjectId> nodes = {node_oids_[1], node_oids_[4], node_oids_[7]};
    CpuCache::build(nodes, *fm_, *rm_, cache_path);

    CpuCache cache(cache_path);
    EXPECT_EQ(cache.num_nodes(), 3u);

    // Lookup in reverse order
    auto result = cache.lookup({node_oids_[7], node_oids_[4], node_oids_[1]});
    ASSERT_EQ(result.hit_positions.size(), 3u);
    EXPECT_EQ(result.miss_positions.size(), 0u);

    auto* data = reinterpret_cast<const float*>(result.features.data());
    // Hit 0: node 7 -> [801, 802, 803, 804]
    EXPECT_FLOAT_EQ(data[0 * D + 0], 801.0f);
    EXPECT_FLOAT_EQ(data[0 * D + 3], 804.0f);
    // Hit 1: node 4 -> [501, 502, 503, 504]
    EXPECT_FLOAT_EQ(data[1 * D + 0], 501.0f);
    EXPECT_FLOAT_EQ(data[1 * D + 3], 504.0f);
    // Hit 2: node 1 -> [201, 202, 203, 204]
    EXPECT_FLOAT_EQ(data[2 * D + 0], 201.0f);
    EXPECT_FLOAT_EQ(data[2 * D + 3], 204.0f);
}

// =============================================================================
// CpuCache: FLOAT64 dtype round-trip
// =============================================================================

TEST_F(FourLevelStoreTest, CpuCache_Float64) {
    // Create FLOAT64 FeatureMatrix
    auto fmat64_path = test_dir_ / "test64.fmat";
    auto rmap64_path = test_dir_ / "test64.rmap";

    std::vector<double> features64(N * D);
    for (uint64_t r = 0; r < N; ++r)
        for (uint64_t c = 0; c < D; ++c)
            features64[r * D + c] = static_cast<double>((r + 1) * 1000 + (c + 1));

    auto fm64 = FeatureMatrix::create(fmat64_path, N, D, GnnDtype::FLOAT64, features64.data());
    auto rm64 = RowMapping::create(rmap64_path, node_oids_);

    auto cache_path = test_dir_ / "cpu_f64.bin";
    std::vector<ObjectId> nodes = {node_oids_[2], node_oids_[6]};
    CpuCache::build(nodes, fm64, rm64, cache_path);

    CpuCache cache(cache_path);
    EXPECT_EQ(cache.num_nodes(), 2u);
    EXPECT_EQ(cache.memory_bytes(), 2 * D * sizeof(double));

    auto result = cache.lookup({node_oids_[2], node_oids_[6]});
    ASSERT_EQ(result.hit_positions.size(), 2u);
    EXPECT_EQ(result.elem_size, sizeof(double));

    auto* data = reinterpret_cast<const double*>(result.features.data());
    // Node 2 -> [3001, 3002, 3003, 3004]
    EXPECT_DOUBLE_EQ(data[0], 3001.0);
    EXPECT_DOUBLE_EQ(data[1], 3002.0);
    EXPECT_DOUBLE_EQ(data[2], 3003.0);
    EXPECT_DOUBLE_EQ(data[3], 3004.0);
    // Node 6 -> [7001, 7002, 7003, 7004]
    EXPECT_DOUBLE_EQ(data[D + 0], 7001.0);
    EXPECT_DOUBLE_EQ(data[D + 3], 7004.0);
}

// =============================================================================
// CpuCache: is_pinned() returns false (no CUDA in test environment)
// =============================================================================

TEST_F(FourLevelStoreTest, CpuCache_PinnedFlag) {
    auto cache_path = test_dir_ / "cpu_pinned.bin";
    CpuCache::build({node_oids_[0]}, *fm_, *rm_, cache_path);

    CpuCache cache(cache_path);
    // In non-CUDA builds, memory is never pinned
#ifndef GNN_CUDA_ENABLED
    EXPECT_FALSE(cache.is_pinned());
#endif
    // In either case, data_ptr() should be valid for non-empty cache
    EXPECT_NE(cache.data_ptr(), nullptr);
}

// =============================================================================
// Error: build() with ObjectId not in RowMapping
// =============================================================================

TEST_F(FourLevelStoreTest, CpuCache_BuildMissingOid) {
    auto cache_path = test_dir_ / "cpu_bad.bin";
    ObjectId bad_oid(0xD4000000DEADBEEFULL);
    std::vector<ObjectId> nodes = {node_oids_[0], bad_oid};

    EXPECT_THROW(
        CpuCache::build(nodes, *fm_, *rm_, cache_path),
        std::runtime_error
    );
}

// =============================================================================
// Error: Loading a truncated file
// =============================================================================

TEST_F(FourLevelStoreTest, CpuCache_TruncatedFile) {
    auto cache_path = test_dir_ / "cpu_trunc.bin";
    CpuCache::build({node_oids_[0], node_oids_[1]}, *fm_, *rm_, cache_path);

    // Truncate the file to just the header (remove OID table and features)
    fs::resize_file(cache_path, CacheFileHeader::SIZE);

    EXPECT_THROW(CpuCache cache(cache_path), std::runtime_error);
}

// =============================================================================
// Error: Loading a file with bad magic
// =============================================================================

TEST_F(FourLevelStoreTest, CpuCache_BadMagic) {
    auto cache_path = test_dir_ / "cpu_badmagic.bin";

    // Write a file with corrupted magic
    CacheFileHeader hdr = CacheFileHeader::make(1, D, GnnDtype::FLOAT32);
    hdr.magic = 0xDEADDEAD;

    std::ofstream f(cache_path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    f.close();

    EXPECT_THROW(CpuCache cache(cache_path), std::runtime_error);
}

// =============================================================================
// Error: Loading a nonexistent file
// =============================================================================

TEST_F(FourLevelStoreTest, CpuCache_NonexistentFile) {
    auto cache_path = test_dir_ / "does_not_exist.bin";
    EXPECT_THROW(CpuCache cache(cache_path), std::runtime_error);
}

// =============================================================================
// GpuCache Tests
// =============================================================================

// =============================================================================
// GpuCache: Build and load empty cache
// =============================================================================

TEST_F(FourLevelStoreTest, GpuCache_BuildAndLoad_Empty) {
    auto cache_path = test_dir_ / "gpu_cache_empty.bin";
    std::vector<ObjectId> nodes = {};
    GpuCache::build(nodes, *fm_, *rm_, cache_path);

    GpuCache cache(cache_path);
    EXPECT_EQ(cache.num_nodes(), 0u);
    EXPECT_EQ(cache.memory_bytes(), 0u);
    EXPECT_FALSE(cache.is_on_gpu());  // no data to put on GPU

    // Lookup against empty cache: all misses
    auto result = cache.lookup({node_oids_[0]});
    EXPECT_EQ(result.hit_positions.size(), 0u);
    EXPECT_EQ(result.miss_positions.size(), 1u);
}

// =============================================================================
// GpuCache: Build with specific nodes, verify contains + lookup features
// =============================================================================

TEST_F(FourLevelStoreTest, GpuCache_BuildWithNodes) {
    auto cache_path = test_dir_ / "gpu_cache_nodes.bin";
    std::vector<ObjectId> nodes = {node_oids_[3], node_oids_[5]};
    GpuCache::build(nodes, *fm_, *rm_, cache_path);

    GpuCache cache(cache_path);
    EXPECT_EQ(cache.num_nodes(), 2u);
    EXPECT_EQ(cache.feature_dim(), D);
    EXPECT_TRUE(cache.contains(node_oids_[3]));
    EXPECT_TRUE(cache.contains(node_oids_[5]));
    EXPECT_FALSE(cache.contains(node_oids_[0]));

    // Lookup: 2 hits (3, 5) + 1 miss (0)
    auto result = cache.lookup({node_oids_[3], node_oids_[0], node_oids_[5]});
    EXPECT_EQ(result.hit_positions.size(), 2u);
    EXPECT_EQ(result.miss_positions.size(), 1u);

    // Hit positions (indices in input): 0(node3), 2(node5)
    EXPECT_EQ(result.hit_positions[0], 0u);
    EXPECT_EQ(result.hit_positions[1], 2u);
    EXPECT_EQ(result.miss_positions[0], 1u);

    // Verify features on CPU (even if tensor was on GPU)
    auto cpu_features = result.features.cpu();
    auto accessor = cpu_features.accessor<float, 2>();
    // First hit: node 3 -> row 3 -> features [401, 402, 403, 404]
    EXPECT_FLOAT_EQ(accessor[0][0], 401.0f);
    EXPECT_FLOAT_EQ(accessor[0][1], 402.0f);
    EXPECT_FLOAT_EQ(accessor[0][2], 403.0f);
    EXPECT_FLOAT_EQ(accessor[0][3], 404.0f);
    // Second hit: node 5 -> row 5 -> features [601, 602, 603, 604]
    EXPECT_FLOAT_EQ(accessor[1][0], 601.0f);
    EXPECT_FLOAT_EQ(accessor[1][1], 602.0f);
    EXPECT_FLOAT_EQ(accessor[1][2], 603.0f);
    EXPECT_FLOAT_EQ(accessor[1][3], 604.0f);
}

// =============================================================================
// GpuCache: Zero nodes -> empty cache, still functional
// =============================================================================

TEST_F(FourLevelStoreTest, GpuCache_ZeroNodes) {
    auto cache_path = test_dir_ / "gpu_zero.bin";
    GpuCache::build({}, *fm_, *rm_, cache_path);

    GpuCache cache(cache_path);
    EXPECT_FALSE(cache.is_on_gpu());
    EXPECT_EQ(cache.num_nodes(), 0u);
    EXPECT_EQ(cache.feature_dim(), D);  // feature_dim preserved from header
    EXPECT_EQ(cache.memory_bytes(), 0u);
}

// =============================================================================
// GpuCache: All nodes cached — every lookup is a hit
// =============================================================================

TEST_F(FourLevelStoreTest, GpuCache_AllNodes) {
    auto cache_path = test_dir_ / "gpu_all.bin";
    GpuCache::build(node_oids_, *fm_, *rm_, cache_path);

    GpuCache cache(cache_path);
    EXPECT_EQ(cache.num_nodes(), N);
    EXPECT_EQ(cache.feature_dim(), D);
    EXPECT_GT(cache.memory_bytes(), 0u);

    // All nodes should be found
    for (uint64_t i = 0; i < N; ++i) {
        EXPECT_TRUE(cache.contains(node_oids_[i])) << "node " << i;
    }

    // Lookup all nodes: all hits, no misses
    auto result = cache.lookup(node_oids_);
    EXPECT_EQ(result.hit_positions.size(), N);
    EXPECT_EQ(result.miss_positions.size(), 0u);

    // Verify every row
    auto cpu_features = result.features.cpu();
    auto accessor = cpu_features.accessor<float, 2>();
    for (uint64_t r = 0; r < N; ++r) {
        for (uint64_t c = 0; c < D; ++c) {
            EXPECT_FLOAT_EQ(accessor[r][c], expected_feature(r, c))
                << "node " << r << ", dim " << c;
        }
    }
}

// =============================================================================
// GpuCache: Lookup all misses
// =============================================================================

TEST_F(FourLevelStoreTest, GpuCache_LookupAllMisses) {
    auto cache_path = test_dir_ / "gpu_partial.bin";
    // Cache only nodes 0 and 1
    std::vector<ObjectId> cached = {node_oids_[0], node_oids_[1]};
    GpuCache::build(cached, *fm_, *rm_, cache_path);

    GpuCache cache(cache_path);

    // Lookup nodes that are NOT in the cache
    std::vector<ObjectId> query = {node_oids_[5], node_oids_[6], node_oids_[7]};
    auto result = cache.lookup(query);
    EXPECT_EQ(result.hit_positions.size(), 0u);
    EXPECT_EQ(result.miss_positions.size(), 3u);
    EXPECT_EQ(result.features.size(0), 0);
    EXPECT_EQ(result.features.size(1), static_cast<int64_t>(D));
}

// =============================================================================
// GpuCache: Lookup empty query
// =============================================================================

TEST_F(FourLevelStoreTest, GpuCache_LookupEmptyQuery) {
    auto cache_path = test_dir_ / "gpu_for_empty_q.bin";
    std::vector<ObjectId> cached = {node_oids_[0]};
    GpuCache::build(cached, *fm_, *rm_, cache_path);

    GpuCache cache(cache_path);

    auto result = cache.lookup({});
    EXPECT_EQ(result.hit_positions.size(), 0u);
    EXPECT_EQ(result.miss_positions.size(), 0u);
    EXPECT_EQ(result.features.size(0), 0);
}

// =============================================================================
// GpuCache: Verify GNNC file format (header + OID table + data)
// =============================================================================

TEST_F(FourLevelStoreTest, GpuCache_FileFormat) {
    auto cache_path = test_dir_ / "gpu_format.bin";
    std::vector<ObjectId> nodes = {node_oids_[2], node_oids_[4]};
    GpuCache::build(nodes, *fm_, *rm_, cache_path);

    // Expected file size: header(32) + OID table(2*8) + data(2*4*4)
    size_t expected = CacheFileHeader::SIZE + 2 * sizeof(uint64_t) + 2 * D * sizeof(float);
    EXPECT_EQ(fs::file_size(cache_path), expected);

    // Reload and verify
    GpuCache cache(cache_path);
    EXPECT_EQ(cache.num_nodes(), 2u);
    EXPECT_EQ(cache.feature_dim(), D);

    auto result = cache.lookup({node_oids_[2], node_oids_[4]});
    ASSERT_EQ(result.hit_positions.size(), 2u);
    auto cpu = result.features.cpu();
    auto acc = cpu.accessor<float, 2>();
    // node 2 -> row 2 -> [301, 302, 303, 304]
    EXPECT_FLOAT_EQ(acc[0][0], 301.0f);
    EXPECT_FLOAT_EQ(acc[0][3], 304.0f);
    // node 4 -> row 4 -> [501, 502, 503, 504]
    EXPECT_FLOAT_EQ(acc[1][0], 501.0f);
    EXPECT_FLOAT_EQ(acc[1][3], 504.0f);
}

// =============================================================================
// GpuCache: memory_bytes matches expected tensor size
// =============================================================================

TEST_F(FourLevelStoreTest, GpuCache_MemoryBytes) {
    auto cache_path = test_dir_ / "gpu_mem.bin";
    std::vector<ObjectId> nodes = {node_oids_[0], node_oids_[1], node_oids_[2]};
    GpuCache::build(nodes, *fm_, *rm_, cache_path);

    GpuCache cache(cache_path);
    // 3 nodes * 4 dims * 4 bytes (float32) = 48 bytes
    EXPECT_EQ(cache.memory_bytes(), 3u * D * sizeof(float));
}

// =============================================================================
// GpuCache: Lookup preserves input order (hit_positions are input indices)
// =============================================================================

TEST_F(FourLevelStoreTest, GpuCache_LookupOrderPreserved) {
    auto cache_path = test_dir_ / "gpu_order.bin";
    // Cache nodes 1, 3, 5
    std::vector<ObjectId> cached = {node_oids_[1], node_oids_[3], node_oids_[5]};
    GpuCache::build(cached, *fm_, *rm_, cache_path);

    GpuCache cache(cache_path);

    // Query in reverse order with a miss interleaved:
    // input[0]=node5(hit), input[1]=node4(miss), input[2]=node3(hit), input[3]=node1(hit)
    std::vector<ObjectId> query = {node_oids_[5], node_oids_[4], node_oids_[3], node_oids_[1]};
    auto result = cache.lookup(query);

    ASSERT_EQ(result.hit_positions.size(), 3u);
    ASSERT_EQ(result.miss_positions.size(), 1u);

    // Hit positions (indices in query): 0(node5), 2(node3), 3(node1)
    EXPECT_EQ(result.hit_positions[0], 0u);
    EXPECT_EQ(result.hit_positions[1], 2u);
    EXPECT_EQ(result.hit_positions[2], 3u);
    EXPECT_EQ(result.miss_positions[0], 1u);

    // Features should be in hit order: [node5, node3, node1]
    auto cpu = result.features.cpu();
    auto acc = cpu.accessor<float, 2>();
    EXPECT_FLOAT_EQ(acc[0][0], 601.0f);  // node 5
    EXPECT_FLOAT_EQ(acc[1][0], 401.0f);  // node 3
    EXPECT_FLOAT_EQ(acc[2][0], 201.0f);  // node 1
}

// =============================================================================
// GpuCache: Duplicate ObjectIds in lookup request
// =============================================================================

TEST_F(FourLevelStoreTest, GpuCache_DuplicateLookup) {
    auto cache_path = test_dir_ / "gpu_dup.bin";
    std::vector<ObjectId> nodes = {node_oids_[3]};
    GpuCache::build(nodes, *fm_, *rm_, cache_path);

    GpuCache cache(cache_path);

    // Same node requested twice -> two hits
    auto result = cache.lookup({node_oids_[3], node_oids_[3]});
    ASSERT_EQ(result.hit_positions.size(), 2u);
    EXPECT_EQ(result.hit_positions[0], 0u);
    EXPECT_EQ(result.hit_positions[1], 1u);
    EXPECT_EQ(result.miss_positions.size(), 0u);

    auto cpu = result.features.cpu();
    auto acc = cpu.accessor<float, 2>();
    // Both hits return features for node 3 -> [401, 402, 403, 404]
    for (int h = 0; h < 2; ++h) {
        EXPECT_FLOAT_EQ(acc[h][0], 401.0f) << "hit " << h;
        EXPECT_FLOAT_EQ(acc[h][1], 402.0f) << "hit " << h;
        EXPECT_FLOAT_EQ(acc[h][2], 403.0f) << "hit " << h;
        EXPECT_FLOAT_EQ(acc[h][3], 404.0f) << "hit " << h;
    }
}

// =============================================================================
// GpuCache: build() with ObjectId not in RowMapping throws
// =============================================================================

TEST_F(FourLevelStoreTest, GpuCache_BuildMissingOid) {
    auto cache_path = test_dir_ / "gpu_bad.bin";
    ObjectId bad_oid(0xD4000000DEADBEEFULL);
    std::vector<ObjectId> nodes = {node_oids_[0], bad_oid};

    EXPECT_THROW(
        GpuCache::build(nodes, *fm_, *rm_, cache_path),
        std::runtime_error
    );
}

// =============================================================================
// GpuCache: Loading a truncated file throws
// =============================================================================

TEST_F(FourLevelStoreTest, GpuCache_TruncatedFile) {
    auto cache_path = test_dir_ / "gpu_trunc.bin";
    GpuCache::build({node_oids_[0], node_oids_[1]}, *fm_, *rm_, cache_path);

    // Truncate the file to just the header
    fs::resize_file(cache_path, CacheFileHeader::SIZE);

    EXPECT_THROW(GpuCache cache(cache_path), std::runtime_error);
}

// =============================================================================
// GpuCache: Loading a file with bad magic throws
// =============================================================================

TEST_F(FourLevelStoreTest, GpuCache_BadMagic) {
    auto cache_path = test_dir_ / "gpu_badmagic.bin";

    CacheFileHeader hdr = CacheFileHeader::make(1, D, GnnDtype::FLOAT32);
    hdr.magic = 0xDEADDEAD;

    std::ofstream f(cache_path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    f.close();

    EXPECT_THROW(GpuCache cache(cache_path), std::runtime_error);
}

// =============================================================================
// GpuCache: Loading a nonexistent file throws
// =============================================================================

TEST_F(FourLevelStoreTest, GpuCache_NonexistentFile) {
    auto cache_path = test_dir_ / "gpu_does_not_exist.bin";
    EXPECT_THROW(GpuCache cache(cache_path), std::runtime_error);
}

// =============================================================================
// GpuCache: GNNC file is interchangeable with CpuCache (same format)
// =============================================================================

TEST_F(FourLevelStoreTest, GpuCache_InterchangeableWithCpuCache) {
    auto cache_path = test_dir_ / "shared_cache.bin";
    std::vector<ObjectId> nodes = {node_oids_[2], node_oids_[6]};

    // Build using CpuCache::build, load with GpuCache
    CpuCache::build(nodes, *fm_, *rm_, cache_path);

    GpuCache gpu_cache(cache_path);
    EXPECT_EQ(gpu_cache.num_nodes(), 2u);
    EXPECT_EQ(gpu_cache.feature_dim(), D);
    EXPECT_TRUE(gpu_cache.contains(node_oids_[2]));
    EXPECT_TRUE(gpu_cache.contains(node_oids_[6]));

    auto result = gpu_cache.lookup({node_oids_[2], node_oids_[6]});
    ASSERT_EQ(result.hit_positions.size(), 2u);

    auto cpu = result.features.cpu();
    auto acc = cpu.accessor<float, 2>();
    // node 2 -> [301, 302, 303, 304]
    EXPECT_FLOAT_EQ(acc[0][0], 301.0f);
    EXPECT_FLOAT_EQ(acc[0][3], 304.0f);
    // node 6 -> [701, 702, 703, 704]
    EXPECT_FLOAT_EQ(acc[1][0], 701.0f);
    EXPECT_FLOAT_EQ(acc[1][3], 704.0f);
}

// #############################################################################
// FourLevelStore Coordinator Tests
// #############################################################################

/**
 * Test fixture for the FourLevelStore coordinator.
 *
 * Uses a db_folder layout matching what build() expects, plus a
 * create_samples() helper that writes SampleStorage with known batches.
 * Feature value scheme: row r, dim c -> (r+1)*100 + (c+1).
 */
class FourLevelStoreCoordTest : public GnnStorageTest {
protected:
    static constexpr uint64_t N = 8;
    static constexpr uint64_t D = 4;

    std::vector<ObjectId> node_oids_;
    std::vector<float> features_;

    fs::path db_folder_;
    fs::path gnn_dir_;
    fs::path fmat_path_;
    fs::path rmap_path_;

    void SetUp() override {
        GnnStorageTest::SetUp();

        db_folder_ = test_dir_ / "test_db";
        gnn_dir_   = db_folder_ / "gnn_features";
        fs::create_directories(gnn_dir_);

        fmat_path_ = gnn_dir_ / "test_feat.fmat";
        rmap_path_ = gnn_dir_ / "test_feat.rmap";

        node_oids_.resize(N);
        for (uint64_t i = 0; i < N; ++i) {
            node_oids_[i] = ObjectId(0xD400000000000000ULL | i);
        }

        features_.resize(N * D);
        for (uint64_t r = 0; r < N; ++r) {
            for (uint64_t c = 0; c < D; ++c) {
                features_[r * D + c] = static_cast<float>((r + 1) * 100 + (c + 1));
            }
        }

        FeatureMatrix::create(fmat_path_, N, D, GnnDtype::FLOAT32, features_.data());
        RowMapping::create(rmap_path_, node_oids_);
    }

    float expected_feature(uint64_t row, uint64_t dim) const {
        return static_cast<float>((row + 1) * 100 + (dim + 1));
    }

    /// Create SampleStorage with configurable batches.
    /// Each batch is defined by a list of node indices.
    SampleStorage create_samples(
        const std::string& name,
        const std::vector<std::vector<uint64_t>>& batch_node_indices)
    {
        SamplingConfig config;
        config.projection_name = "test_proj";
        config.sample_name = name;
        config.fanouts = {2};
        config.batch_size = 4;
        config.train_ratio = 1.0;
        config.val_ratio = 0.0;
        config.test_ratio = 0.0;

        auto storage = SampleStorage::create(db_folder_, config);

        for (uint64_t bid = 0; bid < batch_node_indices.size(); ++bid) {
            GraphSample s;
            s.batch_id = bid;
            s.split = SplitType::TRAIN;
            for (uint64_t idx : batch_node_indices[bid]) {
                s.nodes_per_layer.resize(1);
                s.nodes_per_layer[0].push_back(node_oids_[idx]);
                s.all_unique_nodes.push_back(node_oids_[idx]);
            }
            storage.write_sample(s);
        }
        storage.finalize();

        return SampleStorage::open(
            SampleStorage::get_storage_path(db_folder_, name));
    }

    /// Create SampleStorage with two-layer batches: seeds[b] in layer 0,
    /// neighbours[b] in layer 1, and one edge from every neighbour to a seed,
    /// each with its own edge id. A baked block is readable only for a batch
    /// with at least one hop, so tests that read baked blocks back need these
    /// rather than the seed-only batches of create_samples.
    SampleStorage create_two_layer_samples(
        const std::string& name,
        const std::vector<std::vector<uint64_t>>& seeds,
        const std::vector<std::vector<uint64_t>>& neighbours)
    {
        SamplingConfig config;
        config.projection_name = "test_proj";
        config.sample_name = name;
        config.fanouts = {2};
        config.batch_size = 2;
        config.train_ratio = 1.0;
        config.val_ratio = 0.0;
        config.test_ratio = 0.0;

        auto storage = SampleStorage::create(db_folder_, config);
        uint64_t next_edge = 1;
        for (uint64_t bid = 0; bid < seeds.size(); ++bid) {
            GraphSample s;
            s.batch_id = bid;
            s.split = SplitType::TRAIN;
            s.nodes_per_layer.resize(2);
            s.edges_per_layer.resize(1);
            for (uint64_t idx : seeds[bid]) {
                s.nodes_per_layer[0].push_back(node_oids_[idx]);
            }
            for (size_t j = 0; j < neighbours[bid].size(); ++j) {
                s.nodes_per_layer[1].push_back(node_oids_[neighbours[bid][j]]);
                auto& e = s.edges_per_layer[0];
                e.src_indices.push_back(static_cast<int32_t>(j));
                e.dst_indices.push_back(static_cast<int32_t>(j % seeds[bid].size()));
                e.edge_ids.push_back(ObjectId(0xD500000000000000ULL | next_edge++));
            }
            std::set<uint64_t> seen;
            for (const auto& layer : s.nodes_per_layer) {
                for (const auto& oid : layer) {
                    if (seen.insert(oid.id).second) s.all_unique_nodes.push_back(oid);
                }
            }
            storage.write_sample(s);
        }
        storage.finalize();

        return SampleStorage::open(
            SampleStorage::get_storage_path(db_folder_, name));
    }

    /// Standard 5-batch setup with varying frequencies:
    /// Batch 0: nodes {0, 1, 2}      -> freq: 0 += 1, 1 += 1, 2 += 1
    /// Batch 1: nodes {0, 1, 3}      -> freq: 0 += 1, 1 += 1, 3 += 1
    /// Batch 2: nodes {0, 3, 4}      -> freq: 0 += 1, 3 += 1, 4 += 1
    /// Batch 3: nodes {0, 2, 5}      -> freq: 0 += 1, 2 += 1, 5 += 1
    /// Batch 4: nodes {0, 6, 7}      -> freq: 0 += 1, 6 += 1, 7 += 1
    ///
    /// Final frequencies: 0=5, 1=2, 2=2, 3=2, 4=1, 5=1, 6=1, 7=1
    /// With budget for 1 node each: L2 gets node 0 (no GPU in test)
    /// L3: nodes 1,2,3 (freq > 1)
    /// L4: nodes 4,5,6,7 (freq == 1)
    SampleStorage create_frequency_samples(
        const std::string& name = "fls_sample")
    {
        return create_samples(name, {
            {0, 1, 2},
            {0, 1, 3},
            {0, 3, 4},
            {0, 2, 5},
            {0, 6, 7}
        });
    }

    /// Build config with zero GPU budget and a specific CPU budget.
    FourLevelStore::Config make_config(
        size_t cpu_budget_nodes = 1,
        bool reorder = false,
        bool force = false)
    {
        FourLevelStore::Config config;
        config.gpu.budget_bytes = 0;           // zero GPU budget (test exercises CPU path)
        config.cpu.budget_bytes = cpu_budget_nodes * D * sizeof(float);
        config.reorder = reorder;
        config.force = force;
        config.minhash.num_hashes = 2;
        config.minhash.random_seed = 42;
        return config;
    }
};

// =============================================================================
// Build: Node classification by frequency
// =============================================================================

TEST_F(FourLevelStoreCoordTest, Build_NodeClassification) {
    auto samples = create_frequency_samples();
    auto config = make_config(/*cpu_budget_nodes=*/1, /*reorder=*/false);

    auto result = FourLevelStore::build(
        FeatureMatrix::open(fmat_path_),
        RowMapping::open(rmap_path_),
        samples, config, db_folder_, "test_feat");

    // gpu.budget_bytes=0 so L1 is always empty, regardless of GPU presence.
    EXPECT_EQ(result.l1_nodes, 0u);
    // CPU budget fits 1 node: only node 0 (freq=5, highest)
    EXPECT_EQ(result.l2_nodes, 1u);
    // gpu_available reflects actual CUDA detection (true on GPU machines,
    // false on CPU-only CI). The L1=0 assertion above already validates
    // that a zero GPU budget is respected regardless of hardware.
    EXPECT_EQ(result.gpu_available, torch::cuda::is_available());
    EXPECT_EQ(result.total_batches, 5u);
    EXPECT_GT(result.build_time_ms, -1);
    EXPECT_FALSE(result.packed_slim_dir.empty());
}

// =============================================================================
// Build: Larger CPU budget caches more nodes
// =============================================================================

TEST_F(FourLevelStoreCoordTest, Build_LargerBudget) {
    auto samples = create_frequency_samples("fls_big");
    auto config = make_config(/*cpu_budget_nodes=*/3, /*reorder=*/false);

    auto result = FourLevelStore::build(
        FeatureMatrix::open(fmat_path_),
        RowMapping::open(rmap_path_),
        samples, config, db_folder_, "test_feat");

    // Budget for 3 nodes: top-3 by frequency are 0(5), 1(2), 2(2) or 3(2)
    EXPECT_EQ(result.l1_nodes, 0u);
    EXPECT_EQ(result.l2_nodes, 3u);
}

// =============================================================================
// Build: same sample + no force -> reuse (via the content fingerprint)
//
// Earlier this threw "already exists". The content-fingerprint gate replaces
// that with a reuse-or-recompute decision: a second build of the SAME sample
// without force must detect the matching content fingerprint and REUSE the
// existing artifacts (return tier counts from store.meta, no throw, no rebuild).
// =============================================================================

TEST_F(FourLevelStoreCoordTest, Build_SameSampleReuses) {
    auto samples = create_frequency_samples();
    auto config = make_config(1, false);

    auto r1 = FourLevelStore::build(
        FeatureMatrix::open(fmat_path_),
        RowMapping::open(rmap_path_),
        samples, config, db_folder_, "test_feat");

    // The fingerprint sidecar must have been written next to store.meta.
    auto store_fp = fs::path(db_folder_) / "gnn_features" / "test_feat_store.fp";
    EXPECT_TRUE(fs::exists(store_fp));

    // Second build of the SAME sample without force must REUSE, not throw,
    // and report tier counts identical to the first build.
    auto samples2 = SampleStorage::open(
        SampleStorage::get_storage_path(db_folder_, "fls_sample"));
    FourLevelStore::BuildResult r2;
    EXPECT_NO_THROW({
        r2 = FourLevelStore::build(
            FeatureMatrix::open(fmat_path_),
            RowMapping::open(rmap_path_),
            samples2, config, db_folder_, "test_feat");
    });
    EXPECT_EQ(r2.l1_nodes, r1.l1_nodes);
    EXPECT_EQ(r2.l2_nodes, r1.l2_nodes);
    EXPECT_EQ(r2.l3_nodes, r1.l3_nodes);
    EXPECT_EQ(r2.l4_nodes, r1.l4_nodes);
}

// =============================================================================
// Build: Force overwrite succeeds
// =============================================================================

TEST_F(FourLevelStoreCoordTest, Build_ForceOverwrite) {
    auto samples = create_frequency_samples();
    auto config = make_config(1, false);

    FourLevelStore::build(
        FeatureMatrix::open(fmat_path_),
        RowMapping::open(rmap_path_),
        samples, config, db_folder_, "test_feat");

    // Second build with force should succeed
    auto samples2 = SampleStorage::open(
        SampleStorage::get_storage_path(db_folder_, "fls_sample"));
    auto config_force = make_config(1, false, /*force=*/true);

    EXPECT_NO_THROW(
        FourLevelStore::build(
            FeatureMatrix::open(fmat_path_),
            RowMapping::open(rmap_path_),
            samples2, config_force, db_folder_, "test_feat"));
}

// =============================================================================
// Build: GFLS metadata file written with correct values
// =============================================================================

TEST_F(FourLevelStoreCoordTest, Build_MetadataFileCorrect) {
    auto samples = create_frequency_samples("fls_meta");
    auto config = make_config(1, false);

    auto result = FourLevelStore::build(
        FeatureMatrix::open(fmat_path_),
        RowMapping::open(rmap_path_),
        samples, config, db_folder_, "test_feat");

    auto meta_path = gnn_dir_ / "test_feat_store.meta";
    ASSERT_TRUE(fs::exists(meta_path));
    EXPECT_EQ(fs::file_size(meta_path), StoreMetaHeader::SIZE);

    // Read and validate
    std::ifstream f(meta_path, std::ios::binary);
    ASSERT_TRUE(f.is_open());
    StoreMetaHeader meta{};
    f.read(reinterpret_cast<char*>(&meta), sizeof(meta));
    ASSERT_TRUE(f.good());

    EXPECT_EQ(meta.magic, StoreMetaHeader::MAGIC);
    EXPECT_EQ(meta.version, StoreMetaHeader::VERSION);
    EXPECT_TRUE(meta.is_valid());
    EXPECT_EQ(meta.l1_count, result.l1_nodes);
    EXPECT_EQ(meta.l2_count, result.l2_nodes);
    EXPECT_EQ(meta.feature_dim, D);
    EXPECT_EQ(meta.get_dtype(), GnnDtype::FLOAT32);
    EXPECT_EQ(meta.get_packed_slim_dir(), result.packed_slim_dir);
}

// =============================================================================
// Build: Slim files are v2 (have OID table)
// =============================================================================

TEST_F(FourLevelStoreCoordTest, Build_SlimFilesAreV2) {
    auto samples = create_frequency_samples("fls_v2");
    auto config = make_config(1, false);

    auto result = FourLevelStore::build(
        FeatureMatrix::open(fmat_path_),
        RowMapping::open(rmap_path_),
        samples, config, db_folder_, "test_feat");

    auto slim_dir = fs::path(result.packed_slim_dir);
    ASSERT_TRUE(fs::exists(slim_dir));

    // Check batch 0
    auto batch_path = slim_dir / "batch_000000.bin";
    ASSERT_TRUE(fs::exists(batch_path));

    std::ifstream f(batch_path, std::ios::binary);
    PackedBatchHeader hdr{};
    f.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    ASSERT_TRUE(f.good());

    EXPECT_EQ(hdr.magic, PackedBatchHeader::MAGIC);
    EXPECT_EQ(hdr.version, 2u);
    EXPECT_TRUE(hdr.has_oid_table());
    EXPECT_EQ(hdr.feature_dim, D);
    EXPECT_EQ(hdr.get_dtype(), GnnDtype::FLOAT32);
}

// =============================================================================
// Build: Cache files are created
// =============================================================================

TEST_F(FourLevelStoreCoordTest, Build_CacheFilesCreated) {
    auto samples = create_frequency_samples("fls_cache");
    auto config = make_config(1, false);

    FourLevelStore::build(
        FeatureMatrix::open(fmat_path_),
        RowMapping::open(rmap_path_),
        samples, config, db_folder_, "test_feat");

    EXPECT_TRUE(fs::exists(gnn_dir_ / "test_feat_gpu_cache.bin"));
    EXPECT_TRUE(fs::exists(gnn_dir_ / "test_feat_cpu_cache.bin"));
    EXPECT_TRUE(fs::exists(gnn_dir_ / "test_feat_store.meta"));
}

// =============================================================================
// Build with reorder: reordered files created
// =============================================================================

TEST_F(FourLevelStoreCoordTest, Build_WithReorder) {
    auto samples = create_frequency_samples("fls_reord");
    auto config = make_config(1, /*reorder=*/true);

    auto result = FourLevelStore::build(
        FeatureMatrix::open(fmat_path_),
        RowMapping::open(rmap_path_),
        samples, config, db_folder_, "test_feat");

    EXPECT_TRUE(fs::exists(gnn_dir_ / "test_feat_reordered.fmat"));
    EXPECT_TRUE(fs::exists(gnn_dir_ / "test_feat_reordered.rmap"));

    // Reordered RowMapping must be a bijection
    auto reord_rm = RowMapping::open(gnn_dir_ / "test_feat_reordered.rmap");
    std::set<uint64_t> oid_set;
    for (uint64_t i = 0; i < N; ++i) {
        oid_set.insert(reord_rm.get(i).id);
    }
    EXPECT_EQ(oid_set.size(), N);
}

// =============================================================================
// Runtime: Constructor loads from metadata
// =============================================================================

TEST_F(FourLevelStoreCoordTest, Constructor_LoadsFromMeta) {
    auto samples = create_frequency_samples("fls_load");
    auto config = make_config(1, false);

    FourLevelStore::build(
        FeatureMatrix::open(fmat_path_),
        RowMapping::open(rmap_path_),
        samples, config, db_folder_, "test_feat");

    auto samples2 = SampleStorage::open(
        SampleStorage::get_storage_path(db_folder_, "fls_load"));

    // Should not throw
    FourLevelStore store(db_folder_, "test_feat", samples2);
    EXPECT_EQ(store.feature_dim(), D);
}

// =============================================================================
// Runtime: Constructor fails without metadata
// =============================================================================

TEST_F(FourLevelStoreCoordTest, Constructor_NoMetadataThrows) {
    auto samples = create_frequency_samples("fls_nometa");

    EXPECT_THROW(
        FourLevelStore store(db_folder_, "nonexistent", samples),
        std::runtime_error);
}

// =============================================================================
// Round-trip correctness: load_batch_features matches original features for
// ALL batches (every node's features survive the four-level store unchanged)
// =============================================================================

TEST_F(FourLevelStoreCoordTest, LoadBatchFeatures_S4Property) {
    auto samples = create_frequency_samples("fls_s4");
    auto config = make_config(1, false);

    FourLevelStore::build(
        FeatureMatrix::open(fmat_path_),
        RowMapping::open(rmap_path_),
        samples, config, db_folder_, "test_feat");

    auto samples2 = SampleStorage::open(
        SampleStorage::get_storage_path(db_folder_, "fls_s4"));
    FourLevelStore store(db_folder_, "test_feat", samples2);

    auto rm = RowMapping::open(rmap_path_);

    // Round-trip: for every node in every batch, features match the original
    for (uint64_t b = 0; b < 5; ++b) {
        auto sample = samples2.read_sample(b);
        auto tensor = store.load_batch_features(b);
        ASSERT_EQ(tensor.size(0), static_cast<int64_t>(sample.all_unique_nodes.size()))
            << "Batch " << b << " output size mismatch";
        ASSERT_EQ(tensor.size(1), static_cast<int64_t>(D));

        auto acc = tensor.accessor<float, 2>();
        for (size_t i = 0; i < sample.all_unique_nodes.size(); ++i) {
            auto oid = sample.all_unique_nodes[i];
            auto row = rm.find(oid);
            ASSERT_TRUE(row.has_value()) << "Batch " << b << " node " << i;
            for (uint64_t d = 0; d < D; ++d) {
                EXPECT_FLOAT_EQ(acc[i][d], expected_feature(*row, d))
                    << "S4 violation: batch " << b << " node " << i
                    << " (row " << *row << ") dim " << d;
            }
        }
    }
}

// =============================================================================
// Round-trip correctness with reorder: features still match after MinHash
// reordering of the feature matrix
// =============================================================================

TEST_F(FourLevelStoreCoordTest, LoadBatchFeatures_S4WithReorder) {
    auto samples = create_frequency_samples("fls_s4r");
    auto config = make_config(1, /*reorder=*/true);

    FourLevelStore::build(
        FeatureMatrix::open(fmat_path_),
        RowMapping::open(rmap_path_),
        samples, config, db_folder_, "test_feat");

    auto samples2 = SampleStorage::open(
        SampleStorage::get_storage_path(db_folder_, "fls_s4r"));
    FourLevelStore store(db_folder_, "test_feat", samples2);

    auto rm = RowMapping::open(rmap_path_);

    for (uint64_t b = 0; b < 5; ++b) {
        auto sample = samples2.read_sample(b);
        auto tensor = store.load_batch_features(b);
        auto acc = tensor.accessor<float, 2>();
        for (size_t i = 0; i < sample.all_unique_nodes.size(); ++i) {
            auto oid = sample.all_unique_nodes[i];
            auto row = rm.find(oid);
            ASSERT_TRUE(row.has_value());
            for (uint64_t d = 0; d < D; ++d) {
                EXPECT_FLOAT_EQ(acc[i][d], expected_feature(*row, d))
                    << "S4+reorder violation: batch " << b << " node " << i
                    << " dim " << d;
            }
        }
    }
}

// =============================================================================
// Per-call v2 dispatch outcome: load_batch_features reports which path served
// THIS call through the out-param. The shared last_used_addr_tables() flag is
// telemetry-only (any other call may overwrite it); the out-param is what the
// BatchAssembler self-contained safety net consumes, so a call that falls back
// to legacy MUST report false even when a neighbouring call was served by v2.
// =============================================================================

TEST_F(FourLevelStoreCoordTest, LoadBatchFeatures_PerCallDispatchOutcome) {
    auto samples = create_frequency_samples("fls_percall");
    auto config = make_config(1, false);

    auto build_result = FourLevelStore::build(
        FeatureMatrix::open(fmat_path_),
        RowMapping::open(rmap_path_),
        samples, config, db_folder_, "test_feat");

    auto samples2 = SampleStorage::open(
        SampleStorage::get_storage_path(db_folder_, "fls_percall"));
    FourLevelStore store(db_folder_, "test_feat", samples2);

    // Delete batch 3's addr sidecar so that call can NEVER take the v2 path.
    auto addr3 = fs::path(build_result.packed_slim_dir).parent_path()
               / "addr_tables" / "batch_000003.addr";
    fs::remove(addr3);

    // Batches 0..2: sequentially, the per-call outcome must agree with the
    // shared flag observed immediately after each call. (Whether v2 actually
    // engages depends on the GPU assembler gate; agreement must hold either
    // way. The out-param is what stays correct when calls interleave across
    // prefetch workers.)
    for (uint64_t b = 0; b < 3; ++b) {
        auto sample = samples2.read_sample(b);
        bool used_v2 = true;  // poison: the call must always overwrite it
        auto tensor = store.load_batch_features(sample, &used_v2);
        EXPECT_EQ(tensor.size(0),
                  static_cast<int64_t>(sample.all_unique_nodes.size()));
        EXPECT_EQ(used_v2, store.last_used_addr_tables()) << "batch " << b;
    }

    // Batch 3 (sidecar removed): per-call outcome must be false regardless of
    // what any prior call did, and the legacy fallback must still serve the
    // correct feature contents.
    auto rm = RowMapping::open(rmap_path_);
    auto sample3 = samples2.read_sample(3);
    bool used_v2 = true;  // poison: must be overwritten to false
    auto tensor3 = store.load_batch_features(sample3, &used_v2);
    EXPECT_FALSE(used_v2);
    ASSERT_EQ(tensor3.size(0),
              static_cast<int64_t>(sample3.all_unique_nodes.size()));
    auto tensor3_cpu = tensor3.cpu();
    auto acc = tensor3_cpu.accessor<float, 2>();
    for (size_t i = 0; i < sample3.all_unique_nodes.size(); ++i) {
        auto row = rm.find(sample3.all_unique_nodes[i]);
        ASSERT_TRUE(row.has_value());
        for (uint64_t d = 0; d < D; ++d) {
            EXPECT_FLOAT_EQ(acc[i][d], expected_feature(*row, d))
                << "batch 3 node " << i << " dim " << d;
        }
    }

    // Legacy callers passing no out-param remain valid.
    auto sample0 = samples2.read_sample(0);
    EXPECT_NO_THROW(store.load_batch_features(sample0));
}

// =============================================================================
// Stats: Counts are correct after load_batch_features
// =============================================================================

TEST_F(FourLevelStoreCoordTest, Stats_CountsCorrect) {
    auto samples = create_frequency_samples("fls_stats");
    auto config = make_config(1, false);

    FourLevelStore::build(
        FeatureMatrix::open(fmat_path_),
        RowMapping::open(rmap_path_),
        samples, config, db_folder_, "test_feat");

    auto samples2 = SampleStorage::open(
        SampleStorage::get_storage_path(db_folder_, "fls_stats"));
    FourLevelStore store(db_folder_, "test_feat", samples2);

    store.load_batch_features(0);
    const auto& stats = store.get_stats();

    // Batch 0: nodes {0, 1, 2}
    // node 0 is in L2 (cached), nodes 1,2 are not cached
    uint64_t total = stats.l1_hits.load() + stats.l2_hits.load()
                   + stats.l3_reads.load() + stats.l4_reads.load();

    auto sample = samples2.read_sample(0);
    uint64_t expected_total = sample.all_unique_nodes.size();
    EXPECT_EQ(total, expected_total)
        << "Total hits+reads must equal batch node count";
    EXPECT_EQ(stats.total_requests.load(), expected_total);

    // At least 1 L2 hit (node 0)
    EXPECT_GE(stats.l2_hits.load(), 1u);
}

// =============================================================================
// Stats: reset clears all counters
// =============================================================================

TEST_F(FourLevelStoreCoordTest, Stats_ResetClears) {
    auto samples = create_frequency_samples("fls_rst");
    auto config = make_config(1, false);

    FourLevelStore::build(
        FeatureMatrix::open(fmat_path_),
        RowMapping::open(rmap_path_),
        samples, config, db_folder_, "test_feat");

    auto samples2 = SampleStorage::open(
        SampleStorage::get_storage_path(db_folder_, "fls_rst"));
    FourLevelStore store(db_folder_, "test_feat", samples2);

    store.load_batch_features(0);
    store.reset_stats();

    const auto& stats = store.get_stats();
    // Existing per-tier node-count counters
    EXPECT_EQ(stats.l1_hits.load(), 0u);
    EXPECT_EQ(stats.l2_hits.load(), 0u);
    EXPECT_EQ(stats.l3_reads.load(), 0u);
    EXPECT_EQ(stats.l4_reads.load(), 0u);
    EXPECT_EQ(stats.total_requests.load(), 0u);
    // The byte-level served/wanted/disk counters must also clear.
    EXPECT_EQ(stats.l1_bytes_served.load(), 0u);
    EXPECT_EQ(stats.l2_bytes_served.load(), 0u);
    EXPECT_EQ(stats.l3_bytes_wanted.load(), 0u);
    EXPECT_EQ(stats.l3_bytes_disk.load(),   0u);
    EXPECT_EQ(stats.l4_bytes_wanted.load(), 0u);
    EXPECT_EQ(stats.l4_bytes_disk.load(),   0u);
}

// =============================================================================
// Stats: Accumulate across multiple batches
// =============================================================================

TEST_F(FourLevelStoreCoordTest, Stats_AccumulateAcrossBatches) {
    auto samples = create_frequency_samples("fls_accum");
    auto config = make_config(1, false);

    FourLevelStore::build(
        FeatureMatrix::open(fmat_path_),
        RowMapping::open(rmap_path_),
        samples, config, db_folder_, "test_feat");

    auto samples2 = SampleStorage::open(
        SampleStorage::get_storage_path(db_folder_, "fls_accum"));
    FourLevelStore store(db_folder_, "test_feat", samples2);

    // Load all 5 batches
    uint64_t total_nodes = 0;
    for (uint64_t b = 0; b < 5; ++b) {
        auto sample = samples2.read_sample(b);
        total_nodes += sample.all_unique_nodes.size();
        store.load_batch_features(b);
    }

    const auto& stats = store.get_stats();
    EXPECT_EQ(stats.total_requests.load(), total_nodes);

    uint64_t sum = stats.l1_hits.load() + stats.l2_hits.load()
                 + stats.l3_reads.load() + stats.l4_reads.load();
    EXPECT_EQ(sum, total_nodes);
}

// =============================================================================
// Byte-level counters track bytes served / wanted / read from disk
// =============================================================================

TEST_F(FourLevelStoreCoordTest, Stats_ByteCountersAccumulate) {
    auto samples = create_frequency_samples("fls_bytes");
    auto config = make_config(/*cpu_budget_nodes=*/1, /*reorder=*/false);

    FourLevelStore::build(
        FeatureMatrix::open(fmat_path_),
        RowMapping::open(rmap_path_),
        samples, config, db_folder_, "test_feat");

    auto samples2 = SampleStorage::open(
        SampleStorage::get_storage_path(db_folder_, "fls_bytes"));
    FourLevelStore store(db_folder_, "test_feat", samples2);

    // Load all 5 batches so each tier has chances to fire.
    for (uint64_t b = 0; b < 5; ++b) {
        store.load_batch_features(b);
    }

    const auto& stats = store.get_stats();
    const uint64_t row_bytes = D * sizeof(float);   // 16 B in this fixture

    // Invariant 1: bytes_served / bytes_wanted are exact multiples of row_bytes
    // — we add row_bytes once per resolved node.
    EXPECT_EQ(stats.l1_bytes_served.load(), stats.l1_hits.load()         * row_bytes);
    EXPECT_EQ(stats.l2_bytes_served.load(), stats.l2_hits.load()         * row_bytes);
    EXPECT_EQ(stats.l4_bytes_wanted.load(), stats.l4_reads.load()        * row_bytes);
    // l3_bytes_wanted excludes misses; l3_reads counts both hits and misses.
    // So the row-bytes equivalent of bytes_wanted is <= l3_reads * row_bytes.
    EXPECT_LE(stats.l3_bytes_wanted.load(), stats.l3_reads.load()        * row_bytes);
    EXPECT_EQ(stats.l3_bytes_wanted.load() % row_bytes,                   0u);

    // Invariant 2: l4_bytes_disk >= l4_bytes_wanted because the slim file
    // also holds the per-batch header + OID table, which the per-node
    // wanted counter doesn't include.
    EXPECT_GE(stats.l4_bytes_disk.load(), stats.l4_bytes_wanted.load());
}

// =============================================================================
// L3 bytes_disk is monotonically >= bytes_wanted (alignment overhead)
// =============================================================================

TEST_F(FourLevelStoreCoordTest, Stats_L3DiskAmplificationMonotone) {
    auto samples = create_frequency_samples("fls_amp");
    auto config = make_config(/*cpu_budget_nodes=*/1, /*reorder=*/false);

    FourLevelStore::build(
        FeatureMatrix::open(fmat_path_),
        RowMapping::open(rmap_path_),
        samples, config, db_folder_, "test_feat");

    auto samples2 = SampleStorage::open(
        SampleStorage::get_storage_path(db_folder_, "fls_amp"));
    FourLevelStore store(db_folder_, "test_feat", samples2);

    for (uint64_t b = 0; b < 5; ++b) {
        store.load_batch_features(b);
    }

    const auto& stats = store.get_stats();
    // Whether O_DIRECT is active or mmap fallback is used, the wire-up
    // never under-counts: bytes_disk >= bytes_wanted always.
    // - O_DIRECT: aligned-up reads inflate bytes_disk by 0..2*(blk-1) per row.
    // - mmap fallback: bytes_disk == bytes_wanted (no alignment visibility).
    // - tmpfs (CI): O_DIRECT may transparently fall back; either case keeps
    //   the invariant.
    EXPECT_GE(stats.l3_bytes_disk.load(), stats.l3_bytes_wanted.load());
}

// =============================================================================
// load_features: L1->L2->L3 only (no L4)
// =============================================================================

TEST_F(FourLevelStoreCoordTest, LoadFeatures_L1L2L3Only) {
    auto samples = create_frequency_samples("fls_lf");
    auto config = make_config(1, false);

    FourLevelStore::build(
        FeatureMatrix::open(fmat_path_),
        RowMapping::open(rmap_path_),
        samples, config, db_folder_, "test_feat");

    auto samples2 = SampleStorage::open(
        SampleStorage::get_storage_path(db_folder_, "fls_lf"));
    FourLevelStore store(db_folder_, "test_feat", samples2);

    // Node 0 is in L2 cache: should get correct features
    auto tensor = store.load_features({node_oids_[0]});
    ASSERT_EQ(tensor.size(0), 1);
    ASSERT_EQ(tensor.size(1), static_cast<int64_t>(D));

    auto acc = tensor.accessor<float, 2>();
    for (uint64_t d = 0; d < D; ++d) {
        EXPECT_FLOAT_EQ(acc[0][d], expected_feature(0, d))
            << "load_features node 0, dim " << d;
    }
}

// =============================================================================
// load_features: Empty request returns empty tensor
// =============================================================================

TEST_F(FourLevelStoreCoordTest, LoadFeatures_EmptyRequest) {
    auto samples = create_frequency_samples("fls_empty");
    auto config = make_config(1, false);

    FourLevelStore::build(
        FeatureMatrix::open(fmat_path_),
        RowMapping::open(rmap_path_),
        samples, config, db_folder_, "test_feat");

    auto samples2 = SampleStorage::open(
        SampleStorage::get_storage_path(db_folder_, "fls_empty"));
    FourLevelStore store(db_folder_, "test_feat", samples2);

    auto tensor = store.load_features({});
    EXPECT_EQ(tensor.size(0), 0);
    EXPECT_EQ(tensor.size(1), static_cast<int64_t>(D));
}

// =============================================================================
// Build: Zero CPU budget -> all nodes go to L3/L4
// =============================================================================

TEST_F(FourLevelStoreCoordTest, Build_ZeroBudget) {
    auto samples = create_frequency_samples("fls_zero");
    FourLevelStore::Config config;
    config.gpu.budget_bytes = 0;
    config.cpu.budget_bytes = 0;
    config.reorder = false;

    auto result = FourLevelStore::build(
        FeatureMatrix::open(fmat_path_),
        RowMapping::open(rmap_path_),
        samples, config, db_folder_, "test_feat");

    EXPECT_EQ(result.l1_nodes, 0u);
    EXPECT_EQ(result.l2_nodes, 0u);
    // All accessed nodes go to L3/L4
    EXPECT_GT(result.l3_nodes + result.l4_nodes, 0u);
}

// =============================================================================
// Build: Zero budget + round-trip feature correctness still holds
// =============================================================================

TEST_F(FourLevelStoreCoordTest, Build_ZeroBudget_S4) {
    auto samples = create_frequency_samples("fls_z4");
    FourLevelStore::Config config;
    config.gpu.budget_bytes = 0;
    config.cpu.budget_bytes = 0;
    config.reorder = false;

    FourLevelStore::build(
        FeatureMatrix::open(fmat_path_),
        RowMapping::open(rmap_path_),
        samples, config, db_folder_, "test_feat");

    auto samples2 = SampleStorage::open(
        SampleStorage::get_storage_path(db_folder_, "fls_z4"));
    FourLevelStore store(db_folder_, "test_feat", samples2);
    auto rm = RowMapping::open(rmap_path_);

    for (uint64_t b = 0; b < 5; ++b) {
        auto sample = samples2.read_sample(b);
        auto tensor = store.load_batch_features(b);
        auto acc = tensor.accessor<float, 2>();
        for (size_t i = 0; i < sample.all_unique_nodes.size(); ++i) {
            auto oid = sample.all_unique_nodes[i];
            auto row = rm.find(oid);
            ASSERT_TRUE(row.has_value());
            for (uint64_t d = 0; d < D; ++d) {
                EXPECT_FLOAT_EQ(acc[i][d], expected_feature(*row, d))
                    << "Zero-budget S4: batch " << b << " node " << i;
            }
        }
    }
}

// =============================================================================
// Build: Large budget caches everything -> no L3/L4
// =============================================================================

TEST_F(FourLevelStoreCoordTest, Build_LargeBudget_AllCached) {
    auto samples = create_frequency_samples("fls_all");
    auto config = make_config(/*cpu_budget_nodes=*/N, false);

    auto result = FourLevelStore::build(
        FeatureMatrix::open(fmat_path_),
        RowMapping::open(rmap_path_),
        samples, config, db_folder_, "test_feat");

    // Budget for N nodes: all accessed nodes fit in L2
    // (no GPU -> L1=0, everything in L2)
    EXPECT_EQ(result.l1_nodes, 0u);
    // At most N nodes can be cached
    EXPECT_GE(result.l2_nodes, 1u);
}

// =============================================================================
// Single batch: All nodes in one batch
// =============================================================================

TEST_F(FourLevelStoreCoordTest, SingleBatch_S4) {
    auto samples = create_samples("fls_single", {{0,1,2,3,4,5,6,7}});
    auto config = make_config(2, false);

    FourLevelStore::build(
        FeatureMatrix::open(fmat_path_),
        RowMapping::open(rmap_path_),
        samples, config, db_folder_, "test_feat");

    auto samples2 = SampleStorage::open(
        SampleStorage::get_storage_path(db_folder_, "fls_single"));
    FourLevelStore store(db_folder_, "test_feat", samples2);
    auto rm = RowMapping::open(rmap_path_);

    auto tensor = store.load_batch_features(0);
    ASSERT_EQ(tensor.size(0), static_cast<int64_t>(N));

    auto acc = tensor.accessor<float, 2>();
    for (uint64_t i = 0; i < N; ++i) {
        auto oid = samples2.read_sample(0).all_unique_nodes[i];
        auto row = rm.find(oid);
        ASSERT_TRUE(row.has_value());
        for (uint64_t d = 0; d < D; ++d) {
            EXPECT_FLOAT_EQ(acc[i][d], expected_feature(*row, d))
                << "Single batch S4: node " << i << " dim " << d;
        }
    }
}

// =============================================================================
// Round-trip feature correctness with FLOAT64 end-to-end
// Catches dtype conversion bugs in the pipeline
// =============================================================================

TEST_F(FourLevelStoreCoordTest, LoadBatchFeatures_S4WithFloat64) {
    // Create FLOAT64 FeatureMatrix + RowMapping
    auto fmat64_path = gnn_dir_ / "test_feat64.fmat";
    auto rmap64_path = gnn_dir_ / "test_feat64.rmap";

    std::vector<double> features64(N * D);
    for (uint64_t r = 0; r < N; ++r)
        for (uint64_t c = 0; c < D; ++c)
            features64[r * D + c] = static_cast<double>((r + 1) * 1000 + (c + 1));

    FeatureMatrix::create(fmat64_path, N, D, GnnDtype::FLOAT64, features64.data());
    RowMapping::create(rmap64_path, node_oids_);

    // Create samples for the FLOAT64 test
    auto samples = create_frequency_samples("fls_f64");
    auto config = make_config(/*cpu_budget_nodes=*/1, /*reorder=*/false);

    FourLevelStore::build(
        FeatureMatrix::open(fmat64_path),
        RowMapping::open(rmap64_path),
        samples, config, db_folder_, "test_feat64");

    auto samples2 = SampleStorage::open(
        SampleStorage::get_storage_path(db_folder_, "fls_f64"));
    FourLevelStore store(db_folder_, "test_feat64", samples2);

    auto rm = RowMapping::open(rmap64_path);

    // Round-trip: for every node in every batch, features match the original
    // FLOAT64 values
    for (uint64_t b = 0; b < 5; ++b) {
        auto sample = samples2.read_sample(b);
        auto tensor = store.load_batch_features(b);
        ASSERT_EQ(tensor.size(0), static_cast<int64_t>(sample.all_unique_nodes.size()))
            << "FLOAT64 batch " << b << " output size mismatch";
        ASSERT_EQ(tensor.size(1), static_cast<int64_t>(D));

        // Tensor dtype should be float64
        EXPECT_EQ(tensor.scalar_type(), torch::kFloat64)
            << "FLOAT64 S4: expected double tensor at batch " << b;

        auto acc = tensor.accessor<double, 2>();
        for (size_t i = 0; i < sample.all_unique_nodes.size(); ++i) {
            auto oid = sample.all_unique_nodes[i];
            auto row = rm.find(oid);
            ASSERT_TRUE(row.has_value()) << "FLOAT64 batch " << b << " node " << i;
            for (uint64_t d = 0; d < D; ++d) {
                double expected = static_cast<double>((*row + 1) * 1000 + (d + 1));
                EXPECT_DOUBLE_EQ(acc[i][d], expected)
                    << "FLOAT64 S4 violation: batch " << b << " node " << i
                    << " (row " << *row << ") dim " << d;
            }
        }
    }
}

// =============================================================================
// Large Feature Dimension D=2048
// Tests CUDA kernel tiling (D > blockDim.x=256) and large row handling
// =============================================================================

TEST_F(FourLevelStoreTest, LargeFeatureDim_2048) {
    static constexpr uint64_t BIG_D = 2048;
    static constexpr uint64_t BIG_N = 8;

    // Create 8-node FeatureMatrix with D=2048
    std::vector<float> big_features(BIG_N * BIG_D);
    for (uint64_t r = 0; r < BIG_N; ++r)
        for (uint64_t c = 0; c < BIG_D; ++c)
            big_features[r * BIG_D + c] = static_cast<float>(r * 10000 + c);

    auto fmat_big_path = test_dir_ / "big.fmat";
    auto rmap_big_path = test_dir_ / "big.rmap";

    auto fm_big = FeatureMatrix::create(fmat_big_path, BIG_N, BIG_D, GnnDtype::FLOAT32,
                                        big_features.data());
    auto rm_big = RowMapping::create(rmap_big_path, node_oids_);

    // Build CpuCache with 2 nodes
    auto cpu_cache_path = test_dir_ / "big_cpu_cache.bin";
    std::vector<ObjectId> cpu_nodes = {node_oids_[0], node_oids_[3]};
    CpuCache::build(cpu_nodes, fm_big, rm_big, cpu_cache_path);

    CpuCache cache(cpu_cache_path);
    EXPECT_EQ(cache.num_nodes(), 2u);
    EXPECT_EQ(cache.feature_dim(), BIG_D);
    EXPECT_EQ(cache.memory_bytes(), 2u * BIG_D * sizeof(float));

    // Verify correct features for node 0 (row 0)
    auto result = cache.lookup({node_oids_[0]});
    ASSERT_EQ(result.hit_positions.size(), 1u);
    auto* data = reinterpret_cast<const float*>(result.features.data());
    for (uint64_t c = 0; c < BIG_D; ++c) {
        EXPECT_FLOAT_EQ(data[c], static_cast<float>(0 * 10000 + c))
            << "Big D cache mismatch at dim " << c;
    }

    // Build GpuCache with 2 nodes
    auto gpu_cache_path = test_dir_ / "big_gpu_cache.bin";
    std::vector<ObjectId> gpu_nodes = {node_oids_[5], node_oids_[7]};
    GpuCache::build(gpu_nodes, fm_big, rm_big, gpu_cache_path);

    GpuCache gpu_cache(gpu_cache_path);
    EXPECT_EQ(gpu_cache.num_nodes(), 2u);
    EXPECT_EQ(gpu_cache.feature_dim(), BIG_D);

    auto gpu_result = gpu_cache.lookup({node_oids_[5]});
    ASSERT_EQ(gpu_result.hit_positions.size(), 1u);
    auto cpu_tensor = gpu_result.features.cpu();
    auto acc = cpu_tensor.accessor<float, 2>();
    // Row 5: values 5*10000 + c
    EXPECT_FLOAT_EQ(acc[0][0], 50000.0f);
    EXPECT_FLOAT_EQ(acc[0][1023], 51023.0f);
    EXPECT_FLOAT_EQ(acc[0][2047], 52047.0f);
}

// =============================================================================
// Empty Sample Storage: 0 batches
// Build should succeed with all counts = 0
// =============================================================================

TEST_F(FourLevelStoreCoordTest, Build_EmptySampleStorage) {
    // Create SampleStorage with 0 batches
    auto samples = create_samples("fls_empty_samples", {});
    auto config = make_config(1, false);

    auto result = FourLevelStore::build(
        FeatureMatrix::open(fmat_path_),
        RowMapping::open(rmap_path_),
        samples, config, db_folder_, "test_feat");

    EXPECT_EQ(result.l1_nodes, 0u);
    EXPECT_EQ(result.l2_nodes, 0u);
    EXPECT_EQ(result.l3_nodes, 0u);
    // With 0 batches, all N nodes have freq=0, classified as L4
    EXPECT_EQ(result.l4_nodes, N);
    EXPECT_EQ(result.total_batches, 0u);
}

// =============================================================================
// Budget Boundary: exactly fits all N nodes
// All nodes should go to L2, L3=0, L4=0
// =============================================================================

TEST_F(FourLevelStoreCoordTest, Build_BudgetExactlyFitsAll) {
    auto samples = create_frequency_samples("fls_exact");
    // Set cpu_budget to exactly N * D * sizeof(float) — fits all 8 nodes
    auto config = make_config(/*cpu_budget_nodes=*/N, /*reorder=*/false);

    auto result = FourLevelStore::build(
        FeatureMatrix::open(fmat_path_),
        RowMapping::open(rmap_path_),
        samples, config, db_folder_, "test_feat");

    // All accessed nodes should fit in L2 (no GPU available)
    EXPECT_EQ(result.l1_nodes, 0u);
    // All 8 unique nodes accessed across batches should be cached
    EXPECT_EQ(result.l2_nodes, N);
    // Nothing should spill to L3/L4
    EXPECT_EQ(result.l3_nodes, 0u);
    EXPECT_EQ(result.l4_nodes, 0u);

    // round-trip feature correctness should still hold
    auto samples2 = SampleStorage::open(
        SampleStorage::get_storage_path(db_folder_, "fls_exact"));
    FourLevelStore store(db_folder_, "test_feat", samples2);
    auto rm = RowMapping::open(rmap_path_);

    for (uint64_t b = 0; b < 5; ++b) {
        auto sample = samples2.read_sample(b);
        auto tensor = store.load_batch_features(b);
        auto acc = tensor.accessor<float, 2>();
        for (size_t i = 0; i < sample.all_unique_nodes.size(); ++i) {
            auto oid = sample.all_unique_nodes[i];
            auto row = rm.find(oid);
            ASSERT_TRUE(row.has_value());
            for (uint64_t d = 0; d < D; ++d) {
                EXPECT_FLOAT_EQ(acc[i][d], expected_feature(*row, d))
                    << "Exact budget S4: batch " << b << " node " << i
                    << " dim " << d;
            }
        }
    }
}

// =============================================================================
// Four-Level Feature Store telemetry: on-disk byte accounting
// Validates that BuildResult populates the on-disk size fields
// (slim_bytes, reordered_bytes, gpu_cache_bytes, cpu_cache_bytes,
// total_disk_bytes) and that over_budget triggers correctly when
// disk_budget_bytes is set.
// =============================================================================

TEST_F(FourLevelStoreCoordTest, DiskTelemetryFieldsPopulated) {
    auto samples = create_samples("fls_telemetry_a", {{0,1,2,3,4,5,6,7}});
    auto config = make_config(/*cpu_budget_nodes=*/2, /*reorder=*/false);

    auto result = FourLevelStore::build(
        FeatureMatrix::open(fmat_path_),
        RowMapping::open(rmap_path_),
        samples, config, db_folder_, "test_feat");

    // Telemetry fields must be populated: at least slim must be > 0
    // (we have at least one batch with non-cached nodes).
    EXPECT_GT(result.slim_bytes, 0u)
        << "slim_bytes must be > 0 with at least one batch";
    // reorder=false means no reordered.fmat
    EXPECT_EQ(result.reordered_bytes, 0u)
        << "reordered_bytes must be 0 when config.reorder=false";
    // total = slim + gpu_cache + cpu_cache + reordered
    EXPECT_EQ(result.total_disk_bytes,
              result.slim_bytes + result.gpu_cache_bytes
              + result.cpu_cache_bytes + result.reordered_bytes)
        << "total_disk_bytes must equal sum of components";
    // No budget set => over_budget must be false
    EXPECT_FALSE(result.over_budget)
        << "over_budget must be false when disk_budget_bytes=0";
}

TEST_F(FourLevelStoreCoordTest, DiskOverBudgetTriggers) {
    auto samples = create_samples("fls_telemetry_b", {{0,1,2,3,4,5,6,7}});
    auto config = make_config(/*cpu_budget_nodes=*/2, /*reorder=*/false);
    config.disk_budget_bytes = 1; // Impossibly small — must trigger warning

    auto result = FourLevelStore::build(
        FeatureMatrix::open(fmat_path_),
        RowMapping::open(rmap_path_),
        samples, config, db_folder_, "test_feat");

    EXPECT_GT(result.total_disk_bytes, 1u)
        << "actual size must exceed 1-byte budget";
    EXPECT_TRUE(result.over_budget)
        << "over_budget must be true when total exceeds budget";
}

TEST_F(FourLevelStoreCoordTest, ReorderedBytesNonzero) {
    auto samples = create_samples("fls_telemetry_c", {{0,1,2,3,4,5,6,7}});
    auto config = make_config(/*cpu_budget_nodes=*/2, /*reorder=*/true);

    auto result = FourLevelStore::build(
        FeatureMatrix::open(fmat_path_),
        RowMapping::open(rmap_path_),
        samples, config, db_folder_, "test_feat");

    // With reorder=true, the reordered.fmat must exist and be > 0 bytes.
    EXPECT_GT(result.reordered_bytes, 0u)
        << "reordered_bytes must be > 0 when config.reorder=true";
}

// =============================================================================
// Regression: the addr-table staleness marker resolves the PROJECTION dir.
//
// Bug: compute_meta_sha_head() was called on <db_folder>/gnn_meta.bin, but
// graph_project writes gnn_meta.bin into <db_folder>/projections/<name>/. The
// db-root path never exists, so the FNV hash was always 0 — the sentinel that
// DISABLES the addr-table staleness check in AddrTableReader::open(). The check
// was therefore a permanent no-op. gnn_meta_path_for() now resolves the
// projection-dir path, where the file actually exists, so the hash is real
// (non-zero) and staleness can fire.
// =============================================================================
TEST(FourLevelStoreMetaSha, ResolvesProjectionDirNotDbRoot) {
    auto base = fs::temp_directory_path() /
                ("flsmeta_" + std::to_string(::getpid()));
    fs::remove_all(base);
    auto proj_meta = base / "projections" / "p" / "gnn_meta.bin";
    fs::create_directories(proj_meta.parent_path());
    {
        std::ofstream f(proj_meta, std::ios::binary);
        const char bytes[] = {1, 2, 3, 4, 5, 6, 7, 8};
        f.write(bytes, sizeof(bytes));
    }

    // The resolver points at the PROJECTION dir, where gnn_meta.bin actually
    // lives — NOT the db root.
    auto resolved = FourLevelStore::gnn_meta_path_for(base, "p");
    EXPECT_EQ(resolved, proj_meta);

    // The fix's whole point: the resolved file EXISTS, so compute_meta_sha_head
    // (which returns 0 only when the file is absent/unreadable) yields a real
    // non-zero marker and the staleness check is ENABLED.
    EXPECT_TRUE(fs::exists(resolved));

    // The historical buggy target — the db root — does NOT contain gnn_meta.bin,
    // which is exactly why the old code always hashed a missing file to 0 and
    // silently disabled the staleness check. Guard against regressing to it.
    EXPECT_FALSE(fs::exists(base / "gnn_meta.bin"));

    fs::remove_all(base);
}

// =============================================================================
// Build: the fingerprint-match reuse path honors an explicit bake_blocks
// request instead of silently dropping it.
// =============================================================================

TEST_F(FourLevelStoreCoordTest, Build_ReusePathHonorsBakeBlocks) {
    auto samples = create_frequency_samples("fls_bake");
    auto config = make_config(1, false);

    FourLevelStore::build(
        FeatureMatrix::open(fmat_path_),
        RowMapping::open(rmap_path_),
        samples, config, db_folder_, "test_feat");

    auto blocks_dir =
        SampleStorage::get_storage_path(db_folder_, "fls_bake") / "blocks";
    ASSERT_FALSE(fs::exists(blocks_dir))
        << "first build did not request bake_blocks";

    // Second build of the SAME sample hits the reuse fast path — the
    // explicitly requested bake must still happen.
    auto samples2 = SampleStorage::open(
        SampleStorage::get_storage_path(db_folder_, "fls_bake"));
    auto config_bake = make_config(1, false);
    config_bake.bake_blocks = true;
    auto r2 = FourLevelStore::build(
        FeatureMatrix::open(fmat_path_),
        RowMapping::open(rmap_path_),
        samples2, config_bake, db_folder_, "test_feat");

    EXPECT_TRUE(r2.blocks_built_ok)
        << "bake_blocks on the reuse path must report success";
    ASSERT_TRUE(fs::exists(blocks_dir));
    size_t blk_count = 0;
    for (const auto& e : fs::directory_iterator(blocks_dir)) {
        if (e.path().extension() == ".blk") blk_count++;
    }
    EXPECT_EQ(blk_count, 5u) << "one baked block per batch";
}

// =============================================================================
// Build: the reuse fast path verifies the tier artifacts still exist; a
// fingerprint match with a deleted packed_slim/ must recompute, not silently
// return a store that would zero-fill at train.
// =============================================================================

TEST_F(FourLevelStoreCoordTest, Build_ReuseVerifiesArtifactsExist) {
    auto samples = create_frequency_samples("fls_verify");
    auto config = make_config(1, false);

    auto r1 = FourLevelStore::build(
        FeatureMatrix::open(fmat_path_),
        RowMapping::open(rmap_path_),
        samples, config, db_folder_, "test_feat");

    auto slim_dir = fs::path(r1.packed_slim_dir);
    ASSERT_TRUE(fs::exists(slim_dir));
    fs::remove_all(slim_dir);

    auto samples2 = SampleStorage::open(
        SampleStorage::get_storage_path(db_folder_, "fls_verify"));
    auto r2 = FourLevelStore::build(
        FeatureMatrix::open(fmat_path_),
        RowMapping::open(rmap_path_),
        samples2, config, db_folder_, "test_feat");

    EXPECT_TRUE(fs::exists(slim_dir))
        << "reuse with missing packed_slim/ must recompute the store";
    EXPECT_EQ(r2.l2_nodes, r1.l2_nodes);
}

// =============================================================================
// Constructor: a partially-deleted reordered pair (.fmat without .rmap or
// vice versa) must throw instead of constructing a store that silently
// zero-fills L3 rows.
// =============================================================================

TEST_F(FourLevelStoreCoordTest, Constructor_ThrowsOnPartialReorderedArtifacts) {
    auto samples = create_frequency_samples("fls_partial");
    auto config = make_config(1, /*reorder=*/true);

    FourLevelStore::build(
        FeatureMatrix::open(fmat_path_),
        RowMapping::open(rmap_path_),
        samples, config, db_folder_, "test_feat");

    auto reord_rmap = gnn_dir_ / "test_feat_reordered.rmap";
    ASSERT_TRUE(fs::exists(reord_rmap));
    fs::remove(reord_rmap);

    auto samples2 = SampleStorage::open(
        SampleStorage::get_storage_path(db_folder_, "fls_partial"));
    EXPECT_THROW(
        { FourLevelStore store(db_folder_, "test_feat", samples2); },
        std::runtime_error);
}

// =============================================================================
// Constructor: store.meta records cold (L3/L4) nodes but BOTH cold sources
// (packed_slim/ and the reordered pair) are gone — every cold node would be
// silently zero-filled, so construction must fail loudly.
// =============================================================================

TEST_F(FourLevelStoreCoordTest, Constructor_ThrowsWhenColdTiersMissing) {
    auto samples = create_frequency_samples("fls_cold");
    auto config = make_config(1, /*reorder=*/false);

    auto r1 = FourLevelStore::build(
        FeatureMatrix::open(fmat_path_),
        RowMapping::open(rmap_path_),
        samples, config, db_folder_, "test_feat");

    ASSERT_GT(r1.l3_nodes + r1.l4_nodes, 0u);
    fs::remove_all(fs::path(r1.packed_slim_dir));

    auto samples2 = SampleStorage::open(
        SampleStorage::get_storage_path(db_folder_, "fls_cold"));
    EXPECT_THROW(
        { FourLevelStore store(db_folder_, "test_feat", samples2); },
        std::runtime_error);
}

// =============================================================================
// Constructor: when addr_tables/ is present but the gnn_meta.bin staleness
// marker is missing/unreadable (marker == 0 disables validation), the
// fail-open state must be VISIBLE via a stderr warning.
// =============================================================================

TEST_F(FourLevelStoreCoordTest, Constructor_WarnsWhenStalenessMarkerUnavailable) {
    auto samples = create_frequency_samples("fls_warnsha");
    auto config = make_config(1, false);  // build_addr_tables defaults true

    FourLevelStore::build(
        FeatureMatrix::open(fmat_path_),
        RowMapping::open(rmap_path_),
        samples, config, db_folder_, "test_feat");

    auto addr_dir =
        SampleStorage::get_storage_path(db_folder_, "fls_warnsha") / "addr_tables";
    ASSERT_TRUE(fs::exists(addr_dir));
    // The fixture never creates projections/<name>/gnn_meta.bin, so the
    // marker resolves to 0 (validation disabled).
    ASSERT_FALSE(fs::exists(
        FourLevelStore::gnn_meta_path_for(db_folder_, "test_proj")));

    auto samples2 = SampleStorage::open(
        SampleStorage::get_storage_path(db_folder_, "fls_warnsha"));
    testing::internal::CaptureStderr();
    FourLevelStore store(db_folder_, "test_feat", samples2);
    std::string err = testing::internal::GetCapturedStderr();
    EXPECT_NE(err.find("staleness validation DISABLED"), std::string::npos)
        << "disabled staleness validation must be announced, got: " << err;
}

// =============================================================================
// Build: force:1 + force_meta:false preserves store.meta and throws — the
// message must name the actual conflict, not recommend the very flag
// combination that triggered it.
// =============================================================================

TEST_F(FourLevelStoreCoordTest, Build_ForceWithPreservedMetaNamesTheConflict) {
    auto samples = create_frequency_samples("fls_forcemsg");
    auto config = make_config(1, false);

    FourLevelStore::build(
        FeatureMatrix::open(fmat_path_),
        RowMapping::open(rmap_path_),
        samples, config, db_folder_, "test_feat");

    auto samples2 = SampleStorage::open(
        SampleStorage::get_storage_path(db_folder_, "fls_forcemsg"));
    auto config_force = make_config(1, false, /*force=*/true);
    config_force.force_meta = false;

    try {
        FourLevelStore::build(
            FeatureMatrix::open(fmat_path_),
            RowMapping::open(rmap_path_),
            samples2, config_force, db_folder_, "test_feat");
        FAIL() << "force:1 + force_meta:false on an existing store must throw";
    } catch (const std::runtime_error& e) {
        std::string msg = e.what();
        EXPECT_NE(msg.find("force_meta:true"), std::string::npos)
            << "message must point at the resolving flag, got: " << msg;
        EXPECT_EQ(msg.find("Use force:1 to overwrite"), std::string::npos)
            << "message must not recommend the combination that triggered the "
               "error, got: " << msg;
    }
}

// =============================================================================
// Build: the partitioned packed_slim NOFILE raise is build-phase-only — the
// inherited soft limit must be restored once the build finishes.
// =============================================================================

TEST_F(FourLevelStoreCoordTest, Build_RestoresNofileSoftLimit) {
    // Enough batches that need (= total_batches + 64) exceeds the lowered
    // soft limit below, forcing the partitioned packer to raise it.
    std::vector<std::vector<uint64_t>> batches(64, {0, 1, 2});
    auto samples = create_samples("fls_rlimit", batches);
    auto config = make_config(1, false);

    const rlim_t need = 64 + 64;
    struct rlimit orig {};
    ASSERT_EQ(::getrlimit(RLIMIT_NOFILE, &orig), 0);
    if (orig.rlim_max != RLIM_INFINITY && orig.rlim_max < need) {
        GTEST_SKIP() << "hard NOFILE limit too low to exercise the raise";
    }
    size_t open_fds = 0;
    for (const auto& e : fs::directory_iterator("/proc/self/fd")) {
        (void) e;
        open_fds++;
    }
    if (open_fds > 48) {
        GTEST_SKIP() << "too many fds already open (" << open_fds
                     << ") to safely lower the soft limit";
    }

    struct rlimit lowered = orig;
    lowered.rlim_cur = need - 28;  // < need -> triggers the raise
    ASSERT_EQ(::setrlimit(RLIMIT_NOFILE, &lowered), 0);

    FourLevelStore::build(
        FeatureMatrix::open(fmat_path_),
        RowMapping::open(rmap_path_),
        samples, config, db_folder_, "test_feat");

    struct rlimit after {};
    ASSERT_EQ(::getrlimit(RLIMIT_NOFILE, &after), 0);
    EXPECT_EQ(after.rlim_cur, lowered.rlim_cur)
        << "the NOFILE soft limit raised for the partitioned pack must be "
           "restored after the build";

    ::setrlimit(RLIMIT_NOFILE, &orig);
}

// =============================================================================
// load_batch_features: nodes resolvable in no tier are served as zeros — that
// state must be loud (stderr warning), not silent.
// =============================================================================

TEST_F(FourLevelStoreCoordTest, LoadBatchFeatures_WarnsOnZeroFilledNodes) {
    auto samples = create_frequency_samples("fls_zerofill");
    auto config = make_config(1, false);

    FourLevelStore::build(
        FeatureMatrix::open(fmat_path_),
        RowMapping::open(rmap_path_),
        samples, config, db_folder_, "test_feat");

    auto samples2 = SampleStorage::open(
        SampleStorage::get_storage_path(db_folder_, "fls_zerofill"));
    FourLevelStore store(db_folder_, "test_feat", samples2);

    // A sample referencing a node the store has never seen: it resolves in no
    // tier and is served as a zero row.
    const ObjectId unknown(0xD4000000000000FFULL);
    GraphSample s;
    s.batch_id = 0;
    s.split = SplitType::TRAIN;
    s.nodes_per_layer.resize(1);
    s.nodes_per_layer[0].push_back(unknown);
    s.all_unique_nodes.push_back(unknown);

    testing::internal::CaptureStderr();
    auto tensor = store.load_batch_features(s);
    std::string err = testing::internal::GetCapturedStderr();
    EXPECT_NE(err.find("ZERO-FILLED"), std::string::npos)
        << "zero-filled features must be announced, got: " << err;

    auto cpu = tensor.cpu().contiguous();
    ASSERT_EQ(cpu.size(0), 1);
    auto acc = cpu.accessor<float, 2>();
    for (uint64_t d = 0; d < D; ++d) {
        EXPECT_FLOAT_EQ(acc[0][d], 0.0f);
    }
}

// =============================================================================
// v2 assembly: the pinned destination is filled either directly (one pass) or
// through a heap staging vector (two passes), as MDB_GNN_DIRECT_PINNED_ASSEMBLY
// says. Both arms must serve exactly the source features. With one node in L1
// and one in L2, the batches carry L1, L2 and L4 rows, so every tier the
// switch touches is exercised.
// =============================================================================

TEST_F(FourLevelStoreCoordTest, V2AssemblyMatchesWithDirectPinnedSwitch) {
    if (!torch::cuda::is_available()) {
        GTEST_SKIP() << "CUDA not available: the v2 path needs an L1 cache on the GPU";
    }
    if (!ablation_flag_expected("MDB_GNN_ADDR_TABLE_GATHER", true)) {
        GTEST_SKIP() << "MDB_GNN_ADDR_TABLE_GATHER is off: no batch reaches the v2 assembly";
    }
    auto samples = create_frequency_samples("fls_direct_pinned");
    auto config = make_config(/*cpu_budget_nodes=*/1, /*reorder=*/false);
    config.gpu.budget_bytes = 1 * D * sizeof(float);  // one node in L1

    auto build_result = FourLevelStore::build(
        FeatureMatrix::open(fmat_path_),
        RowMapping::open(rmap_path_),
        samples, config, db_folder_, "test_feat");
    ASSERT_EQ(build_result.l1_nodes, 1u);
    ASSERT_EQ(build_result.l2_nodes, 1u);

    auto samples2 = SampleStorage::open(
        SampleStorage::get_storage_path(db_folder_, "fls_direct_pinned"));
    FourLevelStore store(db_folder_, "test_feat", samples2);
    auto rm = RowMapping::open(rmap_path_);

    for (uint64_t b = 0; b < 5; ++b) {
        auto sample = samples2.read_sample(b);
        bool used_v2 = false;
        auto tensor = store.load_batch_features(sample, &used_v2);
        EXPECT_TRUE(used_v2) << "batch " << b << " must be served by v2";
        auto cpu = tensor.cpu().contiguous();
        ASSERT_EQ(cpu.size(0), static_cast<int64_t>(sample.all_unique_nodes.size()));
        ASSERT_EQ(cpu.size(1), static_cast<int64_t>(D));
        auto acc = cpu.accessor<float, 2>();
        for (size_t i = 0; i < sample.all_unique_nodes.size(); ++i) {
            auto row = rm.find(sample.all_unique_nodes[i]);
            ASSERT_TRUE(row.has_value());
            for (uint64_t d = 0; d < D; ++d) {
                EXPECT_EQ(acc[i][d], expected_feature(*row, d))
                    << "batch " << b << " node " << i << " dim " << d;
            }
        }
    }

    // The switch is resolved inside the v2 assembly, so its line in the
    // registry proves that assembly ran, and with the arm the env asked for.
    const bool direct = ablation_flag_expected("MDB_GNN_DIRECT_PINNED_ASSEMBLY", true);
    std::ostringstream report;
    Ablation::report(report);
    const std::string want = std::string("MDB_GNN_DIRECT_PINNED_ASSEMBLY=")
                           + (direct ? "true" : "false");
    EXPECT_NE(report.str().find(want), std::string::npos)
        << "expected '" << want << "' in the ablation report:\n" << report.str();
}

// =============================================================================
// Dispatch: with MDB_GNN_ADDR_TABLE_GATHER on, every batch whose addr table
// exists is served by v2; with it off, every batch is served by the legacy
// per-node classification although addr_tables/ is on disk. Both arms must
// serve exactly the source features.
// =============================================================================

TEST_F(FourLevelStoreCoordTest, DispatchFollowsAddrGatherSwitch) {
    if (!torch::cuda::is_available()) {
        GTEST_SKIP() << "CUDA not available: the v2 path needs an L1 cache on the GPU";
    }
    auto samples = create_frequency_samples("fls_addr_gather");
    auto config = make_config(/*cpu_budget_nodes=*/1, /*reorder=*/false);
    config.gpu.budget_bytes = 1 * D * sizeof(float);  // one node in L1, so the gate holds

    FourLevelStore::build(
        FeatureMatrix::open(fmat_path_),
        RowMapping::open(rmap_path_),
        samples, config, db_folder_, "test_feat");

    auto samples2 = SampleStorage::open(
        SampleStorage::get_storage_path(db_folder_, "fls_addr_gather"));
    FourLevelStore store(db_folder_, "test_feat", samples2);
    auto rm = RowMapping::open(rmap_path_);

    const bool gather = ablation_flag_expected("MDB_GNN_ADDR_TABLE_GATHER", true);
    EXPECT_EQ(FourLevelStore::addr_table_gather_enabled(), gather);

    for (uint64_t b = 0; b < 5; ++b) {
        auto sample = samples2.read_sample(b);
        bool used_v2 = !gather;  // poison: the call must always overwrite it
        auto tensor = store.load_batch_features(sample, &used_v2);
        EXPECT_EQ(used_v2, gather) << "batch " << b;
        auto cpu = tensor.cpu().contiguous();
        ASSERT_EQ(cpu.size(0), static_cast<int64_t>(sample.all_unique_nodes.size()));
        auto acc = cpu.accessor<float, 2>();
        for (size_t i = 0; i < sample.all_unique_nodes.size(); ++i) {
            auto row = rm.find(sample.all_unique_nodes[i]);
            ASSERT_TRUE(row.has_value());
            for (uint64_t d = 0; d < D; ++d) {
                EXPECT_EQ(acc[i][d], expected_feature(*row, d))
                    << "batch " << b << " node " << i << " dim " << d;
            }
        }
    }
}

// =============================================================================
// BatchAssembler: self-contained blocks need the v2 gather, and the v2 gather
// needs an L1 resident on the GPU. So the assembler is self-contained only when
// the switch is on, CUDA is available and L1 holds a node; with the switch off
// it must choose per-batch (Option-A) blocks even though addr_tables/ and
// self-contained blocks are both on disk.
// =============================================================================

TEST_F(FourLevelStoreCoordTest, SelfContainedModeFollowsAddrGatherSwitch) {
    // Seed-only batches bake blocks with zero hops, which the block reader
    // rejects, so they would leave both arms in Option-A mode.
    auto samples = create_two_layer_samples("fls_addr_gather_sc",
        {{0, 1}, {2, 3}, {4, 5}, {6, 7}, {0, 7}},
        {{2, 3, 4}, {0, 5}, {1, 6, 7}, {2}, {3, 4, 5}});
    auto config = make_config(/*cpu_budget_nodes=*/1, /*reorder=*/false);
    config.bake_blocks = true;
    config.gpu.budget_bytes = 1 * D * sizeof(float);  // one node in L1 on the GPU

    auto build_result = FourLevelStore::build(
        FeatureMatrix::open(fmat_path_),
        RowMapping::open(rmap_path_),
        samples, config, db_folder_, "test_feat");
    ASSERT_TRUE(build_result.blocks_built_ok);

    auto samples2 = SampleStorage::open(
        SampleStorage::get_storage_path(db_folder_, "fls_addr_gather_sc"));
    // The switch alone must decide the mode: the blocks on disk are
    // self-contained for this sample set in both arms.
    const uint64_t catalog_fp = samples2.get_catalog().sample_content_fp;
    ASSERT_NE(catalog_fp, 0u);
    ASSERT_EQ(BlockReader::read_store_fp(block_filename(samples2.get_path() / "blocks", 0)),
              catalog_fp);

    FourLevelStore store(db_folder_, "test_feat", samples2);
    auto rm = RowMapping::open(rmap_path_);

    testing::internal::CaptureStderr();
    BatchAssembler assembler(store, samples2, nullptr, nullptr, rm, "test_feat");
    const std::string err = testing::internal::GetCapturedStderr();

    const bool gather = ablation_flag_expected("MDB_GNN_ADDR_TABLE_GATHER", true);
    const bool v2 = gather && torch::cuda::is_available();
    const std::string want = v2 ? "feature-load mode: self-contained"
                                : "feature-load mode: Option-A blocks";
    EXPECT_NE(err.find(want), std::string::npos)
        << "expected '" << want << "', got: " << err;
}

// =============================================================================
// BatchAssembler: the v2 gather serves only from an L1 resident on the GPU. With
// no GPU L1, self-contained blocks would hand the store a placeholder sample it
// cannot serve: every batch would be gathered twice and the legacy pass would
// read zeros. The assembler must stay in Option-A blocks mode for either setting
// of the switch, with or without CUDA.
// =============================================================================

TEST_F(FourLevelStoreCoordTest, SelfContainedModeNeedsGpuResidentL1) {
    auto samples = create_two_layer_samples("fls_sc_no_gpu_l1",
        {{0, 1}, {2, 3}, {4, 5}, {6, 7}, {0, 7}},
        {{2, 3, 4}, {0, 5}, {1, 6, 7}, {2}, {3, 4, 5}});
    auto config = make_config(/*cpu_budget_nodes=*/1, /*reorder=*/false);  // no GPU L1
    config.bake_blocks = true;

    auto build_result = FourLevelStore::build(
        FeatureMatrix::open(fmat_path_),
        RowMapping::open(rmap_path_),
        samples, config, db_folder_, "test_feat");
    ASSERT_TRUE(build_result.blocks_built_ok);
    ASSERT_EQ(build_result.l1_nodes, 0u);

    auto samples2 = SampleStorage::open(
        SampleStorage::get_storage_path(db_folder_, "fls_sc_no_gpu_l1"));
    // The self-contained blocks are on disk and their fingerprint matches the
    // sample, so the missing GPU L1 is the only reason to stay out of that mode.
    const uint64_t catalog_fp = samples2.get_catalog().sample_content_fp;
    ASSERT_NE(catalog_fp, 0u);
    ASSERT_EQ(BlockReader::read_store_fp(block_filename(samples2.get_path() / "blocks", 0)),
              catalog_fp);

    FourLevelStore store(db_folder_, "test_feat", samples2);
    auto rm = RowMapping::open(rmap_path_);

    testing::internal::CaptureStderr();
    BatchAssembler assembler(store, samples2, nullptr, nullptr, rm, "test_feat");
    const std::string err = testing::internal::GetCapturedStderr();

    EXPECT_NE(err.find("feature-load mode: Option-A blocks"), std::string::npos)
        << "got: " << err;
    EXPECT_EQ(err.find("feature-load mode: self-contained"), std::string::npos)
        << "got: " << err;
}

// =============================================================================
// Build with reorder: the MinHash pass re-reads every batch either without its
// edges (the default) or in full (MDB_GNN_MINHASH_SKIP_EDGES=0). The
// permutation depends only on each batch's node set, so in both arms the
// reordered RowMapping must equal one computed independently from full
// samples. These samples carry real edges, so skipping them is not trivially
// the same as reading them.
// =============================================================================

TEST_F(FourLevelStoreCoordTest, Build_ReorderPermutationIndependentOfEdgeSkip) {
    // Two-layer batches: seeds in layer 0, neighbours in layer 1, and one edge
    // from every neighbour to a seed, each with its own edge id.
    const std::vector<std::vector<uint64_t>> seeds = {
        {0, 1}, {2, 3}, {4, 5}, {6, 7}, {0, 7}};
    const std::vector<std::vector<uint64_t>> neighbours = {
        {2, 3, 4}, {0, 5}, {1, 6, 7}, {2}, {3, 4, 5}};
    const std::string name = "fls_minhash_edges";
    auto samples = create_two_layer_samples(name, seeds, neighbours);
    auto config = make_config(/*cpu_budget_nodes=*/1, /*reorder=*/true);

    FourLevelStore::build(
        FeatureMatrix::open(fmat_path_),
        RowMapping::open(rmap_path_),
        samples, config, db_folder_, "test_feat");

    // The build restores the read mode after the MinHash pass: the same
    // storage object must still hand back each batch's edges.
    auto after = samples.read_sample(0);
    ASSERT_EQ(after.edges_per_layer.size(), 1u);
    EXPECT_EQ(after.edges_per_layer[0].src_indices.size(), neighbours[0].size());
    EXPECT_EQ(after.edges_per_layer[0].edge_ids.size(), neighbours[0].size());

    // The permutation computed independently, from full samples read through
    // a fresh storage, mapped to source rows the way the build maps them.
    auto fresh = SampleStorage::open(SampleStorage::get_storage_path(db_folder_, name));
    auto rm = RowMapping::open(rmap_path_);
    MinHashReorderer reorderer(config.minhash);
    reorderer.build_access_graph(seeds.size(),
        [&](uint64_t batch_id) -> std::vector<uint64_t> {
            auto s = fresh.read_sample(batch_id);
            std::vector<uint64_t> rows;
            rows.reserve(s.all_unique_nodes.size());
            for (const auto& oid : s.all_unique_nodes) {
                auto row = rm.find(oid);
                if (row.has_value()) rows.push_back(*row);
            }
            return rows;
        });
    auto perm = reorderer.compute_permutation(N);
    ASSERT_EQ(perm.size(), N);

    auto reord_rm = RowMapping::open(gnn_dir_ / "test_feat_reordered.rmap");
    ASSERT_EQ(reord_rm.size(), N);
    for (uint64_t i = 0; i < N; ++i) {
        EXPECT_EQ(reord_rm.get(i).id, rm.get(perm[i]).id) << "position " << i;
    }
}

// =============================================================================
// Build: which accessed nodes fill the cache follows
// MDB_GNN_STORE_FREQUENCY_TIERS. Node 7 is in all four batches and nodes 1-4
// in one each, so the hottest node is NOT the lowest accessed row (the
// frequency fixture above cannot tell the arms apart: its hottest node is
// row 0). With a one-node L2: on, the sort puts node 7 first and it is
// cached; off, the ascending row order puts node 1 first and node 7, accessed
// more than once, is counted as L3. Nodes 0, 5 and 6 are never accessed and
// count as L4 in both arms.
// =============================================================================

TEST_F(FourLevelStoreCoordTest, Build_TierFillFollowsFrequencySwitch) {
    auto samples = create_samples("fls_freq_tiers", {{7, 1}, {7, 2}, {7, 3}, {7, 4}});
    auto config = make_config(/*cpu_budget_nodes=*/1, /*reorder=*/false);

    auto result = FourLevelStore::build(
        FeatureMatrix::open(fmat_path_),
        RowMapping::open(rmap_path_),
        samples, config, db_folder_, "test_feat");

    const bool by_frequency = ablation_flag_expected("MDB_GNN_STORE_FREQUENCY_TIERS", true);
    EXPECT_EQ(result.l1_nodes, 0u);
    EXPECT_EQ(result.l2_nodes, 1u);

    CpuCache cache(gnn_dir_ / "test_feat_cpu_cache.bin");
    ASSERT_EQ(cache.num_nodes(), 1u);
    if (by_frequency) {
        EXPECT_TRUE(cache.contains(node_oids_[7]));
        EXPECT_FALSE(cache.contains(node_oids_[1]));
        EXPECT_EQ(result.l3_nodes, 0u);
        EXPECT_EQ(result.l4_nodes, 7u);
    } else {
        EXPECT_TRUE(cache.contains(node_oids_[1]));
        EXPECT_FALSE(cache.contains(node_oids_[7]));
        EXPECT_EQ(result.l3_nodes, 1u);
        EXPECT_EQ(result.l4_nodes, 6u);
    }
}

// =============================================================================
// Cache files: the on-disk entry order follows MDB_GNN_CACHE_FILL_ROW_ORDER.
// On, the entries are sorted by source row; off, they keep the order the
// caller passed. Readers hash the file's own OID table, so a lookup serves
// the same values in both arms.
// =============================================================================

TEST_F(FourLevelStoreTest, CacheFileOrderFollowsFillSwitch) {
    const bool row_order = ablation_flag_expected("MDB_GNN_CACHE_FILL_ROW_ORDER", true);
    const std::vector<uint64_t> rows = {5, 2, 7};  // input order, not row order
    std::vector<ObjectId> nodes;
    for (uint64_t r : rows) nodes.push_back(node_oids_[r]);
    const std::vector<uint64_t> want = row_order
        ? std::vector<uint64_t>{node_oids_[2].id, node_oids_[5].id, node_oids_[7].id}
        : std::vector<uint64_t>{node_oids_[5].id, node_oids_[2].id, node_oids_[7].id};

    // The OID table sits right after the fixed-size header.
    auto read_oid_table = [](const fs::path& path, size_t n) {
        std::vector<uint64_t> ids(n, 0);
        std::ifstream f(path, std::ios::binary);
        f.seekg(static_cast<std::streamoff>(CacheFileHeader::SIZE));
        f.read(reinterpret_cast<char*>(ids.data()),
               static_cast<std::streamsize>(n * sizeof(uint64_t)));
        EXPECT_TRUE(f.good()) << "short read of the OID table in " << path;
        return ids;
    };

    auto cpu_path = test_dir_ / "cpu_fill_order.bin";
    CpuCache::build(nodes, *fm_, *rm_, cpu_path);
    EXPECT_EQ(read_oid_table(cpu_path, nodes.size()), want);

    auto gpu_path = test_dir_ / "gpu_fill_order.bin";
    GpuCache::build(nodes, *fm_, *rm_, gpu_path);
    EXPECT_EQ(read_oid_table(gpu_path, nodes.size()), want);

    // Served values, queried in input order: each hit carries its own row.
    CpuCache cpu(cpu_path);
    auto cr = cpu.lookup(nodes);
    ASSERT_EQ(cr.hit_positions.size(), nodes.size());
    const float* cdata = reinterpret_cast<const float*>(cr.features.data());
    for (size_t h = 0; h < nodes.size(); ++h) {
        EXPECT_EQ(cr.hit_positions[h], h);
        for (uint64_t c = 0; c < D; ++c) {
            EXPECT_EQ(cdata[h * D + c], expected_feature(rows[h], c))
                << "CPU cache hit " << h << " dim " << c;
        }
    }

    GpuCache gpu(gpu_path);
    auto gr = gpu.lookup(nodes);
    ASSERT_EQ(gr.hit_positions.size(), nodes.size());
    auto gfeat = gr.features.cpu().contiguous();
    auto gacc = gfeat.accessor<float, 2>();
    for (size_t h = 0; h < nodes.size(); ++h) {
        EXPECT_EQ(gr.hit_positions[h], h);
        for (uint64_t c = 0; c < D; ++c) {
            EXPECT_EQ(gacc[h][c], expected_feature(rows[h], c))
                << "GPU cache hit " << h << " dim " << c;
        }
    }
}

// =============================================================================
// Cache files: the same bytes whichever writer produced them
// =============================================================================

namespace {

std::vector<char> read_whole_file(const fs::path& path) {
    std::ifstream f(path, std::ios::binary);
    return std::vector<char>((std::istreambuf_iterator<char>(f)),
                             std::istreambuf_iterator<char>());
}

// The GNNC layout written from first principles: header, then the OID of each
// entry, then the source row of each entry, in entry order.
std::vector<char> expected_cache_bytes(const std::vector<std::pair<uint64_t, uint64_t>>& row_oid,
                                       const FeatureMatrix& fm) {
    const auto header = CacheFileHeader::make(row_oid.size(), fm.num_cols(), fm.dtype());
    std::vector<char> out(reinterpret_cast<const char*>(&header),
                          reinterpret_cast<const char*>(&header) + sizeof(header));
    for (const auto& [row, oid] : row_oid) {
        out.insert(out.end(), reinterpret_cast<const char*>(&oid),
                   reinterpret_cast<const char*>(&oid) + sizeof(oid));
    }
    for (const auto& [row, oid] : row_oid) {
        const char* src = static_cast<const char*>(fm.row(row));
        out.insert(out.end(), src, src + fm.row_bytes());
    }
    return out;
}

}  // namespace

// Runs under the default arm and under the arm with the streamed write and the
// scan release off: both must produce exactly the bytes laid out above.
TEST_F(FourLevelStoreTest, CacheFileBytesIndependentOfWriter) {
    const bool row_order = ablation_flag_expected("MDB_GNN_CACHE_FILL_ROW_ORDER", true);
    const std::vector<uint64_t> rows = {6, 1, 4, 3};
    std::vector<ObjectId> nodes;
    std::vector<std::pair<uint64_t, uint64_t>> row_oid;
    for (uint64_t r : rows) {
        nodes.push_back(node_oids_[r]);
        row_oid.emplace_back(r, node_oids_[r].id);
    }
    if (row_order) std::sort(row_oid.begin(), row_oid.end());
    const auto want = expected_cache_bytes(row_oid, *fm_);

    auto cpu_path = test_dir_ / "cpu_bytes.bin";
    CpuCache::build(nodes, *fm_, *rm_, cpu_path);
    EXPECT_EQ(read_whole_file(cpu_path), want);

    auto gpu_path = test_dir_ / "gpu_bytes.bin";
    GpuCache::build(nodes, *fm_, *rm_, gpu_path);
    EXPECT_EQ(read_whole_file(gpu_path), want);
}

// The streamed writer with slices of a few rows, so a file spans many slices
// and the source spans many pages: the bytes must match the layout for every
// worker count, and every source row must still read back after the drops.
TEST_F(FourLevelStoreTest, CacheStreamedWriterSlicesAndDrops) {
    constexpr uint64_t kRows = 3000;  // 16-byte rows: about 12 pages of source
    std::vector<float> values(kRows * D);
    std::vector<ObjectId> oids(kRows);
    for (uint64_t r = 0; r < kRows; ++r) {
        oids[r] = ObjectId(0xD400000000000000ULL | (r + 100));
        for (uint64_t c = 0; c < D; ++c) values[r * D + c] = static_cast<float>(r * 10 + c);
    }
    auto fm = FeatureMatrix::create(test_dir_ / "big.fmat", kRows, D, GnnDtype::FLOAT32,
                                    values.data());

    struct Entry { uint64_t row; ObjectId oid; };
    std::vector<Entry> entries;
    std::vector<std::pair<uint64_t, uint64_t>> row_oid;
    for (uint64_t r = 1; r < kRows; r += 3) {
        entries.push_back({r, oids[r]});
        row_oid.emplace_back(r, oids[r].id);
    }
    const auto want = expected_cache_bytes(row_oid, fm);
    const auto header = CacheFileHeader::make(entries.size(), D, GnnDtype::FLOAT32);

    for (unsigned workers : {1u, 3u}) {
        auto path = test_dir_ / ("streamed_" + std::to_string(workers) + ".bin");
        int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        ASSERT_GE(fd, 0);
        write_cache_file_streamed(fd, path.string(), header, entries, fm, workers,
                                  /*rows_ascending=*/true,
                                  /*slice_bytes=*/7 * fm.row_bytes());
        ::close(fd);
        EXPECT_EQ(read_whole_file(path), want) << "workers=" << workers;
    }
    for (uint64_t r = 0; r < kRows; ++r) {
        const float* row = fm.row_as<float>(r);
        for (uint64_t c = 0; c < D; ++c) {
            ASSERT_EQ(row[c], static_cast<float>(r * 10 + c)) << "row " << r;
        }
    }
}
