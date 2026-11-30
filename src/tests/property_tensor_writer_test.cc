// Unit tests for PropertyTensorWriter on a real projection: every node's
// vector is written as a tensor property, read back through node_key_value
// and the tensor store, listed through key_value_node, and a rewrite with
// other values leaves one record per node while identical values reuse the
// stored tensor.

#include <chrono>
#include <cstdint>
#include <cstring>
#include <memory>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "gnn/output/property_tensor_writer.h"
#include "graph_models/gql/projection/projection_catalog.h"
#include "graph_models/gql/projection/projection_manager.h"
#include "graph_models/gql/projection/projection_storage.h"
#include "graph_models/object_id.h"
#include "storage/index/bplus_tree/bplus_tree.h"
#include "query/query_context.h"
#include "system/buffer_manager.h"
#include "system/tensor_manager.h"

#include "gnn_projection_test_fixture.h"

using gnn_test_fixture::MdbFixture;
using gnn_test_fixture::open_projection;
using mdb::gnn::PropertyTensorWriter;

namespace {

namespace fs = std::filesystem;

constexpr uint64_t kDim = 8;

// A projection of @p n nodes with ids 10, 13, 16, ... linked in a chain, so
// that node ids and positions never coincide by accident.
struct TestGraph {
    std::string           proj_dir;
    std::vector<uint64_t> ids;
};

TestGraph build_graph(const std::string& name, uint64_t n) {
    TestGraph g;
    for (uint64_t i = 0; i < n; ++i) g.ids.push_back(10 + 3 * i);

    auto& manager = GQL::ProjectionManager::get_instance();
    g.proj_dir = manager.create_projection(name);
    GQL::ProjectionStorage storage(g.proj_dir, MdbFixture::instance().db_folder(), name);
    storage.init();
    for (uint64_t id : g.ids) {
        GQL::ProjectedNode node;
        node.node_id = ObjectId(id);
        storage.add_node(node);
    }
    for (uint64_t i = 1; i < n; ++i) {
        GQL::ProjectedEdge edge;
        edge.from_node   = ObjectId(g.ids[i - 1]);
        edge.to_node     = ObjectId(g.ids[i]);
        edge.edge_id     = ObjectId(100000 + i);
        edge.is_directed = true;
        storage.add_edge(edge);
    }
    storage.flush();
    return g;
}

// The vector of @p node under @p variant: distinct per node and per variant,
// with bytes that differ throughout (the tensor store hashes the bytes).
std::vector<float> vector_of(uint64_t node, int variant) {
    std::vector<float> v(kDim);
    uint64_t z = (node + 1) * 0x9E3779B97F4A7C15ull + static_cast<uint64_t>(variant + 1) * 0xBF58476D1CE4E5B9ull;
    for (uint64_t j = 0; j < kDim; ++j) {
        z ^= z >> 30; z *= 0x94D049BB133111EBull; z ^= z >> 31;
        v[j] = static_cast<float>(z % 1000003) / 1000.0f;
    }
    return v;
}

ObjectId key_of(GQL::ProjectionStorage& storage, const std::string& property) {
    return ObjectId(PropertyTensorWriter::resolve_property_key_id(storage, property)
                    | ObjectId::MASK_NODE_KEY);
}

// The tensor ids bound to (node, key) in node_key_value, in index order.
std::vector<uint64_t> values_of(GQL::ProjectionStorage& storage, ObjectId key, uint64_t node) {
    std::vector<uint64_t> out;
    bool interrupted = false;
    auto iter = storage.get_node_key_value_index()->get_range(
        &interrupted, Record<3>{node, key.id, 0}, Record<3>{node, key.id, UINT64_MAX});
    while (const Record<3>* r = iter.next()) out.push_back((*r)[2]);
    return out;
}

// Every (tensor id, node) under @p key in key_value_node, in index order.
std::vector<std::pair<uint64_t, uint64_t>> listing_of(GQL::ProjectionStorage& storage, ObjectId key) {
    std::vector<std::pair<uint64_t, uint64_t>> out;
    bool interrupted = false;
    auto iter = storage.get_key_value_node_index()->get_range(
        &interrupted, Record<3>{key.id, 0, 0}, Record<3>{key.id, UINT64_MAX, UINT64_MAX});
    while (const Record<3>* r = iter.next()) out.emplace_back((*r)[1], (*r)[2]);
    return out;
}

std::vector<float> stored(uint64_t tensor_oid) {
    auto t = tensor_manager.get_tensor<float>(ObjectId(tensor_oid));
    return std::vector<float>(t.data(), t.data() + t.size());
}

// Writes @p variant for every node of @p g and returns finish()'s count.
uint64_t write_all(GQL::ProjectionStorage& storage, const std::string& property,
                   const TestGraph& g, int variant) {
    PropertyTensorWriter writer(storage, property);
    writer.begin();
    for (uint64_t id : g.ids) {
        const auto v = vector_of(id, variant);
        writer.write(ObjectId(id), v.data(), v.size());
    }
    EXPECT_EQ(writer.written(), g.ids.size());
    return writer.finish();
}

// Every node carries exactly the vector of @p variant, once, in both indexes.
void expect_variant(GQL::ProjectionStorage& storage, const std::string& property,
                    const TestGraph& g, int variant) {
    const ObjectId key = key_of(storage, property);
    std::vector<std::pair<uint64_t, uint64_t>> expected_listing;
    for (uint64_t id : g.ids) {
        const auto values = values_of(storage, key, id);
        ASSERT_EQ(values.size(), 1u) << "node " << id;
        EXPECT_EQ(stored(values[0]), vector_of(id, variant)) << "node " << id;
        expected_listing.emplace_back(values[0], id);
    }
    auto listing = listing_of(storage, key);
    std::sort(expected_listing.begin(), expected_listing.end());
    EXPECT_EQ(listing, expected_listing);
}

// Pages edited through the buffer manager are versioned: a reader sees the
// edited page only inside the version scope that edited it, which the server
// opens per query. Each test runs inside one such scope, as a procedure does.
class PropertyTensorWriterTest : public ::testing::Test {
protected:
    void SetUp() override {
        (void)MdbFixture::instance();
        scope_ = buffer_manager.init_version_editable();
        get_query_ctx().prepare(*scope_, std::chrono::seconds(600));
    }

    void TearDown() override {
        scope_->commited = true;
        scope_.reset();
    }

    std::unique_ptr<BufferManager::VersionScope> scope_;
};

}  // namespace

// Every node's vector is stored once and reads back through both indexes;
// the key reaches the catalog on disk.
TEST_F(PropertyTensorWriterTest, WritesEveryNodeAndReadsBack) {
    const TestGraph g = build_graph("ptw_write", 50);
    auto storage = open_projection(g.proj_dir);

    EXPECT_EQ(write_all(*storage, "embedding", g, 0), 50u);
    expect_variant(*storage, "embedding", g, 0);

    GQL::ProjectionCatalog catalog(g.proj_dir);
    catalog.load();
    ASSERT_TRUE(catalog.node_keys2id.count("embedding"));
    EXPECT_EQ(catalog.node_keys2id.at("embedding") | ObjectId::MASK_NODE_KEY,
              key_of(*storage, "embedding").id);
}

// A rewrite with other values replaces each node's record in both indexes,
// with enough nodes for the old key_value_node records to fill whole leaves,
// which the rewrite empties. Identical values reuse the stored tensor.
TEST_F(PropertyTensorWriterTest, RewriteReplacesAndIdenticalValuesReuse) {
    const TestGraph g = build_graph("ptw_rewrite", 1500);
    auto storage = open_projection(g.proj_dir);
    const ObjectId key = key_of(*storage, "embedding");

    EXPECT_EQ(write_all(*storage, "embedding", g, 0), 1500u);
    const auto first = listing_of(*storage, key);
    ASSERT_EQ(first.size(), 1500u);

    EXPECT_EQ(write_all(*storage, "embedding", g, 1), 1500u);
    expect_variant(*storage, "embedding", g, 1);
    const auto second = listing_of(*storage, key);
    for (size_t i = 0; i < second.size(); ++i) {
        EXPECT_NE(second[i].first, first[i].first) << "a new value must be a new tensor";
    }

    // The same bytes again: the tensor store deduplicates, so the records
    // are the ones already there and nothing is added.
    EXPECT_EQ(write_all(*storage, "embedding", g, 1), 1500u);
    expect_variant(*storage, "embedding", g, 1);
    EXPECT_EQ(listing_of(*storage, key), second);
}

// Two properties on the same projection get distinct keys and do not
// disturb each other; a second session resolves the persisted keys.
TEST_F(PropertyTensorWriterTest, TwoPropertiesAndASecondSession) {
    const TestGraph g = build_graph("ptw_two", 20);
    uint64_t key_a = 0;
    uint64_t key_b = 0;
    {
        auto storage = open_projection(g.proj_dir);
        EXPECT_EQ(write_all(*storage, "emb_a", g, 0), 20u);
        EXPECT_EQ(write_all(*storage, "emb_b", g, 1), 20u);
        key_a = key_of(*storage, "emb_a").id;
        key_b = key_of(*storage, "emb_b").id;
        EXPECT_NE(key_a, key_b);
        expect_variant(*storage, "emb_a", g, 0);
        expect_variant(*storage, "emb_b", g, 1);
    }
    auto storage = open_projection(g.proj_dir);
    EXPECT_EQ(key_of(*storage, "emb_a").id, key_a);
    EXPECT_EQ(key_of(*storage, "emb_b").id, key_b);
    expect_variant(*storage, "emb_a", g, 0);
    expect_variant(*storage, "emb_b", g, 1);
}

// The writer refuses to be used out of order.
TEST_F(PropertyTensorWriterTest, WriteAndFinishNeedBegin) {
    const TestGraph g = build_graph("ptw_order", 4);
    auto storage = open_projection(g.proj_dir);
    PropertyTensorWriter writer(*storage, "embedding");
    const auto v = vector_of(10, 0);
    EXPECT_THROW(writer.write(ObjectId(10), v.data(), v.size()), std::logic_error);
    EXPECT_THROW(writer.finish(), std::logic_error);
    writer.begin();
    writer.begin();  // idempotent
    writer.write(ObjectId(10), v.data(), v.size());
    EXPECT_EQ(writer.finish(), 1u);
}

