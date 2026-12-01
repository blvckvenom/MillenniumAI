// Unit tests for LayerwiseInference and BptNeighborScan on real projections.
//
// The reference recomputes every layer over the whole graph with tensor ops,
// drawing each node's neighbours with keyed_choose() over the lists of
// EmbeddingWriter::lookup_neighbors_by_range(), the per-node range query the
// extra-node sampler uses. The engine must reach the same embeddings through
// its ordered B+Tree scan, its chunks, its workers and its scratch files.

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <numeric>
#include <random>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include <unistd.h>

#include <gtest/gtest.h>
#include <torch/torch.h>

#include "gnn/models/graphsage_model.h"
#include "gnn/output/layerwise_inference.h"
#include "gnn/storage/feature_matrix.h"
#include "gnn/storage/row_mapping.h"
#include "graph_models/gql/projection/projection_manager.h"
#include "graph_models/gql/projection/projection_storage.h"
#include "graph_models/object_id.h"

#include "gnn_projection_test_fixture.h"

// Last: it can pull in <liburing.h>, whose BLOCK_SIZE macro breaks later headers.
#include "gnn/output/embedding_writer.h"

using gnn_test_fixture::MdbFixture;
using gnn_test_fixture::open_projection;
using namespace mdb::gnn;

namespace {

namespace fs = std::filesystem;

constexpr uint64_t kFeatureDim = 5;
constexpr uint64_t kHiddenDim  = 8;
constexpr uint64_t kAll        = LayerwiseInference::ALL_NEIGHBORS;

// A projection whose node ids (10, 13, 16, ...) are not contiguous and whose
// feature rows are a shuffle of them, so a row index, a position in id order
// and an id never coincide by accident. Node 0 is a hub linked to every
// other node, the last node has no edge at all, and the rest get a few
// random out-edges.
struct TestGraph {
    std::string           proj_dir;
    std::vector<uint64_t> ids;            ///< in creation order
    std::vector<uint64_t> row_ids;        ///< ids in feature-row order
    torch::Tensor         features;       ///< [rows, kFeatureDim], row order
};

TestGraph build_graph(const std::string& name, uint64_t n, uint64_t seed) {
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

    std::mt19937_64 rng(seed);
    std::set<std::pair<uint64_t, uint64_t>> pairs;
    uint64_t next_edge = 100000;
    auto add = [&](uint64_t from, uint64_t to) {
        if (from == to || !pairs.emplace(from, to).second) return;
        GQL::ProjectedEdge edge;
        edge.from_node   = ObjectId(g.ids[from]);
        edge.to_node     = ObjectId(g.ids[to]);
        edge.edge_id     = ObjectId(next_edge++);
        edge.is_directed = true;
        storage.add_edge(edge);
    };
    const uint64_t isolated = n - 1;
    for (uint64_t j = 1; j < isolated; ++j) {
        if (j % 2 == 0) add(0, j); else add(j, 0);
    }
    for (uint64_t i = 1; i < isolated; ++i) {
        const uint64_t out = rng() % 5;
        for (uint64_t e = 0; e < out; ++e) add(i, 1 + rng() % (isolated - 1));
    }
    storage.flush();

    g.row_ids = g.ids;
    std::shuffle(g.row_ids.begin(), g.row_ids.end(), rng);
    torch::manual_seed(static_cast<uint64_t>(seed));
    g.features = torch::randn({static_cast<int64_t>(n), static_cast<int64_t>(kFeatureDim)});
    return g;
}

GraphSAGEModel make_model(int64_t layers) {
    torch::manual_seed(11);
    GraphSAGEConfig config;
    config.input_dim   = static_cast<int64_t>(kFeatureDim);
    config.hidden_dim  = static_cast<int64_t>(kHiddenDim);
    config.num_classes = 3;
    config.num_layers  = layers;
    config.dropout     = 0.5;
    config.normalize   = false;
    GraphSAGEModel model(config);
    model.eval();
    return model;
}

class CollectSink final : public LayerwiseInference::Sink {
public:
    explicit CollectSink(uint64_t n) : ids(n, 0), emb(n * kHiddenDim, 0.0f), seen(n, 0) {}

    void put(uint64_t position, ObjectId node, const float* embedding) override {
        ids[position] = node.id;
        std::memcpy(&emb[position * kHiddenDim], embedding, kHiddenDim * sizeof(float));
        ++seen[position];
    }

    std::vector<uint64_t> ids;
    std::vector<float>    emb;
    std::vector<int>      seen;
};

// Every layer over the whole graph, rows in feature-row order. As in training,
// a node's own input to layer k is its representation without neighbours,
// S_{k+1} (S_K = x, S_k = layer_k(S_{k+1}, 0)), and its neighbours contribute
// their representation with neighbours, H_{k+1}.
torch::Tensor dense_reference(GraphSAGEModel& model, const TestGraph& g, const RowMapping& rm,
                              GQL::ProjectionStorage& storage, EdgeOrientation orientation,
                              const std::vector<uint64_t>& fanouts, uint64_t seed)
{
    torch::NoGradGuard no_grad;
    auto h = g.features.clone();
    auto s = g.features.clone();
    std::vector<EmbeddingWriter::AdjEntry> adj;
    std::vector<uint64_t> picks;
    for (int64_t k = model.config().num_layers - 1; k >= 0; --k) {
        auto mean = torch::zeros_like(h);
        for (uint64_t r = 0; r < rm.size(); ++r) {
            const uint64_t id = rm.get(r).id;
            EmbeddingWriter::lookup_neighbors_by_range(storage, orientation, id, adj);
            if (adj.empty()) continue;
            EmbeddingWriter::keyed_choose(adj.size(), fanouts[static_cast<size_t>(k)],
                                          EmbeddingWriter::keyed_stream_seed(seed, k, id), picks);
            auto acc = mean[static_cast<int64_t>(r)];
            for (uint64_t p : picks) {
                acc += h[static_cast<int64_t>(*rm.find(ObjectId(adj[p].node_id)))];
            }
            acc /= static_cast<double>(picks.size());
        }
        auto h_next = model.apply_layer(k, s, mean);
        s = model.apply_layer(k, s, torch::zeros_like(s));
        h = h_next;
    }
    return h;
}

class LayerwiseInferenceTest : public ::testing::Test {
protected:
    void SetUp() override {
        (void)MdbFixture::instance();
        dir_ = fs::temp_directory_path()
             / ("mdb_layerwise_" + std::to_string(getpid()) + "_"
                + ::testing::UnitTest::GetInstance()->current_test_info()->name());
        fs::remove_all(dir_);
        fs::create_directories(dir_);
    }

    void TearDown() override { fs::remove_all(dir_); }

    // The feature matrix and row mapping of @p g, in its row order.
    std::pair<FeatureMatrix, RowMapping> files(const TestGraph& g, const std::string& tag) {
        std::vector<ObjectId> oids;
        for (uint64_t id : g.row_ids) oids.emplace_back(id);
        auto rm = RowMapping::create(dir_ / (tag + ".rmap"), oids);
        auto data = g.features.contiguous();
        auto fm = FeatureMatrix::create(dir_ / (tag + ".fmat"), g.row_ids.size(), kFeatureDim,
                                        GnnDtype::FLOAT32, data.data_ptr<float>());
        return {std::move(fm), std::move(rm)};
    }

    LayerwiseInference::Config config(std::vector<uint64_t> fanouts, uint64_t batch,
                                      uint64_t threads) {
        LayerwiseInference::Config c;
        c.fanouts     = std::move(fanouts);
        c.seed        = 42;
        c.batch_size  = batch;
        c.threads     = threads;
        c.scratch_dir = dir_ / "scratch";
        return c;
    }

    // Asserts that the sink saw every node once, in ascending id order, with
    // the reference's embedding for its row.
    void expect_matches(const CollectSink& sink, const torch::Tensor& ref, const RowMapping& rm,
                        double rtol, double atol) {
        ASSERT_EQ(sink.ids.size(), rm.size());
        for (uint64_t p = 0; p < sink.ids.size(); ++p) {
            ASSERT_EQ(sink.seen[p], 1) << "position " << p;
            if (p > 0) {
                ASSERT_LT(sink.ids[p - 1], sink.ids[p]) << "position " << p;
            }
            const auto row = rm.find(ObjectId(sink.ids[p]));
            ASSERT_TRUE(row.has_value());
            auto got = torch::from_blob(const_cast<float*>(&sink.emb[p * kHiddenDim]),
                                        {static_cast<int64_t>(kHiddenDim)}, torch::kFloat32);
            EXPECT_TRUE(torch::allclose(got, ref[static_cast<int64_t>(*row)], rtol, atol))
                << "node " << sink.ids[p];
        }
    }

    fs::path dir_;
};

}  // namespace

// The ordered scan yields, node by node, the lists the per-node range query
// returns, for every orientation, also when it skips nodes and after a rewind.
TEST_F(LayerwiseInferenceTest, ScanMatchesPerNodeRangeQueries) {
    const TestGraph g = build_graph("lw_scan", 40, 1);
    auto storage = open_projection(g.proj_dir);
    std::vector<uint64_t> sorted = g.ids;
    std::sort(sorted.begin(), sorted.end());

    for (auto o : {EdgeOrientation::NATURAL, EdgeOrientation::REVERSE, EdgeOrientation::UNDIRECTED}) {
        BptNeighborScan scan(*storage, o);
        std::vector<uint64_t> got;
        std::vector<EmbeddingWriter::AdjEntry> want;
        for (int pass = 0; pass < 2; ++pass) {
            scan.rewind();
            for (size_t i = 0; i < sorted.size(); ++i) {
                if (pass == 1 && i % 3 == 1) continue;  // skipped nodes
                scan.neighbors(sorted[i], got);
                EmbeddingWriter::lookup_neighbors_by_range(*storage, o, sorted[i], want);
                ASSERT_EQ(got.size(), want.size()) << "node " << sorted[i] << " pass " << pass;
                for (size_t j = 0; j < got.size(); ++j) {
                    EXPECT_EQ(got[j], want[j].node_id) << "node " << sorted[i] << " entry " << j;
                }
            }
        }
    }
}

// Two layers with sampled hops, chunks that do not divide the node count and
// several workers: the reference's embeddings, node by node.
TEST_F(LayerwiseInferenceTest, MatchesDenseReference) {
    const TestGraph g = build_graph("lw_dense", 37, 2);
    auto storage = open_projection(g.proj_dir);
    auto [fm, rm] = files(g, "dense");
    auto model = make_model(2);
    const std::vector<uint64_t> fanouts = {3, 2};

    auto ref = dense_reference(model, g, rm, *storage, EdgeOrientation::UNDIRECTED, fanouts, 42);
    BptNeighborScan scan(*storage, EdgeOrientation::UNDIRECTED);
    LayerwiseInference engine(model, fm, rm, scan, config(fanouts, 7, 3));
    CollectSink sink(rm.size());
    const auto result = engine.run(sink);

    EXPECT_EQ(result.nodes, rm.size());
    EXPECT_EQ(result.layers, 2u);
    EXPECT_EQ(result.embedding_dim, kHiddenDim);
    EXPECT_EQ(result.peak_scratch_bytes, rm.size() * kHiddenDim * sizeof(float));
    expect_matches(sink, ref, rm, 1e-5, 1e-6);
}

// Three layers over whole neighbourhoods, along the stored edge direction.
TEST_F(LayerwiseInferenceTest, ThreeLayersWholeNeighbourhoods) {
    const TestGraph g = build_graph("lw_three", 30, 3);
    auto storage = open_projection(g.proj_dir);
    auto [fm, rm] = files(g, "three");
    auto model = make_model(3);
    const std::vector<uint64_t> fanouts = {kAll, kAll, kAll};

    auto ref = dense_reference(model, g, rm, *storage, EdgeOrientation::NATURAL, fanouts, 42);
    BptNeighborScan scan(*storage, EdgeOrientation::NATURAL);
    LayerwiseInference engine(model, fm, rm, scan, config(fanouts, 4, 2));
    CollectSink sink(rm.size());
    engine.run(sink);

    expect_matches(sink, ref, rm, 1e-5, 1e-6);
}

// The number of workers does not change a single byte.
TEST_F(LayerwiseInferenceTest, SameBytesForAnyThreadCount) {
    const TestGraph g = build_graph("lw_threads", 50, 4);
    auto storage = open_projection(g.proj_dir);
    auto [fm, rm] = files(g, "threads");
    auto model = make_model(2);

    std::vector<std::vector<float>> runs;
    for (uint64_t threads : {1u, 4u}) {
        BptNeighborScan scan(*storage, EdgeOrientation::UNDIRECTED);
        LayerwiseInference engine(model, fm, rm, scan, config({4, 3}, 6, threads));
        CollectSink sink(rm.size());
        engine.run(sink);
        runs.push_back(sink.emb);
    }
    ASSERT_EQ(runs[0].size(), runs[1].size());
    EXPECT_EQ(std::memcmp(runs[0].data(), runs[1].data(), runs[0].size() * sizeof(float)), 0);
}

// Half-precision scratch stays close to the float32 run.
TEST_F(LayerwiseInferenceTest, Float16ScratchStaysClose) {
    const TestGraph g = build_graph("lw_half", 33, 5);
    auto storage = open_projection(g.proj_dir);
    auto [fm, rm] = files(g, "half");
    auto model = make_model(2);
    const std::vector<uint64_t> fanouts = {3, 3};

    auto ref = dense_reference(model, g, rm, *storage, EdgeOrientation::UNDIRECTED, fanouts, 42);
    BptNeighborScan scan(*storage, EdgeOrientation::UNDIRECTED);
    auto c = config(fanouts, 8, 2);
    c.scratch_precision = LayerwiseInference::ScratchPrecision::FLOAT16;
    LayerwiseInference engine(model, fm, rm, scan, c);
    CollectSink sink(rm.size());
    const auto result = engine.run(sink);

    EXPECT_EQ(result.peak_scratch_bytes, rm.size() * kHiddenDim * 2);
    expect_matches(sink, ref, rm, 1e-2, 1e-2);
}

// A one-layer model reads the features and writes the sink: no scratch.
TEST_F(LayerwiseInferenceTest, SingleLayerNeedsNoScratch) {
    const TestGraph g = build_graph("lw_single", 20, 6);
    auto storage = open_projection(g.proj_dir);
    auto [fm, rm] = files(g, "single");
    auto model = make_model(1);
    const std::vector<uint64_t> fanouts = {2};

    auto ref = dense_reference(model, g, rm, *storage, EdgeOrientation::UNDIRECTED, fanouts, 42);
    BptNeighborScan scan(*storage, EdgeOrientation::UNDIRECTED);
    auto c = config(fanouts, 5, 2);
    c.scratch_dir.clear();
    LayerwiseInference engine(model, fm, rm, scan, c);
    CollectSink sink(rm.size());
    const auto result = engine.run(sink);

    EXPECT_EQ(result.peak_scratch_bytes, 0u);
    expect_matches(sink, ref, rm, 1e-5, 1e-6);
}

// A drawn neighbour without a feature row stops the run, and the scratch
// files it had created are gone afterwards.
TEST_F(LayerwiseInferenceTest, NeighbourWithoutFeatureRowThrowsAndCleansScratch) {
    TestGraph g = build_graph("lw_missing", 20, 7);
    // Node index 2 is a neighbour of the hub; leave it out of the rows.
    const uint64_t dropped = g.ids[2];
    std::vector<uint64_t> kept;
    std::vector<int64_t> kept_rows;
    for (size_t r = 0; r < g.row_ids.size(); ++r) {
        if (g.row_ids[r] != dropped) {
            kept.push_back(g.row_ids[r]);
            kept_rows.push_back(static_cast<int64_t>(r));
        }
    }
    g.row_ids  = kept;
    g.features = g.features.index_select(0, torch::tensor(kept_rows, torch::kInt64));

    auto storage = open_projection(g.proj_dir);
    auto [fm, rm] = files(g, "missing");
    auto model = make_model(2);
    BptNeighborScan scan(*storage, EdgeOrientation::UNDIRECTED);
    LayerwiseInference engine(model, fm, rm, scan, config({kAll, kAll}, 4, 2));
    CollectSink sink(rm.size());

    EXPECT_THROW(engine.run(sink), std::runtime_error);
    ASSERT_TRUE(fs::exists(dir_ / "scratch"));
    EXPECT_TRUE(fs::is_empty(dir_ / "scratch"));
}

// Arguments that cannot fit together are refused before anything runs.
TEST_F(LayerwiseInferenceTest, RejectsInconsistentArguments) {
    const TestGraph g = build_graph("lw_args", 12, 8);
    auto storage = open_projection(g.proj_dir);
    auto [fm, rm] = files(g, "args");
    auto model = make_model(2);
    BptNeighborScan scan(*storage, EdgeOrientation::UNDIRECTED);

    EXPECT_THROW(LayerwiseInference(model, fm, rm, scan, config({3}, 4, 2)),
                 std::invalid_argument);
    EXPECT_THROW(LayerwiseInference(model, fm, rm, scan, config({3, 3}, 0, 2)),
                 std::invalid_argument);
    auto no_scratch = config({3, 3}, 4, 2);
    no_scratch.scratch_dir.clear();
    EXPECT_THROW(LayerwiseInference(model, fm, rm, scan, no_scratch), std::invalid_argument);
}
