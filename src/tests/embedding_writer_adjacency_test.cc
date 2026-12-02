// embedding_writer_adjacency_test.cc
//
// Unit tests for `mdb::gnn::EmbeddingWriter::lookup_neighbors_by_range`, the
// per-node neighbour lookup Phase B uses when MDB_GNN_WRITER_ADJ_CACHE is
// off. Turning the cache off is meant to change only how the topology is
// read, so the lookup must return, for every node, exactly the list the
// cache's full scan builds for it: the from_to_edge records first, then the
// to_from_edge records, in index order, nothing deduplicated. Phase B's
// Fisher-Yates draws index into that list, so equal lists in equal order is
// what keeps the sampled neighbourhoods identical between the two settings.
//
// The reference below groups a full scan of the selected indexes by source,
// as build_adjacency_cache_ does, and the comparison is a vector compare
// with order. The fixture carries the cases where a lookup could diverge
// from that scan: a reciprocal pair and a self-loop (listed once per
// direction under UNDIRECTED), an isolated node (empty list), and a hub
// whose out-edges span several leaves, so the range query has to follow
// next-leaf links.
//
// The two lookup tests run on both graph storages. BTREE keeps classic
// leaves. CSR_HYBRID writes the edge indexes as CSR leaves (the node indexes
// take DELTA_VARINT here) under a directory without keys, so every range
// starts at the first leaf. The hub is that leaf's only source and spills
// onto a continuation page, whose destinations and edge ids are deltas from
// the hub's last tuple on the first leaf. A range that starts past that
// leaf emits nothing from it, so the iterator has to seed that tuple itself.
// The lookup tests cannot see a missing seed: the hub is node 0, the source
// a zeroed record already carries, and they drop every hub record by source
// whatever its destination. The third test starts a range inside the
// continuation and checks the destination it decodes.
//
// Lives here and not in src/gnn/tests/test_embedding_writer.cc because the
// edge indexes need an initialised System, which that suite does not have.
// Mirrors the fixture style of topology_accessor_adjacency_cache_test.cc.

// Include the System headers FIRST, before any GNN header that transitively
// pulls in <linux/fs.h> (via liburing.h -> direct_io_reader.h), which
// #defines BLOCK_SIZE as a macro and would break the StringManager::BLOCK_SIZE
// member declaration.
#include "system/system.h"

#include "query/query_context.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <random>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "gnn/output/embedding_writer.h"
#include "gnn/projection/edge_orientation.h"
#include "graph_models/gql/projection/projection_manager.h"
#include "graph_models/gql/projection/projection_storage.h"
#include "graph_models/object_id.h"
#include "storage/index/bplus_tree/bplus_tree.h"
#include "storage/index/bplus_tree/bplus_tree_leaf_csr.h"
#include "storage/index/bplus_tree/bpt_leaf_csr_format.h"
#include "storage/index/bplus_tree/bpt_leaf_format.h"
#include "storage/index/record.h"
#include "storage/page/page.h"

namespace {

namespace fs = std::filesystem;

using mdb::gnn::EdgeOrientation;
using mdb::gnn::EmbeddingWriter;

// Process-lifetime fixture (System + ProjectionManager singletons can only
// be bound once per process). Uses a unique randomly-named db folder so the
// test never collides with a previous run.
class MdbFixture {
public:
    static MdbFixture& instance() {
        static MdbFixture f;
        return f;
    }

    const std::string& db_folder() const { return db_folder_; }

private:
    MdbFixture() {
        std::random_device rd;
        std::mt19937_64 rng(rd());
        db_folder_ = "test_db_emb_writer_adj_" + std::to_string(rng());
        fs::remove_all(db_folder_);

        system_.reset(new System(
            db_folder_,
            1024 * 1024,        // str_static_size
            1024 * 1024,        // str_dynamic_size
            64 * 1024 * 1024,   // shared_buffer_size
            32 * 1024 * 1024,   // private_buffer_size
            1024 * 1024,        // tensor_static_size
            1024 * 1024,        // tensor_dynamic_size
            1                   // workers
        ));

        query_ctx_.reset(new QueryContext());
        QueryContext::set_query_ctx(query_ctx_.get());

        auto& manager = GQL::ProjectionManager::get_instance();
        manager.init(db_folder_);
    }

    std::string                     db_folder_;
    std::unique_ptr<System>         system_;
    std::unique_ptr<QueryContext>   query_ctx_;
};

// Fixture graph. Edge ids are disjoint from node ids so a failure log tells
// them apart.
//
//   1 -> 2 (e=200), 2 -> 1 (e=201)   reciprocal pair
//   3 -> 3 (e=202)                   self-loop
//   1 -> 3 (e=203)
//   4 -> 0 (e=204)                   gives the hub a reverse list
//   0 -> 1000+i (e=100000+i)         hub, i in [0, kHubFanout)
//   (node 5 is isolated)
//
// The hub's 4000 from_to_edge records share their first column, and their
// neighbour and edge ids each vary in the two low bytes. A BITSET leaf then
// spends at least four bytes per record and a DELTA_VARINT leaf at least
// three (one varint byte per column), and a CSR leaf at least two (one for
// the neighbour delta, one for the edge-id delta), so no 4 KiB leaf holds
// them all and the hub's range always crosses leaves. Node 0 is the smallest
// source, so on CSR_HYBRID the hub opens the first leaf and fills it.
struct FixtureGraph {
    static constexpr uint64_t kHubFanout     = 4000;
    static constexpr uint64_t kHubFirstNode  = 1000;
    static constexpr uint64_t kHubFirstEdge  = 100000;
    static constexpr uint64_t kSmallNodes    = 6;  // ids 0..5

    static const std::vector<std::tuple<uint64_t, uint64_t, uint64_t>>& edges() {
        static const std::vector<std::tuple<uint64_t, uint64_t, uint64_t>> E = [] {
            std::vector<std::tuple<uint64_t, uint64_t, uint64_t>> e = {
                {1, 2, 200},
                {2, 1, 201},
                {3, 3, 202},
                {1, 3, 203},
                {4, 0, 204},
            };
            for (uint64_t i = 0; i < kHubFanout; ++i) {
                e.emplace_back(0, kHubFirstNode + i, kHubFirstEdge + i);
            }
            return e;
        }();
        return E;
    }

    static const std::vector<uint64_t>& nodes() {
        static const std::vector<uint64_t> V = [] {
            std::vector<uint64_t> v;
            for (uint64_t i = 0; i < kSmallNodes; ++i) {
                v.push_back(i);
            }
            for (uint64_t i = 0; i < kHubFanout; ++i) {
                v.push_back(kHubFirstNode + i);
            }
            return v;
        }();
        return V;
    }
};

// The two graph storages the tests run on. The name goes into the projection
// name, so each storage builds its own projection.
struct StorageMode {
    const char*       name;
    BPT::GraphStorage graph_storage;
    BPT::LeafFormat   leaf_format;
};

const std::vector<StorageMode>& storage_modes() {
    static const std::vector<StorageMode> modes = {
        {"btree",      BPT::GraphStorage::BTREE,      BPT::LeafFormat::BITSET},
        {"csr_hybrid", BPT::GraphStorage::CSR_HYBRID, BPT::LeafFormat::DELTA_VARINT},
    };
    return modes;
}

std::unique_ptr<GQL::ProjectionStorage> build_fixture_storage(
    const std::string& base_name, const StorageMode& mode)
{
    const std::string projection_name = base_name + "_" + mode.name;
    auto& manager = GQL::ProjectionManager::get_instance();
    std::string proj_dir = manager.create_projection(projection_name);

    auto storage = std::make_unique<GQL::ProjectionStorage>(
        proj_dir,
        MdbFixture::instance().db_folder(),
        projection_name);
    // Read by the index builds in flush() and by the readers it opens.
    storage->requested_graph_storage = mode.graph_storage;
    storage->requested_leaf_format   = mode.leaf_format;
    storage->init();

    for (uint64_t id : FixtureGraph::nodes()) {
        GQL::ProjectedNode node;
        node.node_id = ObjectId(id);
        storage->add_node(node);
    }
    // Every fixture edge is distinct, so the Bloom duplicate check could only
    // drop one on a false positive; skip it and keep the exact counts below.
    for (const auto& [from, to, eid] : FixtureGraph::edges()) {
        GQL::ProjectedEdge edge;
        edge.from_node   = ObjectId(from);
        edge.to_node     = ObjectId(to);
        edge.edge_id     = ObjectId(eid);
        edge.is_directed = true;
        storage->add_edge(edge, /*skip_bloom_check=*/true);
    }
    storage->flush();
    return storage;
}

// The hub's forward records must cross a leaf boundary, or no lookup would
// follow a next-leaf link: from_to_edge.leaf holds two pages or more. On
// CSR_HYBRID the first page holds only the hub, and the page it links to
// must be a continuation of it, the case the iterator has to carry into.
void expect_hub_crosses_leaves(const GQL::ProjectionStorage& storage,
                               const StorageMode& mode)
{
    const fs::path leaf = fs::path(storage.get_projection_dir()) / "from_to_edge.leaf";
    std::ifstream in(leaf, std::ios::binary);
    ASSERT_TRUE(in.good()) << leaf;
    const std::vector<char> bytes((std::istreambuf_iterator<char>(in)),
                                  std::istreambuf_iterator<char>());
    ASSERT_GE(bytes.size(), 2 * Page::SIZE) << mode.name << ": " << leaf;
    if (mode.graph_storage != BPT::GraphStorage::CSR_HYBRID) {
        return;
    }
    // next_leaf sits at bytes 8..11 of a CSR leaf header, little-endian.
    uint32_t next_page = 0;
    std::memcpy(&next_page, bytes.data() + 8, sizeof(next_page));
    ASSERT_NE(next_page, 0u) << "the hub's first CSR leaf links to nothing";
    ASSERT_LE((static_cast<std::size_t>(next_page) + 1) * Page::SIZE, bytes.size());
    const uint8_t flags =
        static_cast<uint8_t>(bytes[static_cast<std::size_t>(next_page) * Page::SIZE + 2]);
    EXPECT_NE(flags & BPT::CSRHybridFlags::kIsContinuation, 0)
        << "the page after the hub's first CSR leaf does not continue it";
}

// CSR_HYBRID only. The hub's first leaf and the continuation it links to
// hold the whole hub between them, so the hub's last record lies on that
// continuation and not on the first leaf. With this fixture each hub record
// after the first costs the first leaf two bytes (one for the destination
// delta, one for the edge-id delta), so after the page header and the
// entry's prefix it keeps 2031 of the 4000 records and the continuation
// the other 1969.
void expect_hub_ends_on_first_continuation(const GQL::ProjectionStorage& storage)
{
    const fs::path leaf = fs::path(storage.get_projection_dir()) / "from_to_edge.leaf";
    std::ifstream in(leaf, std::ios::binary);
    ASSERT_TRUE(in.good()) << leaf;
    const std::vector<char> bytes((std::istreambuf_iterator<char>(in)),
                                  std::istreambuf_iterator<char>());
    ASSERT_GE(bytes.size(), 2 * Page::SIZE) << leaf;

    const BPTLeafCSR<3> head(bytes.data(), BPTLeafCSR<3>::ReadTag{});
    ASSERT_EQ(head.src_entry_count(), 1u) << "the first CSR leaf holds more than the hub";
    const uint32_t next_page = head.next_leaf();
    ASSERT_NE(next_page, 0u) << "the hub's first CSR leaf links to nothing";
    ASSERT_LE((static_cast<std::size_t>(next_page) + 1) * Page::SIZE, bytes.size());

    uint8_t raw[16];
    std::memcpy(raw, bytes.data() + static_cast<std::size_t>(next_page) * Page::SIZE,
                sizeof(raw));
    ASSERT_TRUE(BPT::is_csr_continuation(raw))
        << "the page after the hub's first CSR leaf does not continue it";
    const BPT::BPTLeafCSRContinuationHeader cont =
        BPT::deserialize_csr_continuation_header(raw);
    EXPECT_EQ(cont.chain_head_page_id, 0u);
    ASSERT_GT(cont.chunk_count, 0u);
    ASSERT_EQ(static_cast<uint64_t>(head.get_value_count()) + cont.chunk_count,
              FixtureGraph::kHubFanout)
        << "first leaf " << head.get_value_count() << " hub records, continuation "
        << cont.chunk_count << ": the hub does not end on the first continuation";
}

using PairList = std::vector<std::pair<uint64_t, uint64_t>>;

PairList as_pairs(const std::vector<EmbeddingWriter::AdjEntry>& entries) {
    PairList out;
    out.reserve(entries.size());
    for (const auto& e : entries) {
        out.emplace_back(e.node_id, e.edge_id);
    }
    return out;
}

// The adjacency cache's construction, restated: full scan of each selected
// index, appended under record[0], forward index before reverse.
std::unordered_map<uint64_t, PairList> group_full_scan(
    GQL::ProjectionStorage& storage, EdgeOrientation orientation)
{
    std::unordered_map<uint64_t, PairList> grouped;
    auto scan = [&](BPlusTree<3>* index) {
        if (!index) return;
        Record<3> min_record = {0, 0, 0};
        Record<3> max_record = {UINT64_MAX, UINT64_MAX, UINT64_MAX};
        bool interruption_requested = false;
        auto it = index->get_range(&interruption_requested,
                                   min_record, max_record);
        const Record<3>* rec;
        while ((rec = it.next()) != nullptr) {
            grouped[std::get<0>(*rec)].emplace_back(std::get<1>(*rec),
                                                    std::get<2>(*rec));
        }
    };
    if (orientation == EdgeOrientation::NATURAL
        || orientation == EdgeOrientation::UNDIRECTED)
    {
        scan(storage.get_from_to_edge_index());
    }
    if (orientation == EdgeOrientation::REVERSE
        || orientation == EdgeOrientation::UNDIRECTED)
    {
        scan(storage.get_to_from_edge_index());
    }
    return grouped;
}

const char* orientation_name(EdgeOrientation o) {
    switch (o) {
        case EdgeOrientation::NATURAL:    return "NATURAL";
        case EdgeOrientation::REVERSE:    return "REVERSE";
        case EdgeOrientation::UNDIRECTED: return "UNDIRECTED";
    }
    return "?";
}

}  // namespace

// ---------------------------------------------------------------------------
// Test 1 — For every orientation and every node, the range lookup returns
// exactly the list the full scan groups under that node, in the same order.
// One buffer serves every call, as in Phase B, so a lookup that failed to
// clear it would show up as leftover entries. Runs on both graph storages;
// on CSR_HYBRID every lookup but the hub's starts past the hub's first leaf,
// and nodes 1 to 4 have forward records behind its continuation.
// ---------------------------------------------------------------------------
TEST(EmbeddingWriterAdjacency, RangeLookupMatchesFullScanGrouping) {
    (void)MdbFixture::instance();

    for (const StorageMode& mode : storage_modes()) {
        SCOPED_TRACE(mode.name);
        auto storage = build_fixture_storage("emb_writer_adj_full_scan", mode);
        expect_hub_crosses_leaves(*storage, mode);

        std::vector<EmbeddingWriter::AdjEntry> buf;

        for (auto orientation : {
                EdgeOrientation::NATURAL,
                EdgeOrientation::REVERSE,
                EdgeOrientation::UNDIRECTED,
            })
        {
            const auto expected = group_full_scan(*storage, orientation);

            // Every fixture node, plus an id that is not a node at all.
            std::vector<uint64_t> ids = FixtureGraph::nodes();
            ids.push_back(999999ULL);

            for (uint64_t nid : ids) {
                EmbeddingWriter::lookup_neighbors_by_range(
                    *storage, orientation, nid, buf);
                auto it = expected.find(nid);
                const PairList want = (it == expected.end()) ? PairList{} : it->second;
                EXPECT_EQ(as_pairs(buf), want)
                    << "storage=" << mode.name
                    << " orientation=" << orientation_name(orientation)
                    << " node " << nid;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Test 2 — The semantics the reference encodes, pinned directly: forward
// records before reverse ones, and no deduplication, so under UNDIRECTED a
// self-loop and a reciprocal pair appear once per direction. Runs on both
// graph storages.
// ---------------------------------------------------------------------------
TEST(EmbeddingWriterAdjacency, UndirectedKeepsBothDirectionsInOrder) {
    (void)MdbFixture::instance();

    for (const StorageMode& mode : storage_modes()) {
        SCOPED_TRACE(mode.name);
        auto storage = build_fixture_storage("emb_writer_adj_undirected", mode);

        std::vector<EmbeddingWriter::AdjEntry> buf;

        // Self-loop: (3,3,202) forward; (3,1,203) and (3,3,202) reverse.
        EmbeddingWriter::lookup_neighbors_by_range(
            *storage, EdgeOrientation::UNDIRECTED, 3, buf);
        EXPECT_EQ(as_pairs(buf), (PairList{{3, 202}, {1, 203}, {3, 202}}));

        // Reciprocal pair: 1->2 and 1->3 forward, then 2->1 reverse.
        EmbeddingWriter::lookup_neighbors_by_range(
            *storage, EdgeOrientation::UNDIRECTED, 1, buf);
        EXPECT_EQ(as_pairs(buf), (PairList{{2, 200}, {3, 203}, {2, 201}}));

        // Hub: every forward record across its leaves, then 4->0 reverse.
        EmbeddingWriter::lookup_neighbors_by_range(
            *storage, EdgeOrientation::UNDIRECTED, 0, buf);
        ASSERT_EQ(buf.size(), FixtureGraph::kHubFanout + 1);
        for (uint64_t i = 0; i < FixtureGraph::kHubFanout; ++i) {
            EXPECT_EQ(buf[i].node_id, FixtureGraph::kHubFirstNode + i) << "i=" << i;
            EXPECT_EQ(buf[i].edge_id, FixtureGraph::kHubFirstEdge + i) << "i=" << i;
        }
        EXPECT_EQ(buf.back().node_id, 4u);
        EXPECT_EQ(buf.back().edge_id, 204u);

        // NATURAL and REVERSE read only their own index.
        EmbeddingWriter::lookup_neighbors_by_range(
            *storage, EdgeOrientation::NATURAL, 0, buf);
        EXPECT_EQ(buf.size(), FixtureGraph::kHubFanout);
        EmbeddingWriter::lookup_neighbors_by_range(
            *storage, EdgeOrientation::REVERSE, 0, buf);
        EXPECT_EQ(as_pairs(buf), (PairList{{4, 204}}));

        // Isolated node: empty in every orientation.
        for (auto orientation : {
                EdgeOrientation::NATURAL,
                EdgeOrientation::REVERSE,
                EdgeOrientation::UNDIRECTED,
            })
        {
            EmbeddingWriter::lookup_neighbors_by_range(*storage, orientation, 5, buf);
            EXPECT_TRUE(buf.empty()) << "orientation=" << orientation_name(orientation);
        }
    }
}

// ---------------------------------------------------------------------------
// Test 3. CSR_HYBRID only. A from_to_edge range whose minimum is the hub's
// last record. The directory sends it to the hub's first leaf, every record
// of which sorts below that minimum, so the iterator emits nothing there and
// starts the continuation from the tuple it was seeded with. The
// continuation stores each destination and edge id as a delta from the one
// before it, the first from the first leaf's last tuple (0, 3030, 102030).
// The source cannot show a missing seed, since the hub is node 0 and a
// zeroed record carries 0 too; the destination can. Decoded from a zeroed
// record, every continuation destination comes out short by 3030, the
// first leaf's last destination, so the hub's last record reads
// (0, 1969, 1969) and no record reaches the minimum. Seeded, that record
// reads (0, 4999, 103999) and is the only one that does. The iterator
// checks only the maximum, so the records it emits below the minimum are
// filtered here, as the lookups filter by source.
// ---------------------------------------------------------------------------
TEST(EmbeddingWriterAdjacency, CsrRangeSkippingFirstLeafDecodesHubContinuation) {
    (void)MdbFixture::instance();

    const StorageMode* csr_mode = nullptr;
    for (const StorageMode& mode : storage_modes()) {
        if (mode.graph_storage == BPT::GraphStorage::CSR_HYBRID) {
            csr_mode = &mode;
        }
    }
    ASSERT_NE(csr_mode, nullptr);

    auto storage = build_fixture_storage("emb_writer_adj_csr_seed", *csr_mode);
    expect_hub_crosses_leaves(*storage, *csr_mode);
    ASSERT_NO_FATAL_FAILURE(expect_hub_ends_on_first_continuation(*storage));

    const uint64_t last_dst =
        FixtureGraph::kHubFirstNode + FixtureGraph::kHubFanout - 1;
    const uint64_t last_eid =
        FixtureGraph::kHubFirstEdge + FixtureGraph::kHubFanout - 1;
    const Record<3> min_record = {0, last_dst, 0};
    const Record<3> max_record = {0, UINT64_MAX, UINT64_MAX};

    BPlusTree<3>* index = storage->get_from_to_edge_index();
    ASSERT_NE(index, nullptr);
    bool interruption_requested = false;
    auto it = index->get_range(&interruption_requested, min_record, max_record);

    std::vector<Record<3>> in_range;
    std::size_t emitted = 0;
    uint64_t    last_emitted_dst = 0;
    const Record<3>* rec;
    while ((rec = it.next()) != nullptr) {
        ++emitted;
        last_emitted_dst = (*rec)[1];
        if (*rec >= min_record) {
            in_range.push_back(*rec);
        }
    }

    ASSERT_EQ(in_range.size(), 1u)
        << "the range emitted " << emitted << " records, the last with destination "
        << last_emitted_dst << "; the hub's last destination is " << last_dst;
    EXPECT_EQ(in_range[0][0], 0u);
    EXPECT_EQ(in_range[0][1], last_dst);
    EXPECT_EQ(in_range[0][2], last_eid);
}
