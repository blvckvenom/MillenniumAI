// Unit tests for ProjectionCatalog v1.7: the parallel_edges tri-state byte.
//
//   1. Roundtrip_DefaultUnknown   default 0 survives save/load
//   2. Roundtrip_None             1 survives save/load
//   3. Roundtrip_Present          2 survives save/load
//   4. V16FileReadsAsUnknown      a file whose header says minor 6 and that ends
//                                 after graph_storage loads with parallel_edges 0
//   5. InvalidByte_Rejected       a value above 2 raises on load
//
// The v1.6 fixture is produced from the real save() output by patching the
// minor-version byte and dropping the trailing v1.7 byte, so the test does not
// hard-code the whole layout and cannot drift from the writer.
#include "graph_models/gql/projection/projection_catalog.h"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include <unistd.h>

#include <gtest/gtest.h>

#include "graph_models/gql/projection/index_set.h"
#include "storage/index/bplus_tree/bpt_leaf_format.h"

namespace fs = std::filesystem;

namespace {

std::string make_tempdir(const char* test_name) {
    const auto base = fs::temp_directory_path()
                    / ("mdb_catalog_v7_test_" + std::string(test_name)
                       + "_" + std::to_string(::getpid()));
    fs::remove_all(base);
    fs::create_directories(base);
    return base.string();
}

void populate_baseline(GQL::ProjectionCatalog& cat) {
    cat.projection_name = "test_proj";
    cat.creation_timestamp = 1700000000;
    cat.node_count = 100;
    cat.edge_count = 500;
    cat.directed_edge_count = 500;
    cat.undirected_edge_count = 0;
    cat.includes_node_labels = true;
    cat.includes_edge_labels = true;
    cat.includes_node_properties = false;
    cat.includes_edge_properties = false;
    cat.distinct_node_labels = 7;
    cat.distinct_edge_labels = 3;
    cat.original_query = "CALL graph_project(...)";
    cat.projection_millis = 42;
    cat.add_node_key("_count", 999);
    cat.index_set = GQL::IndexSet::GNN_MINIMAL;
    cat.leaf_formats.assign(5, static_cast<uint8_t>(BPT::LeafFormat::BITSET));
}

std::vector<uint8_t> read_all(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    return std::vector<uint8_t>(std::istreambuf_iterator<char>(in), {});
}
void write_all(const std::string& path, const std::vector<uint8_t>& bytes) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
}

void roundtrip(const char* name, uint8_t value) {
    const auto dir = make_tempdir(name);
    {
        GQL::ProjectionCatalog writer(dir);
        populate_baseline(writer);
        writer.parallel_edges = value;
        writer.save();
    }
    GQL::ProjectionCatalog reader(dir);
    EXPECT_EQ(reader.projection_name, "test_proj");
    EXPECT_EQ(reader.get_graph_storage(), 1u);
    EXPECT_EQ(reader.parallel_edges, value);
    EXPECT_EQ(reader.get_parallel_edges(), value);
    fs::remove_all(dir);
}

TEST(CatalogV7, Roundtrip_DefaultUnknown) {
    GQL::ProjectionCatalog fresh(make_tempdir("fresh"));
    EXPECT_EQ(fresh.parallel_edges, 0u);
    roundtrip("Roundtrip_DefaultUnknown", 0);
}
TEST(CatalogV7, Roundtrip_None)    { roundtrip("Roundtrip_None", 1); }
TEST(CatalogV7, Roundtrip_Present) { roundtrip("Roundtrip_Present", 2); }

TEST(CatalogV7, V16FileReadsAsUnknown) {
    const auto dir = make_tempdir("V16FileReadsAsUnknown");
    {
        GQL::ProjectionCatalog writer(dir);
        populate_baseline(writer);
        writer.parallel_edges = 2;   // would be present, but a v1.6 file cannot say so
        writer.save();
    }
    const std::string path = dir + "/catalog.dat";
    auto bytes = read_all(path);
    // Header: 6 magic bytes, 3 MDB version bytes, model id, MAJOR, MINOR.
    ASSERT_GT(bytes.size(), 12u);
    ASSERT_EQ(bytes[10], GQL::ProjectionCatalog::MAJOR_VERSION);
    ASSERT_EQ(bytes[11], GQL::ProjectionCatalog::MINOR_VERSION);
    bytes[11] = 6;          // a v1.6 writer
    bytes.pop_back();       // which never appended the v1.7 byte
    write_all(path, bytes);

    GQL::ProjectionCatalog reader(dir);
    EXPECT_EQ(reader.projection_name, "test_proj");
    EXPECT_EQ(reader.get_graph_storage(), 1u);   // the v1.6 byte is still read
    EXPECT_EQ(reader.parallel_edges, 0u);        // and the answer is unknown
    fs::remove_all(dir);
}

TEST(CatalogV7, InvalidByte_Rejected) {
    const auto dir = make_tempdir("InvalidByte_Rejected");
    {
        GQL::ProjectionCatalog writer(dir);
        populate_baseline(writer);
        writer.parallel_edges = 1;
        writer.save();
    }
    const std::string path = dir + "/catalog.dat";
    auto bytes = read_all(path);
    bytes.back() = 3;       // the last byte is the v1.7 field
    write_all(path, bytes);
    EXPECT_THROW({ GQL::ProjectionCatalog reader(dir); }, std::runtime_error);
    fs::remove_all(dir);
}

}  // namespace
