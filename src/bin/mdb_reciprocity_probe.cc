// Reports, for a base graph directory or a projection directory, how many
// relationships an UNDIRECTED projection with deduplicateUndirected: true
// would keep, computed from the graph's own sorted edge indexes.
//
// The leaf encoding is never guessed. Both a base graph and a projection
// keep a catalog.dat whose tenth byte is the model id: 2 for a GQL graph
// (GQLCatalog::MODEL_ID) and 255 for a projection (ProjectionCatalog::MODEL_ID).
// A projection's per-index leaf_format byte names its encoding, the same byte
// the B+Tree reader consults; a base graph's leaves are always BITSET, because
// the importer writes them with the v1 bulk writer. A projection built with
// graphStorage: 'CSR_HYBRID' is rejected up front: its edge leaves are a CSR
// layout, not a record stream.
//
// Usage:  mdb_reciprocity_probe <dir-containing-from_to_edge.leaf-and-to_from_edge.leaf>
// Output: one "key value" pair per line.
// Exit:   0 on success, 1 on usage or read error.

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>

#include "graph_models/gql/gql_catalog.h"
#include "graph_models/gql/projection/projection_catalog.h"
#include "graph_models/gql/projection/reciprocity_count.h"
#include "storage/index/bplus_tree/bpt_leaf_format.h"
#include "storage/index/bplus_tree/leaf_record_cursor.h"

namespace {

struct Encoding {
    BPT::LeafEncoding value;
    std::string       source;
};

// The catalog header is 6 magic bytes, 3 version bytes, then the model id
// (storage/catalog/catalog.h). Reading it directly avoids constructing the
// wrong catalog class for the directory.
uint8_t catalog_model_id(const std::string& dir) {
    const std::string path = dir + "/catalog.dat";
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("no readable catalog.dat in " + dir);
    unsigned char head[10];
    if (!in.read(reinterpret_cast<char*>(head), sizeof(head))) {
        throw std::runtime_error(path + " is shorter than a catalog header");
    }
    for (std::size_t i = 0; i < 6; ++i) {
        if (head[i] != GQL::ProjectionCatalog::magic_number[i]) {
            throw std::runtime_error(path + " does not carry the MillenniumDB catalog magic");
        }
    }
    return head[9];
}

// Mirrors projection_storage.cc, which reads leaf_formats[0] as the
// projection-wide format because the current surface builds every index
// with the same one.
Encoding resolve_encoding(const std::string& dir) {
    const uint8_t model = catalog_model_id(dir);
    if (model == GQLCatalog::MODEL_ID) {
        return {BPT::LeafEncoding::BITSET, "base GQL graph (catalog model 2; the importer writes BITSET leaves)"};
    }
    if (model != GQL::ProjectionCatalog::MODEL_ID) {
        throw std::runtime_error(dir + "/catalog.dat has model id " + std::to_string(model)
                                 + ", neither a GQL graph (2) nor a projection (255)");
    }
    GQL::ProjectionCatalog cat(dir);
    if (cat.get_graph_storage() == static_cast<uint8_t>(BPT::GraphStorage::CSR_HYBRID)) {
        throw std::runtime_error(
            "projection uses graphStorage CSR_HYBRID; its edge leaves are not a record stream."
            " Rebuild with graphStorage: 'BTREE' to probe it");
    }
    const auto& formats = cat.get_leaf_formats();
    const uint8_t fmt = formats.empty()
        ? static_cast<uint8_t>(BPT::LeafFormat::BITSET) : formats[0];
    if (fmt == static_cast<uint8_t>(BPT::LeafFormat::DELTA_VARINT)) {
        return {BPT::LeafEncoding::DELTA_VARINT, "projection catalog leaf_formats[0] = DELTA_VARINT"};
    }
    return {BPT::LeafEncoding::BITSET, "projection catalog leaf_formats[0] = BITSET"};
}

}  // namespace

int main(int argc, char* argv[]) {
    if (argc != 2) {
        std::cerr << "Usage: " << argv[0] << " <dir>\n"
                  << "  <dir> must contain from_to_edge.leaf and to_from_edge.leaf\n";
        return 1;
    }
    const std::string dir = argv[1];
    try {
        const Encoding enc = resolve_encoding(dir);
        BPT::LeafRecordCursor<3> from_to(dir + "/from_to_edge.leaf", enc.value);
        BPT::LeafRecordCursor<3> to_from(dir + "/to_from_edge.leaf", enc.value);
        const auto c = GQL::Projection::count_reciprocity(from_to, to_from);
        const uint64_t after = c.records - c.reciprocal_pairs - c.adjacent_duplicates;
        std::cout << "encoding " << BPT::leaf_encoding_name(enc.value) << '\n'
                  << "encoding_source " << enc.source << '\n'
                  << "records " << c.records << '\n'
                  << "self_loops " << c.self_loops << '\n'
                  << "adjacent_duplicates " << c.adjacent_duplicates << '\n'
                  << "reciprocal_pairs " << c.reciprocal_pairs << '\n'
                  << "expected_after_undirected_dedup " << after << '\n';
    } catch (const std::exception& e) {
        std::cerr << "mdb_reciprocity_probe: " << e.what() << '\n';
        return 1;
    }
    return 0;
}
