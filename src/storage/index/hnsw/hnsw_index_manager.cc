#include "hnsw_index_manager.h"

#include <algorithm>
#include <filesystem>
#include <mutex>

#include "misc/logger.h"
#include "system/file_manager.h"

using namespace HNSW;
namespace fs = std::filesystem;

void HNSWIndexManager::init()
{
    const auto hnsw_indexes_path = file_manager.get_file_path(HNSW_INDEX_DIR);
    if (!fs::is_directory(hnsw_indexes_path)) {
        // Hnsw indexes directory did not exist
        fs::create_directories(hnsw_indexes_path);
    }
}

HNSWIndexManager::~HNSWIndexManager()
{
    for (const auto& [name, index] : name2hnsw_index) {
        if (index->has_changes) {
            write_to_disk(name, index.get());
        }
    }
}

void HNSWIndexManager::load_hnsw_index(const std::string& name, const HNSWIndexMetadata& metadata)
{
    std::unique_lock<std::shared_mutex> lck(name2hnsw_index_mutex);

    try {
        const auto metric_func = metric_type2metric_func(metadata.metric_type);
        auto hnsw_index = HNSWIndex::load(name, metric_func);

        name2hnsw_index[name] = std::move(hnsw_index);
        name2metadata[name] = metadata;
        predicate2names[metadata.predicate].emplace_back(name);
    } catch (const std::exception& e) {
        logger.error() << "Failed to load HnswIndex \"" + name + "\": " + e.what();
    } catch (...) {
        logger.error() << "Failed to load HnswIndex \"" + name + "\": Unknown error";
    }
}

void HNSWIndexManager::write_to_disk(const std::string& name, HNSWIndex* index)
{
    const auto relative_index_path = fs::path(HNSWIndexManager::HNSW_INDEX_DIR) / name;
    const auto absolute_index_path = file_manager.get_file_path(relative_index_path);
    const auto absolute_data_file_path = fs::path(absolute_index_path) / HNSWIndex::DATA_FILENAME;

    std::fstream ofs(absolute_data_file_path, std::ios::out | std::ios::trunc | std::ios::binary);
    // write params
    ofs.write(reinterpret_cast<const char*>(&(index->params)), sizeof(HNSWIndex::HNSWIndexParams));
    if (!ofs.good()) {
        throw std::runtime_error("Could not write index file");
    }

    const uint64_t num_nodes = index->node_storage.size();
    ofs.write(reinterpret_cast<const char*>(&num_nodes), sizeof(uint64_t));
    if (!ofs.good()) {
        throw std::runtime_error("Could not write index file");
    }

    for (uint32_t node_id = 0; node_id < num_nodes; ++node_id) {
        // write node
        const HNSWNode& node = index->node_storage[node_id];
        ofs.write(reinterpret_cast<const char*>(&node), sizeof(HNSWNode));
        if (!ofs.good()) {
            throw std::runtime_error("Could not write index file");
        }

        // write neighbors
        const auto& node_neighbors_at_layers = index->node_neighbors_at_layer[node_id];
        const uint64_t num_layers = node_neighbors_at_layers.size();
        ofs.write(reinterpret_cast<const char*>(&num_layers), sizeof(uint64_t));
        if (!ofs.good()) {
            throw std::runtime_error("Could not write index file");
        }

        for (const auto& neighbors_at_layer_i : node_neighbors_at_layers) {
            // layer i size
            const uint64_t num_neighbors_at_layer_i = neighbors_at_layer_i.size();
            ofs.write(reinterpret_cast<const char*>(&num_neighbors_at_layer_i), sizeof(uint64_t));
            if (!ofs.good()) {
                throw std::runtime_error("Could not write index file");
            }

            // layer i data
            for (const auto& neighbor_entry : neighbors_at_layer_i) {
                ofs.write(reinterpret_cast<const char*>(&neighbor_entry), sizeof(neighbor_entry));
                if (!ofs.good()) {
                    throw std::runtime_error("Could not write index file");
                }
            }
        }
    }

    // write tombstones
    using block_type = boost::dynamic_bitset<>::block_type;
    std::vector<block_type> tombstone_blocks;
    boost::to_block_range(index->node_tombstones, std::back_inserter(tombstone_blocks));
    ofs.write(
        reinterpret_cast<const char*>(tombstone_blocks.data()),
        sizeof(block_type) * tombstone_blocks.size()
    );
    if (!ofs.good()) {
        throw std::runtime_error("Could not write index file");
    }

    // write raw embeddings flag and data (for GNN indexes)
    const bool uses_raw = index->uses_raw_embeddings();
    ofs.write(reinterpret_cast<const char*>(&uses_raw), sizeof(bool));
    if (!ofs.good()) {
        throw std::runtime_error("Could not write index file");
    }

    if (uses_raw) {
        const uint64_t raw_size = index->raw_embeddings_.size();
        ofs.write(reinterpret_cast<const char*>(&raw_size), sizeof(uint64_t));
        if (!ofs.good()) {
            throw std::runtime_error("Could not write index file");
        }

        if (raw_size > 0) {
            ofs.write(
                reinterpret_cast<const char*>(index->raw_embeddings_.data()),
                sizeof(float) * raw_size
            );
            if (!ofs.good()) {
                throw std::runtime_error("Could not write index file");
            }
        }

        // Write pre-computed norms for optimized search
        const uint64_t norms_size = index->raw_embedding_norms_.size();
        ofs.write(reinterpret_cast<const char*>(&norms_size), sizeof(uint64_t));
        if (!ofs.good()) {
            throw std::runtime_error("Could not write index file");
        }

        if (norms_size > 0) {
            ofs.write(
                reinterpret_cast<const char*>(index->raw_embedding_norms_.data()),
                sizeof(float) * norms_size
            );
            if (!ofs.good()) {
                throw std::runtime_error("Could not write index file");
            }
        }
    }
}

HNSWIndex* HNSWIndexManager::get_hnsw_index(const std::string& name)
{
    std::shared_lock lck(name2hnsw_index_mutex);
    auto it = name2hnsw_index.find(name);
    if (it == name2hnsw_index.end()) {
        return nullptr;
    }

    return it->second.get();
}

bool HNSWIndexManager::drop_hnsw_index(const std::string& name)
{
    std::unique_lock lck(name2hnsw_index_mutex);

    // Check if index exists
    auto it = name2hnsw_index.find(name);
    if (it == name2hnsw_index.end()) {
        return false;
    }

    // Get predicate from metadata for cleanup
    std::string predicate;
    auto meta_it = name2metadata.find(name);
    if (meta_it != name2metadata.end()) {
        predicate = meta_it->second.predicate;
        name2metadata.erase(meta_it);
    }

    // Remove from predicate2names
    if (!predicate.empty()) {
        auto pred_it = predicate2names.find(predicate);
        if (pred_it != predicate2names.end()) {
            auto& names = pred_it->second;
            names.erase(std::remove(names.begin(), names.end(), name), names.end());
            if (names.empty()) {
                predicate2names.erase(pred_it);
            }
        }
    }

    // Remove from memory
    name2hnsw_index.erase(it);

    // Remove from disk
    const auto relative_index_path = fs::path(HNSW_INDEX_DIR) / name;
    const auto absolute_index_path = file_manager.get_file_path(relative_index_path);
    try {
        if (fs::exists(absolute_index_path)) {
            fs::remove_all(absolute_index_path);
        }
    } catch (const std::exception& e) {
        logger.error() << "Failed to remove HNSW index directory: " << e.what();
    }

    has_changes_.store(true, std::memory_order_release);
    return true;
}

template <Catalog::ModelID model_id>
uint_fast32_t HNSWIndexManager::create_hnsw_index(
    const std::string& name,
    const std::string& predicate,
    uint64_t dimension,
    uint64_t max_edges,
    uint64_t num_candidates,
    MetricType metric_type
)
{
    uint_fast32_t result;
    auto hnsw_index = build_hnsw_index<model_id>(
        name,
        predicate,
        dimension,
        max_edges,
        num_candidates,
        metric_type,
        result
    );
    register_hnsw_index<model_id>(name, predicate, metric_type, std::move(hnsw_index));
    return result;
}

template<Catalog::ModelID model_id>
std::unique_ptr<HNSWIndex> HNSWIndexManager::build_hnsw_index(
    const std::string& name,
    const std::string& predicate,
    uint64_t dimension,
    uint64_t max_edges,
    uint64_t num_candidates,
    MetricType metric_type,
    uint_fast32_t& inserted_elements
)
{
    try {
        const auto metric_func = metric_type2metric_func(metric_type);
        auto hnsw_index = HNSWIndex::create(name, dimension, max_edges, num_candidates, metric_func);

        if constexpr (model_id == Catalog::ModelID::QUAD) {
            inserted_elements = hnsw_index->index_property(predicate);
        } else if constexpr (model_id == Catalog::ModelID::RDF) {
            inserted_elements = hnsw_index->index_predicate(predicate);
        } else {
            throw std::runtime_error(
                "Unhandled ModelID at HNSWIndexManager::create_hnsw_index: "
                + std::to_string(static_cast<int>(model_id))
            );
        }

        // write the index to disk
        write_to_disk(name, hnsw_index.get());
        hnsw_index->has_changes = false;
        return hnsw_index;
    } catch (const std::exception& e) {
        throw std::runtime_error("Failed to create HNSW index \"" + name + "\": " + e.what());
    } catch (...) {
        throw std::runtime_error("Failed to create HNSW index \"" + name + "\": Unknown error");
    }
}

template<Catalog::ModelID model_id>
void HNSWIndexManager::register_hnsw_index(
    const std::string& name,
    const std::string& predicate,
    MetricType metric_type,
    std::unique_ptr<HNSWIndex> index
)
{
    std::unique_lock lck(name2hnsw_index_mutex);
    name2hnsw_index[name] = std::move(index);
    name2metadata[name] = {
        metric_type,
        predicate,
        model_id == Catalog::ModelID::QUAD ? HNSWSource::PROPERTY : HNSWSource::PREDICATE,
        "" // these two builders always read the base graph
    };
    predicate2names[predicate].emplace_back(name);
    has_changes_.store(true, std::memory_order_release);
}

void HNSWIndexManager::remove_unregistered_hnsw_index_folder(const std::string& name)
{
    const fs::path name_path(name);
    if (name.empty() || name == "." || name == ".." || name_path.has_parent_path()) {
        logger.error() << "Did not remove the folder of the HNSW index \"" << name
                       << "\": its name is not a folder name";
        return;
    }
    const auto relative_index_path = fs::path(HNSW_INDEX_DIR) / name_path;
    const auto absolute_index_path = file_manager.get_file_path(relative_index_path);
    std::error_code ec;
    if (!fs::exists(absolute_index_path, ec)) {
        // Never made, as when the name is too long to be a folder name.
        return;
    }
    fs::remove_all(absolute_index_path, ec);
    if (ec) {
        logger.error() << "Failed to remove the folder of the HNSW index \"" << name
                       << "\": " << ec.message();
    }
}

template uint_fast32_t HNSWIndexManager::create_hnsw_index<
    Catalog::ModelID::QUAD>(const std::string&, const std::string&, uint64_t, uint64_t, uint64_t, MetricType);
template uint_fast32_t HNSWIndexManager::create_hnsw_index<
    Catalog::ModelID::RDF>(const std::string&, const std::string&, uint64_t, uint64_t, uint64_t, MetricType);
template std::unique_ptr<HNSWIndex> HNSWIndexManager::build_hnsw_index<Catalog::ModelID::RDF>(
    const std::string&,
    const std::string&,
    uint64_t,
    uint64_t,
    uint64_t,
    MetricType,
    uint_fast32_t&
);
template void HNSWIndexManager::register_hnsw_index<
    Catalog::ModelID::RDF>(const std::string&, const std::string&, MetricType, std::unique_ptr<HNSWIndex>);
// Note: GQL uses a different HNSW creation path (direct HNSWIndex::create +
// index_from_raw_embeddings + write_to_disk + load_hnsw_index) via
// gnn_hnsw_create_procedure.cc, so no GQL template instantiation is needed.
