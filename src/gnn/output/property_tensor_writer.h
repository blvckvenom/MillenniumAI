#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>

#include "graph_models/object_id.h"

namespace GQL {
class ProjectionStorage;
}

template <std::size_t N> class BPlusTree;

namespace mdb::gnn {

/**
 * @brief Writes float tensors as the values of one node property of a
 *        projection, one node at a time.
 *
 * Each value goes to the tensor store and is bound to its node by one record
 * in each property index of the projection, (node, key, tensor) in
 * node_key_value and (key, tensor, node) in key_value_node, so a query reads
 * the property like any other node property and gnn_hnsw_create_property can
 * index it. A node's earlier values under the key are removed before the new
 * record goes in, so a rewrite leaves one record per node.
 *
 * Nothing is kept per node: a caller streams as many nodes as it likes with
 * a constant footprint. When the nodes arrive in ascending ObjectId order
 * both indexes only ever grow at their right edge, because tensor ids are
 * the growing offsets of the tensor store, which makes each insert an
 * append.
 *
 * The tensor store itself is append-only and deduplicates identical bytes:
 * a rewrite that produces the same vectors stores nothing new, one that
 * produces different vectors leaves the previous copies as dead space.
 *
 * Usage: begin(), write() per node, finish(). On an exception from write(),
 * flush() persists what went in so the on-disk indexes match the catalog
 * before the error is reported.
 */
class PropertyTensorWriter {
public:
    /// First synthetic key id usable for a property registered here. Matches
    /// the base NativeProjectionBuilder uses for synthetic keys
    /// (RENAME_KEY_SYNTHETIC_START = 2000), so dynamically allocated ids never
    /// dip below the build-time synthetic range.
    static constexpr uint64_t KEY_SYNTHETIC_BASE = 2000;

    /**
     * @brief Compute the next free synthetic key id for a new node property.
     *
     * Returns max(KEY_SYNTHETIC_BASE, highest id in use + 1). Both key
     * namespaces are scanned because NativeProjectionBuilder allocates node
     * and edge synthetic ids from a single shared counter.
     */
    static uint64_t next_available_key_id(
        const std::unordered_map<std::string, uint64_t>& node_keys,
        const std::unordered_map<std::string, uint64_t>& edge_keys);

    /**
     * @brief Resolve (or allocate and register) the key id for a node property.
     *
     * Re-syncs the key mappings from the on-disk projection catalog first:
     * ProjectionStorage::open() restores statistics but not the key maps, so
     * without the re-sync a property persisted by an earlier session would
     * be re-allocated under a colliding id and the next save_catalog() would
     * drop every previously registered key. An already-registered name
     * returns its existing id; otherwise a fresh id strictly above every id
     * in use is registered and returned.
     *
     * @throws std::runtime_error if the chosen id is already bound to a
     *         different property name, or the registration does not stick.
     */
    static uint64_t resolve_property_key_id(GQL::ProjectionStorage& storage,
                                            const std::string&      property_name);

    /// @p storage must outlive the writer.
    PropertyTensorWriter(GQL::ProjectionStorage& storage, std::string property_name);

    PropertyTensorWriter(const PropertyTensorWriter&) = delete;
    PropertyTensorWriter& operator=(const PropertyTensorWriter&) = delete;

    /**
     * @brief Resolve the key, create the property indexes when the
     *        projection has none, and persist the catalog.
     *
     * The catalog goes to disk before the first record: pages dirtied by a
     * partially completed write can reach disk through the buffer pool, and
     * records under a key id that never made it into catalog.dat would be
     * unresolvable.
     */
    void begin();

    /**
     * @brief Store @p num_bytes bytes of float32 as a tensor and bind it to
     *        @p node under the property, replacing any earlier value.
     *
     * @throws std::runtime_error when an index refuses a record that was not
     *         already present: the write did not happen and must not be
     *         counted.
     */
    void write(ObjectId node, const char* bytes, size_t num_bytes);

    /// write() for @p dim floats.
    void write(ObjectId node, const float* values, size_t dim) {
        write(node, reinterpret_cast<const char*>(values), dim * sizeof(float));
    }

    /// Persist the catalog and the records written so far, without checking
    /// the indexes. For the failure path: the records inserted before an
    /// error reach disk, and a re-run replaces them.
    void flush();

    /**
     * @brief Persist the catalog and verify both property indexes.
     *
     * check() verifies, for every directory entry of both trees,
     * greatest_left_record < separator <= smallest_right_record. A separator
     * that violates it leaves records physically present but unreachable by
     * descent, so a lookup would answer NULL or another node's tensor.
     * Because that invariant is what makes a record findable, check()
     * passing is what licenses the count below to be reported as written.
     *
     * @return The number of nodes written since begin().
     * @throws std::runtime_error when an index is inconsistent: the records
     *         are on disk but the write must not be reported as complete.
     */
    uint64_t finish();

    uint64_t written() const { return written_; }

    const std::string& property_name() const { return property_name_; }

private:
    GQL::ProjectionStorage& storage_;
    std::string             property_name_;
    ObjectId                key_oid_;
    BPlusTree<3>*           nkv_ = nullptr;   ///< (node, key, value)
    BPlusTree<3>*           kvn_ = nullptr;   ///< (key, value, node)
    bool                    begun_ = false;
    uint64_t                written_ = 0;
};

} // namespace mdb::gnn
