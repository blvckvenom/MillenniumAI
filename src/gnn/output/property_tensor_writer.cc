#include "system/tensor_manager.h"

#include "gnn/output/property_tensor_writer.h"

#include <sstream>
#include <stdexcept>
#include <vector>

#include "graph_models/gql/projection/projection_catalog.h"
#include "graph_models/gql/projection/projection_storage.h"
#include "storage/index/bplus_tree/bplus_tree.h"

namespace mdb::gnn {

uint64_t PropertyTensorWriter::next_available_key_id(
    const std::unordered_map<std::string, uint64_t>& node_keys,
    const std::unordered_map<std::string, uint64_t>& edge_keys)
{
    uint64_t next_id = KEY_SYNTHETIC_BASE;
    for (const auto& [name, id] : node_keys) {
        if (id >= next_id) {
            next_id = id + 1;
        }
    }
    for (const auto& [name, id] : edge_keys) {
        if (id >= next_id) {
            next_id = id + 1;
        }
    }
    return next_id;
}

uint64_t PropertyTensorWriter::resolve_property_key_id(GQL::ProjectionStorage& storage,
                                                       const std::string&      property_name)
{
    // ProjectionStorage::open() restores statistics from the on-disk catalog
    // but not the property key maps, so a storage opened from disk starts
    // with empty key maps even when earlier sessions registered keys.
    // Re-sync them before allocating: otherwise an existing property would
    // be re-allocated under a colliding id, and the save_catalog() at flush
    // time would drop every previously persisted key from the catalog.
    // register_node_key / register_edge_key keep the first binding for a
    // name, so in-memory registrations from this session always win.
    const std::filesystem::path catalog_file =
        std::filesystem::path(storage.get_projection_dir()) / "catalog.dat";
    if (std::filesystem::exists(catalog_file)) {
        GQL::ProjectionCatalog catalog(storage.get_projection_dir());
        catalog.load();
        for (const auto& [name, id] : catalog.node_keys2id) {
            storage.register_node_key(name, id);
        }
        for (const auto& [name, id] : catalog.edge_keys2id) {
            storage.register_edge_key(name, id);
        }
    }

    // Reuse the existing binding when the property was already registered.
    auto existing = storage.get_node_key_id(property_name);
    if (existing) {
        return *existing;
    }

    // Allocate a fresh id strictly above every id in use, refusing to bind
    // an id that already belongs to a different property (two names on one
    // key id would make their values indistinguishable at query time).
    const uint64_t key_id_raw = next_available_key_id(storage.get_node_keys(),
                                                      storage.get_edge_keys());

    for (const auto& [name, id] : storage.get_node_keys()) {
        if (id == key_id_raw) {
            throw std::runtime_error(
                "PropertyTensorWriter: key id " + std::to_string(key_id_raw)
                + " for property '" + property_name
                + "' is already bound to property '" + name + "'");
        }
    }

    storage.register_node_key(property_name, key_id_raw);

    // register_node_key silently ignores a name that is already present, so
    // verify the binding actually took the id we allocated.
    auto bound = storage.get_node_key_id(property_name);
    if (!bound || *bound != key_id_raw) {
        throw std::runtime_error(
            "PropertyTensorWriter: failed to register property key '"
            + property_name + "' under id " + std::to_string(key_id_raw));
    }

    return key_id_raw;
}

PropertyTensorWriter::PropertyTensorWriter(GQL::ProjectionStorage& storage,
                                           std::string             property_name)
    : storage_(storage)
    , property_name_(std::move(property_name))
{ }

void PropertyTensorWriter::begin() {
    if (begun_) {
        return;
    }

    // Step 1: resolve (or allocate and register) the property key.
    const uint64_t key_id_raw = resolve_property_key_id(storage_, property_name_);
    key_oid_ = ObjectId(key_id_raw | ObjectId::MASK_NODE_KEY);

    // Step 2: the property B+Trees. A projection built without
    // include_node_properties has none; create them empty.
    storage_.ensure_node_property_indexes();
    nkv_ = storage_.get_node_key_value_index();
    kvn_ = storage_.get_key_value_node_index();

    // Persist the catalog, carrying the key registered above, before any
    // record is inserted. flush() is idempotent: it only rebuilds indexes
    // when streaming buffers hold pending records, and they hold none.
    storage_.flush();
    begun_ = true;
}

void PropertyTensorWriter::write(ObjectId node_oid, const char* bytes, size_t num_bytes) {
    if (!begun_) {
        throw std::logic_error("PropertyTensorWriter: write() before begin()");
    }

    // The tensor store deduplicates identical bytes.
    const uint64_t tensor_id = tensor_manager.get_or_create_id(bytes, num_bytes);
    const ObjectId tensor_oid(ObjectId::MASK_TENSOR_FLOAT_EXTERN | tensor_id);

    // Delete any existing records for this (node, key) BEFORE inserting.
    // get_node_property() returns the first record in the (node, key) range,
    // so a leftover record from a previous write (smaller tensor id sorts
    // first) would shadow the new value. Property indexes are v1-mutable, so
    // delete_record is supported. Stale values are collected first so the
    // range iterator is destroyed before the tree is mutated.
    std::vector<uint64_t> stale_value_ids;
    {
        Record<3> min_record = { node_oid.id, key_oid_.id, 0 };
        Record<3> max_record = { node_oid.id, key_oid_.id, UINT64_MAX };

        bool interruption_requested = false;
        auto iter = nkv_->get_range(&interruption_requested, min_record, max_record);
        const Record<3>* rec;
        while ((rec = iter.next()) != nullptr) {
            stale_value_ids.push_back((*rec)[2]);
        }
    }
    // A record carrying exactly the value we are about to write is not
    // stale, it is already the target state. Remember that so the inserts
    // below can tell "already present" (legitimate on a re-run) apart from
    // "refused", which is a defect.
    bool already_present = false;
    for (uint64_t stale_value_id : stale_value_ids) {
        if (stale_value_id == tensor_oid.id) {
            already_present = true;
            continue;  // identical record; the insert below is a no-op
        }
        Record<3> stale_nkv = { node_oid.id, key_oid_.id, stale_value_id };
        nkv_->delete_record(stale_nkv);

        Record<3> stale_kvn = { key_oid_.id, stale_value_id, node_oid.id };
        kvn_->delete_record(stale_kvn);
    }

    // Insert into both property indexes back-to-back, so a failure leaves at
    // most the FINAL (node, key) pair ragged (nkv inserted, kvn not). The
    // delete-before-insert pass above repairs such a pair on re-run.
    // Primary: (node_id, key_id, value_id), for node property lookups.
    Record<3> nkv_record;
    nkv_record[0] = node_oid.id;
    nkv_record[1] = key_oid_.id;
    nkv_record[2] = tensor_oid.id;
    const bool nkv_inserted = nkv_->insert(nkv_record);

    // Auxiliary: (key_id, value_id, node_id), for property -> node lookups.
    Record<3> kvn_record;
    kvn_record[0] = key_oid_.id;
    kvn_record[1] = tensor_oid.id;
    kvn_record[2] = node_oid.id;
    const bool kvn_inserted = kvn_->insert(kvn_record);

    // BPlusTree::insert returns false only when the identical record was
    // already in the tree. After the pass above that can be true only for
    // the record we deliberately kept, so any other refusal is a write that
    // did NOT happen: surface it instead of counting it. The count is what
    // is reported as nodesWritten, and it must never exceed what is on disk.
    if ((!nkv_inserted || !kvn_inserted) && !already_present) {
        throw std::runtime_error(
            "property record refused by the index for node "
            + std::to_string(node_oid.id)
            + " (node_key_value inserted=" + (nkv_inserted ? "true" : "false")
            + ", key_value_node inserted=" + (kvn_inserted ? "true" : "false") + ")");
    }

    ++written_;
}

void PropertyTensorWriter::flush() {
    storage_.flush();
}

uint64_t PropertyTensorWriter::finish() {
    if (!begun_) {
        throw std::logic_error("PropertyTensorWriter: finish() before begin()");
    }

    // Persist the catalog with the key mapping. flush() only rebuilds
    // indexes when streaming buffers hold pending records, and direct
    // inserts leave none.
    storage_.flush();

    // Every record went in through BPlusTree::insert one at a time, so both
    // trees took the directory-split path, and key_value_node takes it with
    // keys in ASCENDING order (its leading columns are the property key and
    // the tensor id, and tensor ids are monotonically growing blob offsets),
    // which makes "the child that splits is the rightmost child" the normal
    // case rather than a rare one. check() verifies the separators of every
    // directory entry; a separator that violates them leaves records present
    // but unreachable by descent, so refuse to report a count we cannot
    // stand behind.
    std::ostringstream nkv_report;
    std::ostringstream kvn_report;
    const bool nkv_sane = nkv_->check(nkv_report);
    const bool kvn_sane = kvn_->check(kvn_report);

    if (!nkv_sane || !kvn_sane) {
        throw std::runtime_error(
            "PropertyTensorWriter: property index corrupted after writing "
            + std::to_string(written_) + " values of '" + property_name_
            + "'. Records are on disk but not all of them are reachable by lookup, so "
              "the write must not be reported as complete; the projection's property "
              "indexes need to be rebuilt. node_key_value: "
            + (nkv_sane ? std::string("ok") : nkv_report.str())
            + " key_value_node: "
            + (kvn_sane ? std::string("ok") : kvn_report.str()));
    }

    return written_;
}

} // namespace mdb::gnn
