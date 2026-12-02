#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <boost/unordered/unordered_map.hpp>

#include "graph_models/rdf_model/rdf_catalog.h"
#include "query/parser/op/sparql/update/op_create_hnsw_index.h"
#include "query/parser/op/sparql/update/op_create_text_index.h"
#include "query/parser/op/sparql/update/op_delete_data.h"
#include "query/parser/op/sparql/update/op_insert_data.h"
#include "query/update/hnsw_index_update_stats.h"
#include "query/update/text_index_update_stats.h"

namespace SPARQL {

// Runs the operations of a SPARQL update inside an editable version scope.
// The triples, strings and tensors it writes are in versioned pages and
// files, which the scope commits or rolls back. The catalog's counts and
// tags and the HNSW indexes live in memory beside them and are saved apart,
// so the executor keeps what the update does to them aside and applies it
// in commit(), the way the MQL update executor applies its counts at its
// end. An executor destroyed without commit() leaves them as they were.
class UpdateExecutor : public OpVisitor {
public:
    ~UpdateExecutor();

    // Builds the HNSW and text indexes the update asked for, over the data
    // as the whole update left it, and writes the HNSW ones to their
    // folders without registering them. Call it once, after the last
    // operation and before the version scope is marked committed: it may
    // throw, and the update is then rolled back with none of these indexes
    // left.
    void prepare_commit();

    // Applies the update's changes to the catalog and to the HNSW indexes
    // that existed before it, and registers the HNSW indexes it built. Call
    // it once the version scope is marked committed and before the scope
    // ends, which makes the update visible. It does not throw: an error is
    // logged, as the update is committed.
    void commit();

    struct GraphUpdateData {
        uint_fast32_t triples_inserted { 0 };
        uint_fast32_t triples_deleted { 0 };

        bool empty() const
        {
            return triples_inserted == 0 && triples_deleted == 0;
        }

        friend std::ostream& operator<<(std::ostream& os, const GraphUpdateData& data)
        {
            os << "{\"triples_inserted\": " << data.triples_inserted;
            os << ", \"triples_deleted\": " << data.triples_deleted << "}";
            return os;
        }
    };

    void visit(OpDeleteData&) override;
    void visit(OpInsertData&) override;
    void visit(OpCreateTextIndex&) override;
    void visit(OpCreateHNSWIndex&) override;

    void visit(OpUpdate&) override { }

    // Not updates
    void visit(OpAsk&) override { }
    void visit(OpBasicGraphPattern&) override { }
    void visit(OpBind&) override { }
    void visit(OpConstruct&) override { }
    void visit(OpDescribe&) override { }
    void visit(OpEmpty&) override { }
    void visit(OpFrom&) override { }
    void visit(OpFilter&) override { }
    void visit(OpGraph&) override { }
    void visit(OpGroupBy&) override { }
    void visit(OpHaving&) override { }
    void visit(OpJoin&) override { }
    void visit(OpMinus&) override { }
    void visit(OpNotExists&) override { }
    void visit(OpOptional&) override { }
    void visit(OpOrderBy&) override { }
    void visit(OpPath&) override { }
    void visit(OpProcedure&) override { }
    void visit(OpSelect&) override { }
    void visit(OpSequence&) override { }
    void visit(OpSemiJoin&) override { }
    void visit(OpService&) override { }
    void visit(OpShow&) override { }
    void visit(OpTriple&) override { }
    void visit(OpUnion&) override { }
    void visit(OpUnitTable&) override { }
    void visit(OpValues&) override { }

    void print_stats(std::ostream& os);

private:
    // An entry the update adds to or removes from an HNSW index that existed
    // before it, in the order the update made them.
    struct HnswEntryChange {
        std::string index_name;
        ObjectId ref;
        ObjectId tensor;
        bool insert;
    };

    // The parameters of an HNSW index the update creates.
    struct HnswIndexCreation {
        std::string name;
        std::string predicate;
        uint64_t dimension;
        uint64_t max_edges;
        uint64_t num_candidates;
        HNSW::MetricType metric_type;
    };

    // The parameters of the text index the update creates.
    struct TextIndexCreation {
        std::string name;
        std::string predicate;
        TextSearch::NORMALIZE_TYPE normalize_type;
        TextSearch::TOKENIZE_TYPE tokenize_type;
    };

    RdfCatalog::CountChanges count_changes;

    std::vector<HnswEntryChange> hnsw_entry_changes;

    std::vector<HnswIndexCreation> hnsw_index_creations;

    std::optional<TextIndexCreation> text_index_creation;

    // An HNSW index prepare_commit() built and wrote to its folder, which
    // commit() registers. Until then no query can find it, so an update
    // that does not commit frees it and removes its folder.
    struct BuiltHnswIndex {
        std::string name;
        std::string predicate;
        HNSW::MetricType metric_type;
        std::unique_ptr<HNSW::HNSWIndex> index;
    };

    std::vector<BuiltHnswIndex> built_hnsw_indexes;

    bool committed = false;

    std::map<ObjectId, ObjectId> created_ids;

    GraphUpdateData graph_update_data;

    boost::unordered_map<std::string, TextIndexUpdateStats> name2text_search_index_update_data;
    boost::unordered_map<std::string, HNSWIndexUpdateStats> name2hnsw_index_update_data;

    // returns true if oid was transformed
    bool transform_if_tmp(ObjectId& oid);

    // helpers for string with lang and string with datatype, given the
    // catalog's tags of that kind and the ones this update added.
    // return true if oid was transformed
    bool try_transform_inline(
        ObjectId& oid,
        const std::vector<std::string>& tags,
        std::vector<std::string>& new_tags,
        char split
    );

    bool try_transform_tmp(
        ObjectId& oid,
        const std::vector<std::string>& tags,
        std::vector<std::string>& new_tags,
        char split
    );

    bool try_transform_extern(
        ObjectId& oid,
        const std::vector<std::string>& tags,
        std::vector<std::string>& new_tags,
        char split
    );

    void insert_text_search_index_update_data(TextIndexUpdateStats&& text_search_index_update_data);

    void insert_hnsw_index_update_data(HNSWIndexUpdateStats&& hnsw_index_update_data);
};
} // namespace SPARQL
