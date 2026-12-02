#pragma once

#include <memory>
#include <string>
#include <vector>

#include "query/procedure/procedure.h"
#include "query/procedure/procedure_context.h"

namespace GQL {
namespace Procedures {

/**
 * @brief Streams the nodes of an HNSW index in order of increasing distance to a
 * seed, one at a time, for as long as the query keeps asking.
 *
 * Where gnn_hnsw_search returns a fixed top-k, this procedure has no k: it
 * resumes the index search in batches of ef candidates each time the rows it
 * already produced run out. Followed by a pattern and a LIMIT, the query visits
 * neighbours nearest first and stops as soon as LIMIT of them satisfy the
 * pattern, so a selective pattern still returns its k answers and a loose one
 * reads only a few batches. This is the iterate-and-filter evaluation of hybrid
 * vector and graph queries; with ORDER BY or an aggregate above it the whole
 * index is streamed, since those read every row first.
 *
 * Within a batch rows come out by increasing distance. Each batch is the best
 * ef nodes the search reaches from the candidates the previous batches set
 * aside, so the order across batches is approximate, as the search itself is.
 *
 * ## Syntax
 *
 * @code{.gql}
 *   CALL gnn_hnsw_scan(indexName, seed, ef)
 *   YIELD node, nodeId, distance, rank
 * @endcode
 *
 * ## Example
 *
 * @code{.gql}
 *   USE cora
 *   CALL gnn_hnsw_scan('cora_emb_idx', 163, 64) YIELD node, distance
 *   MATCH (node)-[:CITES]-(m) WHERE m.label = 3
 *   RETURN DISTINCT node, distance LIMIT 10;
 * @endcode
 *
 * @see gnn_hnsw_search() for a fixed top-k, gnn_hnsw_create_property() to build the index
 */
class GnnHnswScanProcedure : public Procedure {
public:
    std::string name() const override {
        return "gnn_hnsw_scan";
    }

    std::string qualified_name() const override {
        return "gnn_hnsw_scan";
    }

    std::string description() const override {
        return "Streams the nodes of an HNSW index declared over a node property, nearest "
               "first, until the query stops asking.";
    }

    std::vector<Parameter> parameters() const override {
        return {
            Parameter("indexName", ParamType::STRING, true,
                "Name of the HNSW index"),
            Parameter("seed", ParamType::ANY, true,
                "Node id of an indexed node, or a literal list of numbers"),
            Parameter("ef", ParamType::INT, true,
                "Candidates explored per batch, higher means better recall")
        };
    }

    std::vector<YieldField> yield_fields() const override {
        return {
            YieldField{"node", YieldType::NODE, "The neighbouring node"},
            YieldField{"nodeId", YieldType::INT, "Its numeric id"},
            YieldField{"distance", YieldType::FLOAT, "Distance under the index metric"},
            YieldField{"rank", YieldType::INT, "Position in the stream, starting at 1"}
        };
    }

    std::unique_ptr<ProcedureRowStream> open_stream(ProcedureContext& ctx) override;

    // Runs the stream to its end. Only reached by a caller that does not pull
    // streams, since CallProcedure prefers open_stream().
    void execute(ProcedureContext& ctx) override;
};

} // namespace Procedures
} // namespace GQL
