#include "gnn_hnsw_search_procedure.h"

#include <cstdint>
#include <stdexcept>
#include <string>

#include "graph_models/object_id.h"
#include "storage/index/hnsw/hnsw_heap.h"
#include "storage/index/hnsw/hnsw_index.h"

#include "gnn_hnsw_seed.h"

using namespace GQL;
using namespace GQL::Procedures;

void GnnHnswSearchProcedure::execute(ProcedureContext& ctx)
{
    if (ctx.arguments.size() != 4) {
        throw std::runtime_error(
            "gnn_hnsw_search() requires exactly 4 arguments, got "
            + std::to_string(ctx.arguments.size()) + ".\n\n"
            "Usage:\n"
            "  CALL gnn_hnsw_search(indexName, seed, k, ef)\n"
            "  YIELD node, nodeId, distance\n\n"
            "The seed is the id of an indexed node, or a literal list of numbers.\n\n"
            "Example:\n"
            "  CALL gnn_hnsw_search('cora_emb_idx', 42, 10, 64)"
        );
    }

    const auto k = ctx.get_int_argument(2);
    const auto ef = ctx.get_int_argument(3);

    if (k <= 0) {
        throw std::runtime_error("Invalid k: must be positive, got " + std::to_string(k));
    }
    if (ef < k) {
        throw std::runtime_error(
            "Invalid ef: must be at least k. Got ef=" + std::to_string(ef)
            + ", k=" + std::to_string(k)
        );
    }

    auto [hnsw_index, query_tensor] = resolve_hnsw_seeded_query(ctx, 1);

    // --- search --------------------------------------------------------------
    HNSW::HNSWHeap results = hnsw_index->query(
        query_tensor,
        static_cast<uint64_t>(k),
        static_cast<uint64_t>(ef),
        nullptr,
        nullptr
    );

    while (!results.empty()) {
        const auto entry = results.get_min();
        results.pop_min();

        // Read the identity the index stored rather than rebuilding it from the
        // row position, which is what makes this correct for any row ordering.
        const ObjectId node_oid = hnsw_index->get_node(entry.node_id).object_oid;

        ctx.yield("node", node_oid);
        ctx.yield("nodeId", ctx.create_int(static_cast<int64_t>(node_oid.get_value())));
        ctx.yield("distance", ctx.create_float(entry.distance));
        ctx.yield_row();
    }
}
