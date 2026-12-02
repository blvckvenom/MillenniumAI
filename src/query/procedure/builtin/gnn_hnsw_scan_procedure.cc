#include "gnn_hnsw_scan_procedure.h"

#include <cstdint>
#include <stdexcept>
#include <string>

#include "graph_models/object_id.h"
#include "query/query_context.h"
#include "storage/index/hnsw/hnsw_entry.h"
#include "storage/index/hnsw/hnsw_index.h"
#include "storage/index/hnsw/hnsw_query_iterator.h"

#include "gnn_hnsw_seed.h"

using namespace GQL;
using namespace GQL::Procedures;

namespace {

class HnswScanStream : public ProcedureRowStream {
public:
    HnswScanStream(HNSW::HNSWIndex* index_, std::unique_ptr<HNSW::HNSWQueryIterator> iter_) :
        index { index_ },
        iter { std::move(iter_) }
    { }

    bool next(ProcedureContext& ctx) override
    {
        if (!iter->next()) {
            return false;
        }
        const HNSW::Entry& entry = iter->get_current();

        // The identity the index stored, as gnn_hnsw_search reports it.
        const ObjectId node_oid = index->get_node(entry.node_id).object_oid;
        ++rank;

        ctx.yield("node", node_oid);
        ctx.yield("nodeId", ctx.create_int(static_cast<int64_t>(node_oid.get_value())));
        ctx.yield("distance", ctx.create_float(entry.distance));
        ctx.yield("rank", ctx.create_int(rank));
        ctx.yield_row();
        return true;
    }

private:
    HNSW::HNSWIndex* index;
    std::unique_ptr<HNSW::HNSWQueryIterator> iter;
    int64_t rank = 0;
};

} // namespace

std::unique_ptr<ProcedureRowStream> GnnHnswScanProcedure::open_stream(ProcedureContext& ctx)
{
    if (ctx.arguments.size() != 3) {
        throw std::runtime_error(
            "gnn_hnsw_scan() requires exactly 3 arguments, got "
            + std::to_string(ctx.arguments.size()) + ".\n\n"
            "Usage:\n"
            "  CALL gnn_hnsw_scan(indexName, seed, ef)\n"
            "  YIELD node, nodeId, distance, rank\n\n"
            "The seed is the id of an indexed node, or a literal list of numbers.\n"
            "Rows come nearest first for as long as the query asks; bound them with LIMIT.\n\n"
            "Example:\n"
            "  CALL gnn_hnsw_scan('cora_emb_idx', 42, 64) YIELD node, distance\n"
            "  MATCH (node)-[]-(m) RETURN DISTINCT node, distance LIMIT 10"
        );
    }

    const auto ef = ctx.get_int_argument(2);
    if (ef <= 0) {
        throw std::runtime_error("Invalid ef: must be positive, got " + std::to_string(ef));
    }

    auto [hnsw_index, query_tensor] = resolve_hnsw_seeded_query(ctx, 1);

    // An empty index yields an empty first batch and nothing set aside, so the
    // stream simply ends. The batch and the candidate pool are both ef: the first batch is the best
    // ef of an ef-wide search, and every later one resumes with the same width.
    auto iter = hnsw_index->query_iterator(
        &get_query_ctx().thread_info.interruption_requested,
        std::move(query_tensor),
        static_cast<uint64_t>(ef),
        static_cast<uint64_t>(ef)
    );
    iter->begin();

    return std::make_unique<HnswScanStream>(hnsw_index, std::move(iter));
}

void GnnHnswScanProcedure::execute(ProcedureContext& ctx)
{
    auto stream = open_stream(ctx);
    while (stream->next(ctx)) { }
}
