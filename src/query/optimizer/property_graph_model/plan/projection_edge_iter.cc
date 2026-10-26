#include "projection_edge_iter.h"

#include <array>
#include <vector>

#include "graph_models/gql/gql_model.h"
#include "graph_models/gql/projection/projection_query_context.h"
#include "query/executor/binding_iter/edge_direction_left.h"
#include "query/executor/binding_iter/edge_direction_right.h"
#include "query/executor/binding_iter/edge_direction_undirected.h"
#include "query/executor/binding_iter/empty_binding_iter.h"
#include "query/executor/binding_iter/index_scan.h"
#include "query/executor/binding_iter/scan_ranges/scan_range.h"
#include "query/executor/binding_iter/union.h"
#include "query/query_context.h"

namespace {

enum class Traversal { RIGHT, LEFT, UNDIRECTED };

std::unique_ptr<BindingIter> scan(
    BPlusTree<3>& index,
    Id first, bool first_assigned,
    Id second, bool second_assigned,
    Id third, bool third_assigned,
    Traversal traversal,
    VarId direction_var
)
{
    std::array<std::unique_ptr<ScanRange>, 3> ranges;
    ranges[0] = ScanRange::get(first, first_assigned);
    ranges[1] = ScanRange::get(second, second_assigned);
    ranges[2] = ScanRange::get(third, third_assigned);
    auto index_scan = std::make_unique<IndexScan<3>>(index, std::move(ranges));
    switch (traversal) {
    case Traversal::RIGHT:
        return std::make_unique<EdgeDirectionRight>(std::move(index_scan), direction_var);
    case Traversal::LEFT:
        return std::make_unique<EdgeDirectionLeft>(std::move(index_scan), direction_var);
    default:
        return std::make_unique<EdgeDirectionUndirected>(std::move(index_scan), direction_var);
    }
}

} // namespace

std::unique_ptr<BindingIter> GQL::projection_edge_pattern_iter(
    Id edge,
    Id from,
    Id to,
    VarId direction_var,
    bool edge_assigned,
    bool from_assigned,
    bool to_assigned,
    bool undirected_only
)
{
    auto& storage = *get_query_ctx().projection_ctx->storage;
    const bool has_undirected = storage.get_undirected_edge_count() > 0;
    const bool has_directed = storage.get_directed_edge_count() > 0;

    if (undirected_only && !has_undirected) {
        return std::make_unique<EmptyBindingIter>();
    }

    // The direction variable records how each row traverses its edge. When
    // every edge of the projection is undirected the row is undirected; when
    // some are directed, a row read in from_to order is a right traversal and
    // one read in to_from order a left one (a projection mixing both kinds
    // reports its undirected edges as directed here; telling them apart would
    // take a lookup in the edge_direction index per row).
    const bool all_undirected = undirected_only || (has_undirected && !has_directed);
    const Traversal forward = all_undirected ? Traversal::UNDIRECTED : Traversal::RIGHT;
    const Traversal backward = all_undirected ? Traversal::UNDIRECTED : Traversal::LEFT;
    const bool loop = (from == to);

    std::vector<std::unique_ptr<BindingIter>> iters;

    if (edge_assigned) {
        // Edge-first indexes hold one record per edge; the second orientation
        // is the same record read with the endpoints swapped. A loop has one.
        if (has_undirected) {
            auto& index = gql_model.get_edge_n1_n2();
            iters.push_back(scan(index, edge, true, from, from_assigned, to, to_assigned,
                                 Traversal::UNDIRECTED, direction_var));
            if (!loop) {
                iters.push_back(scan(index, edge, true, to, to_assigned, from, from_assigned,
                                     Traversal::UNDIRECTED, direction_var));
            }
        }
        if (has_directed && !undirected_only) {
            auto& index = gql_model.get_edge_from_to();
            iters.push_back(scan(index, edge, true, from, from_assigned, to, to_assigned,
                                 Traversal::RIGHT, direction_var));
            if (!loop) {
                iters.push_back(scan(index, edge, true, to, to_assigned, from, from_assigned,
                                     Traversal::LEFT, direction_var));
            }
        }
    } else if (from_assigned || !to_assigned) {
        // The first endpoint is the prefix (or nothing is bound): from_to gives
        // the stored orientation, to_from the swapped one.
        iters.push_back(scan(gql_model.get_from_to_edge(), from, from_assigned, to, to_assigned,
                             edge, edge_assigned, forward, direction_var));
        if (!loop) {
            iters.push_back(scan(gql_model.get_to_from_edge(), from, from_assigned, to, to_assigned,
                                 edge, edge_assigned, backward, direction_var));
        }
    } else {
        // Only the second endpoint is bound: read the same two orders with the
        // endpoints swapped so the bound one is the prefix of both searches.
        iters.push_back(scan(gql_model.get_to_from_edge(), to, to_assigned, from, from_assigned,
                             edge, edge_assigned, forward, direction_var));
        iters.push_back(scan(gql_model.get_from_to_edge(), to, to_assigned, from, from_assigned,
                             edge, edge_assigned, backward, direction_var));
    }

    if (iters.empty()) {
        return std::make_unique<EmptyBindingIter>();
    }
    if (iters.size() == 1) {
        return std::move(iters[0]);
    }
    return std::make_unique<Union>(std::move(iters));
}
