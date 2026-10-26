#pragma once

#include <memory>

#include "query/executor/binding_iter.h"
#include "query/id.h"
#include "query/var_id.h"

namespace GQL {
// The binding iterator of an edge pattern (from)-[edge]-(to) evaluated over a
// projection. A projection stores every edge once: an undirected edge in
// canonical order (smaller node id first), a directed one as written; the
// from_to_edge index holds that record and to_from_edge the same record with
// the endpoints swapped. The main graph answers an any-direction pattern with
// both orientations of every edge, and so must the projection, so the pattern
// reads both orders, choosing the pair whose prefix is the bound endpoint. With
// undirected_only the pattern is (from)~[edge]~(to) and matches nothing when
// the projection holds no undirected edge.
std::unique_ptr<BindingIter> projection_edge_pattern_iter(
    Id edge,
    Id from,
    Id to,
    VarId direction_var,
    bool edge_assigned,
    bool from_assigned,
    bool to_assigned,
    bool undirected_only
);
} // namespace GQL
