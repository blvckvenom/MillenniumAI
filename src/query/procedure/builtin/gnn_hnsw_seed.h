#pragma once

#include <cstddef>
#include <string>

#include "graph_models/common/datatypes/tensor/tensor.h"
#include "query/procedure/procedure_context.h"
#include "storage/index/hnsw/hnsw_index.h"

namespace GQL {
namespace Procedures {

/// An HNSW index declared over a node property, and the query vector a seed
/// argument resolved to.
struct HnswSeededQuery {
    HNSW::HNSWIndex* index;
    tensor::Tensor<float> query;
};

/// Looks up the index named by argument 0 and turns the seed in argument
/// seed_index into a query vector of the index's width.
///
/// The seed is either a literal list of numbers or the id of a node in the
/// indexed graph, whose vector is then read from the indexed property. Shared
/// by gnn_hnsw_search and gnn_hnsw_scan so both accept and reject exactly the
/// same seeds.
///
/// @throws std::runtime_error naming what is wrong with the index or the seed.
HnswSeededQuery resolve_hnsw_seeded_query(const ProcedureContext& ctx, size_t seed_index);

} // namespace Procedures
} // namespace GQL
