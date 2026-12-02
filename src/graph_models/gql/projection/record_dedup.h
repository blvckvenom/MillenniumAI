#pragma once

// How many leading fields of a Record<N> define its identity when a sorted
// record stream is deduplicated during a B+Tree build.
//
// The build sorts lexicographically over all N fields, so records that
// agree on the first `fields` fields are adjacent in the stream. Comparing
// each record with its predecessor on that prefix is therefore an exact
// duplicate check: no window, no hash set, no memory beyond one record.
// Within a run of equal prefixes the first record survives, and because
// the sort is total over the remaining fields that is the record with the
// smallest remaining fields.
//
// The full width N is the historical behaviour. For an edge index the
// record is (from, to, edge_id) and every projected edge carries a
// distinct edge_id, so at full width no two edge records ever compare
// equal. Width 2 on an edge index collapses records that agree on
// (from, to) whatever their edge_id; that is what the graph_project key
// deduplicateUndirected asks for. It is the same step PyG's
// torch_geometric.utils.coalesce describes ("row-wise sorts edge_index and
// removes its duplicated entries") applied after our (min, max)
// canonicalisation, and it yields what DGL's to_bidirected returns for a
// mutual pair: a result that "is a simple graph, meaning there is no
// parallel edge".

#include <cstddef>

#include "storage/index/record.h"

namespace GQL::Projection {

struct DedupKeyWidth {
    std::size_t fields;
};

template <std::size_t N>
constexpr DedupKeyWidth full_record_width() noexcept {
    return DedupKeyWidth{N};
}

template <std::size_t N>
inline bool same_dedup_key(const Record<N>& a, const Record<N>& b,
                           DedupKeyWidth width) noexcept {
    const std::size_t n = width.fields < N ? width.fields : N;
    for (std::size_t i = 0; i < n; ++i) {
        if (a[i] != b[i]) return false;
    }
    return true;
}

}  // namespace GQL::Projection
