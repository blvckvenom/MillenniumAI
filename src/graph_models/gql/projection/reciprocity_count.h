#pragma once

// One-pass counts over the two edge indexes of a graph or projection.
//
// from_to_edge holds (from, to, edge_id) and to_from_edge holds
// (to, from, edge_id); both are B+Trees, so both are sorted on all three
// fields and therefore on their first two. Walking the two streams in
// step, advancing whichever is behind, visits every from_to key once and
// tells whether the same (x, y) also occurs as a to_from key, which means
// the reverse edge y -> x exists. That is the merge step of a merge sort,
// applied to two already sorted inputs; it needs one record of lookahead
// per stream and nothing else.
//
// The counts are the oracle for the UNDIRECTED deduplication key: after
// canonicalisation and prefix deduplication the projection keeps exactly
//     records - reciprocal_pairs - adjacent_duplicates
// relationships. On an unmodified graph adjacent_duplicates is the number
// of genuine parallel edges; on a projection already stored (min, max) it
// is the number of folded reciprocal pairs and reciprocal_pairs is zero.

#include <cstdint>

#include "graph_models/object_id.h"
#include "storage/index/record.h"

namespace GQL::Projection {

struct ReciprocityCounts {
    uint64_t records             = 0;  ///< records read from from_to
    uint64_t self_loops          = 0;  ///< from_to records with from == to
    uint64_t adjacent_duplicates = 0;  ///< consecutive from_to records equal on (from, to)
    uint64_t reciprocal_pairs    = 0;  ///< unordered {a, b}, a < b, with both a->b and b->a
};

template <typename CursorA, typename CursorB>
ReciprocityCounts count_reciprocity(CursorA& from_to, CursorB& to_from) {
    constexpr uint64_t MASK = ObjectId::VALUE_MASK;
    ReciprocityCounts  c;

    Record<3> a{}, b{};
    bool has_a = from_to.next(a);
    bool has_b = to_from.next(b);

    bool     have_prev = false;
    uint64_t p0 = 0, p1 = 0;

    while (has_a) {
        ++c.records;
        const uint64_t a0 = a[0] & MASK;
        const uint64_t a1 = a[1] & MASK;
        const bool     duplicate_of_prev = have_prev && a0 == p0 && a1 == p1;

        if (a0 == a1) ++c.self_loops;
        if (duplicate_of_prev) ++c.adjacent_duplicates;

        // Advance to_from past every key smaller than (a0, a1). Keys are
        // compared lexicographically on the two masked fields.
        while (has_b) {
            const uint64_t b0 = b[0] & MASK;
            const uint64_t b1 = b[1] & MASK;
            if (b0 < a0 || (b0 == a0 && b1 < a1)) {
                has_b = to_from.next(b);
            } else {
                break;
            }
        }

        // A match means the reverse edge exists. Count each unordered pair
        // once (a0 < a1) and once per distinct key (skip duplicates).
        if (has_b && !duplicate_of_prev && a0 < a1) {
            const uint64_t b0 = b[0] & MASK;
            const uint64_t b1 = b[1] & MASK;
            if (b0 == a0 && b1 == a1) ++c.reciprocal_pairs;
        }

        have_prev = true;
        p0 = a0;
        p1 = a1;
        has_a = from_to.next(a);
    }
    return c;
}

}  // namespace GQL::Projection
