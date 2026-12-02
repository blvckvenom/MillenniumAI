// Pins the one-pass merge that counts reciprocal pairs, self-loops and
// adjacent duplicates over the two sorted edge indexes. The cursors are
// in-memory so the arithmetic is tested without touching a .leaf file.
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

#include "graph_models/gql/projection/reciprocity_count.h"
#include "graph_models/object_id.h"

namespace {

struct VecCursor {
    std::vector<Record<3>> v;
    std::size_t            i = 0;
    bool next(Record<3>& out) {
        if (i >= v.size()) return false;
        out = v[i++];
        return true;
    }
};

using GQL::Projection::count_reciprocity;

TEST(ReciprocityCount, EmptyStreamsGiveZeros) {
    VecCursor a, b;
    auto c = count_reciprocity(a, b);
    EXPECT_EQ(c.records, 0u);
    EXPECT_EQ(c.self_loops, 0u);
    EXPECT_EQ(c.adjacent_duplicates, 0u);
    EXPECT_EQ(c.reciprocal_pairs, 0u);
}

TEST(ReciprocityCount, PathHasNoPairs) {
    // 1->2, 2->3. to_from holds (to, from, edge_id).
    VecCursor a{{{1, 2, 10}, {2, 3, 11}}};
    VecCursor b{{{2, 1, 10}, {3, 2, 11}}};
    auto c = count_reciprocity(a, b);
    EXPECT_EQ(c.records, 2u);
    EXPECT_EQ(c.reciprocal_pairs, 0u);
    EXPECT_EQ(c.adjacent_duplicates, 0u);
    EXPECT_EQ(c.self_loops, 0u);
}

TEST(ReciprocityCount, MutualEdgeCountsOnce) {
    // 1->2 and 2->1: one unordered pair.
    VecCursor a{{{1, 2, 10}, {2, 1, 11}}};
    VecCursor b{{{1, 2, 11}, {2, 1, 10}}};
    auto c = count_reciprocity(a, b);
    EXPECT_EQ(c.records, 2u);
    EXPECT_EQ(c.reciprocal_pairs, 1u);
    EXPECT_EQ(c.adjacent_duplicates, 0u);
}

TEST(ReciprocityCount, SelfLoopIsNotAPair) {
    VecCursor a{{{3, 3, 10}}};
    VecCursor b{{{3, 3, 10}}};
    auto c = count_reciprocity(a, b);
    EXPECT_EQ(c.self_loops, 1u);
    EXPECT_EQ(c.reciprocal_pairs, 0u);
}

TEST(ReciprocityCount, CanonicalisedPairShowsAsAdjacentDuplicate) {
    // What an UNDIRECTED projection stores for a mutual pair: two records
    // equal on (from, to), different edge_id. No reciprocal pair is visible
    // because both directions were folded into (min, max).
    VecCursor a{{{1, 2, 10}, {1, 2, 11}}};
    VecCursor b{{{2, 1, 10}, {2, 1, 11}}};
    auto c = count_reciprocity(a, b);
    EXPECT_EQ(c.adjacent_duplicates, 1u);
    EXPECT_EQ(c.reciprocal_pairs, 0u);
}

TEST(ReciprocityCount, ParallelPlusMutualCollapseToOne) {
    // 1->2 twice and 2->1 once: after UNDIRECTED dedup all three become one.
    VecCursor a{{{1, 2, 10}, {1, 2, 11}, {2, 1, 12}}};
    VecCursor b{{{1, 2, 12}, {2, 1, 10}, {2, 1, 11}}};
    auto c = count_reciprocity(a, b);
    EXPECT_EQ(c.records, 3u);
    EXPECT_EQ(c.adjacent_duplicates, 1u);
    EXPECT_EQ(c.reciprocal_pairs, 1u);
    EXPECT_EQ(c.records - c.adjacent_duplicates - c.reciprocal_pairs, 1u);
}

TEST(ReciprocityCount, TypeTagsAreStrippedBeforeComparing) {
    const uint64_t tag = 0xE0ULL << 56;
    VecCursor a{{{tag | 1, tag | 2, 10}, {tag | 2, tag | 1, 11}}};
    VecCursor b{{{tag | 1, tag | 2, 11}, {tag | 2, tag | 1, 10}}};
    auto c = count_reciprocity(a, b);
    EXPECT_EQ(c.reciprocal_pairs, 1u);
}

}  // namespace
